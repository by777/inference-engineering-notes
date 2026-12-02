# Lesson 11 附：ORT Profile JSON 解读指南

> 以 `profile.json_2026-08-03_13-46-44_786.json`（`./main profile 1` 生成）为示例
> 环境：ORT 1.27.0，3 层 MLP 模型，4 线程，跑 1 次推理（+1 预热）
>
> 课程总体说明、bench 结论、踩坑清单见 [README.md](./README.md)；本文专注 **JSON 怎么读**。
> §1–§7 是对着上面那份示例文件逐行讲的；§8 是 profiling API 本身的坑（实测过）。

---

## 1. 这是什么格式

**Chrome Trace 格式**（`chrome://tracing` / [Perfetto](https://ui.perfetto.dev) 的输入格式）。
顶层是一个**事件数组**（ORT 1.27+ 直接是 `[...]`，旧版是 `{"traceEvents": [...]}`）。

每个事件的关键字段：

| 字段 | 含义 |
|------|------|
| `cat` | 类别：`Node`=算子执行 / `Session`=会话阶段 |
| `name` | 事件名：`xxx_kernel_time`（带节点名前缀） |
| `dur` | 持续时间（**微秒 us**，不是毫秒！） |
| `ts` | 开始时间戳（us，相对 profiling 开始） |
| `args.op_name` | 算子类型（分析热点**必须用它**，不是 name） |
| `args.node_index` | 优化后图中的节点序号 |
| `args.thread_scheduling_stats` | 线程调度详情（多线程是否生效） |

---

## 2. 示例文件的行号索引（只跑 1 次 = 14 条事件）

```
行  9   model_loading_uri       dur=1746  ← 读模型文件 (一次性)
行 19   session_initialization  dur=2365  ← 建图+图优化 (一次性)

──── 第 1 次推理 = 预热 (冷启动) ────
行 29   fused Gemm1  dur=55     ← 冷启动, 慢 5 倍 (op_name=FusedGemm, 行56)
行 96   fused Gemm2  dur=21
行 163  Gemm3       dur=3
行 228  Softmax1    dur=9
行 288  SequentialExecutor  dur=98   ← 整次执行区间
行 298  model_run   dur=107          ← 整次推理总耗时

──── 第 2 次推理 = 正式 (热了) ────
行 308  fused Gemm1  dur=10     ← 55 → 10, 预热效果明显
行 375  fused Gemm2  dur=13
行 442  Gemm3       dur=2
行 507  Softmax1    dur=2
行 567  SequentialExecutor  dur=34
行 577  model_run   dur=38     ← 107 → 38, 预热后的稳定值（仍含 profiling 开销）
```

**最核心的 6 行：**

| 行号 | 是什么 | 值 | 结论 |
|------|--------|-----|------|
| 行 29 | 第 1 次 Gemm1 | 55 us | 冷启动慢 ~5 倍 |
| 行 308 | 第 2 次 Gemm1 | 10 us | 预热后稳定 |
| 行 298 | 第 1 次 model_run | 107 us | 含冷启动，不可信 |
| 行 577 | 第 2 次 model_run | 38 us | 预热后稳定值，**但不是真实性能**（少 3 倍，见 §4） |
| 行 56 | op_name | FusedGemm | Gemm1/2 已被算子融合 |
| 行 288→567 | SequentialExecutor | 98→34 | 每次推理的执行区间 |

> ⚠️ 38 us 是"开着 profiling 跑出来的"，同一台机器 `./main bench 2000 4` 只有 **12 us**。
> 这份 JSON 的正确用法是看**占比**（谁占大头），不是看绝对值。

---

## 3. 怎么读：三步法

### 3.1 看整体时间线（`ts` + `dur`）

```
ts=1     dur=1746  model_loading_uri
ts=1750  dur=2365  session_initialization   ← 这两条是一次性的, 不计入推理耗时
ts=4129  dur=55    fused Gemm1 (预热, 慢)
ts=4235  dur=10    fused Gemm1 (正式, 快)   ← 之后稳定
```

> **前几次 `dur` 明显偏大 = 冷启动**。session 创建、内存池、kernel 首次编译都是一次性开销。

### 3.2 找热点（`args.op_name` 聚合）

| op_name | 第 2 次推理 dur | 说明 |
|---------|----------------|------|
| FusedGemm (Gemm1+Gemm2) | 10 + 13 = 23 us | **热点** |
| Gemm | 2 us | 未融合（输出接 Softmax） |
| Softmax | 2 us | 几乎可忽略 |

`./main profile 20` 跑多次取均值更可靠（`analyze_profile.py` 已默认丢掉第 1 次）：

| op_name | 每次推理均值 | 占比 |
|---------|-------------|------|
| **FusedGemm** | **15 us** | **~81%** |
| Gemm | 2.1 us | ~11% |
| Softmax | 1.4 us | ~7.5% |

> 注意：**必须用 `args.op_name` 聚合**，不能用 `name`——`name` 带节点前缀（`fused Gemm1_kernel_time`），每个都不重复，聚合无意义。
>
> 还要注意**先分节点、再按 op 求和**：`FusedGemm` 对应 Gemm1/Gemm2 两个节点，各自一条事件。
> 如果按事件条数平均，两个节点会被平均成"一个节点"的耗时（少算一半）。

### 3.3 看线程是否生效（`thread_scheduling_stats`）

```json
"main_thread": { "core": 14, "Run": 6, "Wait": 0 },
"sub_threads": {
    "...120": { "num_run": 3, "core": 6 },
    "...416": { "num_run": 3, "core": 4 },
    "...712": { "num_run": 3, "core": 25 }
}
```

**1 主 + 3 子 = 4 线程配置确实生效**，Gemm 被切块并行。`num_run` 逐次递增 = 同一节点执行多次。

---

## 4. 性能账本（示例数据的结论）

先明确一件事：**这份 JSON 里所有 `dur` 都是"开着 profiling 测出来的"**，
profiler 每个 kernel 前后打时间戳，实测让每次 Run 慢了近一倍（见 §8.1）。
所以下面的数字只能用来**看占比**，绝对值要去 `./main bench` 拿。

```
这份 JSON (行 577, 第 2 次推理):  38 us
  ├─ 算子计算: 10+13+2+2 = 27 us   (71%)
  └─ 其余:     38 - 27   = 11 us   (29%)

同一台机器 ./main bench 2000 4 :  12 us   ← 真实绝对值，差 3 倍
```

优化方向：

- **算子耗时 (71%)** → 优化 Gemm 本身（int8 量化 / 更好实现 / 减小 hidden size）。
  `make profile` 跑 20 次后统计更稳：FusedGemm 占 **~81%**，Gemm ~11%，Softmax ~7.5%。
- **剩下的 29% 不是"搬运开销"** → 实测这 11 us 主要是打点、调度和内存池查找。
  Lesson 12 的 IoBinding 在本模型上只提升 **0.1%~1.2%**（`./main bench 5000` 实测），
  CPU 小模型没有拷贝可省。IoBinding 的收益在 GPU / 大张量 / 零拷贝场景。

---

## 5. 分析方法（命令行）

```bash
# ① 用脚本聚合热点（默认丢掉第 1 次冷启动）
python3 analyze_profile.py profile.json_*.json
#   total events / 推理次数 / Top 10 热点算子(均值+占比) / 框架开销
python3 analyze_profile.py profile.json_*.json --all   # 连预热一起算

# ② 看时间线瀑布图 (推荐)
# Chrome: 打开 chrome://tracing → Load → 选 json
# 或在线: https://ui.perfetto.dev → Open trace file

# ③ 手动快速查某行
grep -n '"name"\|"dur"\|"op_name"' profile.json_*.json
```

---

## 6. 常见误区

| 误区 | 正解 |
|------|------|
| "这么多事件 = 这么多节点？" | 事件 = **节点 × 执行次数**。跑 N 次推理，每个节点出现 N 条 |
| "用 `name` 聚合热点" | 用 `args.op_name`，`name` 带节点前缀无法合并 |
| "`dur` 单位是毫秒" | 是**微秒**（us），1000 us = 1 ms |
| "第一次推理的耗时可信" | 不可信，冷启动。看预热后的稳定值 |
| "`dur` 就是真实耗时" | **不是**。开 profiling 每次 Run 慢约一倍，绝对值只能用 bench 测（§8.1） |
| "顶层是 dict" | 1.27+ 是**数组**，脚本要兼容两种 |

---

## 7. 实操建议

- **profile 次数**：`./main profile 1` 看结构；`profile 20` 统计稳定热点（`make profile` 一步到位）
- **分工**：profile 看"**占比**"，bench 看"**绝对值**"，两个都要跑
- **优化后复测**：改完再跑 `make profile` 对比占比，跑 `make bench` 对比绝对值


```json
[
    {
        "cat": "Session",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 1746,
        "ts": 1,
        "ph": "X",
        "name": "model_loading_uri",
        "args": {}
    },
    {
        "cat": "Session",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 2365,
        "ts": 1750,
        "ph": "X",
        "name": "session_initialization",
        "args": {}
    },
    {
        "cat": "Node",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 55,
        "ts": 4129,
        "ph": "X",
        "name": "fused Gemm1_kernel_time",
        "args": {
            "node_index": "6",
            "provider": "CPUExecutionProvider",
            "activation_size": "1024",
            "input_type_shape": [
                {
                    "float": [
                        1,
                        256
                    ]
                },
                {
                    "float": [
                        1024
                    ]
                }
            ],
            "output_type_shape": [
                {
                    "float": [
                        1,
                        1024
                    ]
                }
            ],
            "output_size": "4096",
            "op_name": "FusedGemm",
            "thread_scheduling_stats": {
                "main_thread": {
                    "thread_pool_name": "session-1-intra-op",
                    "thread_id": "140424732347264",
                    "block_size": [
                        1
                    ],
                    "core": 14,
                    "Distribution": 1,
                    "DistributionEnqueue": 0,
                    "Run": 14,
                    "Wait": 6,
                    "WaitRevoke": 0
                },
                "sub_threads": {
                    "140424700229120": {
                        "num_run": 1,
                        "core": 6
                    },
                    "140424691836416": {
                        "num_run": 1,
                        "core": 4
                    },
                    "140424683443712": {
                        "num_run": 1,
                        "core": 25
                    }
                }
            },
            "parameter_size": "4096"
        }
    },
    {
        "cat": "Node",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 21,
        "ts": 4186,
        "ph": "X",
        "name": "fused Gemm2_kernel_time",
        "args": {
            "op_name": "FusedGemm",
            "thread_scheduling_stats": {
                "main_thread": {
                    "thread_pool_name": "session-1-intra-op",
                    "thread_id": "140424732347264",
                    "block_size": [
                        1
                    ],
                    "core": 14,
                    "Distribution": 0,
                    "DistributionEnqueue": 0,
                    "Run": 6,
                    "Wait": 10,
                    "WaitRevoke": 0
                },
                "sub_threads": {
                    "140424700229120": {
                        "num_run": 2,
                        "core": 6
                    },
                    "140424691836416": {
                        "num_run": 2,
                        "core": 4
                    },
                    "140424683443712": {
                        "num_run": 2,
                        "core": 25
                    }
                }
            },
            "parameter_size": "1024",
            "activation_size": "4096",
            "node_index": "7",
            "provider": "CPUExecutionProvider",
            "output_size": "1024",
            "input_type_shape": [
                {
                    "float": [
                        1,
                        1024
                    ]
                },
                {
                    "float": [
                        256
                    ]
                }
            ],
            "output_type_shape": [
                {
                    "float": [
                        1,
                        256
                    ]
                }
            ]
        }
    },
    {
        "cat": "Node",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 3,
        "ts": 4210,
        "ph": "X",
        "name": "Gemm3_kernel_time",
        "args": {
            "op_name": "Gemm",
            "activation_size": "1024",
            "node_index": "4",
            "input_type_shape": [
                {
                    "float": [
                        1,
                        256
                    ]
                },
                {
                    "float": [
                        10
                    ]
                }
            ],
            "output_type_shape": [
                {
                    "float": [
                        1,
                        10
                    ]
                }
            ],
            "provider": "CPUExecutionProvider",
            "output_size": "40",
            "thread_scheduling_stats": {
                "main_thread": {
                    "thread_pool_name": "session-1-intra-op",
                    "thread_id": "140424732347264",
                    "block_size": [],
                    "core": 14,
                    "Distribution": 0,
                    "DistributionEnqueue": 0,
                    "Run": 0,
                    "Wait": 0,
                    "WaitRevoke": 0
                },
                "sub_threads": {
                    "140424700229120": {
                        "num_run": 2,
                        "core": 6
                    },
                    "140424691836416": {
                        "num_run": 2,
                        "core": 4
                    },
                    "140424683443712": {
                        "num_run": 2,
                        "core": 25
                    }
                }
            },
            "parameter_size": "40"
        }
    },
    {
        "cat": "Node",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 9,
        "ts": 4215,
        "ph": "X",
        "name": "Softmax1_kernel_time",
        "args": {
            "op_name": "Softmax",
            "node_index": "5",
            "activation_size": "40",
            "output_type_shape": [
                {
                    "float": [
                        1,
                        10
                    ]
                }
            ],
            "parameter_size": "0",
            "thread_scheduling_stats": {
                "main_thread": {
                    "thread_pool_name": "session-1-intra-op",
                    "thread_id": "140424732347264",
                    "block_size": [],
                    "core": 14,
                    "Distribution": 0,
                    "DistributionEnqueue": 0,
                    "Run": 0,
                    "Wait": 0,
                    "WaitRevoke": 0
                },
                "sub_threads": {
                    "140424700229120": {
                        "num_run": 2,
                        "core": 6
                    },
                    "140424691836416": {
                        "num_run": 2,
                        "core": 4
                    },
                    "140424683443712": {
                        "num_run": 2,
                        "core": 25
                    }
                }
            },
            "input_type_shape": [
                {
                    "float": [
                        1,
                        10
                    ]
                }
            ],
            "provider": "CPUExecutionProvider",
            "output_size": "40"
        }
    },
    {
        "cat": "Session",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 98,
        "ts": 4128,
        "ph": "X",
        "name": "SequentialExecutor::Execute",
        "args": {}
    },
    {
        "cat": "Session",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 107,
        "ts": 4122,
        "ph": "X",
        "name": "model_run",
        "args": {}
    },
    {
        "cat": "Node",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 10,
        "ts": 4235,
        "ph": "X",
        "name": "fused Gemm1_kernel_time",
        "args": {
            "activation_size": "1024",
            "node_index": "6",
            "op_name": "FusedGemm",
            "output_size": "4096",
            "parameter_size": "4096",
            "input_type_shape": [
                {
                    "float": [
                        1,
                        256
                    ]
                },
                {
                    "float": [
                        1024
                    ]
                }
            ],
            "thread_scheduling_stats": {
                "main_thread": {
                    "thread_pool_name": "session-1-intra-op",
                    "thread_id": "140424732347264",
                    "block_size": [
                        1
                    ],
                    "core": 14,
                    "Distribution": 0,
                    "DistributionEnqueue": 0,
                    "Run": 6,
                    "Wait": 0,
                    "WaitRevoke": 0
                },
                "sub_threads": {
                    "140424700229120": {
                        "num_run": 3,
                        "core": 6
                    },
                    "140424691836416": {
                        "num_run": 3,
                        "core": 4
                    },
                    "140424683443712": {
                        "num_run": 3,
                        "core": 25
                    }
                }
            },
            "output_type_shape": [
                {
                    "float": [
                        1,
                        1024
                    ]
                }
            ],
            "provider": "CPUExecutionProvider"
        }
    },
    {
        "cat": "Node",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 13,
        "ts": 4247,
        "ph": "X",
        "name": "fused Gemm2_kernel_time",
        "args": {
            "output_size": "1024",
            "op_name": "FusedGemm",
            "thread_scheduling_stats": {
                "main_thread": {
                    "thread_pool_name": "session-1-intra-op",
                    "thread_id": "140424732347264",
                    "block_size": [
                        1
                    ],
                    "core": 14,
                    "Distribution": 0,
                    "DistributionEnqueue": 0,
                    "Run": 3,
                    "Wait": 5,
                    "WaitRevoke": 0
                },
                "sub_threads": {
                    "140424700229120": {
                        "num_run": 4,
                        "core": 6
                    },
                    "140424691836416": {
                        "num_run": 4,
                        "core": 4
                    },
                    "140424683443712": {
                        "num_run": 4,
                        "core": 25
                    }
                }
            },
            "parameter_size": "1024",
            "activation_size": "4096",
            "input_type_shape": [
                {
                    "float": [
                        1,
                        1024
                    ]
                },
                {
                    "float": [
                        256
                    ]
                }
            ],
            "node_index": "7",
            "output_type_shape": [
                {
                    "float": [
                        1,
                        256
                    ]
                }
            ],
            "provider": "CPUExecutionProvider"
        }
    },
    {
        "cat": "Node",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 2,
        "ts": 4262,
        "ph": "X",
        "name": "Gemm3_kernel_time",
        "args": {
            "parameter_size": "40",
            "provider": "CPUExecutionProvider",
            "node_index": "4",
            "activation_size": "1024",
            "thread_scheduling_stats": {
                "main_thread": {
                    "thread_pool_name": "session-1-intra-op",
                    "thread_id": "140424732347264",
                    "block_size": [],
                    "core": 14,
                    "Distribution": 0,
                    "DistributionEnqueue": 0,
                    "Run": 0,
                    "Wait": 0,
                    "WaitRevoke": 0
                },
                "sub_threads": {
                    "140424700229120": {
                        "num_run": 4,
                        "core": 6
                    },
                    "140424691836416": {
                        "num_run": 4,
                        "core": 4
                    },
                    "140424683443712": {
                        "num_run": 4,
                        "core": 25
                    }
                }
            },
            "input_type_shape": [
                {
                    "float": [
                        1,
                        256
                    ]
                },
                {
                    "float": [
                        10
                    ]
                }
            ],
            "output_size": "40",
            "output_type_shape": [
                {
                    "float": [
                        1,
                        10
                    ]
                }
            ],
            "op_name": "Gemm"
        }
    },
    {
        "cat": "Node",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 2,
        "ts": 4266,
        "ph": "X",
        "name": "Softmax1_kernel_time",
        "args": {
            "node_index": "5",
            "input_type_shape": [
                {
                    "float": [
                        1,
                        10
                    ]
                }
            ],
            "output_size": "40",
            "activation_size": "40",
            "op_name": "Softmax",
            "output_type_shape": [
                {
                    "float": [
                        1,
                        10
                    ]
                }
            ],
            "thread_scheduling_stats": {
                "main_thread": {
                    "thread_pool_name": "session-1-intra-op",
                    "thread_id": "140424732347264",
                    "block_size": [],
                    "core": 14,
                    "Distribution": 0,
                    "DistributionEnqueue": 0,
                    "Run": 0,
                    "Wait": 0,
                    "WaitRevoke": 0
                },
                "sub_threads": {
                    "140424700229120": {
                        "num_run": 4,
                        "core": 6
                    },
                    "140424691836416": {
                        "num_run": 4,
                        "core": 4
                    },
                    "140424683443712": {
                        "num_run": 4,
                        "core": 25
                    }
                }
            },
            "provider": "CPUExecutionProvider",
            "parameter_size": "0"
        }
    },
    {
        "cat": "Session",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 34,
        "ts": 4235,
        "ph": "X",
        "name": "SequentialExecutor::Execute",
        "args": {}
    },
    {
        "cat": "Session",
        "pid": 1967460,
        "tid": 1967460,
        "dur": 38,
        "ts": 4231,
        "ph": "X",
        "name": "model_run",
        "args": {}
    }
]
```
---

## 8. profiling API 细节（实测补充）

这一节的内容都在本机（ORT 1.27.0、gcc 11.4、i9-14900K）实测过，
对应的可执行验证就是 `./main overhead` 和下文的小程序。

### 8.1 profiler 自身开销约一倍，绝对值别从 JSON 里读

同一进程、同线程数（4），只差 `EnableProfiling` 一个开关：

```
$ ./main overhead 2000 4
profiling OFF: 12.296 us / iter
profiling ON : 23.2 ~ 23.8 us / iter  (+90% ~ +93%)
```

每个 kernel 前后要记时间戳，还要收集 `thread_scheduling_stats`（主线程 Run/Wait、
每个子线程跑在哪颗核上），小模型上这个打点成本比算子本身还大。

**结论**：JSON 的 `dur` 用来算**占比**（谁是热点、各占几成），
绝对值永远去 `./main bench` 拿。

### 8.2 三个粒度的开关

| API | 生效范围 | 产物 |
|---|---|---|
| `EnableProfiling(opts, prefix)` | **整个 Session**，从 CreateSession 开始记 | 一个 JSON，含 session 初始化 + 每次 Run |
| `DisableProfiling(opts)` | 同上，建 session 前反悔用 | 建出来的 session 不带 profiler |
| `RunOptionsEnableProfiling(ro, prefix)` | **单次 Run**（ORT ≥ 1.25） | 每次 Run 一个 JSON，只有这一次的事件 |

`DisableProfiling` 的参数是 `OrtSessionOptions*`，**不是** `OrtSession*`。
传错了编译器只给 `-Wincompatible-pointer-types` 警告，运行时直接段错误。

```c
EnableProfiling(opts, "profile.json");
DisableProfiling(opts);            // ✅ 建 session 前取消
// DisableProfiling(session);      // ❌ 类型不对，运行时崩
```

### 8.3 `SessionEndProfiling` 只能调一次

调过一次 profiler 就永久停了，之后**返回空字符串**，再跑也不记：

```
段1 文件=[/tmp/seg.json_2026-11-25_17-19-18_833.json]   ← 前 3 次推理
段2 文件=[]                                              ← 后 2 次，什么都没有
```

想分段统计只有两条路：建两个 Session，或者用 §8.2 的 per-run profiling。

### 8.4 per-run profiling 的文件名会撞

`RunOptionsEnableProfiling` 的文件名 = `prefix` + **毫秒级**时间戳。
小模型一次 Run 只要几十微秒，同一毫秒内会开好几次 → **文件互相覆盖**。
实测连跑 5 次，只活下来 2 个文件（其余 3 次的数据直接没了，没有任何报错）：

```
$ ./collide          # 同一个 prefix，5 次 Run
/tmp/col.json_2026-11-27_10-16-45_724.json   model_run x 1
/tmp/col.json_2026-11-27_10-16-45_725.json   model_run x 1   ← 5 次只剩这 2 份
```

要每次都拿到，就每次换 prefix（`run0.json`、`run1.json`…）；或者干脆用 Session 级 profiling。

### 8.5 `ts` 换算成绝对时间

JSON 里的 `ts` 是从 profiling 开始算的相对微秒。要和 perf / 应用日志对齐，
先取锚点（`CLOCK_REALTIME` 纳秒）：

```c
uint64_t start_ns = 0;
api->SessionGetProfilingStartTimeNs(session, &start_ns);
// 绝对时间 = start_ns + ts * 1000
```

实测锚点比调用时的 `clock_gettime` 早约 3 ms（就是建 Session 的耗时），
所以 `model_loading_uri` 的 `ts=1` 表示"从开始建 session 那一刻计时"。

### 8.6 Python 读同一个模型要先降 IR

`gen_model.py` 用当前 `onnx` 的默认 `ir_version=13`。C API（1.27）能吃，
但 pip 装的 ORT 1.23.2 只到 IR 11：

```
Unsupported model IR version: 13, max supported IR version: 11
```

```python
import onnx
m = onnx.load("mlp3.onnx")
m.ir_version = 11
onnx.save(m, "mlp3_ir11.onnx")
```

### 8.7 inter-op 线程在串行图上完全无效

本模型是纯串行链（Gemm→Relu→Gemm→…），实测：

```
./main bench 500 <t>  1    4    16      ← inter_threads
Average:            12us  12us  12us
```

`SetInterOpNumThreads` 只对**有分支的图**有用，而且还得配
`SetSessionExecutionMode(opts, ORT_PARALLEL)`。Python 侧对照实验
（SEQUENTIAL vs PARALLEL × inter=1/4）也验证了：这个模型上全在噪声范围内。

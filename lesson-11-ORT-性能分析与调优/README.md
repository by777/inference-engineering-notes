# Lesson 11: 性能分析与调优

> 环境：ORT 1.27.0（`../ort-bin`）、gcc 11.4、Ubuntu 22.04、i9-14900K（24C/32T）
> 模型：3 层 MLP，`X[1,256] → Gemm+Relu → Gemm+Relu → Gemm → Softmax → Y[1,10]`

一句话：**先测（bench）再拆（profile），别凭经验调线程数。**

---

## 一、这课要回答什么

| 问题 | 用什么回答 | 结论 |
|---|---|---|
| 一次推理多快？ | `./main bench` | 4 线程 ~12 us，8 线程 ~9 us |
| 该开几个线程？ | `make bench` 扫描 | **8 线程最优**，16 开始抖，32 打回串行水平 |
| 慢在哪个算子？ | `make profile` + Perfetto | FusedGemm 一个占 **~81%** |
| profiling 本身准吗？ | `make overhead` | **不准，开 profiling 慢 ~90%**，只能看占比 |

---

## 二、两个核心东西

### 1. 线程数：intra-op vs inter-op

```c
SetIntraOpNumThreads(opts, n);   // 算子内部并行：Gemm 的 M/N/K 切块靠它
SetInterOpNumThreads(opts, m);   // 算子之间并行：只有图有分支才有用
```

本模型是纯串行链（Gemm1→Relu→Gemm2→...），所以 **inter-op 完全无效**（实测 inter=1/4/16 都是 12 us）。要真正并行执行算子还得配 `SetSessionExecutionMode(opts, ORT_PARALLEL)`，而且对分支多的图才有意义。

`make bench` 实测（2000 iters，跑 4 轮取区间）：

| intra | 耗时 | 说明 |
|---|---|---|
| 1 | 0.025–0.027 ms | 串行 |
| 2 | 0.016–0.017 ms | |
| 4 | 0.012–0.013 ms | |
| **8** | **0.009 ms** | **最优，且最稳定** |
| 16 | 0.010–0.018 ms | 开始抖，调度开销咬人 |
| 32 | 0.020–0.024 ms | **打回 1 线程水平**，并行收益全被开销吃掉 |

> 坑：这个模型 ~8 线程就吃满了，线程再多只是空转 + 抢核。`nproc` 是 32 也**不要**照抄，
> 更不要按"核数越多越快"来设。数字随机器变，方法不变：扫一遍，取拐点。

### 2. Profiling：一个 Chrome Trace JSON

```c
EnableProfiling(opts, "profile.json");   // 必须在 CreateSession 之前
... Run 若干次 ...
SessionEndProfiling(session, allocator, &path);   // 返回真实文件名（带时间戳）
```

产物是 Chrome Trace 格式，`chrome://tracing` 或 https://ui.perfetto.dev 打开看瀑布图。
**字段语义、行号索引、三种读法都在 [PROFILE_GUIDE.md](./PROFILE_GUIDE.md)**，这里只讲结论。

---

## 三、实测结论

### 3.1 热点：FusedGemm 一个占八成

`make profile`（20 次推理，自动丢掉第 1 次冷启动）：

```
推理次数: 21  (每个节点 21 条事件)

===== Top 10 热点算子 (预热后, 每次推理均值) =====
  op_name                                耗时  占比
  FusedGemm                          15.1 us   81.0%
  Gemm                                2.1 us   11.3%
  Softmax                             1.4 us    7.8%

算子总耗时 / 次推理: 18.7 us
model_run 总耗时     : 24.4 us  (框架开销 5.7 us)
```

三个要点：

1. **6 个节点变成 4 个 kernel** —— Relu 被融进 Gemm 了（`ORT_ENABLE_ALL` 的融合）。
   profile 反映的是**优化后**的图，不是 ONNX 里的节点数。
2. `FusedGemm` 是 Gemm1+Gemm2 两个节点，**必须按 `args.op_name` 聚合**才看得见；按 `name`（`fused Gemm1_kernel_time`）聚合每个都是独立一项，没有意义。
3. `Gemm3` 后面没有 Relu 可融（Softmax 不在 Gemm 的融合列表里），所以单独成 kernel。
   融合看的是**图结构**，不是"算子重不重要"——没有可融的邻居就融不了。

→ 优化方向很明确：**优化 Gemm**（换 int8、换更好的 GEMM 实现、或减小 hidden size），别去动 Softmax。

### 3.2 冷启动：第 1 次不可信

从 JSON 里能直接看出来（同一个 kernel 的 `dur`）：

| 节点 | 第 1 次（冷） | 预热后均值 |
|---|---|---|
| fused Gemm1 | 39–46 us | 7.6–8.6 us |
| fused Gemm2 | 19–23 us | 7.8–8.1 us |
| Softmax1 | 8–9 us | 1.4–2.2 us |
| **model_run** | **89–99 us** | **24.6–27.4 us** |

冷启动慢 3–5 倍：内存池首次分配、kernel 首次选择/预打包、线程池拉起。
所以 `analyze_profile.py` **默认丢掉第 1 次**（`--all` 可以保留）。

> 老文档把 `profile 1` 里的 `行 577 model_run = 38us` 标成"真实单次推理耗时"，
> 有两处不对：① 同一份文件里第 1 条是 107us，38us 只是预热后的值；
> ② 38us 仍带着 profiling 开销，同一台机器 bench 只有 12us。

### 3.3 profiling 本身有 ~2x 开销

`make overhead` 在同一进程里只差 `EnableProfiling` 一个开关：

```
profiling OFF: 12.296 us / iter
profiling ON : 23.2 ~ 23.8 us / iter  (+90% ~ +93%)
```

每个 kernel 前后要打时间戳 + 收集线程调度信息，小模型上这个打点成本比算子本身还大。

> **推论：profile 出来的 `dur` 只能看相对占比，绝对值永远用 `bench` 测。**
> （上面 model_run 24.4 us vs bench 12.2 us，差了一倍，就是这个原因。）

### 3.4 "框架开销"不是"拷贝开销"

`model_run - Σkernel` 剩的 5.7 us（约 23%），老文档把它算成"搬运开销"，并说 Lesson 12 的 IoBinding 能回收。**实测不成立**：

```
lesson-12 ./main bench 5000
普通 Run:  0.012 ms/iter
IoBinding: 0.012 ms/iter
提升: 0.1% ~ 1.2%
```

这 5.7 us 主要是**打点本身 + 调度 + 内存池查找**，不是张量拷贝（本模型总共才 ~5KB 数据，纯 CPU 内存）。IoBinding 在 CPU 小模型上基本没收益，对 GPU / 大模型 / 零拷贝场景才有意义。

---

## 四、文件分工

| 文件 | 作用 |
|---|---|
| `main.c` | C API 演示：`bench` / `profile` / `overhead` 三个模式 |
| `gen_model.py` | 生成 `mlp3.onnx`（*.onnx 被 gitignore，需自己生成） |
| `analyze_profile.py` | 解析 profile json，按 op_name 聚合、默认丢预热、算出框架开销 |
| `PROFILE_GUIDE.md` | JSON 格式逐字段解读 + 行号索引（对着 `profile.json_2026-08-03_13-46-44_786.json`） |
| `Makefile` | `model` / `bench` / `profile` / `overhead` / `clean` |
| `run_bench.sh` | 早期手写脚本，功能已被 Makefile 覆盖，留作对照 |

```bash
make model      # 生成模型
make bench      # 线程数扫描
make profile    # 跑 20 次 + 自动分析热点
make overhead   # 量化 profiler 开销
```

---

## 五、几个容易踩的坑

### 1. `SessionEndProfiling` 只能调一次

调过一次之后 profiler 就永久停了，**再调返回空字符串**，之后的 `Run` 也不再记录：

```
段1 文件=[/tmp/seg.json_2026-11-25_17-19-18_833.json]   ← 3 次推理的事件
段2 文件=[]                                              ← 后面 2 次，什么都没有
```

想分段统计，只能建两个 Session，或者用下面的 per-run profiling。

### 2. 想只 profile 某几次推理：用 `RunOptions`

`RunOptionsEnableProfiling`（ORT ≥ 1.25）：

```c
OrtRunOptions *ro; CreateRunOptions(&ro);
RunOptionsEnableProfiling(ro, "run.json");   // prefix
Run(session, ro, ...);                        // 只记这一次
RunOptionsDisableProfiling(ro);
```

代价是**每次 Run 一个文件**（文件里只有那一次的事件，没有 session 初始化）。

> 坑：文件名是 `prefix` + **毫秒**时间戳。同一毫秒内连续开多次会**互相覆盖**（实测 4 次只留下 2 个文件）。要分开就每次换 prefix。

### 3. `DisableProfiling` 是 SessionOptions 上的，不是 Session 上的

```c
EnableProfiling(opts, ...);
DisableProfiling(opts);        // 建 session 前反悔：合法，session 就不带 profiler
// DisableProfiling(session);  // 编译能过，但参数类型不对，运行会崩
```

### 4. `SessionGetProfilingStartTimeNs` 把 `ts` 换算成绝对时间

JSON 里的 `ts` 是从 profiling 开始的相对微秒。要跟其它 trace / 日志对齐，先拿锚点：

```c
uint64_t start_ns;
SessionGetProfilingStartTimeNs(session, &start_ns);   // CLOCK_REALTIME 纳秒
```

实测与 `clock_gettime(CLOCK_REALTIME)` 相差 3 ms（就是建 session 的耗时），可以认为 `绝对时间 = start_ns + ts*1000`。

### 5. 想用 Python 读同一个模型：先降 IR 版本

`gen_model.py` 用当前 onnx 默认 `ir_version=13`。C API（ORT 1.27）能吃，但 **pip 装的 ORT 1.23.2 只支持到 IR 11**：

```
Unsupported model IR version: 13, max supported IR version: 11
```

```python
import onnx
m = onnx.load("mlp3.onnx"); m.ir_version = 11; onnx.save(m, "mlp3_ir11.onnx")
```

### 6. `dur` 是微秒，顶层是数组

- `dur` 单位 **us**，不是 ms。
- ORT 1.27+ 顶层直接是 `[...]`，旧版是 `{"traceEvents": [...]}`，脚本要兼容两种（`analyze_profile.py` 已处理）。

---

## 六、这课没覆盖的

- **算子内部**哪一行慢、cache miss、IPC —— ORT profiler 只管到 kernel 边界，要 `perf record -g` + 火焰图。
- **模型加载 / 图优化**耗时 —— `model_loading_uri` / `session_initialization` 两个 Session 事件能看到（本机 1.5 ms + 2.3 ms），但想拆到具体 pass 要用 ORT 的 `ORT_LOG_SEVERITY_VERBOSE`。
- **远端 / 板子上**怎么采 —— 同一个 JSON 机制可用，但 `perf` 和线程亲和性要另说（见 Lesson 18/19）。
- **TVM 那边怎么 profile** —— `debug_executor.profile()` 逐算子、`time_evaluator` 单 kernel，见 Lesson 13–15。

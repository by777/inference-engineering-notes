# ONNX AES-256-GCM 加密与 C++ 内存加载 Demo

本示例演示：Python 将单文件 ONNX 模型加密为 `.enc`；C++ 使用 OpenSSL 解密并认证；解密得到的内存字节直接传给 ONNX Runtime 创建 Session，不写出明文模型文件。

## 目录

- `python/generate_model.py`：生成演示模型 `y = 2*x + 1`
- `python/encrypt_model.py`：AES-256-GCM 加密工具
- `cpp/main.cpp`：C++ 解密、认证及 ONNX Runtime 内存推理
- `CMakeLists.txt`：构建配置
- `3rd_party/`：第三方二进制依赖（ONNX Runtime SDK），见 [`3rd_party/README.md`](3rd_party/README.md)

## 依赖

- Python 3.9+
- Python 包：`cryptography`、`onnx` → **只用 pip 装到工程内 `.venv`**（`pip install -r python/requirements.txt`）
- C++17 编译器、CMake 3.16+
- OpenSSL 开发包（系统包，`sudo apt install libssl-dev`）
- ONNX Runtime C/C++ SDK（CPU 版即可）→ 唯一的二进制依赖，放在 `3rd_party/`

CMake 默认从系统前缀 `/usr` 找 OpenSSL，可用 `-DOPENSSL_ROOT_DIR=/path/to/prefix` 改到自建的
sysroot。**不要**把 OpenSSL 一起拷进 `3rd_party/`：它是 Linux 通用基础设施，vendoring 反而会带来
glibc 版本兼容问题。

## 1. 准备 ONNX Runtime SDK

SDK 统一放在 `3rd_party/` 下，CMake 会自动发现，无需再传 `-DONNXRUNTIME_ROOT`：

```bash
bash 3rd_party/fetch_onnxruntime.sh          # 联网下载（按本机架构选包）
```

离线环境可从已有的包或目录导入：

```bash
bash 3rd_party/fetch_onnxruntime.sh --from /path/to/onnxruntime-linux-x64-1.23.2.tgz
bash 3rd_party/fetch_onnxruntime.sh --from /path/to/onnxruntime-linux-x64-1.23.2
```

脚本是幂等的：`3rd_party/onnxruntime-*/include/onnxruntime_cxx_api.h` 已存在时直接跳过。
脚本还会校验 SDK 的实际 ELF 架构与目录名是否一致（防止 aarch64 包被装成 `linux-x64` 目录，
否则链接报错时错误信息会严重误导）。
详见 [`3rd_party/README.md`](3rd_party/README.md)。

## 2. 生成并加密模型

在工程根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r python/requirements.txt
python python/generate_model.py
```

生成一个仅用于验证链路的 3 元素浮点输入模型。生成 32 字节演示密钥并加密：

```bash
export MODEL_DEK_HEX="$(python -c 'import os;print(os.urandom(32).hex())')"
python python/encrypt_model.py model.onnx model.onnx.enc
```

> 演示环境若 `openssl` 命令被交叉编译版本覆盖（`openssl version` 报 `ld-linux-aarch64.so.1` 缺失），
> 用上面的 Python 一行命令生成密钥，效果相同。

生产环境不要把密钥硬编码进脚本、命令行历史或交付包。这里用环境变量只是为了方便演示。

## 3. 编译 C++ 程序

```bash
cmake -S . -B build      # ① 配置：探测编译器/依赖，在 build/ 生成构建文件
cmake --build build -j   # ② 编译：按上一步的构建文件真正编译、链接
```

两条命令是 CMake 的两个阶段，不是重复执行：

| 阶段 | 做什么 | 什么时候需要重跑 |
|---|---|---|
| `cmake -S . -B build` | configure。检查编译器、找 OpenSSL 和 ONNX Runtime，生成 `build/Makefile` | 改了 `CMakeLists.txt`、换了 `-D` 参数、新装/升级了依赖 |
| `cmake --build build -j` | build。调用底层构建器（这里是 make）编译链接 | 每次改代码 |

只改 `cpp/main.cpp` 时可以**只跑第②条**，配置结果已缓存在 `build/CMakeCache.txt`。
想从干净状态开始就删掉 `build/` 再走两步。

CMake 会打印实际选用的 SDK 与 OpenSSL 版本，便于核对：

```text
-- OpenSSL: /usr/lib/x86_64-linux-gnu/libcrypto.so (include /usr/include)
-- ONNX Runtime SDK: .../3rd_party/onnxruntime-linux-x64-1.23.2
```

<!-- SDK 的 `lib` 目录已写入可执行文件 RUNPATH，**运行时不需要设置 `LD_LIBRARY_PATH`**。
如需换 SDK 版本或交叉编译，显式覆盖（这两个 `-D` 只影响对应的依赖）：

```bash
cmake -S . -B build \
      -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-aarch64-1.23.2 \
      -DOPENSSL_ROOT_DIR=/path/to/sysroot/usr
``` -->

## 4. 解密并内存推理

在同一 shell 中（保留刚才的 `MODEL_DEK_HEX`）：

```bash
./build/onnx_decrypt_infer model.onnx.enc
```

预期输出：

```text
Inference output: 3 5 7
Expected: 3 5 7
```

## 5. 验证认证失败

错误密钥（同样用 Python 生成，避免依赖本机 `openssl` 命令）：

```bash
export MODEL_DEK_HEX="$(python -c 'import os;print(os.urandom(32).hex())')"
./build/onnx_decrypt_infer model.onnx.enc
```

应报 `Authentication failed`，不会创建推理 Session。恢复正确密钥后，可复制加密文件并修改任意字节，再运行程序验证篡改检测：

```bash
cp model.onnx.enc tampered.onnx.enc
python - <<'PY'
p = bytearray(open('tampered.onnx.enc', 'rb').read())
p[-1] ^= 0x01
open('tampered.onnx.enc', 'wb').write(p)
PY
./build/onnx_decrypt_infer tampered.onnx.enc
```

## 文件格式与互通约定

| 字段 | 长度 | 说明 |
|---|---:|---|
| Magic | 8 字节 | ASCII `ONNXENC1` |
| Version | 1 字节 | `0x01` |
| Nonce | 12 字节 | 每次加密随机生成 |
| Ciphertext | 可变 | ONNX 模型字节密文 |
| GCM Tag | 16 字节 | 认证标签，位于文件末尾 |

AAD 固定为前 9 字节，即 `Magic || Version`。Python 和 C++ 必须保持完全一致。AES 密钥为 32 字节；同一密钥下不得重复使用 nonce。正式产品建议每个模型版本使用独立 DEK。

## 重要限制

1. 本 Demo 假设 ONNX 模型是单文件模型。若使用 ONNX External Data，必须先将权重合并为单文件，或设计并实现外部权重数据的整体加密与加载；不能只加密主 `.onnx` 文件而把外部权重留在明文状态。
2. 该方案保护磁盘上的模型文件。推理时模型明文和密钥会在进程内存中短暂存在，具备足够权限的攻击者仍可能通过调试或内存转储获取它们。
3. 示例使用 CPU Execution Provider。GPU/NPU 等 Execution Provider 需要在目标平台及对应 ONNX Runtime 版本上另行验证。
4. 示例代码用于功能验证。产品化前还需补充密钥生命周期管理、错误日志策略、内存清理、输入边界检查、交叉版本兼容性和性能测试。
5. 代码中的模型字节缓冲区在 Session 创建后仍保留到推理完成，避免模型加载实现可能依赖该缓冲区时发生生命周期问题。

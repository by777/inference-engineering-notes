# 3rd_party　第三方依赖集中存放

本目录统一存放本 Demo 需要的**非 Python 二进制依赖**，避免再从 `/opt` 或任意系统路径取包。
CMake 默认就在这里找 ONNX Runtime SDK，不需要再传 `-DONNXRUNTIME_ROOT`。

```text
3rd_party/
├── fetch_onnxruntime.sh          # 取 ONNX Runtime SDK（联网 / 离线）
├── README.md
└── onnxruntime-linux-x64-1.23.2/ # 已解压的 SDK（include/ + lib/）
```

体积构成（23 MB）：

| 内容 | 大小 | 是否必需 |
|---|---:|---|
| `lib/libonnxruntime.so.1.23.2` | 22 MB | 必需，ORT 本体（官方单体编译，无法拆分） |
| `include/*.h` | 796 KB | 必需，编译期头文件 |
| `LICENSE` / `ThirdPartyNotices.txt` | 328 KB | 建议保留（MIT 分发需带版权声明） |
| `lib/cmake/`、`lib/pkgconfig/` | 36 KB | 非必需，本工程用 `find_library` 不读它们 |
| `libonnxruntime_providers_shared.so` | 16 KB | 非必需，CPU-only 用不到 |

## 依赖归属

| 依赖 | 归属 | 获取方式 |
|---|---|---|
| ONNX Runtime C/C++ SDK | **本目录** | `bash 3rd_party/fetch_onnxruntime.sh` |
| OpenSSL（C 库 + 头文件） | 系统包 | 见下 |
| Python 包 `cryptography`、`onnx` | 工程内 `.venv`，**不经由本目录** | `pip install -r python/requirements.txt` |

Python 包一律走 pip 装到工程内 `.venv`，本目录不存放它们。

OpenSSL 走系统包管理，是因为它同时被系统其他程序使用，vendoring 反而容易与其他组件版本冲突：

```bash
# Debian/Ubuntu
sudo apt install -y build-essential cmake libssl-dev
```

CMake 默认在 `/usr` 下成对查找 OpenSSL 的头文件和库（不依赖 CMake 默认搜索顺序，
因为 `CMAKE_SYSTEM_PREFIX_PATH` 里 `/usr/local` 排在 `/usr` 之前）。若 `/usr/local` 下装过
交叉编译版 OpenSSL（`libcrypto.a` 报 `file in wrong format (EM: 183)`），正是这个默认行为在挡它。
需要换一套 OpenSSL时传 `-DOPENSSL_ROOT_DIR=/path/to/openssl`。

## 取 SDK

```bash
# 联网（默认 1.23.2，按本机架构自动选 linux-x64 / linux-aarch64）
bash 3rd_party/fetch_onnxruntime.sh

# 指定版本
ORT_VERSION=1.23.2 bash 3rd_party/fetch_onnxruntime.sh

# 离线：从本地 tgz 包或已解压目录
bash 3rd_party/fetch_onnxruntime.sh --from /path/to/onnxruntime-linux-x64-1.23.2.tgz
bash 3rd_party/fetch_onnxruntime.sh --from /path/to/onnxruntime-linux-x64-1.23.2
```

## CMake 如何找到它

`CMakeLists.txt` 的查找顺序：

1. 显式传入的 `-DONNXRUNTIME_ROOT=...`（换 SDK 版本或交叉编译时用）
2. `3rd_party/onnxruntime-linux-x64-*` / `onnxruntime-linux-aarch64-*` 中版本号最大的一个

找到后会把 SDK 的 `lib` 目录写进可执行文件的 RPATH，运行时不需设置 `LD_LIBRARY_PATH`。

## 版本一致性

SDK 版本需与运行时实际加载的 `libonnxruntime.so` 一致。头文件（编译期）与 `.so`（运行期）版本不一致时，
往往能编过但行为不可控。同机上若还装着 pip 版 `onnxruntime`，它的 `capi/libonnxruntime.so.*`
与本目录 SDK 是两份独立副本，注意别混用。

## 架构校验

`fetch_onnxruntime.sh` 会把 `libonnxruntime.so.*` 的 ELF 架构与目录名比对：

- 目录名 `onnxruntime-linux-x64-*` → 库必须是 `x86-64`
- 目录名 `onnxruntime-linux-aarch64-*` → 库必须是 `ARM aarch64`

不符则拒绝安装并返回非零。这条校验是为了拦住 `--from` 传错包的情况 —— 否则 aarch64 SDK
会被复制成 `linux-x64` 目录名，等到链接阶段才报错，而错误信息会指向一个「名叫 x64」的目录，
排查方向完全被带偏。

注意 SDK **本身**自带的 `lib/cmake/onnxruntime/*.cmake` 不可用：其中 `IMPORTED_LOCATION`
指向 `lib64/`、`INTERFACE_INCLUDE_DIRECTORIES` 指向 `include/onnxruntime`，这两个路径在发行包里
都不存在（x64 与 aarch64 包均如此）。因此本工程用 `include/` + `lib/` 直接定位，不要改成
`find_package(onnxruntime)`。若确实想用官方 config 包，需在 SDK 内补 `lib64 -> lib` 和
`include/onnxruntime -> include` 两个软链接，但每次重下 SDK 都会失效。

## 不要提交的内容

`3rd_party/onnxruntime-*/`（约 23 MB）是可再生成产物（`fetch_onnxruntime.sh` 一条命令即可重下）。
若后续纳入 git，建议加进 `.gitignore`，只保留 `fetch_onnxruntime.sh` 与本文档。

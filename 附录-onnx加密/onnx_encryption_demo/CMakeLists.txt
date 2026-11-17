cmake_minimum_required(VERSION 3.16)
project(onnx_encryption_demo LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── OpenSSL ───────────────────────────────────────────────────────────────────
# 默认用系统包：sudo apt install libssl-dev（Debian/Ubuntu 的库在
# /usr/lib/x86_64-linux-gnu/ 这类 multiarch 目录下）。
# 换一套 OpenSSL（交叉编译 sysroot 等）时传 -DOPENSSL_ROOT_DIR=/path/to/sysroot。
#
# 这里不用 find_package(OpenSSL)：它按 CMAKE_SYSTEM_PREFIX_PATH 搜索，/usr/local
# 优先级高于 /usr，而本项目开发机的 /usr/local/lib/libcrypto.a 是给 aarch64 交叉
# 编译的静态库，链进 x86-64 目标会报 "file in wrong format (EM: 183)"。
# 直接按 root 拼路径，头文件和库必然来自同一套安装。
set(OPENSSL_ROOT_DIR "/usr" CACHE PATH "OpenSSL 安装前缀")

find_path(OPENSSL_INCLUDE_DIR openssl/evp.h
  PATHS "${OPENSSL_ROOT_DIR}/include" NO_DEFAULT_PATH)
find_library(OPENSSL_CRYPTO_LIBRARY crypto
  PATHS "${OPENSSL_ROOT_DIR}/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
        "${OPENSSL_ROOT_DIR}/lib64"
        "${OPENSSL_ROOT_DIR}/lib"
  NO_DEFAULT_PATH)

if(NOT OPENSSL_INCLUDE_DIR OR NOT OPENSSL_CRYPTO_LIBRARY)
  message(FATAL_ERROR
    "在 ${OPENSSL_ROOT_DIR} 下找不到 OpenSSL。\n"
    "  系统包：sudo apt install libssl-dev\n"
    "  或指定前缀：cmake -S . -B build -DOPENSSL_ROOT_DIR=/path/to/openssl")
endif()

# ── ONNX Runtime SDK ──────────────────────────────────────────────────────────
# 放在 3rd_party/ 下（见 3rd_party/README.md），自动取版本号最大的一份；
# 也可用 -DONNXRUNTIME_ROOT=/path/to/onnxruntime 显式指定（换版本或交叉编译）。
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime 安装目录（留空则自动取 3rd_party/ 中最新的）")

if(NOT ONNXRUNTIME_ROOT)
  file(GLOB _ort_dirs LIST_DIRECTORIES true "${CMAKE_CURRENT_SOURCE_DIR}/3rd_party/onnxruntime-*")
  list(SORT _ort_dirs)          # 目录名含版本号，字典序即版本序
  list(REVERSE _ort_dirs)       # 取最新的一个
  foreach(_dir IN LISTS _ort_dirs)
    if(EXISTS "${_dir}/include/onnxruntime_cxx_api.h")
      set(ONNXRUNTIME_ROOT "${_dir}")
      break()
    endif()
  endforeach()
endif()

if(NOT ONNXRUNTIME_ROOT)
  message(FATAL_ERROR
    "未找到 ONNX Runtime SDK。\n"
    "  取包：bash 3rd_party/fetch_onnxruntime.sh\n"
    "  或指定：cmake -S . -B build -DONNXRUNTIME_ROOT=/path/to/onnxruntime")
endif()

if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
  message(FATAL_ERROR
    "${ONNXRUNTIME_ROOT} 不像 ONNX Runtime SDK：缺少 include/onnxruntime_cxx_api.h")
endif()

message(STATUS "OpenSSL: ${OPENSSL_CRYPTO_LIBRARY} (include ${OPENSSL_INCLUDE_DIR})")
message(STATUS "ONNX Runtime SDK: ${ONNXRUNTIME_ROOT}")

# ── 目标 ──────────────────────────────────────────────────────────────────────
add_executable(onnx_decrypt_infer cpp/main.cpp)
target_include_directories(onnx_decrypt_infer PRIVATE
  "${ONNXRUNTIME_ROOT}/include"
  "${OPENSSL_INCLUDE_DIR}")

find_library(ONNXRUNTIME_LIB onnxruntime
  PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH)
if(NOT ONNXRUNTIME_LIB)
  message(FATAL_ERROR
    "在 ${ONNXRUNTIME_ROOT}/lib 下找不到 libonnxruntime。\n"
    "  确认该目录包含 libonnxruntime.so（Linux）或 .dylib（macOS）。")
endif()

target_link_libraries(onnx_decrypt_infer PRIVATE
  "${OPENSSL_CRYPTO_LIBRARY}"
  "${ONNXRUNTIME_LIB}")

# 写 RUNPATH，运行时无需设置 LD_LIBRARY_PATH。
# 手写的 find_library 不会让 CMake 自动生成 RPATH，必须显式指定。
set_target_properties(onnx_decrypt_infer PROPERTIES
  BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
  INSTALL_RPATH "${ONNXRUNTIME_ROOT}/lib")

#!/usr/bin/env bash
# 把 ONNX Runtime C/C++ SDK 取到 3rd_party/ 下，供 CMake 自动发现。
#
# 用法：
#   bash 3rd_party/fetch_onnxruntime.sh                 # 联网下载官方预编译包
#   bash 3rd_party/fetch_onnxruntime.sh --from <路径>   # 离线：本地 tgz 包或已解压的 SDK 目录
#   ORT_VERSION=1.23.2 bash 3rd_party/fetch_onnxruntime.sh
#
# 版本必须与运行时实际加载的 libonnxruntime 一致；C++ 头文件与 .so 版本不一致时
# 多数情况能编过但运行时行为不可控，因此这里固定版本号而不取 "latest"。
set -euo pipefail

ORT_VERSION="${ORT_VERSION:-1.23.2}"
case "$(uname -m)" in
  x86_64|amd64) ORT_ARCH="linux-x64" ;;
  aarch64|arm64) ORT_ARCH="linux-aarch64" ;;
  *) echo "不支持的架构: $(uname -m)" >&2; exit 1 ;;
esac

PKG="onnxruntime-${ORT_ARCH}-${ORT_VERSION}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${HERE}/${PKG}"
FROM=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM="${2:?--from 需要路径}"; shift 2 ;;
    -h|--help) sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "未知参数: $1" >&2; exit 1 ;;
  esac
done

if [[ -f "${DEST}/include/onnxruntime_cxx_api.h" ]]; then
  echo "已存在，跳过: ${DEST}"
  exit 0
fi

# 校验 SDK 的实际架构与目录名一致，避免 aarch64 包被复制成 linux-x64 目录名，
# 导致后续链接报错时错误信息严重误导。
check_arch() {
  local dir="$1"
  local so
  so="$(find "${dir}/lib" -maxdepth 1 -name 'libonnxruntime.so.*' -type f | head -1)"
  if [[ -z "${so}" ]]; then
    echo "警告：${dir}/lib 下找不到 libonnxruntime.so.*，跳过架构校验" >&2
    return 0
  fi
  local desc
  desc="$(file -b "${so}")"
  local expect
  case "${ORT_ARCH}" in
    linux-x64)     expect="x86-64" ;;
    linux-aarch64) expect="ARM aarch64" ;;
  esac
  if [[ "${desc}" != *"${expect}"* ]]; then
    echo "架构不符：期望 ${expect}（${ORT_ARCH}），实际为：" >&2
    echo "  ${so}" >&2
    echo "  ${desc}" >&2
    echo "请改用对应架构的 SDK，或用 ORT_ARCH 显式指定目标架构。" >&2
    return 1
  fi
  echo "架构校验通过：${expect}"
}

tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT

if [[ -n "${FROM}" ]]; then
  if [[ -d "${FROM}" ]]; then
    [[ -f "${FROM}/include/onnxruntime_cxx_api.h" ]] || {
      echo "${FROM} 不是 ONNX Runtime SDK 目录（缺少 include/onnxruntime_cxx_api.h）" >&2; exit 1; }
    check_arch "${FROM}" || exit 1
    cp -a "${FROM}" "${DEST}"
    echo "已复制本地 SDK: ${FROM} -> ${DEST}"
    exit 0
  fi
  [[ -f "${FROM}" ]] || { echo "找不到文件: ${FROM}" >&2; exit 1; }
  tar -xzf "${FROM}" -C "${tmp}"
else
  url="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${PKG}.tgz"
  echo "下载: ${url}"
  curl -fL --retry 3 -o "${tmp}/ort.tgz" "${url}"
  tar -xzf "${tmp}/ort.tgz" -C "${tmp}"
fi

# 压缩包内顶层目录名可能与预期不同，按实际内容移动
src="$(find "${tmp}" -maxdepth 2 -name onnxruntime_cxx_api.h -printf '%h\n' | head -1)"
[[ -n "${src}" ]] || { echo "包内未找到 include/onnxruntime_cxx_api.h" >&2; exit 1; }
staged="$(dirname "${src}")"
check_arch "${staged}" || exit 1
mv "${staged}" "${DEST}"
echo "完成: ${DEST}"
echo "校验: ${DEST}/include/onnxruntime_cxx_api.h 与 ${DEST}/lib/libonnxruntime.so*"

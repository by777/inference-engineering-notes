"""Encrypt a single-file ONNX model using AES-256-GCM.

Container format: MAGIC(8) || VERSION(1) || NONCE(12) || CIPHERTEXT || TAG(16)
AAD is exactly MAGIC || VERSION.
"""
import argparse
import os
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"ONNXENC1"  # exactly 8 bytes
VERSION = b"\x01"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", default="model.onnx")
    parser.add_argument("output", nargs="?", default="model.onnx.enc")
    parser.add_argument("--key-hex", default=os.environ.get("MODEL_DEK_HEX"),
                        help="32-byte AES key in hex; alternatively set MODEL_DEK_HEX")
    args = parser.parse_args()
    if not args.key_hex:
        parser.error("provide --key-hex or set MODEL_DEK_HEX")
    try:
        key = bytes.fromhex(args.key_hex)
    except ValueError as exc:
        parser.error(f"invalid key hex: {exc}")
    if len(key) != 32:
        parser.error("AES-256 key must be exactly 32 bytes (64 hex characters)")

    model = Path(args.input).read_bytes() ## ① 读明文模型 → 一串 bytes
    # Number Used Once
    nonce = os.urandom(12) ## ② 生成 12 字节随机数nonce 可以理解为每次加密操作使用的一个唯一值。为了避免同一密钥重复加密时出现危险的重复使用情况
    header = MAGIC + VERSION #  # ③ 拼 9 字节文件头 header 的内容可以由我们设计，但加密端和解密端必须遵循同一套规则，不能在加密完成后随意修改。
    encrypted = AESGCM(key).encrypt(nonce, model, header)
    Path(args.output).write_bytes(header + nonce + encrypted)
    print(f"Encrypted {args.input} -> {args.output} ({len(model)} bytes -> {len(header + nonce + encrypted)} bytes)")


if __name__ == "__main__":
    main()

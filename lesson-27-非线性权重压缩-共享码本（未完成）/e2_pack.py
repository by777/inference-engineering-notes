# e2_pack.py
# Lesson 27 实验2: 5-bit 打包与解包 —— 40 bit 的代价在哪
#
# 要回答四个问题:
#   1. 5-bit 紧密打包怎么保证不跨组错位? (5x8=40bit=5字节)
#   2. 单个取数要几次字节访问? 为什么平均是 1.5 次?
#   3. 批量取数相比 INT16 到底省了多少?
#   4. 打包-解包往返之后, 权重的精度损失有多大?

import numpy as np


# ============================================================================
# 打包: 8 个 5-bit 值 → 5 字节 (40 bit)
# ============================================================================
def pack8(vals):
    """把 8 个 0~31 的值打包成 5 字节

    关键: 5 bit x 8 = 40 bit = 5 字节, 所以每组严格落在整字节边界,
          组与组之间永不错位。
    """
    assert len(vals) == 8
    assert all(0 <= v < 32 for v in vals)
    bits = 0
    for k, v in enumerate(vals):
        bits |= (v & 0x1F) << (5 * k)  # 第 k 个放 bit [5k, 5k+4]
    # 取出低 40 bit, 小端序写成 5 字节
    return bits.to_bytes(5, "little")


def unpack8(data5):
    """5 字节 → 8 个 0~31 的值 (批量解包, 这是推荐做法)"""
    bits = int.from_bytes(data5, "little")
    return [(bits >> (5 * k)) & 0x1F for k in range(8)]


# ============================================================================
# 单个取数: 演示"为什么平均 1.5 次字节访问"
# ============================================================================
def get_one_scalar(data, idx):
    """按索引取第 idx 个 5-bit 值 —— 逐个取数的做法

    bit 偏移 = idx*5, 起始字节 = (idx*5)//8, 字节内偏移 = (idx*5)%8
    若偏移 > 3, 则 5 个 bit 会跨到下一个字节 → 需要读 2 个字节
    """
    bit_off = idx * 5
    byte_i = bit_off // 8
    in_byte = bit_off % 8
    accesses = 1
    if in_byte > 3:  # 5 bit 装不下, 跨字节
        accesses = 2
        # 读两个字节拼成 16 位
        lo = data[byte_i]
        hi = data[byte_i + 1] if byte_i + 1 < len(data) else 0
        word = lo | (hi << 8)
    else:
        word = data[byte_i]
    return (word >> in_byte) & 0x1F, accesses


# ============================================================================
# 与 INT16 的访存对比
# ============================================================================
def compare_access_patterns():
    print("\n" + "=" * 72)
    print("[1] 单个取数: 为什么平均是 1.5 次字节访问")
    print("=" * 72)

    # 8 个值在 40 bit 内的起始 bit 偏移
    offs = [(5 * k) % 8 for k in range(8)]
    print(f"  8 个字段的字节内起始偏移: {offs}")
    print(f"  (即 (5k) mod 8, k=0..7)")
    print()
    print(f"  {'k':>2} {'bit偏移':>7} {'字节内偏移':>10} {'跨字节?':>8} {'访问次数':>8}")
    cross = 0
    for k in range(8):
        bit_off = 5 * k
        in_byte = bit_off % 8
        is_cross = in_byte > 3  # 5 bit 需要 in_byte..in_byte+4
        if is_cross:
            cross += 1
        print(f"  {k:>2} {bit_off:>7} {in_byte:>10} {'是' if is_cross else '否':>8} "
              f"{1 if not is_cross else 2:>8}")

    avg = (8 + cross) / 8
    print(f"\n  跨字节字段数: {cross}/8 = {cross/8*100:.0f}%")
    print(f"  平均字节访问次数 = (8 + {cross}) / 8 = {avg:.2f} 次/权重")
    print(f"  INT16 对比: 2 字节对齐, 恒为 1 次/权重")
    print(f"  → 单个取数时 Q5 比 INT16 多 {(avg-1)*100:.0f}% 的访问次数 ❌")


def compare_bytes():
    print("\n" + "=" * 72)
    print("[2] 批量取数: 每权重读入字节数")
    print("=" * 72)
    print(f"  {'方案':<28} {'load次数/8值':>12} {'读入字节/8值':>13} {'字节/权重':>10}")
    print(f"  {'-'*28} {'-'*12} {'-'*13} {'-'*10}")
    # INT16: 8 个值 = 16 字节, 用两条 64-bit load
    print(f"  {'INT16 (2x64bit)':<28} {2:>12} {16:>13} {2.0:>10.2f}")
    # Q5 批量: 5 字节, 1 条 32bit + 1 条 8bit (或 1 条非对齐 64bit 读 8 字节)
    print(f"  {'Q5 批量 (32bit+8bit)':<28} {2:>12} {5:>13} {5/8:>10.3f}")
    print(f"  {'Q5 批量 (非对齐64bit)':<28} {1:>12} {8:>13} {8/8:>10.3f}")
    print()
    print(f"  → 批量时 Q5 每权重只需 0.625~1.0 字节, 相比 INT16 的 2.0 字节")
    print(f"    节省 {(1-0.625/2)*100:.0f}%~{(1-1.0/2)*100:.0f}% 的访存字节 ✅")
    print()
    print(f"  ⚠️ 若为省事用一次 16-bit load 覆盖跨字节情形:")
    print(f"     读入仍是 2 字节/权重, 完全不省, 只白付解包成本 ❌")


def demo_pack():
    print("\n" + "=" * 72)
    print("[3] 打包/解包正确性验证")
    print("=" * 72)
    # 用文档里的真实例子: 一行权重的 8 个编号
    vals = [15, 10, 16, 31, 0, 27, 5, 22]
    print(f"  原始 8 个值: {vals}")
    packed = pack8(vals)
    print(f"  打包结果: {packed.hex(' ')}  ({len(packed)} 字节 = {len(packed)*8} bit)")
    back = unpack8(packed)
    print(f"  解包还原: {back}")
    print(f"  一致? {'✅ 完全一致' if back == vals else '❌ 不一致'}")

    # 二进制展开, 看清 40 bit 如何被切分
    bits = int.from_bytes(packed, "little")
    print(f"\n  二进制 (小端序, 40 bit):")
    b = format(bits, "040b")
    # 从低位到高位, 每 5 bit 一个字段
    fields = [b[max(0, 40 - 5 * (k + 1)):40 - 5 * k] for k in range(8)]
    print(f"    {b}")
    print(f"    字段(从低位): {[f'{int(f,2):2d}' for f in fields]}")

    # 跨组不错位验证: 连续打包 3 组, 检查边界
    print(f"\n  跨组对齐验证 (连续 3 组, 检查字节边界):")
    total = b""
    for g in range(3):
        total += pack8([g * 8 + i for i in range(8)])
    print(f"    3 组共 {len(total)} 字节 (= 3 x 5), 每组严格 5 字节边界 ✅")
    for g in range(3):
        seg = total[g * 5:(g + 1) * 5]
        print(f"    组{g}: {seg.hex(' ')} → {unpack8(seg)}")


def quant_roundtrip():
    """端到端: 真实权重 → Q5 量化 → 打包 → 解包 → 还原, 看总误差"""
    print("\n" + "=" * 72)
    print("[4] 端到端精度: 量化 + 打包解包往返")
    print("=" * 72)

    import json
    from pathlib import Path
    REPO = Path(__file__).resolve().parent.parent
    W_DIR = REPO / "lesson-21-量化原理与误差分析" / "fsmn_out" / "weights"
    name = "onnx__MatMul_212"  # [128,128] 规模适中
    meta_p, bin_p = W_DIR / f"{name}.meta.json", W_DIR / f"{name}.bin"

    if meta_p.exists() and bin_p.exists():
        meta = json.load(open(meta_p))
        w = np.fromfile(bin_p, dtype=np.float32).reshape(meta["shape"])
        src = "真实 FSMN 权重"
    else:
        rng = np.random.default_rng(0)
        w = (rng.normal(0, 1, (128, 128)) * rng.uniform(0.3, 1, (128, 1)) * 0.1).astype(np.float32)
        src = "合成权重(未找到真实权重)"

    print(f"  权重: {name} {w.shape}  ({src})")

    # 简化的量化: per-row scale + 均匀 32 档
    # (实验1 已证明 5-bit 下 LM 与均匀差异很小, 这里用均匀便于验证打包)
    levels = 32
    scale = np.abs(w).max(axis=1)
    scale[scale == 0] = 1.0
    xn = w / scale[:, None]
    # 映射到 0..31 的无符号编号 (加偏移使全部非负)
    q = np.clip(np.round((xn + 1.0) * (levels - 1) / 2.0), 0, levels - 1).astype(np.uint8)

    # 打包整个矩阵
    flat = q.reshape(-1)
    n = len(flat)
    pad = (-n) % 8
    flat_pad = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
    packed = b"".join(pack8(flat_pad[i:i + 8].tolist()) for i in range(0, len(flat_pad), 8))

    # 解包
    back = []
    for i in range(0, len(packed), 5):
        back.extend(unpack8(packed[i:i + 5]))
    back = np.array(back[:n], dtype=np.uint8)

    # 还原权重
    xn_hat = back.astype(np.float32).reshape(w.shape) / (levels - 1) * 2.0 - 1.0
    w_hat = xn_hat * scale[:, None]

    print(f"\n  原始权重: {n} 个")
    print(f"  INT16 占用: {n*2} 字节 = {n*2/1024:.2f} KiB")
    print(f"  Q5  占用: {len(packed)} 字节 = {len(packed)/1024:.2f} KiB"
          f"  (压缩 {(1-len(packed)/(n*2))*100:.1f}%)")
    print(f"  打包/解包编号一致? {'✅' if np.array_equal(flat, back) else '❌'}")

    err = np.abs(w - w_hat)
    print(f"\n  精度损失(仅量化误差, 打包无损):")
    print(f"    最大绝对误差: {err.max():.6f}")
    print(f"    平均绝对误差: {err.mean():.6f}")
    print(f"    相对误差(avg/权重std): {err.mean()/w.std()*100:.2f}%")
    mse = float(np.mean((w - w_hat) ** 2))
    snr = 10 * np.log10(float(np.mean(w ** 2)) / mse) if mse > 0 else float("inf")
    print(f"    SNR: {snr:.2f} dB")

    print(f"\n  ⚠️ 注意: 打包解包本身是**无损**的(编号完全一致),")
    print(f"     所有误差都来自量化(32 档近似), 与打包无关。")


def main():
    print("=" * 72)
    print("Lesson 27 实验2: 5-bit 打包与解包")
    print("=" * 72)

    demo_pack()
    compare_access_patterns()
    compare_bytes()
    quant_roundtrip()

    print("\n" + "=" * 72)
    print("结论")
    print("=" * 72)
    print("""
1. 5 x 8 = 40 bit = 5 字节, 所以每 8 个权重严格落在整字节边界,
   组与组之间永不错位 —— 这是批量处理的前提。

2. 但 40 bit 不等于 32/64/128, 不能一次对齐 load 取完,
   需要 1~2 次 load 拼接。这不算致命问题。

3. 【核心】单个取数是 Q5 的陷阱:
   8 个字段的起始偏移是 0,5,2,7,4,1,6,3, 其中恰好 50% 会跨字节,
   平均需要 1.5 次字节访问 —— 比 INT16 的 1 次多 50%。
   → 逐个取数时 Q5 反而更慢。

4. 【结论】批量 load + 解包到临时变量不是可选优化, 而是该方案成立的前提。
   批量时每权重只需 0.625~1.0 字节, 相比 INT16 的 2 字节省 50%~69%。

5. 打包解包本身无损(编号完全一致), 精度损失全部来自 32 档量化。

6. 实现约束(重要): GEMM 的循环结构必须让权重在内层按 K 方向复用,

       for i:                  // 输出行
         for k in steps of 8:  // 批量 load 5 字节, 解包 8 个到寄存器
           unpack(w8, buf[8])
           for j:              // 权重在寄存器内复用
             for kk in 0..7: acc[j] += buf[kk] * x[j][k+kk]

   若写成 for j: for i: for k: (权重被反复重载),
   重载次数 x 解包成本 = 双重恶化, Q5 会比 INT16 更慢。
   实测能跑出 1.9x 加速, 说明现有实现属于前者。
""")


if __name__ == "__main__":
    main()

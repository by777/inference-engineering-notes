# e4_simd.py
# Lesson 27 实验4: 解包实现对比 —— 标量 / SWAR批量 / 4+1平面拆分
#
# 核心问题: 5-bit 紧流的解包成本能不能降下来?
#   方案1 标量逐个: (load >> off) & 0x1F
#   方案2 SWAR批量: 一次读 5 字节, 8 个字段统一处理 (Python 里只能演示逻辑)
#   方案3 4+1 平面拆分: llama.cpp Q5_0 的做法, nibble + 高位平面
#
# 说明: 本实验用 numpy 模拟各方案的**操作次数**, 不是真实 cycle 测量。
#       真实耗时必须在目标板子上用 cycle counter 测。

import numpy as np


# ============================================================================
# 方案1: 纯 5-bit 紧流, 标量逐个解包
# ============================================================================
def unpack_scalar(data, count):
    """逐个取数: 每个值 1~2 次字节访问 + shift + mask"""
    out = []
    ops = 0
    accesses = 0
    for idx in range(count):
        bit_off = idx * 5
        byte_i = bit_off // 8
        in_byte = bit_off % 8
        if in_byte > 3:                     # 跨字节
            word = data[byte_i] | (data[byte_i + 1] << 8)
            accesses += 2
        else:
            word = data[byte_i]
            accesses += 1
        out.append((word >> in_byte) & 0x1F)
        ops += 2                            # shift + and
    return out, ops, accesses


# ============================================================================
# 方案2: 纯 5-bit 紧流, 批量解包(SWAR 思路)
# ============================================================================
def unpack_batch(data, count):
    """批量: 每 8 个读 5 字节(1~2 次 load), 然后统一展开"""
    out = []
    ops = 0
    accesses = 0
    for g in range(0, count, 8):
        chunk = data[g // 8 * 5: g // 8 * 5 + 5]
        bits = int.from_bytes(chunk, "little")
        accesses += 2                       # 32bit + 8bit 两次 load
        for k in range(min(8, count - g)):
            out.append((bits >> (5 * k)) & 0x1F)
            ops += 2                        # shift + and
    return out, ops, accesses


# ============================================================================
# 方案3: 4+1 平面拆分 (llama.cpp Q5_0 布局)
# ============================================================================
def pack_4plus1(vals):
    """每 32 个权重 = 4 字节高位平面 + 16 字节 nibble 平面 = 20 字节
    (Q5_0 还有 2 字节 scale, 此处省略以聚焦位操作)
    """
    n = len(vals)
    assert n == 32
    # 低 4 位: nibble, 每字节装 2 个
    qs = bytearray(16)
    for i, v in enumerate(vals):
        lo = v & 0x0F
        if i % 2 == 0:
            qs[i // 2] = lo
        else:
            qs[i // 2] |= lo << 4
    # 第 5 位: 每 bit 一个权重
    qh = bytearray(4)
    for i, v in enumerate(vals):
        hi = (v >> 4) & 0x01
        if hi:
            qh[i // 8] |= 1 << (i % 8)
    return bytes(qh) + bytes(qs)


def unpack_4plus1(data, count):
    """解包: nibble 用查表(模拟 vtbx), 高位用 shift+mask"""
    qh = data[:4]
    qs = data[4:20]
    out = []
    ops = 0
    accesses = 0
    # nibble 展开: 真实实现是一条 vtbx 处理 16 个(用 32 字节查找表)
    # 这里按"每 2 个值 1 次位操作"计
    nibbles = []
    for byte in qs:
        nibbles.append(byte & 0x0F)
        nibbles.append((byte >> 4) & 0x0F)
        ops += 2                            # 1 and + 1 shift+and
        accesses += 1
    # 高位展开: 每 8 个值 1 次 shift, 然后逐个 mask(真实可用向量化)
    for i in range(count):
        hi = (qh[i // 8] >> (i % 8)) & 0x01
        out.append(nibbles[i] | (hi << 4))
        ops += 2                            # shift + and, 然后 or
    return out, ops, accesses


# ============================================================================
def main():
    print("=" * 72)
    print("Lesson 27 实验4: 解包实现对比")
    print("=" * 72)
    print("\n⚠️ 本实验统计的是**操作次数**, 不是真实 cycle。")
    print("   真实耗时需在目标板子上用 cycle counter 测量。")

    N = 32  # 处理 32 个权重做对比
    vals = list(range(N))  # 0..31

    # ------------------------------------------------------------------
    # 方案1 vs 方案2: 逐个 vs 批量 (同为纯 5-bit 紧流)
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print(f"[1] 方案1 标量逐个  vs  方案2 SWAR批量  (纯 5-bit 紧流, {N} 个值)")
    print("=" * 72)

    total_bytes = (N * 5 + 7) // 8
    packed5 = bytearray()
    for g in range(0, N, 8):
        grp = vals[g:g + 8]
        bits = 0
        for k, v in enumerate(grp):
            bits |= v << (5 * k)
        packed5 += bits.to_bytes(5, "little")
    data = bytes(packed5)

    r1, ops1, acc1 = unpack_scalar(data, N)
    r2, ops2, acc2 = unpack_batch(data, N)

    print(f"  原始 {N} 个值 → 打包 {len(data)} 字节")
    print(f"  {'方案':<22} {'ALU ops':>9} {'字节访问':>10} {'ops/权重':>10} {'访问/权重':>11}")
    print(f"  {'-'*22} {'-'*9} {'-'*10} {'-'*10} {'-'*11}")
    print(f"  {'方案1 标量逐个':<22} {ops1:>9} {acc1:>10} {ops1/N:>10.2f} {acc1/N:>11.2f}")
    print(f"  {'方案2 SWAR批量':<22} {ops2:>9} {acc2:>10} {ops2/N:>10.2f} {acc2/N:>11.2f}")
    print(f"\n  解包正确性: 方案1 {'✅' if r1 == vals else '❌'}   "
          f"方案2 {'✅' if r2 == vals else '❌'}")
    print(f"  → 批量把字节访问从 {acc1/N:.2f} 降到 {acc2/N:.2f} 次/权重 "
          f"({(1-acc2/acc1)*100:.0f}% 减少)")
    print(f"  → ALU ops 基本相同({ops1/N:.2f} vs {ops2/N:.2f}), 省的是**访存**不是 ALU")

    # ------------------------------------------------------------------
    # 方案3: 4+1 平面拆分
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print(f"[2] 方案3 4+1 平面拆分  (llama.cpp Q5_0 布局, {N} 个值)")
    print("=" * 72)

    packed41 = pack_4plus1(vals)
    r3, ops3, acc3 = unpack_4plus1(packed41, N)

    print(f"  打包结果: {len(packed41)} 字节 = "
          f"{len(packed41)*8} bit = {len(packed41)*8/N:.2f} bit/权重")
    print(f"  (含 4 字节高位平面 + 16 字节 nibble; Q5_0 还要 +2 字节 scale)")
    print(f"\n  {'方案':<22} {'ALU ops':>9} {'字节访问':>10} {'ops/权重':>10} {'bit/权重':>10}")
    print(f"  {'-'*22} {'-'*9} {'-'*10} {'-'*10} {'-'*10}")
    print(f"  {'方案2 纯5bit紧流':<22} {ops2:>9} {acc2:>10} {ops2/N:>10.2f} {5.0:>10.2f}")
    print(f"  {'方案3 4+1平面拆分':<22} {ops3:>9} {acc3:>10} {ops3/N:>10.2f} "
          f"{len(packed41)*8/N:>10.2f}")
    print(f"\n  解包正确性: {'✅' if r3 == vals else '❌'}")

    print(f"""
  ⚠️ 【如实报告】标量模拟下, 4+1 平面拆分的 ops({ops3/N:.2f}/权重) 反而**高于**
     纯 5-bit 紧流的批量方案({ops2/N:.2f}/权重)。

     原因: 平面拆分的优势**完全依赖向量化**, 标量下手写 nibble 展开要做
     "取低4位 / 取高4位 / 查表 / 拼高位" 四次操作, 比直接 shift+mask 更啰嗦。
     也就是说: **不开 SIMD 的话, 平面拆分是负优化。**

     下面用 NEON 指令数建模, 才是公平的对比。""")

    # ------------------------------------------------------------------
    # SIMD 建模: 这才是平面拆分真正的战场
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print(f"[3] SIMD 建模: 按 NEON 指令数估算 (处理 {N} 个权重)")
    print("=" * 72)

    # 纯 5-bit 紧流: 无法向量化(5 不是 2 的幂), 只能退回标量
    simd_5bit_ops = ops2
    simd_5bit_loads = acc2

    # 4+1 平面拆分: 真实 NEON 实现
    #   vld1 (qh 4B) + vld1 (qs 16B)      2 次 load
    #   vtbx x2 (每 vtbx 处理 16 个 nibble) 2 ops
    #   高位 vshl + vand (4 字节一次处理)    ~4 ops
    #   合并 vshl + vorr                    ~2 ops
    #   int8 -> int16 符号扩展               ~2 ops
    simd_41_ops = 10
    simd_41_loads = 2

    print(f"  {'方案':<28} {'NEON ops':>9} {'load次数':>10} {'ops/权重':>10} {'可向量化':>9}")
    print(f"  {'-'*28} {'-'*9} {'-'*10} {'-'*10} {'-'*9}")
    print(f"  {'纯5bit紧流(退回标量)':<28} {simd_5bit_ops:>9} {simd_5bit_loads:>10} "
          f"{simd_5bit_ops/N:>10.2f} {'❌':>9}")
    print(f"  {'4+1 平面拆分(NEON)':<28} {simd_41_ops:>9} {simd_41_loads:>10} "
          f"{simd_41_ops/N:>10.2f} {'✅':>9}")

    reduce_x = simd_5bit_ops / simd_41_ops
    print(f"\n  → 向量化后, 4+1 的 ops 從標量的 {ops3} 降到 {simd_41_ops}, "
          f"相對純 5-bit 的收益 {reduce_x:.1f}x")
    print(f"  → 這才是平面拆分真正的價值: **讓 5-bit 數據能用 SIMD 處理**")
    print(f"     (純 5-bit 緊流因 5 不是 2 的幂, 根本無法向量化)")
    print(f"\n  ⚠️ 上表是按公開 NEON 指令語義估算的**理論值**, 不是實測。")
    print(f"     真实 cycle 必须在目标板子上测 —— 见 [5] 节。")

    # ------------------------------------------------------------------
    # 布局对比表
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("[4] 三种布局的取舍")
    print("=" * 72)
    print(f"  {'布局':<24} {'bit/权重':>9} {'解包难点':<28} {'SIMD 友好':>10}")
    print(f"  {'-'*24} {'-'*9} {'-'*28} {'-'*10}")
    print(f"  {'纯 5-bit 紧流(标量)':<24} {5.0:>9.2f} {'5 不是 2 的幂, 跨字节':<28} {'❌':>10}")
    print(f"  {'纯 5-bit 紧流(SWAR)':<24} {5.0:>9.2f} {'需手工拼词':<28} {'⚠️':>10}")
    print(f"  {'4+1 平面拆分':<24} {len(packed41)*8/N:>9.2f} {'nibble 天然对齐':<28} {'✅':>10}")
    print(f"  {'4+1 + scale (Q5_0)':<24} {(len(packed41)+2)*8/N:>9.2f} {'同上':<28} {'✅':>10}")

    print("""
  关键差别:

  纯 5-bit 紧流:  低 4 位和高 1 位混在同一个字节流里,
                  每个字段都要 shift + mask, 向量化极难(5 不是 2 的幂)。

  4+1 平面拆分:   把"第 5 位"单独抽成一个平面, 剩余 4 位是标准 nibble。
                  · nibble 是**天然的 2 的幂**, 一个字节正好装 2 个
                  · NEON 的 vtbx / SSSE3 的 pshufb 可以一次查表展开 16 个 nibble
                  · 高位平面每 8 个值占 1 字节, 用 1 次 shift + mask 就能取出

  代价: 每 32 个权重多花 4 字节(高位平面), 即 5.0 → 5.5 bit/权重
        (若 scale 用行级共享, 可不占块内 → 仍是 5.0 bit)

  结论: 平面拆分的收益**只在开 SIMD 时才成立**。标量下它比纯 5-bit 紧流更啰嗦
        (见前面 [2] 节的实测), 一旦向量化则优势明显。这是"紧凑"与"可计算"
        之间的经典权衡 —— 想清楚你的编译器会不会帮你向量化。
""")

    # ------------------------------------------------------------------
    # 给读者的实践建议
    # ------------------------------------------------------------------
    print("=" * 72)
    print("[4] 实践建议")
    print("=" * 72)
    print("""
  1. 【若坚持流式解包 + 能用 SIMD】改成 4+1 平面拆分。
     nibble 展开是公认最好向量化的位操作。但注意: 标量下它是负优化。

  2. 【更省的方案】如果 RAM 富余, 干脆开机解码一次缓存成 int8/int16。
     本课模型只有 227.96 KiB, 解码成 int8 也就 357 KiB,
     4 MiB PSRAM 里只占 8.7%。之后推理全程走标准 int8 路径,
     稳态零解包开销 —— 把"压缩"和"解包开销"彻底解耦。
     这是本课最推荐的方案: 只赢不输, 不赌精度。

  3. 【最激进】若精度余量够, 换 affine int5(均匀码本)。
     可以完全省掉 LUT gather:
        y_i = s_i ( sum_j q_ij*x_j - z*sum_j x_j )
     后项 sum_j x_j 可预计算, s_i 和 z 提到输出端。
     每权重零查表、零乘法, q 直接当 int8 做 MAC。
     (实验1 已证明 5-bit 下 LM 相对均匀的优势只有 1~10% MSE,
      所以这条路的精度代价可能比想象的小 —— 值得实测。)

  4. 【必做】真实 cycle 必须在目标板子上测。
     本实验只统计操作次数, 不能替代实测 ——
     cache 命中率、流水线停顿、LUT 访问延迟都会显著影响实际结果。
""")

    print("=" * 72)
    print("结论")
    print("=" * 72)
    print(f"""
1. 标量逐个解包是最差的选择: 每权重 {ops1/N:.2f} ops + {acc1/N:.2f} 次字节访问。

2. SWAR 批量把访问降到 {acc2/N:.2f} 次/权重, 但 ALU ops 没变 ——
   说明**"批量"省的是访存, 不是计算**。这也解释了为什么它在带宽受限场景有效。

3. 【如实记录一个反直觉结果】4+1 平面拆分在**标量**模拟下 ops 反而更高
   ({ops3/N:.2f} vs {ops2/N:.2f} 每权重) —— 它的优势完全依赖向量化。
   不要看到"nibble 更友好"就以为标量下也更快。

4. 解包成本不是这套方案的致命伤, 有三条出路:
   · 【推荐】RAM 富余 → 开机解码一次缓存成 int8, 零稳态开销, 不赌精度
   · RAM 紧张且能 SIMD → 4+1 平面拆分
   · 精度富余 → affine int5, 完全省掉 LUT gather

   三条路都比"标量逐个解 5-bit 紧流"好。选哪条取决于 RAM/精度/编译器能力。
""")


if __name__ == "__main__":
    main()

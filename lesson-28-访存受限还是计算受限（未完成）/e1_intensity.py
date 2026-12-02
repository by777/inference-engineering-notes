# e1_intensity.py
# Lesson 28 实验1: 纸面估算 —— 一个算子"理论上"属于哪一类
#
# 核心问题:
#   不跑代码, 光看形状能不能判断访存受限还是计算受限?
#   能, 但要先把两件事算对: 算术强度 I 和 字节数 Bytes。
#
# 这一步只算公式, 不碰硬件。它给出的是"应该是什么", 不是"实际是什么"。
# 但先有纸面预期, 才知道实测偏离时该怀疑什么 —— 所以顺序是先纸面后实测。

ITEMSIZE = 4          # 本课统一 fp32


# ============================================================================
# 各算子的 FLOPs 与 Bytes
# ============================================================================
def elemwise(n, itemsize=ITEMSIZE):
    """ReLU / Add 这类: 每元素 1 次运算, 读 1 次写 1 次"""
    return 2 * n, 2 * n * itemsize


def gemm(m, k, batch=1, itemsize=ITEMSIZE):
    """Y[m,batch] = W[m,k] @ X[k,batch]

    batch=1 是 GEMV(LLM decode 的形状), batch>1 才是 GEMM。
    同一组权重, 只改变 batch 就能跨过 roofline 的拐点 —— 这是本课的主线。
    """
    flops = 2 * m * k * batch
    nbytes = (m * k + k * batch + m * batch) * itemsize
    return flops, nbytes


def conv3x3(hw, cin, cout, itemsize=ITEMSIZE):
    """Conv 3x3 (stride 1, same padding), 只算 conv 本体"""
    flops = 2 * hw * hw * cout * 9 * cin
    nbytes = (9 * cin * cout + hw * hw * cin + hw * hw * cout) * itemsize
    return flops, nbytes


def conv_bn_relu(hw, cin, cout, fused=True, itemsize=ITEMSIZE):
    """融合与否, 差的正是中间 tensor 的那两次读写"""
    flops, nbytes = conv3x3(hw, cin, cout, itemsize)
    if fused:
        return flops, nbytes
    mid = hw * hw * cout * itemsize
    return flops, nbytes + 2 * (2 * mid)


def show(name, fb, ridge):
    flops, nbytes = fb
    i = flops / nbytes
    verdict = "访存受限" if i < ridge else "计算受限"
    print(f"  {name:<32} {flops/1e6:>10.1f} MFLOP {nbytes/1e6:>9.3f} MB "
          f"I={i:>8.2f}  {verdict}")


def main():
    print("=" * 80)
    print("Lesson 28 实验1: 纸面算术强度  I = FLOPs / Bytes")
    print("=" * 80)

    # 端侧 CPU 的平衡点通常是个位数; 这里先假设 3.4, e2 会在这台机器上实测
    RIDGE = 3.4
    print(f"\n[参考] I_ridge = {RIDGE} FLOP/byte (端侧 CPU 典型量级; e2 现场实测)")
    print(f"       I < {RIDGE} → 访存受限;  I > {RIDGE} → 计算受限")
    print(f"\n  {'算子':<32} {'工作量':>12} {'字节数':>11} {'算术强度':>10}  判定")
    print("  " + "-" * 78)

    print("\n    ① elementwise: 复用 0 次, I 恒等于 1/字节宽度  (2 FLOP / 2×宽度 字节)")
    n = 1 << 20
    show(f"ReLU  N={n/2**20:.0f}M fp32", elemwise(n), RIDGE)
    show(f"ReLU  N={n/2**20:.0f}M int8", elemwise(n, 1), RIDGE)

    print("\n    ② 同一组权重, 只改 batch —— 瓶颈就在这里翻转")
    for b in (1, 2, 4, 8, 16):
        show(f"W[1024,1024] fp32, batch={b}", gemm(1024, 1024, b), RIDGE)

    print("\n    ③ 大 GEMM: 方阵时 I ≈ N/3, 天然计算受限")
    for d in (64, 256, 1024):
        show(f"GEMM {d}x{d} @ {d}x{d}", gemm(d, d, d), RIDGE)

    print("\n    ④ 卷积: 权重不大但被 HW 个位置复用, 所以 I 很高")
    for hw, cin, cout in ((56, 64, 64), (28, 128, 128), (7, 512, 512)):
        show(f"Conv3x3 {cin}->{cout} @ {hw}x{hw}", conv3x3(hw, cin, cout), RIDGE)

    print("\n    ⑤ 反面教材: 不融合会凭空多出中间 tensor 的读写")
    show("Conv+BN+ReLU  融合", conv_bn_relu(56, 64, 64, True), RIDGE)
    show("Conv+BN+ReLU  不融合", conv_bn_relu(56, 64, 64, False), RIDGE)

    print("\n" + "=" * 80)
    print("结论")
    print("=" * 80)
    print("""
  1. I 只跟"每字节被复用多少次"有关。
     elementwise 复用 0 次 → I = 0.25 (fp32) / 1.0 (int8), 永远访存受限。
     **降精度把 I 提高了 4 倍**, 但 1.0 离 3.4 仍然很远 —— 所以 int8 的
     elementwise 依然访存受限, 收益 100% 来自"搬得少"。

  2. GEMV 的 I = 2/权重字节数, 与 M、K 无关。
     所以 decode(batch=1) 在任何硬件上都是访存受限, 这不需要实测。

  3. batch 是唯一能把权重主导算子推过拐点的杠杆。
     fp32 权重时需要 batch ≥ 6.8 ≈ 7 才跨过 3.4;
     这就是为什么 LLM 服务靠 batching 提升吞吐, 而不是靠更快的 kernel。

  4. 大 GEMM 方阵时 I ≈ N/3, 天然在计算受限一侧 —— 优化方向完全不同。

  5. 忘记中间 tensor 是最常见的低估。融合把 I 提高近 3 倍,
     这不是"少写几行代码", 而是真的少搬了内存。

  以上都是"应该"。偏离实测的部分, 才是接下来 e2/e3/e4 要回答的问题。""")


if __name__ == "__main__":
    main()

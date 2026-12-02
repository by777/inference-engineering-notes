# e3_ablation.py
# Lesson 28 实验3: 消融实验 —— 用"只改一个变量"判断瓶颈
#
# 核心问题:
#   e1 算的是"应该", e2 给的是机器上限。但真实实现可能既没打满带宽、
#   也没打满算力(就是实现差)。怎么把"受限"和"实现差"区分开?
#   答: 控制变量法。只改一个维度, 看时间怎么变。
#
#   A. 改计算不改字节  → 时间不变 ⇒ 卡在搬字节; 明显变慢 ⇒ 卡在算术
#   B. 改字节不改计算  → 近比例下降 ⇒ 访存受限; 不变 ⇒ 计算受限
#   C. 加复用(batch)   → 每样本耗时显著下降 ⇒ 提高算术强度有效
#   D. 改布局/融合     → 前三个都不动 ⇒ 是实现问题, 不是"受限"
#
# A 与 B 都用同一条 ufunc 路径, 避免把"不同实现质量"的差异误判成瓶颈。

import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from bench_utils import bench, measure_copy_bandwidth  # noqa: E402

N = 16 * 1024 * 1024                  # 16M 元素, fp32 = 64 MiB, 远大于 L3
DT = np.float32
ITEM = np.dtype(DT).itemsize


def gbps(nbytes, t):
    return nbytes / t / 1e9


# ============================================================================
# A. 固定字节, 拉长算术深度
# ============================================================================
def ablation_compute(x, ref):
    """同一块 buffer 原地运算: 读写字节恒定, 只有每元素的运算量在变"""
    print("\n[A] 改计算不改字节 —— 原地 x = f(x), 128 MiB 读写/次完全相同")
    print("  " + "-" * 76)
    print(f"  {'实现':<26} {'每元素运算':<12} {'耗时':>11} {'有效带宽':>11} {'vs 首档':>9}")

    saved = x.copy()
    cases = [
        ("x *= 3        (1 mul)",    "1 FMA",   lambda: x.__imul__(3.0)),
        ("x += x        (1 add)",    "1 add",   lambda: x.__iadd__(x)),
        ("x *= x        (1 mul)",    "1 mul",   lambda: x.__imul__(x)),
        ("x = sqrt(x)",              "1 sqrt",  lambda: np.sqrt(x, out=x)),
        ("x = exp(x)",               "1 exp",   lambda: np.exp(x, out=x)),
        ("x = tanh(x)",              "1 tanh",  lambda: np.tanh(x, out=x)),
    ]
    base = None
    for name, ops, fn in cases:
        # 每轮计时前把 x 还原(不计时), 否则原地运算会迭代到溢出/退化,
        # 让 exp/tanh 落到不同的数值分支上, 测得的时间就不是同一件事了。
        ts = []
        for _ in range(5):
            x[:] = saved
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        t = min(ts)
        base = base or t
        print(f"  {name:<26} {ops:<12} {t*1e6:>9.1f} us "
              f"{gbps(2*N*ITEM, t):>8.1f} GB/s {t/base:>8.2f}x")

    print(f"""
  读法: 前四档(乘/加/开方)耗时几乎压在一起, 有效带宽也都在 35~40 GB/s
        (接近本机 copy 实测的 {ref:.0f} GB/s) → 算术再少也快不了,
        **时间由搬字节决定**, 这就是访存受限。
        到 exp/tanh 才跳出一个数量级 → 算术深度终于盖过访存。
        这个跳变点就是"当前实现"的平衡点, 它比 e2 的机器 I_ridge 更靠右,
        因为标量超越函数走的是查表+多项式, 不是向量 FMA。""")


# ============================================================================
# B. 固定元素数, 改数据宽度
# ============================================================================
def ablation_bytes():
    """同样的元素数与运算, 只改 dtype 宽度 —— 字节按 4:2:1 缩放"""
    print("\n[B] 改字节不改计算 (同 16M 元素, 只改 dtype)")
    print("  " + "-" * 76)
    print(f"  {'dtype':<10} {'字节/次':>10} {'耗时':>11} {'表观带宽':>11} {'vs fp32':>9}")

    src = (np.random.rand(N) * 100).astype(np.float32)
    t32 = None
    for name, dt in (("float32", np.float32), ("int16", np.int16), ("int8", np.int8)):
        x = src if dt is np.float32 else src.astype(dt)
        y = np.empty_like(x)
        t = bench(lambda: np.copyto(y, x), reps=5)
        nbytes = 2 * N * x.itemsize
        t32 = t32 or t
        rel = f"{t / t32:>8.2f}x" if name != "float32" else "      —"
        print(f"  {name:<10} {nbytes/1e6:>7.1f} MB {t*1e6:>9.1f} us "
              f"{gbps(nbytes, t):>8.1f} GB/s {rel}")

    print("""
  读法: 字节降到 1/4, 时间也降到 ~1/4。注意"有效带宽"不但没降, 反而更高
        —— 小数组更容易拿到高带宽, 这是 cache 与 TLB 的副作用。
        真正的判据是 **时间与字节数成比例**: 时间 = 字节数 ÷ 带宽。
        反过来说, 若时间不随字节变化, 那带宽就是富余的。""")


# ============================================================================
# C. 固定权重, 加 batch —— 提高算术强度的唯一正当手段
# ============================================================================
def ablation_reuse(m=4096, k=4096):
    print(f"\n[C] 加复用 (W[{m},{k}] = {m*k*ITEM/2**20:.0f} MiB > L3, batch 1→32)")
    print("  " + "-" * 76)
    print(f"  {'batch':>6} {'耗时':>11} {'算术强度':>10} {'GFLOPS':>9} "
          f"{'GB/s':>8} {'每样本':>10} {'vs b=1':>8}")

    w = np.random.rand(m, k).astype(np.float32)
    per1 = None
    for b in (1, 2, 4, 8, 16, 32):
        x = np.random.rand(k, b).astype(np.float32)
        y = np.empty((m, b), dtype=np.float32)
        t = bench(lambda: np.matmul(w, x, out=y), reps=5)
        flops = 2.0 * m * k * b
        nbytes = (m * k + k * b + m * b) * ITEM
        per = t / b
        per1 = per1 or per
        print(f"  {b:>6d} {t*1e6:>9.1f} us {flops/nbytes:>10.2f} "
              f"{flops/t/1e9:>9.1f} {gbps(nbytes, t):>8.1f} "
              f"{per*1e6:>7.1f} us {per/per1:>7.2f}x")

    print("""
  读法: batch 每翻一倍, 权重搬运量不变、计算量翻倍 → 每样本耗时一路下降。
        注意 GB/s 反而**下降**(带宽越来越富余), GFLOPS 一路上升(算力越来越紧)
        —— 这就是从访存受限滑向计算受限的全过程。
        所谓"提高算术强度", 不是算得更快, 而是让每搬一个字节多干点活。
        也正因如此, 这条曲线不会无限改善: 它会撞上 e2 里的算力平台。""")



# ============================================================================
# D. 第四种情况: 既不是访存也不是计算 —— 实现/布局问题
# ============================================================================
def ablation_layout():
    """同样的内存跨度、同样的运算, 只改访问方式或融合程度"""
    print("\n[D] 两种“都不像”的情况 —— 真实项目里最常见")
    print("  " + "-" * 76)

    span = 1 << 22                                  # 16 MiB 跨度, 各档一致
    big = np.random.rand(span * 2).astype(np.float32)

    print("  D1. 固定 16 MiB 内存跨度, 只改取数步长")
    print(f"     {'stride':>7} {'有用元素':>10} {'耗时':>11} {'有效带宽':>11} {'跨越字节':>10}")
    base = None
    for stride in (1, 2, 4, 8):
        v = big[:span][::stride]
        y = np.empty_like(v)
        t = bench(lambda: np.copyto(y, v), reps=5)
        base = base or t
        print(f"     {stride:>7d} {v.size/1e6:>8.2f}M {t*1e6:>9.1f} us "
              f"{2*v.size*4/t/1e9:>8.1f} GB/s {span*4/1e6:>8.0f} MB")

    print("""
     读法: 四档跨过的内存都是 16 MB(cache line 该读的一条不少), 只是每次
           只用其中的 1/2、1/4、1/8。于是耗时几乎不变, 有效带宽却掉到 1/4。
           这不是“带宽不够”, 是**带宽被浪费** —— 修法是改数据布局(SoA/AoSoA、
           预转置、分块), 而不是加带宽或减精度。""")

    print("\n  D2. 固定元素数与运算量, 只改融合程度 (多串几次 ufunc)")
    print(f"     {'实现':<24} {'耗时':>11} {'有效带宽':>10} {'相对字节':>10}")
    n = 1 << 22
    x = np.random.rand(n).astype(np.float32)
    y = np.empty_like(x)
    tmp = np.empty_like(x)
    t1 = None
    for steps in (1, 2, 4, 8):
        def run():
            cur = x
            for _ in range(steps):
                np.multiply(cur, 1.01, out=tmp)
                np.add(tmp, 0.5, out=y)
                cur = y
        t = bench(run, reps=5)
        t1 = t1 or t
        print(f"     {f'{2*steps} 个 ufunc 串行':<24} {t*1e6:>9.1f} us "
              f"{2*n*4/t/1e9:>7.1f} GB/s {2*steps:>9d}x")

    print("""
     读法: 元素数不变、“输出张量大小”也不变, 但每多串一轮就多一轮中间 tensor
           的读写。这不是“算不动”, 也不是“带宽不够”, 而是**搬了不该搬的东西**。
           判据很直接: 融合之后立刻回到接近 memcpy 的速度。""")

def main():
    print("=" * 78)
    print("Lesson 28 实验3: 消融实验 —— 判定的唯一可靠办法")
    print("=" * 78)
    print(f"\n配置: {N/1e6:.0f}M 元素 fp32, 单线程, 取 5 次最快值")
    print("      (共享机器上负载会波动, 所以一律取 min 而不是 mean)")

    bw = measure_copy_bandwidth(sizes_mb=(64, 256, 1024))
    dram_bw = max(g for _, g in bw)
    print(f"      现场 DRAM 带宽 ≈ {dram_bw:.0f} GB/s  (由 copy 量出, 作为参照上限)")

    x = np.random.rand(N).astype(np.float32) + 1.0

    ablation_compute(x, dram_bw)
    ablation_bytes()
    ablation_reuse()
    ablation_layout()

    print("\n" + "=" * 78)
    print("结论: 四张表怎么读")
    print("=" * 78)
    print("""
  A(改计算)   B(改字节)   C(加复用)    D(改布局)   判定
  ----------  ----------  -----------  ----------  ------------------------
  时间不变    近比例下降   远优于线性   无变化      **访存受限**: 减字节/提复用
  明显变慢    基本不变     近线性       无变化      **计算受限**: tile/ISA/降精度
  都不明显    都不明显     都不明显     **明显改善**  **实现差**: 先改布局/融合
  都有效      都有效       都有效       有改善      **混合**: 用 e4 反解占比

  第三种最容易被忽略。带宽只用了 20%、算力只用了 5% 时, 结论不是
  “访存受限”也不是“计算受限”, 而是“这两个都不是瓶颈, 代码才有问题”。

  还有一条判据不在表里, 但同样好用:
  **有效带宽是否钉在同一个值上**。带宽饱和时, 无论你怎么改算法,
  吞吐都钉在 ~DRAM 带宽, 这比看时间比值更直接。

  最后提醒一句: 这四个问题的答案都依赖“你测的是哪一版实现”。
  换编译器、换库、换线程数, 同一段公式可以落到不同的谷里。""")


if __name__ == "__main__":
    main()

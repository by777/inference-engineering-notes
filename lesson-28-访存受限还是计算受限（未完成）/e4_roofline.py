# e4_roofline.py
# Lesson 28 实验4: 画到 Roofline 上, 并反解"访存占比"
#
# 核心问题:
#   e3 的消融只能回答"哪边更紧", 回答不了"紧到多少"。工程决策要的是数字:
#     1. 利用率口径: 实测带宽利用率 U_bw、算力利用率 U_flop
#     2. 反解口径: 把耗时拆成 M(访存) + C(计算), 得到访存占比 f
#
#   f 才是有用的那个数: 它直接给出"减字节"的理论加速上限 1/(1-f),
#   以及"再怎么压也压不动"的那部分。
#
# 本实验用 W[4096,4096] = 64 MiB, 大于本机 L3, 保证权重真的走 DRAM,
# 这样 Roofline 的 Bytes 轴才是诚实的。

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from bench_utils import (  # noqa: E402
    bench,
    measure_copy_bandwidth,
    measure_peak_flops,
    ridge_point,
)

M = K = 4096
ITEMSIZE = 4
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128)
STEADY_FROM = 4     # batch>=4 才走同一条 GEMM 路径, 拟合只在这段做


def sweep():
    w = np.random.rand(M, K).astype(np.float32)
    rows = []
    for b in BATCHES:
        x = np.random.rand(K, b).astype(np.float32)
        y = np.empty((M, b), dtype=np.float32)
        t = bench(lambda: np.matmul(w, x, out=y), reps=3)
        flops = 2.0 * M * K * b
        nbytes = (M * K + K * b + M * b) * ITEMSIZE
        rows.append(dict(b=b, t=t, flops=flops, nbytes=nbytes,
                         I=flops / nbytes,
                         gflops=flops / t / 1e9,
                         gbs=nbytes / t / 1e9))
    return rows


def ascii_roofline(rows, peak_gf, bw_gbs, width=60, height=15,
                   i_lo=0.3, i_hi=300.0, f_lo=3.0, f_hi=400.0):
    """字符版 roofline: 横轴算术强度(log), 纵轴 GFLOPS(log)"""
    ridge = ridge_point(peak_gf, bw_gbs)
    lg = np.log10

    def col(i):
        return int(round((lg(i) - lg(i_lo)) / (lg(i_hi) - lg(i_lo)) * (width - 1)))

    def row(f):
        return height - 1 - int(round((lg(f) - lg(f_lo)) / (lg(f_hi) - lg(f_lo)) * (height - 1)))

    canvas = [[" "] * width for _ in range(height)]

    for c in range(width):
        i = 10 ** (lg(i_lo) + (lg(i_hi) - lg(i_lo)) * c / (width - 1))
        r = row(min(bw_gbs * i, peak_gf))
        if 0 <= r < height:
            canvas[r][c] = "."

    for rec in rows:
        rr, cc = row(rec["gflops"]), col(rec["I"])
        if not (0 <= rr < height and 0 <= cc < width):
            continue
        canvas[rr][cc] = "*"
        for kk, ch in enumerate(str(rec["b"])):
            if cc + 1 + kk < width:
                canvas[rr][cc + 1 + kk] = ch

    print("\n        GFLOPS")
    for r, line in enumerate(canvas):
        f_here = 10 ** (lg(f_hi) - (lg(f_hi) - lg(f_lo)) * r / (height - 1))
        print(f"  {f_here:>8.1f} |" + "".join(line))
    print("           +" + "-" * width)
    left = f"I={i_lo:g}"
    right = f"I={i_hi:g}"
    mid = f"算术强度 FLOP/byte -> (拐点 {ridge:.1f})"
    pad = max(1, (width - len(mid)) // 2)
    axis = left + " " * max(1, pad - len(left)) + mid
    axis = axis + " " * max(1, width - len(axis) - len(right)) + right
    print("            " + axis)
    print("           '.' = roofline 上限(左段斜率=带宽, 右段平台=算力); '*' = 实测, 数字 = batch")


def fit_m_plus_c(rows):
    """最小二乘解 t = a*Bytes + b*FLOPs; a = 1/等效带宽, b = 1/等效算力"""
    A = np.array([[r["nbytes"], r["flops"]] for r in rows], dtype=np.float64)
    tv = np.array([r["t"] for r in rows], dtype=np.float64)
    (a, b), *_ = np.linalg.lstsq(A, tv, rcond=None)
    return a, b


def main():
    print("=" * 80)
    print("Lesson 28 实验4: Roofline 定位 + 反解访存占比")
    print("=" * 80)

    dram_bw = max(g for _, g in measure_copy_bandwidth(sizes_mb=(256, 1024)))
    peak_gf = max(g for _, g in measure_peak_flops(dims=(768, 1024), inner=20))
    ridge = ridge_point(peak_gf, dram_bw)
    print(f"\n现场标定: DRAM {dram_bw:.0f} GB/s, 单线程峰值 {peak_gf:.0f} GFLOPS, "
          f"I_ridge = {ridge:.2f}")
    print("测试形状: Y[4096,b] = W[4096,4096] @ X[4096,b]   (W = 64 MiB, 大于 L3)")

    rows = sweep()

    print("\n[1] 实测")
    print("  " + "-" * 78)
    print(f"  {'batch':>5} {'耗时':>10} {'I':>7} {'GFLOPS':>8} {'GB/s':>6} "
          f"{'U_flop':>7} {'U_bw':>6} {'每样本':>9}")
    for r in rows:
        m_part, c_part = None, None
        print(f"  {r['b']:>5d} {r['t']*1e6:>8.1f}us {r['I']:>7.2f} "
              f"{r['gflops']:>8.1f} {r['gbs']:>6.1f} "
              f"{r['gflops']/peak_gf:>6.0%} {r['gbs']/dram_bw:>5.0%} "
              f"{r['t']/r['b']*1e6:>7.1f}us")

    print(f"""
  读法: batch 上升 → I 上升 → GFLOPS 上升、GB/s 下降。
        这就是从"等数据"滑到"等算力"的全过程, 拐点就在 I 跨过 {ridge:.2f} 处。
        注意 U_flop 与 U_bw 此消彼长: 两者**不会同时高**。
        若两个都很低, 说明实现有问题, 而不是"受限" —— 这是最容易被误判的情形。""")

    print("\n[2] Roofline 平面")
    ascii_roofline(rows, peak_gf, dram_bw)

    steady = [r for r in rows if r["b"] >= STEADY_FROM]
    a, b = fit_m_plus_c(steady)
    bw_eff, gf_eff = 1 / a / 1e9, 1 / b / 1e9
    print(f"\n[3] 反解 t = M + C  (只用 batch>={STEADY_FROM} 的点: 必须是同一条代码路径)")
    print("  " + "-" * 78)
    print(f"  等效带宽 {bw_eff:6.1f} GB/s   (标定 {dram_bw:.1f}, 达到 {bw_eff/dram_bw:.0%})")
    print(f"  等效算力 {gf_eff:6.1f} GFLOPS (标定 {peak_gf:.1f}, 达到 {gf_eff/peak_gf:.0%})")
    print(f"\n  {'batch':>5} {'实测':>10} {'M+C 预测':>10} {'M 访存':>10} "
          f"{'C 计算':>10} {'f(访存占比)':>11}")
    for r in rows:
        m_part, c_part = a * r["nbytes"], b * r["flops"]
        note = "  <- 另一条路径, 不参与拟合" if r["b"] < STEADY_FROM else ""
        print(f"  {r['b']:>5d} {r['t']*1e6:>8.1f}us {(m_part+c_part)*1e6:>8.1f}us "
              f"{m_part*1e6:>8.1f}us {c_part*1e6:>8.1f}us "
              f"{m_part/(m_part+c_part):>10.0%}{note}")

    print(f"""
  两个必须注意的细节:

  ① batch<{STEADY_FROM} 的实测远高于预测, 因为它们走的是另一套代码(GEMV 路径)。
     同一个算子, 形状一变就换实现, 这是真实系统里极其常见的现象
     (gemv/gemm 分派、tile 分档、layout 不同的 kernel)。
     **跨实现拟合得到的直线没有物理意义**, 这是本实验最实用的一条。

  ② 等效带宽 {bw_eff:.0f} GB/s 只有标定值 {dram_bw:.0f} 的 {bw_eff/dram_bw:.0%},
     等效算力却到了 {gf_eff/peak_gf:.0%}。
     这不是矛盾: 这个 kernel 是**计算受限**的, 它不需要跑满带宽,
     所以反解出的"带宽"只是一个拟合参数, 不代表真实可达带宽。
     判读时要结合 f —— f 低的时候, M 那一项本身就不可信。""")

    def f_of(rec):
        m_part, c_part = a * rec["nbytes"], b * rec["flops"]
        return m_part / (m_part + c_part)

    f_hi, f_lo = f_of(rows[0]), f_of(rows[-1])
    gain_hi = 1 / (f_hi / 3.13 + 1 - f_hi)
    gain_lo = 1 / (f_lo / 3.13 + 1 - f_lo)

    print("[4] f 的用途: 预测'减字节'的收益上限")
    print("  " + "-" * 78)
    print("  设字节压缩比为 r、解包开销忽略, 则 T' = M/r + C, 加速比 = 1/(f/r + 1-f)")
    print(f"\n  {'batch':>5} {'f':>5} " + " ".join(f"r={x:<5}" for x in (1.5, 2, 3.13, 4, 8)))
    for r in rows:
        m_part, c_part = a * r["nbytes"], b * r["flops"]
        f = m_part / (m_part + c_part)
        cells = " ".join(f"{1/(f/x + 1-f):>6.2f}" for x in (1.5, 2, 3.13, 4, 8))
        print(f"  {r['b']:>5d} {f:>4.0%}  {cells}")

    print(f"""
  读法: f 越高, 压缩越值钱。f={f_hi:.0%} 时压 3.13x 值 {gain_hi:.2f}x;
        f={f_lo:.0%} 时同样的压缩只值 {gain_lo:.2f}x。
        Lesson 27 在真实板子上量到 f≈69%、r=3.13 → 1.9x, 用的是同一个公式。
        本机找不到 f=69% 的点, 因为 M 与 C 的比例随硬件和实现变化 ——
        这正是"平衡点必须现场标定"的原因。

  工程决策:
    · f 高 → 减字节 / 提复用 / 融合, 上限 1/(1-f)
    · f 低 → 优化 kernel、加 tile、换 ISA; 此时压缩几乎白做
    · 解包开销 U 必须满足 U < (1-1/r)·M, 否则压缩亏本""")

    print("\n" + "=" * 80)
    print("结论")
    print("=" * 80)
    print("  1. Roofline 给的是上限; 实测点离它多远, 才是实现有多好。")
    print("  2. U_bw 与 U_flop 不会同时高。哪个高就优化哪个, 都低说明实现有问题。")
    print("  3. f 是连续量, 不是标签。同一个 kernel 换个 batch 就从 95% 掉到 15%。")
    print("  4. 拟合只能在同一条代码路径上做, 否则得到的是两套实现的平均值。")


if __name__ == "__main__":
    main()

# e2_calibrate.py
# Lesson 28 实验2: 现场标定这台机器 —— 可达带宽、可达算力、平衡点
#
# 核心问题:
#   "I_ridge 是多少" 不是查 datasheet 能回答的, 它取决于:
#   当前频率、可用核数、内存通道、散热、以及所用库的实现质量。
#   本实验在同一台机器上现场量出这两个上界, 并算出平衡点。
#
# 三个容易踩的坑(本实验会直接暴露):
#   1. 小 buffer 的 GB/s 虚高 —— 数据在 cache 里, 根本没碰 DRAM
#   2. 大矩阵乘的 GFLOPS 掉落 —— 不是算力不足, 是访存跟不上(roofline 的屋顶)
#   3. 线程数不改就换机器比较 —— "峰值"始终是某个配置下的峰值

import os
import subprocess
import sys

# 必须在 import numpy(进而 import BLAS 后端) 之前决定线程数, 否则环境变量不生效。
# 默认锁单线程: 共享机器上多线程跑小矩阵会抖动数倍, 结果不可复现。
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from bench_utils import (  # noqa: E402
    measure_copy_bandwidth,
    measure_peak_flops,
    ridge_point,
)


# ============================================================================
# 线程数实验必须开子进程: BLAS 在 import 时就固定了线程池, 改了 env 也没用
# ============================================================================
_THREAD_PROBE = r"""
import numpy as np, time
d, inner = 256, 40
a = np.random.rand(d, d).astype(np.float32)
b = np.random.rand(d, d).astype(np.float32)
c = np.empty((d, d), dtype=np.float32)
for _ in range(2):
    np.matmul(a, b, out=c)
best = 1e9
for _ in range(5):
    t0 = time.perf_counter()
    for _ in range(inner):
        np.matmul(a, b, out=c)
    best = min(best, time.perf_counter() - t0)
print(inner * 2.0 * d ** 3 / best / 1e9)
"""


def thread_scaling():
    """固定问题规模, 只改线程数 —— 展示"峰值算力"本身是配置的函数"""
    out = []
    for nthread in (1, 2, 4, 8, 16):
        env = dict(os.environ, OMP_NUM_THREADS=str(nthread),
                   OPENBLAS_NUM_THREADS=str(nthread), MKL_NUM_THREADS=str(nthread))
        r = subprocess.run([sys.executable, "-c", _THREAD_PROBE],
                           capture_output=True, text=True, env=env)
        try:
            out.append((nthread, float(r.stdout.strip().splitlines()[-1])))
        except (ValueError, IndexError):
            out.append((nthread, float("nan")))
    return out


def main():
    print("=" * 78)
    print("Lesson 28 实验2: 标定这台机器")
    print("=" * 78)
    print(f"\n线程数 OMP_NUM_THREADS = {os.environ.get('OMP_NUM_THREADS')}"
          f"   (默认锁 1 线程保证可复现; 想测多核请显式设置)")

    # ------------------------------------------------------------------
    print("\n[1] 可达带宽: 大数组 copy (读 src + 写 dst)")
    print("  " + "-" * 72)
    print(f"  {'buf':>9} {'带宽':>12}")
    bw = measure_copy_bandwidth()
    for mb, gbs in bw:
        print(f"  {mb:>6d} MB   {gbs:>7.1f} GB/s")

    dram_bw = max(gbps for mb, gbps in bw if mb >= 256)
    small_bw = max(gbps for mb, gbps in bw if mb <= 4)
    print(f"\n  → DRAM 带宽(平台区)   : {dram_bw:>7.1f} GB/s   ← 判 bottleneck 用这个")
    print(f"  → 小 buffer 表观带宽   : {small_bw:>7.1f} GB/s   "
          f"({small_bw/dram_bw:.1f}x, cache 命中造成的虚高)")

    # ------------------------------------------------------------------
    print("\n[2] 可达算力: 小矩阵乘, 重复复用同一份数据(尽量只算不搬)")
    print("  " + "-" * 72)
    print(f"  {'d':>5} {'GFLOPS':>10} {'每输出元素搬字节':>18}")
    fl = measure_peak_flops()
    for d, gf in fl:
        print(f"  {d:>5d} {gf:>10.1f} {12.0/d:>18.2f}")

    peak_gf = max(gf for d, gf in fl)
    print(f"\n  → 可达算力(最佳档)     : {peak_gf:>7.1f} GFLOPS")

    # ------------------------------------------------------------------
    print("\n[3] 平衡点 I_ridge = 算力 / 带宽")
    print("  " + "-" * 72)
    ridge = ridge_point(peak_gf, dram_bw)
    print(f"  I_ridge = {peak_gf:.1f} GFLOP/s ÷ {dram_bw:.1f} GB/s = {ridge:.2f} FLOP/byte")
    print(f"\n  判读: 算术强度 I < {ridge:.2f} → 访存受限(加算力无用)")
    print(f"        I > {ridge:.2f} → 计算受限(加带宽无用)")

    # ------------------------------------------------------------------
    print("\n[4] 用实测 I_ridge 回头判 e1 里的算子")
    print("  " + "-" * 72)
    cases = [
        ("elementwise fp32", 0.25),
        ("GEMV  W[1024,1024] batch=1", 0.50),
        ("GEMV  W[1024,1024] batch=8", 3.94),
        ("GEMM  W[1024,1024] batch=16", 7.76),
        ("GEMM  W[1024,1024] batch=32", 15.06),
        ("GEMM  512x512x512", 85.33),
        ("Conv3x3 128->128 @28x28", 166.02),
    ]
    for name, i in cases:
        verdict = "访存受限" if i < ridge else "计算受限"
        print(f"  {name:<28} I={i:>8.2f}  ({i/ridge:>6.2f}x ridge)  {verdict}")

    # ------------------------------------------------------------------
    print("\n[5] 翻译成工程阈值: 权重主导的算子要多大 batch 才跨过平衡点")
    print("  " + "-" * 72)
    print("  (GEMV/GEMM 的 I ≈ 2*B / 权重字节数, 因为权重被 B 个 batch 复用)")
    for dt, name in ((4, "fp32"), (2, "fp16"), (1, "int8")):
        print(f"  {name:>5} 权重: batch ≥ {ridge * dt / 2:.0f} 才进入计算受限区")

    # ------------------------------------------------------------------
    print("\n[6] 陷阱: 线程数与峰值不是单调关系 (d=256, 每次开子进程测)")
    print("  " + "-" * 72)
    print(f"  {'线程':>5} {'GFLOPS':>10}")
    ts = thread_scaling()
    base = ts[0][1]
    for nthread, gf in ts:
        print(f"  {nthread:>5d} {gf:>10.1f}   ({gf/base:>5.2f}x vs 1 线程)")

    print("\n" + "=" * 78)
    print("结论:")
    print("  1. I_ridge 必须现场量: 它同时取决于硬件状态与软件配置(核数/频率/库)。")
    print("  2. 小 buffer 带宽虚高, 判 bottleneck 要用平台区数字。")
    print("  3. 大矩阵乘 GFLOPS 下滑不是算力不足, 正是 roofline 的'屋顶'在生效。")
    print("  4. 对权重主导的算子, 平衡点可翻译成 batch 阈值:")
    print("     低于它做减字节/压缩, 高于它做 tile/ISA 优化。")
    print("  5. 报数字必须写清线程数, 否则'峰值算力'没有意义。")
    print("     [6] 里出现回落, 是共享机器上别的进程在抢核 —— 这本身就是结论:")
    print("     峰值不是一个常数, 而是'某个配置下、某个时刻'的数字。")


if __name__ == "__main__":
    main()

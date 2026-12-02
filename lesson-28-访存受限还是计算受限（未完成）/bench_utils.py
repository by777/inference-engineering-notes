# bench_utils.py
# Lesson 28 公用工具: 计时 + 现场标定机器的两个上界(带宽 / 算力)
#
# 为什么要自己标定:
#   datasheet 是"理论峰值", 而且频率/核数/散热都不是你手上的状态。
#   Roofline 的判据 I_ridge 必须用**同机现测**的可达带宽与可达算力。
#   这不是洁癖: 同一块板子降频后两者能差 2 倍, 足以把结论从"访存受限"翻成"计算受限"。

import time
import numpy as np


# ============================================================================
# 计时: 取最小值而不是平均值
# ============================================================================
def bench(fn, reps=5, warmup=1):
    """返回最快一次耗时(秒)。

    取 min 的理由: 操作系统抢占、频率抖动、page fault 只会让某次变慢,
    永远不会让它变快。最小值最接近"这段代码本身需要多久"。
    平均值反而把噪声掺进来。
    """
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


# ============================================================================
# 上界1: 可达内存带宽 (用 memcpy 量, 不用 datasheet)
# ============================================================================
def measure_copy_bandwidth(sizes_mb=(1, 4, 16, 64, 256, 1024), reps=3):
    """返回 [(MB, GB/s), ...]

    copy 一次搬 2N 字节(读源 + 写目的), 所以 GB/s = 2 * N * 4 / t。

    注意: 小 buffer 的 GB/s 会**虚高**, 因为它落在 cache 里根本没碰 DRAM。
    判 bottleneck 要用平台区(右侧平坦段)的数字, 那才是 DRAM 带宽。
    """
    out = []
    for mb in sizes_mb:
        n = mb * 1024 * 1024 // 4
        src = np.ones(n, dtype=np.float32)
        dst = np.empty_like(src)
        t = bench(lambda: np.copyto(dst, src), reps=reps)
        out.append((mb, 2 * n * 4 / t / 1e9))
    return out


# ============================================================================
# 上界2: 可达算力 (用小矩阵乘量, 让数据留在 cache 里)
# ============================================================================
def measure_peak_flops(dims=(256, 384, 512, 768, 1024), inner=20, reps=5):
    """返回 [(d, GFLOPS), ...]

    只测"算"不测"搬": 矩阵要小到能留在 L2/L3, 且重复 inner 次复用同一份数据。
    若 d 太大, 时间会被 DRAM 读取主导, GFLOPS 反而掉下来 —— 这本身就是一个 roofline 现象。

    ⚠️ 共享机器上这个数字抖动很大(别的进程抢核、降频)。所以:
       ① 每档取 reps 次里的**最快**值(最接近无干扰的理论能力)
       ② 多档取 max, 避免某一档被杀掉就跑偏
       ③ 比较不同实现时, 固定 OMP_NUM_THREADS 再比
    """
    out = []
    for d in dims:
        a = np.random.rand(d, d).astype(np.float32)
        b = np.random.rand(d, d).astype(np.float32)
        c = np.empty((d, d), dtype=np.float32)

        def run():
            for _ in range(inner):
                np.matmul(a, b, out=c)

        t = bench(run, reps=reps)
        flops = inner * 2.0 * d ** 3
        out.append((d, flops / t / 1e9))
    return out


# ============================================================================
# 两个上界 → 机器平衡点
# ============================================================================
def ridge_point(peak_gflops, bw_gbs):
    """I_ridge = 算力 / 带宽, 单位 FLOP/byte。

    含义: 机器每搬 1 字节, 最多能用掉这么多算力。算法每字节做不够这么多运算,
    就是在等数据(memory bound); 做超了, 就是在等算术单元(compute bound)。
    """
    return peak_gflops * 1e9 / (bw_gbs * 1e9)

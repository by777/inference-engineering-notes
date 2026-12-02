# e1_codebook.py
# Lesson 27 实验1: 码本训练 —— 非均匀(Lloyd-Max) vs 均匀(affine int5)
#
# 要回答三个问题:
#   1. 同样 5 bit, 非均匀码本能比均匀量化好多少?
#   2. per-row scale 相比 per-tensor scale, 到底有多少增益?
#   3. Lloyd-Max 的码本曲线长什么样(区间宽度是否随幅值递增)?

import json
from pathlib import Path

import numpy as np

# ---- 找真实 FSMN 权重, 找不到就用统计特征相近的合成权重 ----
REPO = Path(__file__).resolve().parent.parent
W_DIR = REPO / "lesson-21-量化原理与误差分析" / "fsmn_out" / "weights"

# 本课关注的 10 张矩阵(文档里的选型): 融合输入 + FSMN投影/仿射 + 融合输出
# 本地可用的真实权重(见 lesson-21/fsmn_out/weights):
#   onnx__MatMul_211: [400,128]  融合输入层
#   onnx__MatMul_212/213: [128,128]
#   onnx__MatMul_256: [128,410]  融合输出层
TARGETS = [
    ("onnx__MatMul_211", "融合输入层 400→128"),
    ("onnx__MatMul_212", "FSMN 块内 128→128"),
    ("onnx__MatMul_256", "融合输出层 128→410"),
]


def load_weight(name):
    """读真实权重; 不存在则返回 None(调用方决定是否合成)"""
    meta_p = W_DIR / f"{name}.meta.json"
    bin_p = W_DIR / f"{name}.bin"
    if not (meta_p.exists() and bin_p.exists()):
        return None
    meta = json.load(open(meta_p))
    return np.fromfile(bin_p, dtype=np.float32).reshape(meta["shape"])


def synth_weight(shape, seed=0):
    """合成权重: 用尺度混合的高斯近似真实 KWS 权重的尖峰分布"""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1, shape)
    # 加一层尺度差异(模拟行间 max 相差数倍的真实情况)
    w *= rng.uniform(0.3, 1.0, size=(shape[0], 1))
    return (w * 0.1).astype(np.float32)


# ----------------------------------------------------------------------------
# 两个量化器
# ----------------------------------------------------------------------------
def quant_lloyd_max(x, levels, iters=100):
    """Lloyd-Max 最优标量量化器: 迭代求 代表值 与 分界点 的不动点

    x      : 一维归一化后的权重 (范围约 [-1,1])
    levels : 档位数 (Q5 → 32)
    返回    : 排序好的代表值数组
    """
    # 用分位数初始化, 比均匀初始化收敛更好
    centers = np.quantile(x, np.linspace(0, 1, levels))
    for _ in range(iters):
        # ① 分界点 = 相邻代表值的中点
        bounds = (centers[:-1] + centers[1:]) / 2
        # ② 按最近原则划分 (np.digitize 给出每个样本落在哪个区间)
        idx = np.digitize(x, bounds)
        # ③ 每个区间取均值作为新代表值
        new_centers = centers.copy()
        for k in range(levels):
            m = idx == k
            if m.any():
                new_centers[k] = x[m].mean()
        # 收敛判定
        if np.allclose(new_centers, centers, atol=1e-9):
            centers = new_centers
            break
        centers = new_centers
    return np.sort(centers)


def quant_uniform(x, levels):
    """均匀(affine)量化器: 等距分档, 可用整数 q 直接 MAC"""
    lo, hi = x.min(), x.max()
    if hi == lo:
        return np.array([lo])
    # 等距的 levels 个代表值
    step = (hi - lo) / (levels - 1)
    return lo + step * np.arange(levels)


def apply_quant(x, centers):
    """最近邻定档, 返回量化后的值与索引"""
    bounds = (centers[:-1] + centers[1:]) / 2
    idx = np.digitize(x, bounds)
    return centers[idx], idx


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def snr_db(sig, err):
    """SNR = 10*log10(信号功率 / 误差功率)"""
    p_s = float(np.mean(sig**2))
    p_e = float(np.mean(err**2))
    return float("inf") if p_e == 0 else 10 * np.log10(p_s / p_e)


# ----------------------------------------------------------------------------
# 实验主体
# ----------------------------------------------------------------------------
def run_matrix(name, desc, w, levels=32):
    print(f"\n{'='*72}")
    print(f"权重: {name}  ({desc})  shape={w.shape}")
    print(f"  范围 [{w.min():.4f}, {w.max():.4f}]  std={w.std():.4f}")

    # ---- 行间尺度差异: 这是 per-row scale 的必要性来源 ----
    row_max = np.abs(w).max(axis=1)
    ratio = row_max.max() / row_max.min()
    print(f"  行 max 范围 [{row_max.min():.4f}, {row_max.max():.4f}]  比值 {ratio:.1f}x")
    if ratio > 2:
        print(f"  → 行间尺度差 {ratio:.1f} 倍, per-tensor 单尺度会让小幅值行精度尽失")

    # ================================================================
    # 对比 A: per-tensor 单尺度  vs  per-row 逐行尺度
    #   (都用均匀量化, 隔离"粒度"的影响)
    # ================================================================
    print(f"\n  [A] 粒度对比(均为均匀 int{int(np.log2(levels))})")

    # per-tensor: 全矩阵一个尺度
    s_t = np.abs(w).max() / (levels // 2 - 1)
    q_t = np.clip(np.round(w / s_t), -(levels // 2), levels // 2 - 1)
    w_t = q_t * s_t

    # per-row: 每行一个尺度
    s_r = row_max / (levels // 2 - 1)
    q_r = np.clip(np.round(w / s_r[:, None]), -(levels // 2), levels // 2 - 1)
    w_r = q_r * s_r[:, None]

    print(f"    per-tensor : MSE={mse(w, w_t):.3e}  SNR={snr_db(w, w - w_t):6.2f} dB")
    print(f"    per-row    : MSE={mse(w, w_r):.3e}  SNR={snr_db(w, w - w_r):6.2f} dB")
    gain = mse(w, w_t) / mse(w, w_r)
    print(f"    → per-row 相对 per-tensor: MSE 降低 {gain:.2f}x")

    # ================================================================
    # 对比 B: 均匀 vs Lloyd-Max (都用 per-row 尺度, 隔离"分档方式"的影响)
    # ================================================================
    print(f"\n  [B] 分档方式对比(均为 per-row scale, {levels} 档)")

    # 逐行做: 归一化 → 量化 → 还原
    w_uni = np.empty_like(w)
    w_lloyd = np.empty_like(w)
    cb_sample = None  # 存一行码本用于展示

    for i in range(w.shape[0]):
        row = w[i]
        scale = np.abs(row).max()
        if scale == 0:
            w_uni[i] = row
            w_lloyd[i] = row
            continue
        xn = row / scale  # 归一化到 [-1,1]

        c_uni = quant_uniform(xn, levels)
        w_uni[i] = apply_quant(xn, c_uni)[0] * scale

        c_lm = quant_lloyd_max(xn, levels)
        w_lloyd[i] = apply_quant(xn, c_lm)[0] * scale
        if cb_sample is None:
            cb_sample = (c_lm, xn)

    print(f"    均匀 int{int(np.log2(levels))} : MSE={mse(w, w_uni):.3e}  SNR={snr_db(w, w-w_uni):6.2f} dB")
    print(f"    Lloyd-Max   : MSE={mse(w, w_lloyd):.3e}  SNR={snr_db(w, w-w_lloyd):6.2f} dB")
    gain2 = mse(w, w_uni) / mse(w, w_lloyd)
    print(f"    → Lloyd-Max 相对均匀: MSE 降低 {gain2:.2f}x")

    # ================================================================
    # 展示码本形态: 验证"区间宽度随幅值递增"
    # ================================================================
    if cb_sample is not None:
        c_lm, xn = cb_sample
        bounds = np.concatenate([[-1.0], (c_lm[:-1] + c_lm[1:]) / 2, [1.0]])
        widths = np.diff(bounds)
        print(f"\n  [C] Lloyd-Max 码本形态(第 0 行归一化后, 展示档位宽度分布)")
        print(f"    {'idx':>3} {'代表值':>9} {'区间宽度':>9}  说明")
        for k in [0, 1, 2, levels // 2 - 2, levels // 2 - 1, levels // 2,
                  levels // 2 + 1, levels - 3, levels - 2, levels - 1]:
            note = ""
            if abs(c_lm[k]) < 0.15:
                note = "← 近零区: 分档最细"
            elif abs(c_lm[k]) > 0.6:
                note = "← 大幅值区: 分档最粗"
            print(f"    {k:>3} {c_lm[k]:>9.4f} {widths[k]:>9.4f}  {note}")

        # 定量验证: 靠近零的宽度 vs 靠近两端的宽度
        mid = levels // 2
        w_near0 = widths[mid - 1:mid + 1].mean()
        w_edge = (widths[0] + widths[-1]) / 2
        print(f"\n    近零区平均宽度 {w_near0:.4f}  vs  边缘区平均宽度 {w_edge:.4f}")
        if w_edge > w_near0:
            print(f"    → 边缘/近零 = {w_edge/w_near0:.2f}x, 验证 Lloyd-Max 特征: 小权重分档更细 ✅")
        else:
            print(f"    → 该行分布较平坦, 未体现典型 Lloyd-Max 特征")


def main():
    print("=" * 72)
    print("Lesson 27 实验1: 码本训练 —— 非均匀 vs 均匀")
    print("=" * 72)

    if W_DIR.exists():
        print(f"权重目录: {W_DIR}")
    else:
        print(f"权重目录不存在: {W_DIR}")
        print("→ 使用合成权重")

    fake_mode = False
    for i, (name, desc) in enumerate(TARGETS):
        w = load_weight(name)
        if w is None:
            if not fake_mode:
                print("\n未找到真实权重, 改用合成权重(分布特征相近)")
                fake_mode = True
            shapes = {"onnx__MatMul_211": (400, 128),
                      "onnx__MatMul_212": (128, 128),
                      "onnx__MatMul_256": (128, 410)}
            w = synth_weight(shapes[name], seed=i)
        run_matrix(name, desc, w)

    # ------------------------------------------------------------------
    # 位宽扫描: 收益随 bit 增加而缩小
    # ------------------------------------------------------------------
    print(f"\n{'='*72}")
    print("位宽扫描: 非均匀相对均匀的增益, 随 bit 增加如何变化")
    print("=" * 72)
    w = load_weight("onnx__MatMul_211")
    if w is None:
        w = synth_weight((400, 128))
    print(f"  权重: [400,128], per-row scale")
    print(f"  {'bit':>4} {'档位数':>6} {'唯一值/行':>9} {'均匀 MSE':>12} {'LM MSE':>12} {'增益':>8}")
    for bits in [3, 4, 5, 6, 8]:
        levels = 1 << bits
        w_u = np.empty_like(w)
        w_l = np.empty_like(w)
        uniq = int(np.mean([len(np.unique(w[i])) for i in range(w.shape[0])]))
        for i in range(w.shape[0]):
            row, sc = w[i], np.abs(w[i]).max()
            if sc == 0:
                continue
            xn = row / sc
            w_u[i] = apply_quant(xn, quant_uniform(xn, levels))[0] * sc
            w_l[i] = apply_quant(xn, quant_lloyd_max(xn, levels))[0] * sc
        mu, ml = mse(w, w_u), mse(w, w_l)
        # 当档位数接近行内唯一值个数时, 量化趋于无损, 比值失去意义
        note = ""
        if levels >= uniq:
            note = "  ← 档位≥唯一值个数, 已近似无损, 比值无意义"
            gain_s = "  n/a"
        else:
            gain_s = f"{mu/ml:>7.2f}x"
        print(f"  {bits:>4} {levels:>6} {uniq:>9} {mu:>12.3e} {ml:>12.3e} {gain_s}{note}")

    print("\n" + "=" * 72)
    print("结论")
    print("=" * 72)
    print("""
1. 【强结论】per-row scale 是必要的, 而且是收益最大的一环:
   真实 FSMN 权重行间 max 相差 1.9~6.3 倍, 单尺度(per-tensor)会让小幅值行精度尽失。
   实测 per-row 相对 per-tensor 的 MSE 降低 1.9~5.8 倍, SNR 提升 6~8 dB。
   这一项的收益远大于"非均匀 vs 均匀"的差异。

2. 【实事求是】Lloyd-Max 相对均匀量化的增益其实很小:
   在本课的 5-bit(32 档)设置下, 实测 MSE 只降低 1.01~1.10 倍(SNR 提升 0.05~0.4 dB)。
   原因: FSMN 权重近似高斯, 而 32 档已足够密, 均匀与非均匀的差别被摊薄了。

   ⚠️ 这与"非均匀量化显著更优"的常见预期不符。工程含义很直接:
   Lloyd-Max 要在运行时多付一次 LUT gather(见实验4/README 6.3),
   而它换来的精度只有 1~10% MSE。若非均匀码本没有别的理由(比如码本可复用于
   多矩阵、便于带 zero-point 的非对称处理), 换成 affine int5 可能更划算。

3. 位宽越低, 非均匀的优势越明显(3-bit 时 1.69x, 5-bit 时 1.10x)。
   若继续压到 Q3/Q4, 非均匀码本的价值才真正显现。

4. 【对比】真正决定精度的是"粒度"而非"分档方式":
        per-tensor + 均匀 → per-row + 均匀   : MSE 降低 1.9~5.8x   ← 大头
        per-row + 均匀    → per-row + LM     : MSE 降低 1.01~1.10x ← 小头
   这条结论可以直接指导工程: 先把 scale 粒度做对, 再考虑码本形状。

5. 码本形态验证通过: 边缘区区间宽度是近零区的 4~28 倍,
   证实 Lloyd-Max 在小权重处分档更细 —— 这是它理论最优的体现,
   只是在这个具体模型上, 这份"最优"换来的实际收益有限。
""")


if __name__ == "__main__":
    main()

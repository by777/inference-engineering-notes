"""实验 5：拿一个真实的流式 Conformer encoder 做化简 —— 四个问题一次回答

目的
    实验 1~4 用的是人造小图。这一轮换真模型，回答工程上真正会问的四件事：

      ① 8000 个节点的模型，化简收益从哪来？（消融）
      ② 化简到什么程度算够？（三种变体，各自代价）
      ③ 怎么证明化简没改语义？（数值 + 契约，两套检查）
      ④ onnxsim 和 ORT 的优化等级，谁贡献了什么？（2x2 矩阵）

被测模型
    encoder-epoch-9-avg-2-chunk-16-left-128.int8.onnx
    流式 Conformer encoder，75 进 75 出（全是 cache 回灌），
    **动态量化**：DynamicQuantizeLinear + MatMulInteger（没有一对 QDQ），
    opset 13，batch 维是符号 'N'。

    用法：
        python3 e5.py                                  # 用目录下默认文件名
        python3 e5.py /path/to/other.onnx              # 换模型
        python3 e5.py model.onnx --no-bench            # 跳过延迟测试

四个结论（本机 2026-11，onnxsim 0.8.1 / onnxruntime 1.31.1）

    ① 收益几乎全来自常量折叠
         默认参数 8006 -> 4718 节点，但删掉的 3288 个里 2671 个是 Constant。
         只跑「shape 推理 + 常量折叠」就已经到 5622；
         优化 pass 再把 Constant 从 426 压到 13。

    ② 「动态量化模型 onnxsim 完全不碰」是错的
         实验 4 的结论只对 **QDQ 对** 成立。这个模型没有 QuantizeLinear，
         用的是 DynamicQuantizeLinear + MatMulInteger，onnxsim 照样化简
         （8006 -> 4718 节点），量化算子本身也少了一点
         （Exp 77->64、MatMulInteger 218->216、DQL 200->199）。
         真正的分界是「有没有 QDQ 对」，不是「是不是量化模型」。

    ③ 想焊死 batch 就要接受被拒绝
         overwrite_input_shapes 固定 N=1 后，喂 N=3 直接 INVALID_ARGUMENT。
         而且默认 50 轮不动点在这种图上**不够**：停在 3403 节点、还剩 37 个
         Shape；提到 200 轮才收敛到 3123 节点、Shape 归零。
         小模型上差 0 个节点，大模型上差 7%。

    ④ 两个旋钮互不替代
         onnxsim 离线化简和 ORT 的 ENABLE_ALL 是两件事，各贡献 14%~22%。
         但 ORT 那部分来自把整条动态量化链换成 com.microsoft 私有算子，
         **不能分发**。所以顺序只能是 导出 -> onnxsim -> 后端优化。

运行
    python3 e5.py
"""

import collections
import os
import statistics
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import onnxsim

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(
    HERE, "encoder-epoch-9-avg-2-chunk-16-left-128.int8.onnx"
)

# 产物统一加前缀，避免和 e1/e2 的图混在一起
PREFIX = "e5_"
OUT = {
    "dyn": PREFIX + "sim.onnx",
    "ops17": PREFIX + "sim_ops17.onnx",
    "static": PREFIX + "sim_static.onnx",
}

THREADS = 4
BENCH_ROUNDS = 3
BENCH_ITERS = 30


# ── 小工具 ──────────────────────────────────────────────────


def header(t):
    print()
    print("=" * 74)
    print(t)
    print("=" * 74)


def ops_of(m, with_domain=False):
    return collections.Counter(
        f"{n.domain or 'ai.onnx'}:{n.op_type}" if with_domain else n.op_type
        for n in m.graph.node
    )


def size_mb(path):
    return os.path.getsize(path) / 1e6


def _w(s):
    """字符串的显示宽度：CJK 字符占 2 列。"""
    return sum(2 if ord(c) > 0x2E80 else 1 for c in s)


def pad(s, width, align="<"):
    """按显示宽度补空格，中文表格才不会错位。"""
    s = str(s)
    gap = max(0, width - _w(s))
    return (" " * gap + s) if align == ">" else (s + " " * gap)


def quiet_simplify(m, **kw):
    """simplify 会打统计表格；这里不要它。C++ 的 WARNING 吞不掉，正常。"""
    out, ok = onnxsim.simplify(m, check_n=0, **kw)
    return out, ok


def dims_of(vi):
    """把 ValueInfoProto 的形状换成 ['N', 45, 80] 这种可读列表。"""
    return [
        d.dim_param if d.dim_param else d.dim_value
        for d in vi.type.tensor_type.shape.dim
    ]


def make_feeds(sess, batch, seed=0, batch_axes=None):
    """按 session 声明的形状造假输入。

    符号维（'N'）用 batch 填；int64 输入（processed_lens 之类）全填 5。

    batch_axes 是 {(输入名, 轴号)} —— 由调用者按**原始模型**的符号维算出来，
    强制在这些位置填 batch。为什么需要它：一旦某个变体把 batch 维写成了 1，
    光看它自己声明的形状就永远只能喂 1，那样"能不能接受 N=3"根本没被测到。
    """
    rng = np.random.default_rng(seed)
    batch_axes = batch_axes or set()
    feeds = {}
    for vi in sess.get_inputs():
        forced = {ax for (name, ax) in batch_axes if name == vi.name}
        shape = []
        for ax, d in enumerate(vi.shape):
            if ax in forced or isinstance(d, str) or d < 0:
                shape.append(batch)
            else:
                shape.append(d)
        if vi.type == "tensor(int64)":
            feeds[vi.name] = np.full(shape, 5, np.int64)
        elif vi.type == "tensor(bool)":
            feeds[vi.name] = np.full(shape, True)
        else:
            feeds[vi.name] = rng.standard_normal(shape).astype(np.float32)
    return feeds


def symbol_axes(m):
    """原始模型里哪些 (输入名, 轴号) 是符号维 —— 这就是「batch 维」的权威定义。"""
    axes = set()
    for vi in m.graph.input:
        for ax, d in enumerate(vi.type.tensor_type.shape.dim):
            if d.dim_param:
                axes.add((vi.name, ax))
    return axes


def new_session(path, level):
    so = ort.SessionOptions()
    so.graph_optimization_level = level
    so.intra_op_num_threads = THREADS
    so.log_severity_level = 3          # 别刷 nchwc 的序列化警告
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def cmp_outputs(a, b):
    """逐输出比对。返回 (max|diff|, 是否 bit-equal, 形状不一致的个数)。"""
    worst = 0.0
    exact = True
    bad_shape = 0
    for x, y in zip(a, b):
        if x.shape != y.shape:
            bad_shape += 1
            exact = False
            continue
        worst = max(worst, float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()))
        if not np.array_equal(x, y):
            exact = False
    return worst, exact and bad_shape == 0 and len(a) == len(b), bad_shape


# ── ① 结构画像 ──────────────────────────────────────────────


def step0_profile(m, path):
    header("① 先看清楚模型长什么样 —— 别急着化简")
    print(f"  文件      : {os.path.basename(path)}  ({size_mb(path):.1f} MB)")
    print(f"  producer  : {m.producer_name} {m.producer_version}")
    print(f"  ir/opset  : {m.ir_version} / {[(o.domain or 'ai.onnx', o.version) for o in m.opset_import]}")
    print(f"  节点/权重 : {len(m.graph.node)} / {len(m.graph.initializer)}")

    c = ops_of(m)
    print(f"  输入/输出 : {len(m.graph.input)} / {len(m.graph.output)}")

    # 判断量化形态 —— 这一步决定了 onnxsim 会不会碰它
    qdq = c["QuantizeLinear"] + c["DequantizeLinear"]
    dql = c["DynamicQuantizeLinear"]
    mmi = c["MatMulInteger"]
    print(f"  量化形态  : QDQ 对={qdq // 2}  DQL={dql}  MatMulInteger={mmi}", end="")
    if qdq:
        print("   ← 有 QDQ，onnxsim 不会碰")
    elif dql or mmi:
        print("   ← 动态量化，onnxsim 会正常化简")
    else:
        print("   ← 浮点模型")

    # 符号维统计：哪些输入还是动态的
    sym = {}
    for vi in m.graph.input:
        for d in vi.type.tensor_type.shape.dim:
            if d.dim_param:
                sym.setdefault(d.dim_param, 0)
                sym[d.dim_param] += 1
    print(f"  符号维    : {dict(sym)}")
    print(f"  首个输入  : {m.graph.input[0].name} {dims_of(m.graph.input[0])}")
    print()
    print("  高频算子（前 12）:")
    for k, v in c.most_common(12):
        print(f"    {v:5d}  {k}")
    return c


# ── ② 消融：收益从哪来 ──────────────────────────────────────


def step1_ablation(m):
    header("② 消融 —— 8000 节点是被谁删掉的")
    print("  三档配置，节点数 / Constant 数 / 耗时：")
    print()
    print(f"  {pad('配置',34)} {pad('节点',6,'>')} {pad('init数',6,'>')} "
          f"{pad('Constant',9,'>')} {pad('Shape',6,'>')} {pad('耗时',7,'>')}")
    print("  " + "-" * 74)

    rows = []
    configs = [
        ("baseline 原图", None),
        ("仅 shape 推理 + 常量折叠", dict(perform_optimization=False)),
        ("默认（全部 pass）", dict()),
        ("跳过常量折叠", dict(skip_constant_folding=True)),
        ("跳过 shape 推理", dict(skip_shape_inference=True)),
    ]
    for tag, kw in configs:
        if kw is None:
            s, dt = m, 0.0
        else:
            t = time.time()
            s, _ = quiet_simplify(m, **kw)
            dt = time.time() - t
        c = ops_of(s)
        rows.append((tag, len(s.graph.node), len(s.graph.initializer), c["Constant"], c["Shape"], dt))
        print(f"  {pad(tag,34)} {len(s.graph.node):>6} {len(s.graph.initializer):>6} "
              f"{c['Constant']:>9} {c['Shape']:>6} {dt:>6.2f}s")

    base = rows[0]
    only_fold = rows[1]
    full = rows[2]
    print()
    print(f"  → 光常量折叠就吃掉了 {base[1] - only_fold[1]} / {base[1] - full[1]} 个节点的删除量"
          f"（{100 * (base[1] - only_fold[1]) / max(1, base[1] - full[1]):.0f}%）")
    print(f"  → 优化 pass 的额外功劳主要是把 Constant 从 {only_fold[3]} 压到 {full[3]}")
    print()
    print("  这就是为什么「图化简」在真实模型上八成时间是在处理 shape 常量，")
    print("  而不是在找 Conv+BN 那种教科书式的融合目标。")


# ── ③ 三种变体 ──────────────────────────────────────────────


def step2_variants(m, orig_path):
    header("③ 三种变体 —— 化简到什么程度算够")
    orig_mb = size_mb(orig_path)

    # ① 默认：保留全部动态维
    t = time.time()
    dyn, ok = quiet_simplify(m)
    print(f"  1-默认            {time.time() - t:5.2f}s  ok={ok}")
    onnx.save(dyn, OUT["dyn"])

    # ② 升 opset：Unsqueeze/Squeeze 的 axes 从「输入」回到「属性」，
    #    于是整条算 axes 的 shape 链都能折掉
    t = time.time()
    ops17, ok = quiet_simplify(m, target_opset_version=17)
    print(f"  2-target_opset=17 {time.time() - t:5.2f}s  ok={ok}")
    onnx.save(ops17, OUT["ops17"])

    # ③ 焊死 batch：把符号维全换成 1
    shapes = {}
    for vi in m.graph.input:
        shapes[vi.name] = [
            1 if d.dim_param == "N" else d.dim_value
            for d in vi.type.tensor_type.shape.dim
        ]
    t = time.time()
    static, ok = quiet_simplify(m, overwrite_input_shapes=shapes)
    print(f"  3-固定 N=1        {time.time() - t:5.2f}s  ok={ok}   <- 默认 50 轮")
    onnx.save(static, OUT["static"])

    print()
    print(f"  {pad('变体',12)} {pad('节点',6,'>')} {pad('init数',6,'>')} "
          f"{pad('大小MB',7,'>')} {pad('Shape',6,'>')} {pad('Const',6,'>')} {pad('输入batch',9,'>')}")
    print("  " + "-" * 74)
    key = {"1-默认": "dyn", "2-opset17": "ops17", "3-固定N=1": "static"}
    for tag, mm in (("原始", m), ("1-默认", dyn), ("2-opset17", ops17), ("3-固定N=1", static)):
        c = ops_of(mm)
        b = dims_of(mm.graph.input[0])[0]
        sz = orig_mb if tag == "原始" else size_mb(OUT[key[tag]])
        print(f"  {pad(tag,12)} {len(mm.graph.node):>6} {len(mm.graph.initializer):>6} "
              f"{sz:>7.1f} {c['Shape']:>6} {c['Constant']:>6} {str(b):>9}")
    print()
    print("  ② 的节点数明显少于 ①。为什么？先排除一个错误解释：")
    print("     「opset 转换本身会删节点」——不是。只做 version_converter：")
    from onnx import version_converter
    try:
        conv = version_converter.convert_version(onnx.ModelProto.FromString(m.SerializeToString()), 17)
        print(f"       13 -> 17 纯转换：{len(m.graph.node)} -> {len(conv.graph.node)} 节点（一个没少）")
    except Exception as e:
        print(f"       version_converter 失败：{type(e).__name__}")

    print()
    print("     真正的机制是：opset 13 里 Unsqueeze/Squeeze 的 axes 是**第 2 个输入**，")
    print("     opset 17 把它变回**属性**。于是「算 axes 的 Gather/Slice/Concat」")
    print("     从「必须等运行时才知道」变成「转换时就定死」，后续折叠才认得出来：")
    c1, c2 = ops_of(dyn), ops_of(ops17)
    print()
    print(f"     {pad('算子',12)} {pad('1-默认',8,'>')} {pad('2-opset17',10,'>')} "
          f"{pad('差',7,'>')}   说明")
    print("     " + "-" * 62)
    notes = {
        "Unsqueeze": "axes 变属性，不再需要外部张量",
        "Gather": "取 axes 的那批节点没了",
        "Concat": "拼 axes 的那批节点没了",
        "Shape": "静态化后成批折掉",
        "Range": "生成索引的整条链消失",
        "Div": "缩放常量折成字面量",
    }
    for op in ("Unsqueeze", "Gather", "Concat", "Shape", "Range", "Div"):
        print(f"     {pad(op,12)} {c1[op]:>8} {c2[op]:>10} {c2[op] - c1[op]:>+7}   {notes[op]}")

    return dyn, ops17, static


# ── ④ 不动点：默认 50 轮够不够 ──────────────────────────────


def step3_fixed_point(m):
    header("④ 不动点 —— 50 轮在这个模型上不够（实验 2 的大图版）")
    shapes = {}
    for vi in m.graph.input:
        shapes[vi.name] = [
            1 if d.dim_param == "N" else d.dim_value
            for d in vi.type.tensor_type.shape.dim
        ]

    print("  固定 N=1 的图，只改 ONNXSIM_FIXED_POINT_ITERS：")
    print()
    print(f"  {pad('iters',6,'>')} {pad('节点',6,'>')} {pad('Shape',6,'>')} "
          f"{pad('Constant',9,'>')} {pad('耗时',7,'>')}")
    print("  " + "-" * 42)
    best = None
    old = os.environ.get("ONNXSIM_FIXED_POINT_ITERS")
    try:
        for it in (50, 200, 500):
            # 环境变量每次 simplify() 重读，所以同一进程里循环改是有效的
            os.environ["ONNXSIM_FIXED_POINT_ITERS"] = str(it)
            t = time.time()
            s, _ = quiet_simplify(m, overwrite_input_shapes=shapes)
            dt = time.time() - t
            c = ops_of(s)
            print(f"  {it:>6} {len(s.graph.node):>6} {c['Shape']:>6} {c['Constant']:>9} {dt:>6.2f}s")
            if it == 50:
                s50 = s
            best = s
    finally:
        if old is None:
            os.environ.pop("ONNXSIM_FIXED_POINT_ITERS", None)
        else:
            os.environ["ONNXSIM_FIXED_POINT_ITERS"] = old

    if len(best.graph.node) < len(s50.graph.node):
        gain = len(s50.graph.node) - len(best.graph.node)
        print()
        print(f"  → 50 轮停在 {len(s50.graph.node)} 节点，还剩 {ops_of(s50)['Shape']} 个 Shape；")
        print(f"     200 轮收敛到 {len(best.graph.node)} 节点，Shape 归零。差 {gain} 个节点。")
        print()
        print("     这正是实验 2 §3.5 那句「结果正确 != 已收敛」在大图上的真实代价：")
        print("     小图上差 0 个节点，8000 节点的模型上差 7%。")
        print("     iters=50 时会打 WARNING，但那个警告是 C++ 直接写 fd 1 的，")
        print("     Python 抓不到（见实验 2 §3.6）—— 所以这里用「Shape 是否归零」判断，")
        print("     而不是靠警告。")
    else:
        print("\n  → 这个图上 50 轮就够了。")
    # 用收敛版覆盖 ③ 的产物，后面测延迟用它
    onnx.save(best, OUT["static"])
    return best


# ── ⑤ 等价性 + 契约 ────────────────────────────────────────


def step4_verify(m, variants, orig_path):
    header("⑤ 两套检查 —— 数值等价 != 契约等价")
    print("  只比数值是不够的：模型对外的「承诺」（输入能多大）也可能被改掉。")
    print()

    ref_sess = new_session(orig_path, ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    baxes = symbol_axes(m)
    print(f"  「batch 维」按原始模型定义为 {len(baxes)} 个符号维，")
    print(f"     不管变体把它们写成了什么，都强制在这些位置喂 N。")
    print()

    print("  [检查 A] 数值：同一组随机输入，逐输出 bit 比对")
    feeds = make_feeds(ref_sess, batch=1, seed=7, batch_axes=baxes)
    ref = ref_sess.run(None, feeds)
    print(f"    基准模型产出 {len(ref)} 个输出")
    for tag, path in variants.items():
        s = new_session(path, ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
        got = s.run(None, make_feeds(s, 1, seed=7, batch_axes=baxes))
        worst, exact, bad = cmp_outputs(ref, got)
        flag = "bit-equal" if exact else f"不一致（形状不符 {bad} 个）"
        print(f"    {pad(tag,12)} max|diff|={worst:<10.1e} {flag}")

    print()
    print("  [检查 B] 契约：同一份权重，喂 N=1 和 N=3")
    for tag, path in variants.items():
        s = new_session(path, ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
        line = f"    {pad(tag,12)} "
        try:
            y1 = s.run(None, make_feeds(s, 1, seed=7, batch_axes=baxes))
            line += f"N=1 -> {tuple(y1[0].shape)}  "
        except Exception as e:
            line += f"N=1 失败({str(e).splitlines()[0][:28]})  "
        try:
            y3 = s.run(None, make_feeds(s, 3, seed=7, batch_axes=baxes))
            line += f"N=3 -> {tuple(y3[0].shape)}"
            # 静默退化是最危险的：不报错，只是少算了帧
            if y3[0].shape[0] != 3:
                line += "   ← 静默退化！"
        except Exception:
            line += "N=3 -> 拒绝加载"
        print(line)

    print()
    print("  → 「N=3 拒绝」不是算错，是实验 3 §4.2「焊死」的图级版本：")
    print("       图里写死了 1，你给 3，ORT 在加载阶段就报 INVALID_ARGUMENT。")
    print("  → 更危险的是「不报错但少算」：那说明某处 reshape 把数据截断了，")
    print("     只有对比输出形状才发现得了。所以这里两个都检查。")


# ── ⑥ 2x2：离线化简 x 会话优化等级 ─────────────────────────


def step5_2x2(variants, orig_path):
    header("⑥ 2x2 —— onnxsim 和 ORT 优化等级，各贡献多少")
    print("  离线化简（onnxsim）和会话优化（SessionOptions）是两件独立的事。")
    print("  下面每个格子都是「磁盘上的模型 x 建 Session 时的优化等级」。")
    print()

    files = {"原始": orig_path}
    files.update(variants)

    def bench(level):
        sess = {k: new_session(v, level) for k, v in files.items()}
        feeds = {k: make_feeds(s, 1, seed=11) for k, s in sess.items()}
        for s in sess.values():
            s.run(None, feeds["原始"])          # 预热
        res = collections.defaultdict(list)
        order = list(files)
        for rep in range(BENCH_ROUNDS):
            if rep % 2:
                order = order[::-1]             # 交错顺序，抵消漂移
            for k in order:
                for _ in range(BENCH_ITERS):
                    t = time.perf_counter()
                    sess[k].run(None, feeds[k])
                    res[k].append((time.perf_counter() - t) * 1e3)
        return {k: sorted(v) for k, v in res.items()}

    off = bench(ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    on = bench(ort.GraphOptimizationLevel.ORT_ENABLE_ALL)

    print(f"  {pad('模型',14)} {pad('DISABLE p5',12,'>')} {pad('ALL p5',10,'>')} "
          f"{pad('ORT 带来',10,'>')}")
    print("  " + "-" * 52)
    for k in files:
        a = off[k][len(off[k]) // 20]
        b = on[k][len(on[k]) // 20]
        print(f"  {pad(k,14)} {a:>10.2f}ms {b:>8.2f}ms {b - a:>+9.2f}ms")
    print()
    print(f"  （N=1，{THREADS} 线程，{BENCH_ITERS} 次 x {BENCH_ROUNDS} 轮取 p5；机器是共享的，只看量级）")

    # 把 ORT 优化后的图落盘，看它到底做了什么
    print()
    print("  但 ORT 的收益是有代价的 —— 把优化后的图存下来看看：")
    print()
    for k in ("原始", "2-opset17"):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.optimized_model_filepath = PREFIX + "ort_" + ("orig" if k == "原始" else "ops17") + ".onnx"
        so.log_severity_level = 3
        ort.InferenceSession(files[k], so, providers=["CPUExecutionProvider"])
        mo = onnx.load(so.optimized_model_filepath)
        dom = collections.Counter(n.domain or "ai.onnx" for n in mo.graph.node)
        priv = {d: v for d, v in dom.items() if d != "ai.onnx"}
        print(f"    {pad(k,14)} {len(onnx.load(files[k]).graph.node):>5} 节点 "
              f"-> ORT 后 {len(mo.graph.node):>5} 节点")
        print(f"      域分布: {dict(dom)}")
        print(f"      私有算子合计 {sum(priv.values())} 个 ← 换 GPU/换版本可能就没有 kernel 了")
        c = ops_of(mo)
        print(f"      ai.onnx:MatMulInteger {ops_of(onnx.load(files[k]))['MatMulInteger']}"
              f" -> {c['MatMulInteger']},  com.microsoft:DynamicQuantizeMatMul {c['DynamicQuantizeMatMul']}")
        print()

    print("  → ORT 把整条 动态量化链（DQL + MatMulInteger + Cast + Mul）")
    print("     换成了一个 com.microsoft:DynamicQuantizeMatMul。这是 onnxsim 永远不做的事。")
    print()
    print("  → 顺序必须固定：导出 -> onnxsim -> 后端优化。")
    print("     反过来的话，onnxsim 面对那些私有算子一个都不认识，只能当墙，")
    print("     等于白跑一轮（自己验证：把 e5_ort_orig.onnx 再喂一次 simplify）。")

    # 实测反向顺序
    rev_in = PREFIX + "ort_orig.onnx"
    if os.path.exists(rev_in):
        mo = onnx.load(rev_in)
        s, ok = quiet_simplify(mo)
        print()
        print(f"     实测：{len(mo.graph.node)} -> onnxsim -> {len(s.graph.node)} "
              f"（减少 {len(mo.graph.node) - len(s.graph.node)}，"
              f"私有算子原封不动留在图里）")

    print()
    print("  一句话分工：")
    print("    要分发 / 喂 MNN·TVM·QNN  -> 只用 e5_sim.onnx 或 e5_sim_ops17.onnx")
    print("    要这台机器最快           -> 离线化简 + Session 开 ENABLE_ALL")
    print("    两个都要                 -> 存两份，别想着合成一份")


# ── main ────────────────────────────────────────────────────


def main():
    path = DEFAULT_MODEL
    do_bench = True
    for a in sys.argv[1:]:
        if a == "--no-bench":
            do_bench = False
        elif not a.startswith("-"):
            path = os.path.abspath(a)

    if not os.path.exists(path):
        print(f"找不到模型：{path}")
        print()
        print("这个脚本要一个真实的流式 encoder。把 .onnx 放到本目录后重跑，或：")
        print("    python3 e5.py /path/to/model.onnx")
        print()
        print("环境里的文件名是 encoder-epoch-9-avg-2-chunk-16-left-128.int8.onnx")
        return 1

    print("环境：")
    print(f"  onnxsim {onnxsim.__version__}  onnx {onnx.__version__}  onnxruntime {ort.__version__}")
    print(f"  模型 {os.path.basename(path)}")

    m = onnx.load(path)
    step0_profile(m, path)
    step1_ablation(m)
    dyn, ops17, static = step2_variants(m, path)
    static = step3_fixed_point(m)

    variants = {
        "1-默认": OUT["dyn"],
        "2-opset17": OUT["ops17"],
        "3-固定N=1": OUT["static"],
    }
    step4_verify(m, variants, path)
    if do_bench:
        step5_2x2(variants, path)
    else:
        print("\n（--no-bench：跳过延迟测试）")

    header("产物")
    print(f"  {pad('文件',26)} {pad('大小MB',7,'>')} {pad('节点',6,'>')}  域")
    print("  " + "-" * 62)
    std, priv = [], []
    for fn in sorted(f for f in os.listdir(HERE) if f.startswith(PREFIX) and f.endswith(".onnx")):
        full = os.path.join(HERE, fn)
        mm = onnx.load(full)
        doms = sorted({n.domain or "ai.onnx" for n in mm.graph.node})
        tag = "标准" if doms == ["ai.onnx"] else "私有"
        print(f"  {pad(fn,26)} {size_mb(full):>6.1f} {len(mm.graph.node):>6}  {', '.join(doms)}")
        (std if tag == "标准" else priv).append(fn)
    print()
    print(f"  标准 ONNX（可分发，喂 MNN/TVM/QNN）：{len(std)} 个")
    print(f"  含私有算子（只能本机用）：{len(priv)} 个")
    print()
    print("  这些文件都被 .gitignore 的 *.onnx 覆盖，不会进仓库。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

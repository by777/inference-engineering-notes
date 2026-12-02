# analyze_profile.py
# Lesson 11: 分析 ORT profiling 输出的 json，打印热点算子耗时 Top N
# 用法: python3 analyze_profile.py <profile_file.json> [--all]
#   默认丢掉第 1 次推理（冷启动），只统计预热后的稳定值；--all 则全部计入
#
# 注意: 每个节点在每次推理里各出现一条事件，所以必须"先按节点分别去掉预热，
#       再按 op_name 求和"。直接按 op_name 把全部事件混在一起平均，会把
#       FusedGemm 的两个节点（Gemm1/Gemm2）算成半个。

import json
import sys
from collections import defaultdict


def load_events(path):
    with open(path) as f:
        data = json.load(f)
    # ORT profiling 输出格式（不同版本不同）:
    #   旧版: {"traceEvents": [...]}   (dict)
    #   新版 1.27+: 顶层直接是事件数组 (list)
    if isinstance(data, list):
        return data
    return data.get("traceEvents", [])


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    keep_warmup = "--all" in sys.argv
    if not args:
        print("Usage: python3 analyze_profile.py <profile_file.json> [--all]")
        sys.exit(1)

    events = load_events(args[0])
    print(f"total events: {len(events)}")

    # 按节点名分组: {"fused Gemm1_kernel_time": [dur_run1, dur_run2, ...]}
    per_node = defaultdict(list)
    for e in events:
        if e.get("cat") == "Node" and e.get("name", "").endswith("_kernel_time"):
            per_node[e["name"]].append((e.get("dur", 0), e.get("args", {})))

    if not per_node:
        print("没有 Node 事件，确认模型真的跑过推理、以及 EnableProfiling 生效")
        return

    runs = max(len(v) for v in per_node.values())
    skip = 0 if keep_warmup else 1
    label = "全部" if skip == 0 else "预热后"
    print(f"推理次数: {runs}  (每个节点 {runs} 条事件)")

    # 先按节点去掉预热，再按 op_name 合并（Gemm1/Gemm2 都会被融合成 FusedGemm）
    per_op = defaultdict(float)
    for name, recs in per_node.items():
        kept = [d for d, _ in recs[skip:]]
        if not kept:
            continue
        # 事件名带节点名前缀，只有 args.op_name 才是算子类型
        op = recs[0][1].get("op_name") or name.replace("_kernel_time", "")
        per_op[op] += sum(kept) / len(kept)

    per_run_total = sum(per_op.values())

    print(f"\n===== Top 10 热点算子 ({label}, 每次推理均值) =====")
    print(f"  {'op_name':<30} {'耗时':>10}  占比")
    for op, mean in sorted(per_op.items(), key=lambda x: -x[1])[:10]:
        share = mean / per_run_total * 100 if per_run_total else 0
        print(f"  {op:<30} {mean:>8.1f} us  {share:>5.1f}%")

    print(f"\n算子总耗时 / 次推理: {per_run_total:.1f} us")

    # model_run 覆盖整次推理（含算子之间调度、搬运），差额是框架开销
    model_run = [e["dur"] for e in events if e.get("name") == "model_run"]
    if len(model_run) > skip:
        kept = model_run[skip:]
        e2e = sum(kept) / len(kept)
        print(f"model_run 总耗时     : {e2e:.1f} us  (框架开销 {e2e - per_run_total:.1f} us)")
        print("注: 开启 profiling 后每次 Run 会慢近一倍，绝对值请用 ./main bench 测")


if __name__ == "__main__":
    main()

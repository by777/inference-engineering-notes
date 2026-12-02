#!/bin/bash
# run_bench.sh —— Lesson 11 测试命令备忘（等价于 make bench / make profile）
# 用法: ./run_bench.sh [次数] [线程数]

set -e
ITERS="${1:-2000}"   # 第1个参数: 测试次数, 默认 2000
THREADS="${2:-4}"    # 第2个参数: intra线程数, 默认 4

# 0. 准备
python3 gen_model.py      # 生成模型 (已存在会覆盖)
make main                 # 编译

# 1. bench 测速
echo "====== bench: $ITERS 次, intra_threads=$THREADS ======"
./main bench "$ITERS" "$THREADS"

# 2. profile 导出热点 (跑 20 次, 固定 4 线程)
echo "====== profile: 导出热点 ======"
# 注意: 不要 rm profile.json_*.json —— 仓库里有两份示例文件是跟踪的。
# 取最新的那份（就是刚生成的）即可。
./main profile 20
PROFILE_FILE=$(ls -t profile.json_*.json | head -1)
python3 analyze_profile.py "$PROFILE_FILE"

# 3. profiler 自身开销
echo "====== overhead: profiler 开销 ======"
./main overhead "$ITERS" "$THREADS"

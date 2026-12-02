# Makefile
# Lesson 11: 性能分析与调优
#
# 目标：
#   make            编译 main
#   make model      生成 mlp3.onnx（模型不进仓库，*.onnx 被 gitignore）
#   make bench      线程数扫描：同一个模型换 intra-op 线程数测速
#   make profile    跑 20 次导出 json，并打印热点算子
#   make overhead   量化 profiler 自身开销（开/关 profiling 对比）
#   make run        = model + 默认 bench

CC := gcc
ORT_HOME := $(realpath ../ort-bin)
CFLAGS  := -std=c17 -D_POSIX_C_SOURCE=199309L -I$(ORT_HOME)/include
LD_FLAGS := -L$(ORT_HOME)/lib -lonnxruntime -Wl,-rpath,$(ORT_HOME)/lib

.PHONY: all model run bench profile overhead analyze clean

all: main

model:
	python3 gen_model.py

main: main.c
	$(CC) $(CFLAGS) -o $@ $< $(LD_FLAGS)

run: model main
	./main bench 2000 4

bench: model main
	@for t in 1 2 4 8 16 32; do \
		printf "intra=%-3s " $$t; \
		./main bench 2000 $$t | grep Average; \
	done

profile: model main
	./main profile 20
	@python3 analyze_profile.py $$(ls -t profile.json_*.json | head -1)

overhead: model main
	./main overhead 2000 4

analyze:
	@python3 analyze_profile.py $$(ls -t profile.json_*.json | head -1)

# 注意: profile.json_2026-08-03_*.json 两份是仓库里的示例（已跟踪），别删
clean:
	rm -f main mlp3.onnx
	@ls profile.json_*.json 2>/dev/null | grep -v 2026-08-03 | xargs -r rm -f
	@echo "保留示例 profile（profile.json_2026-08-03_*.json）"

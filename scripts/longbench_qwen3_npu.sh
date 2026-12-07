#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=.:evaluation/LongBench /data/envs/adamas/bin/python -u evaluation/LongBench/longbench_npu_engine.py \
    --model Qwen3-8B \
    --tasks qasper narrativeqa hotpotqa multifieldqa_en triviaqa gov_report \
    --budgets 256 512 1024 2048 4096 "$@"
cd evaluation/LongBench
/data/envs/adamas/bin/python -u eval.py --model Qwen3-8B

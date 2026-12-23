#!/usr/bin/env bash
# Next round (2026-12-23):
#   1. IXI with bending 1.0, between 0.5 (NMI 1.130, 6.5% folding) and 5.0 (NMI 1.094, 0%)
#   2. per-stage diagnosis of AbdomenCTCT, where DLIR ends below the unregistered Dice
#   bash scripts/run_next_server.sh      (background; logs in results/)
cd "$(dirname "$0")/.."
mkdir -p results
RUN_NAME=bend1 TRAIN_ARGS="--bending 1.0" RUECKERT_SHARDS=0 GPUS="1" GPU_MEM_GB=7 DATASETS="ixi" \
    nohup bash scripts/run_benchmark_server.sh > results/server_runner_bend1.log 2>&1 &
echo "IXI bending 1.0 started (pid $!): tail -f results/server_runner_bend1.log"
CUDA_VISIBLE_DEVICES=0 nohup .venv/bin/python scripts/diagnose_dlir.py abdomenctct long 4 \
    > results/diagnose_abdomen.log 2>&1 &
echo "Abdomen diagnosis started (pid $!): cat results/diagnose_abdomen.log"

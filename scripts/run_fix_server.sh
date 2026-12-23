#!/usr/bin/env bash
# Retrain the two DLIR models that needed a fix, on GPU 1, then re-evaluate them:
#   - lungct: no affine stage, deformable stages start from the NLST model
#   - ixi:    bending weight 0.5 (the 0.05 run folded 8% of voxels)
#   bash scripts/run_fix_server.sh          (runs in the background; log below)
cd "$(dirname "$0")/.."
mkdir -p results
RUN_NAME=fix RUECKERT_SHARDS=0 GPUS="${GPUS:-1 1}" GPU_MEM_GB=7 DATASETS="lungct ixi" \
    nohup bash scripts/run_benchmark_server.sh > results/server_runner_fix.log 2>&1 &
echo "Started (pid $!). Follow: tail -f results/server_runner_fix.log"

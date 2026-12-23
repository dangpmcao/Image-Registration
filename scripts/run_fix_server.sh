#!/usr/bin/env bash
# Retrain the two DLIR models that needed a fix, on GPU 1, then re-evaluate them:
#   - lungct: lung-only inputs (chest-ct-lung), no affine stage, init from NLST
#   - ixi:    bending weight 5.0 (0.05 folded 8% of voxels, 0.5 still 6.5%)
#   bash scripts/run_fix_server.sh [run name, default fix2]
cd "$(dirname "$0")/.."
mkdir -p results
run=${1:-fix2}
RUN_NAME=$run RUECKERT_SHARDS=0 GPUS="${GPUS:-1 1}" GPU_MEM_GB=7 DATASETS="lungct ixi" \
    nohup bash scripts/run_benchmark_server.sh > "results/server_runner_$run.log" 2>&1 &
echo "Started run '$run' (pid $!). Follow: tail -f results/server_runner_$run.log"

#!/usr/bin/env bash
# Whole local benchmark: Rueckert on the CPU (two shards) and DLIR on the GPU,
# while asking Windows not to sleep. Rerun at any time: finished pairs and
# trained models are skipped, interrupted training resumes from last.pt.
#   bash scripts/run_benchmark_local.sh
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/benchmark/logs results/dlir_logs
echo "Started $(date '+%F %T')"

# Keep the system awake while this script runs (released when the process exits).
python -c "
import ctypes, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
while True: time.sleep(60)
" &
awake=$!

rueckert=()
for shard in 0 1; do
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -u -m experiments.benchmark \
        --method rueckert --datasets all --shard "$shard/2" \
        >> "results/benchmark/logs/rueckert_shard$shard.log" 2>&1 &
    rueckert+=($!)
done

bash scripts/train_all_local.sh >> results/dlir_logs_runner.log 2>&1
wait "${rueckert[@]}"
kill "$awake" 2>/dev/null
echo "Finished $(date '+%F %T'). Refresh the demo: python -m demo.export"

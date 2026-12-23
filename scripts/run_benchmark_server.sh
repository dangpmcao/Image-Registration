#!/usr/bin/env bash
# Whole benchmark on a Linux server: DLIR train + evaluate on two GPUs, Rueckert on CPU.
#
#   nohup bash scripts/run_benchmark_server.sh > results/server_runner.log 2>&1 &
#
# Settings (environment variables, defaults in brackets):
#   GPUS="0 1"           one worker per entry, each takes the next dataset;
#                        repeat an id to run several jobs on one GPU ("0 0 1 1")
#   DATASETS="..."       datasets to run (default: all 11, longest first)
#   RUN_NAME=bench       DLIR run folder results/<ds>/dlir/<RUN_NAME>; a name other
#                        than "bench" re-evaluates and overwrites the DLIR results
#   GPU_MEM_GB=5         PyTorch memory cap per GPU (the largest run needed ~3 GB)
#   RUECKERT_SHARDS=4    parallel CPU processes for Rueckert (0 = skip Rueckert)
#   RUECKERT_THREADS=4   threads per Rueckert process
#   PYTHON=.venv/bin/python
#   TRAIN_ARGS="..."     extra train.py options, e.g. "--bending 1.0"
#
# Rerun at any time: trained models (results/<ds>/dlir/bench/DONE) and finished
# pairs (results/benchmark/<ds>/<method>/*.json) are skipped; interrupted training
# resumes from last.pt. Logs: results/dlir_logs/<ds>.log, results/benchmark/logs/.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

GPUS=${GPUS:-"0 1"}
export GPU_MEM_GB=${GPU_MEM_GB:-5}
RUECKERT_SHARDS=${RUECKERT_SHARDS:-4}
RUECKERT_THREADS=${RUECKERT_THREADS:-4}
PYTHON=${PYTHON:-.venv/bin/python}
[[ -x "$PYTHON" ]] || PYTHON=python3

# Longest first so the GPUs finish at about the same time.
read -r -a DATASETS <<< "${DATASETS:-nlst2023 oasis_3d lungct abdomenctct sunnybrook ixi acdc oasis_2d sunnybrook_2d tcia_breast_nact mnist}"
RUN_NAME=${RUN_NAME:-bench}
EVAL_ARGS=()
[[ $RUN_NAME != bench ]] && EVAL_ARGS=(--overwrite)

CLAIMS="results/.dlir_claims_$RUN_NAME"
rm -rf "$CLAIMS"
mkdir -p "$CLAIMS" results/dlir_logs results/benchmark/logs
echo "Started $(date '+%F %T') run=$RUN_NAME on GPU workers [$GPUS], cap ${GPU_MEM_GB} GB each"
echo "Datasets: ${DATASETS[*]}"

"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'CUDA torch not found'; \
print('torch', torch.__version__, '|', torch.cuda.device_count(), 'GPUs visible')" || exit 1

train() {  # train <dataset> <log> [extra args]
    local dataset=$1 log=$2; shift 2
    "$PYTHON" -u scripts/gpu_cap.py train.py --architecture dlir --dataset "$dataset" \
        --preset auto --run-name "$RUN_NAME" --device cuda --cache-dir results/cache ${TRAIN_ARGS:-} "$@" >> "$log" 2>&1
}

gpu_worker() {  # gpu_worker <gpu id>
    local gpu=$1 worker=$2
    export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    for dataset in "${DATASETS[@]}"; do
        mkdir "$CLAIMS/$dataset" 2>/dev/null || continue   # another GPU took it
        local run="results/$dataset/dlir/$RUN_NAME" log="results/dlir_logs/$dataset.log"
        [[ $RUN_NAME != bench ]] && log="results/dlir_logs/${dataset}_$RUN_NAME.log"
        if [[ -f "$run/DONE" ]]; then
            echo "[gpu$gpu.$worker] $dataset: already trained"
        else
            echo "[gpu$gpu.$worker] $dataset: training ($(date '+%F %T'))"
            local ok=0
            if [[ -f "$run/last.pt" ]]; then
                if train "$dataset" "$log" --resume; then
                    ok=1
                elif tail -5 "$log" | grep -q "resume configuration"; then
                    # Checkpoint from another machine (different torch/source hashes).
                    local stale="$run.stale_$(date +%Y%m%d_%H%M%S)"
                    echo "[gpu$gpu.$worker] $dataset: cannot resume, moved old run to $stale"
                    mv "$run" "$stale"
                fi
            fi
            if [[ $ok -eq 0 && ! -f "$run/last.pt" ]]; then
                train "$dataset" "$log" && ok=1
            fi
            if [[ $ok -eq 0 ]]; then
                echo "[gpu$gpu.$worker] $dataset: training FAILED, see $log"
                continue
            fi
            touch "$run/DONE"
        fi
        local old="results/benchmark/$dataset/dlir"
        if [[ $RUN_NAME != bench && -d $old && ! -d ${old}_bench ]]; then
            cp -r "$old" "${old}_bench"   # keep the first (short) DLIR results
        fi
        echo "[gpu$gpu.$worker] $dataset: evaluating ($(date '+%F %T'))"
        "$PYTHON" -u scripts/gpu_cap.py -m experiments.benchmark --method dlir \
            --datasets "$dataset" --device cuda --run-name "$RUN_NAME" "${EVAL_ARGS[@]}" >> "$log" 2>&1 \
            || echo "[gpu$gpu.$worker] $dataset: evaluation FAILED, see $log"
        echo "[gpu$gpu.$worker] $dataset: done ($(date '+%F %T'))"
    done
    echo "[gpu$gpu.$worker] queue empty ($(date '+%F %T'))"
}

pids=()
for ((shard = 0; shard < RUECKERT_SHARDS; shard++)); do
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$RUECKERT_THREADS OPENBLAS_NUM_THREADS=1 \
        "$PYTHON" -u -m experiments.benchmark --method rueckert --datasets all \
        --device cpu --shard "$shard/$RUECKERT_SHARDS" \
        >> "results/benchmark/logs/rueckert_shard${shard}of${RUECKERT_SHARDS}.log" 2>&1 &
    pids+=($!)
done
[[ $RUECKERT_SHARDS -gt 0 ]] && echo "Rueckert: $RUECKERT_SHARDS CPU shards running"

worker=0
for gpu in $GPUS; do
    gpu_worker "$gpu" "$worker" &
    pids+=($!)
    worker=$((worker + 1))
    sleep 20   # stagger start-up so the two workers do not build caches at once
done

wait "${pids[@]}"
echo "Finished $(date '+%F %T')."
echo "Errors:"; grep -l '"error"' results/benchmark/*/*/*.json 2>/dev/null || echo "  none"
echo "Refresh the demo: $PYTHON -m demo.export"

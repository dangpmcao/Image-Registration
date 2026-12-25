#!/usr/bin/env bash
# Train and evaluate DLIR on the GPU while Rueckert runs on the CPU, for any set of datasets.
#
#   bash scripts/run_benchmark.sh                        (all 11 datasets)
#   DATASETS="mnist acdc" bash scripts/run_benchmark.sh
#
# Settings (environment variables, defaults in brackets):
#   DATASETS="..."       datasets to run [all 11, longest first]
#   GPUS="0"             one worker per entry; "0 1" uses two GPUs, "0 0" runs two jobs on
#                        one GPU. lungct starts from the trained nlst2023 model, so with
#                        several workers train nlst2023 first.
#   RUN_NAME=bench       DLIR run folder results/<dataset>/dlir/<RUN_NAME>; a name other than
#                        "bench" overwrites the DLIR results in results/benchmark
#   GPU_MEM_GB=          optional PyTorch memory cap per GPU, in GB
#   RUECKERT_SHARDS=2    parallel CPU processes for Rueckert (0 = skip Rueckert)
#   RUECKERT_THREADS=4   threads per Rueckert process
#   TRAIN_ARGS="..."     extra train.py options, e.g. "--bending 1.0"
#   PYTHON=...           Python interpreter [.venv, else python3 or python]
#
# Rerun at any time: trained models and finished pairs are skipped, and interrupted training
# resumes from last.pt. Logs: results/dlir_logs/ and results/benchmark/logs/.
set -uo pipefail
cd "$(dirname "$0")/.."

if [[ -z ${PYTHON:-} ]]; then
    for candidate in .venv/bin/python .venv/Scripts/python.exe python3 python; do
        "$candidate" -c "" 2>/dev/null && PYTHON=$candidate && break
    done
fi
read -r -a DATASETS <<< "${DATASETS:-nlst2023 oasis_3d lungct abdomenctct sunnybrook ixi acdc oasis_2d sunnybrook_2d tcia_breast_nact mnist}"
GPUS=${GPUS:-0}
RUN_NAME=${RUN_NAME:-bench}
RUECKERT_SHARDS=${RUECKERT_SHARDS:-2}
RUECKERT_THREADS=${RUECKERT_THREADS:-4}
RUN=("${PYTHON:?no working Python found}" -u)
[[ -n ${GPU_MEM_GB:-} ]] && export GPU_MEM_GB && RUN+=(scripts/gpu_cap.py)
EVAL_ARGS=()
[[ $RUN_NAME != bench ]] && EVAL_ARGS=(--overwrite)

CLAIMS="results/.dlir_claims_$RUN_NAME"
rm -rf "$CLAIMS"
mkdir -p "$CLAIMS" results/dlir_logs results/benchmark/logs
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'a CUDA build of PyTorch is required'" || exit 1
echo "Started $(date '+%F %T'): run=$RUN_NAME GPUs=[$GPUS] datasets: ${DATASETS[*]}"

train() {  # train <dataset> <log> [extra args]
    local dataset=$1 log=$2; shift 2
    "${RUN[@]}" train.py --architecture dlir --dataset "$dataset" --preset auto \
        --run-name "$RUN_NAME" --device cuda --cache-dir results/cache ${TRAIN_ARGS:-} "$@" >> "$log" 2>&1
}

gpu_worker() {  # gpu_worker <gpu id>
    export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    local dataset
    for dataset in "${DATASETS[@]}"; do
        mkdir "$CLAIMS/$dataset" 2>/dev/null || continue   # another worker took it
        local run="results/$dataset/dlir/$RUN_NAME" log="results/dlir_logs/${dataset}_$RUN_NAME.log"
        if [[ ! -f "$run/DONE" ]]; then
            local resume=()
            [[ -f "$run/last.pt" ]] && resume=(--resume)
            echo "[gpu$1] $dataset: training ($(date '+%F %T'))"
            if ! train "$dataset" "$log" ${resume[@]+"${resume[@]}"}; then
                echo "[gpu$1] $dataset: training FAILED, see $log"
                continue
            fi
            touch "$run/DONE"
        fi
        echo "[gpu$1] $dataset: evaluating ($(date '+%F %T'))"
        "${RUN[@]}" -m experiments.benchmark --method dlir --datasets "$dataset" --device cuda \
            --run-name "$RUN_NAME" ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"} >> "$log" 2>&1 \
            || echo "[gpu$1] $dataset: evaluation FAILED, see $log"
    done
}

pids=()
for ((shard = 0; shard < RUECKERT_SHARDS; shard++)); do
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$RUECKERT_THREADS OPENBLAS_NUM_THREADS=1 \
        "$PYTHON" -u -m experiments.benchmark --method rueckert --datasets "${DATASETS[@]}" \
        --shard "$shard/$RUECKERT_SHARDS" >> "results/benchmark/logs/rueckert_$shard.log" 2>&1 &
    pids+=($!)
done
for gpu in $GPUS; do
    gpu_worker "$gpu" &
    pids+=($!)
    sleep 5
done
wait "${pids[@]}"
echo "Finished $(date '+%F %T'). Pairs with errors:"
grep -l '"error"' results/benchmark/*/*/*.json 2>/dev/null || echo "  none"
echo "Next: python scripts/summarize.py, then python -m demo.export"

#!/usr/bin/env bash
# Train and evaluate DLIR for every dataset, one after another, on the local GPU.
#   bash scripts/train_all_local.sh [dataset ...]
# Uses .venv (CUDA torch). Rerun to continue: finished datasets are skipped and an
# interrupted run resumes from last.pt. Logs: results/dlir_logs/<dataset>.log
set -uo pipefail
cd "$(dirname "$0")/.."
python_bin=".venv/Scripts/python"
[[ -x "$python_bin" ]] || python_bin=".venv/bin/python"
datasets=("$@")
if [[ ${#datasets[@]} -eq 0 ]]; then
    # Shortest first, so the demo fills in early.
    datasets=(mnist ixi tcia_breast_nact oasis_2d sunnybrook_2d acdc oasis_3d abdomenctct
              lungct sunnybrook nlst2023)
fi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p results/dlir_logs
for dataset in "${datasets[@]}"; do
    run="results/$dataset/dlir/bench"
    log="results/dlir_logs/$dataset.log"
    if [[ -f "$run/DONE" ]]; then
        echo "[$dataset] already trained"
    else
        resume=()
        [[ -f "$run/last.pt" ]] && resume=(--resume)
        echo "[$dataset] training ($(date +%T))"
        if ! "$python_bin" -u train.py --architecture dlir --dataset "$dataset" --preset auto \
                --run-name bench --device cuda --cache-dir results/cache "${resume[@]}" >> "$log" 2>&1; then
            echo "[$dataset] training failed; see $log"
            continue
        fi
        touch "$run/DONE"
    fi
    echo "[$dataset] evaluating ($(date +%T))"
    "$python_bin" -u -m experiments.benchmark --method dlir --datasets "$dataset" \
        --device cuda --run-name bench >> "$log" 2>&1 || echo "[$dataset] evaluation failed; see $log"
done
echo "All done ($(date +%T)). Refresh the demo with: python -m demo.export"

#!/usr/bin/env bash
#SBATCH --job-name=dlir-bench
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH --array=0-10%2

# Train one DLIR model per dataset (experiments/protocol.py, --preset auto),
# then evaluate it on that dataset's evaluation split.
# Submit from the Optimization root:
#   mkdir -p Image-Registration/results/slurm_logs
#   sbatch --output="$PWD/Image-Registration/results/slurm_logs/bench_%A_%a.log" \
#       Image-Registration/scripts/slurm/benchmark_dlir.sbatch "$PWD"
# Rerunning resumes an interrupted training run from last.pt.
set -euo pipefail
root="$1"
datasets=(mnist oasis_2d sunnybrook_2d acdc sunnybrook tcia_breast_nact
          lungct nlst2023 oasis_3d abdomenctct ixi)
dataset="${datasets[$SLURM_ARRAY_TASK_ID]}"
cd "$root/Image-Registration"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl-bench-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
python_bin="${DLIR_PYTHON:-/home/dang.cpm/miniconda3/bin/python}"
run="results/$dataset/dlir/bench"
resume=()
[[ -f "$run/last.pt" ]] && resume=(--resume)
if ! grep -q "Completed all" "$run/train.log" 2>/dev/null; then
    "$python_bin" -u train.py --architecture dlir --dataset "$dataset" --preset auto \
        --run-name bench --device cuda --cache-dir results/cache "${resume[@]}" \
        2>&1 | tee -a "$run.train.log"
    mkdir -p "$run" && mv -f "$run.train.log" "$run/train.log"
fi
"$python_bin" -u -m experiments.benchmark --method dlir --datasets "$dataset" \
    --device cuda --run-name bench

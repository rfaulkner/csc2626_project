#!/bin/bash
#SBATCH --job-name=csc2626-route-b300
#SBATCH --account=aip-rgrosse
#SBATCH --output=slurm/output/%A_%a_%x.out
#SBATCH --error=slurm/output/%A_%a_%x.err
#SBATCH --array=0-19
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Killarney sweep for ROUTE (B=100 across lambdas + B=25 at lam=0) and B=300 (lam=0).

set -euo pipefail

readonly PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
mkdir -p slurm/output results

export HF_HOME="${HF_HOME:-/scratch/${USER}/hf_cache}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# shellcheck disable=SC1091
source .venv/bin/activate

readonly TASKS=(stack sort)
readonly VARIANTS=(semantic exec)
readonly SEEDS=(0 1 2 3 4)
readonly LAMS="${LAMS:-0.0 0.05 0.1 0.2}"
readonly PARALLEL="${PARALLEL:-3}"

idx="${SLURM_ARRAY_TASK_ID:-0}"
seed="${SEEDS[$((idx % 5))]}"
idx=$((idx / 5))
variant="${VARIANTS[$((idx % 2))]}"
task="${TASKS[$((idx / 2))]}"

run_cond() {
  python run_iil.py \
    --task "${task}" --variant "${variant}" --channel "$1" \
    --budget "$2" --lam "$3" --seed "${seed}" --skip_existing
}

queue_cond() {
  while (( $(jobs -rp | wc -l) >= PARALLEL )); do
    wait -n
  done
  run_cond "$@" &
}

# ROUTE across B=100 lambdas + B=25 (lam=0).
for lam in ${LAMS}; do
  queue_cond route 100 "${lam}"
done
queue_cond route 25 0.0

# High-budget B=300 comparison (lam=0).
run_cond bc 300 0.0
for ch in lang act route; do
  queue_cond "${ch}" 300 0.0
done

wait

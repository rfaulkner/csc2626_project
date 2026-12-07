#!/bin/bash
#SBATCH --job-name=csc2626-noise
#SBATCH --account=aip-rgrosse
#SBATCH --output=slurm/output/%A_%a_%x.out
#SBATCH --error=slurm/output/%A_%a_%x.err
#SBATCH --array=0-19
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G

# Killarney: Noisy language oracle sweep (LANG and ROUTE with uniform subgoal
# corruption p) on core tasks {stack, sort} x {semantic, exec} x 5 seeds.
# Default p in {0.1, 0.2, 0.3, 0.5} brackets the VLM offline error rates (0.20-0.62).
#
# Submit (5 seeds, 20 jobs): sbatch slurm/12_noisy_oracle.sh
# Faster 3-seed option:      sbatch --array=0-11 --export=ALL,N_SEEDS=3 slurm/12_noisy_oracle.sh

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

readonly TASKS=(stack stack sort sort)
readonly VARIANTS=(semantic exec semantic exec)
readonly N_SEEDS="${N_SEEDS:-5}"
readonly IDX="${SLURM_ARRAY_TASK_ID:-0}"
readonly SEED=$((IDX % N_SEEDS))
readonly TV=$((IDX / N_SEEDS))
readonly TASK="${TASKS[${TV}]}"
readonly VARIANT="${VARIANTS[${TV}]}"

readonly BUDGET="${BUDGET:-100}"
readonly LAMS="${LAMS:-0.1}"
readonly NOISES="${NOISES:-0.1 0.2 0.3 0.5}"
readonly PARALLEL="${PARALLEL:-4}"
readonly CKPT_ROOT="${CKPT_ROOT:-checkpoints}"
readonly RESULTS_ROOT="${RESULTS_ROOT:-results}"
readonly BC_DIR="${CKPT_ROOT}/${TASK}_${VARIANT}_seed${SEED}"

[[ -f "${BC_DIR}/bc_ckpt.pt" ]] || { echo "missing BC checkpoint ${BC_DIR}" >&2; exit 1; }

FAILED=0
queue() {
  while (( $(jobs -rp | wc -l) >= PARALLEL )); do
    wait -n || FAILED=$((FAILED + 1))
  done
  "$@" &
}

run_cond() {
  local ch="$1" lam="$2" p="$3"
  # shellcheck disable=SC2086
  python run_iil.py \
    --task "${TASK}" --variant "${VARIANT}" --channel "${ch}" \
    --budget "${BUDGET}" --lam "${lam}" --seed "${SEED}" \
    --oracle_noise "${p}" \
    --bc_dir "${BC_DIR}" \
    --out_dir "${RESULTS_ROOT}/${TASK}_${VARIANT}/${ch}_noise${p}_lam${lam}_B${BUDGET}/seed${SEED}" \
    --skip_existing ${RUN_EXTRA:-}
}

for p in ${NOISES}; do
  queue run_cond lang 0.0 "${p}"
  for lam in ${LAMS}; do
    queue run_cond route "${lam}" "${p}"
  done
done

while (( $(jobs -rp | wc -l) > 0 )); do
  wait -n || FAILED=$((FAILED + 1))
done
if (( FAILED > 0 )); then
  echo "${FAILED} run(s) failed" >&2
  exit 1
fi

#!/bin/bash
#SBATCH --job-name=csc2626-complex-sweep
#SBATCH --account=aip-rgrosse
#SBATCH --output=slurm/output/%A_%a_%x.out
#SBATCH --error=slurm/output/%A_%a_%x.err
#SBATCH --array=0-29
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G

# Killarney: Full IIL sweep on {clear_stack, drawer} x {semantic, exec, mixed} x 5 seeds (array 0-29).
# Submit: sbatch slurm/08_complex_sweep.sh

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

readonly TASKS=(clear_stack clear_stack clear_stack drawer drawer drawer)
readonly VARIANTS=(semantic exec mixed semantic exec mixed)
readonly N_SEEDS="${N_SEEDS:-5}"
readonly IDX="${SLURM_ARRAY_TASK_ID:-0}"
readonly SEED=$((IDX % N_SEEDS))
readonly TV=$((IDX / N_SEEDS))
readonly TASK="${TASKS[${TV}]}"
readonly VARIANT="${VARIANTS[${TV}]}"

readonly DEMO_FILE="data/demos_${TASK}_${VARIANT}.pt"
readonly BC_DIR="checkpoints/${TASK}_${VARIANT}_seed${SEED}"
readonly BUDGET="${BUDGET:-100}"
readonly LAMS="${LAMS:-0.0 0.05 0.1 0.2}"
readonly PARALLEL="${PARALLEL:-4}"

[[ -f "${DEMO_FILE}" ]] || { echo "missing demos ${DEMO_FILE}" >&2; exit 1; }
[[ -f "${BC_DIR}/bc_ckpt.pt" ]] || { echo "missing BC checkpoint ${BC_DIR}" >&2; exit 1; }

FAILED=0
queue() {
  while (( $(jobs -rp | wc -l) >= PARALLEL )); do
    wait -n || FAILED=$((FAILED + 1))
  done
  "$@" &
}

run_cond() {
  local ch="$1" budget="$2" lam="$3"
  # shellcheck disable=SC2086
  python run_iil.py \
    --task "${TASK}" --variant "${VARIANT}" --channel "${ch}" \
    --demos "${DEMO_FILE}" --bc_dir "${BC_DIR}" \
    --budget "${budget}" --lam "${lam}" --seed "${SEED}" \
    --steps_h "${STEPS_H:-1200}" --steps_l "${STEPS_L:-6000}" \
    --skip_existing ${RUN_EXTRA:-}
}

run_cond bc "${BUDGET}" 0.0
for lam in ${LAMS}; do
  for ch in act act_label route random_act; do
    queue run_cond "${ch}" "${BUDGET}" "${lam}"
  done
done
for ch in lang random_lang; do
  queue run_cond "${ch}" "${BUDGET}" 0.0
done

while (( $(jobs -rp | wc -l) > 0 )); do
  wait -n || FAILED=$((FAILED + 1))
done
if (( FAILED > 0 )); then
  echo "${FAILED} run(s) failed" >&2
  exit 1
fi

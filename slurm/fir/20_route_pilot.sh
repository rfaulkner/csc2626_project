#!/bin/bash
#SBATCH --job-name=csc2626-route
#SBATCH --account=rrg-zhijing
#SBATCH --output=/scratch/%u/csc2626/logs/%x_%A_%a.out
#SBATCH --error=/scratch/%u/csc2626/logs/%x_%A_%a.err
#SBATCH --array=0-11
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G

# ROUTE vs LANG vs ACT at a matched budget on one (task, variant, seed).
# Default array covers 4 variants x 3 seeds (N_SEEDS=3).
# Submit: bash slurm/fir/submit.sh slurm/fir/20_route_pilot.sh

PARALLEL="${PARALLEL:-5}"
source slurm/fir/common.sh
N_SEEDS="${N_SEEDS:-3}" decode_index "${SLURM_ARRAY_TASK_ID:-0}"
readonly BUDGET="${BUDGET:-100}"
readonly LAMS="${LAMS:-0.0 0.1}"
readonly BC_DIR="${CKPT_ROOT}/${TASK}_${VARIANT}_seed${SEED}"
[[ -f "${BC_DIR}/bc_ckpt.pt" ]] || { echo "missing BC checkpoint ${BC_DIR}" >&2; exit 1; }

run_cond() {
  local ch="$1" lam="$2"
  python run_iil.py \
    --task "${TASK}" --variant "${VARIANT}" --channel "${ch}" \
    --budget "${BUDGET}" --lam "${lam}" --seed "${SEED}" \
    --bc_dir "${BC_DIR}" \
    --out_dir "${RESULTS_ROOT}/${TASK}_${VARIANT}/${ch}_lam${lam}_B${BUDGET}/seed${SEED}" \
    --skip_existing
}

# Writes the shared round-0 eval cache before the parallel runs read it.
run_cond bc 0.0
queue run_cond lang 0.0
for lam in ${LAMS}; do
  queue run_cond act "${lam}"
  queue run_cond route "${lam}"
done
wait_all

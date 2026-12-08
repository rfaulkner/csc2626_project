#!/bin/bash
#SBATCH --job-name=csc2626-router
#SBATCH --account=rrg-zhijing
#SBATCH --output=/scratch/%u/csc2626/logs/%x_%A_%a.out
#SBATCH --error=/scratch/%u/csc2626/logs/%x_%A_%a.err
#SBATCH --array=0-19
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G

# One-shot routers vs the language-first cascade (ROUTE).
#   route_oracle:  sends each gated query to LANG if the learner's subgoal is wrong, else ACT (ceiling).
#   route_learned: round 1 runs the cascade to collect labels; later rounds pick LANG or ACT with a
#                  logistic regression refit on all past queries.
# Default: 4 variants x 5 seeds, B=100, lambda in {0, 0.1}. ROUTE/LANG/ACT come from the main sweep
# on the same checkpoints.
# Submit: CKPT_ROOT=... RESULTS_ROOT=... bash slurm/fir/submit.sh slurm/fir/40_routers.sh

PARALLEL="${PARALLEL:-4}"
source slurm/fir/common.sh
N_SEEDS="${N_SEEDS:-5}" decode_index "${SLURM_ARRAY_TASK_ID:-0}"
readonly BUDGET="${BUDGET:-100}"
readonly LAMS="${LAMS:-0.0 0.1}"
readonly ROUTERS="${ROUTERS:-route_oracle route_learned}"
readonly BC_DIR="${CKPT_ROOT}/${TASK}_${VARIANT}_seed${SEED}"
[[ -f "${BC_DIR}/bc_ckpt.pt" ]] || { echo "missing BC checkpoint ${BC_DIR}" >&2; exit 1; }
[[ -f "${BC_DIR}/eval0_n100_v2.json" ]] || { echo "missing eval0 cache in ${BC_DIR}" >&2; exit 1; }

run_cond() {
  local ch="$1" lam="$2"
  python run_iil.py \
    --task "${TASK}" --variant "${VARIANT}" --channel "${ch}" \
    --budget "${BUDGET}" --lam "${lam}" --seed "${SEED}" \
    --bc_dir "${BC_DIR}" \
    --out_dir "${RESULTS_ROOT}/${TASK}_${VARIANT}/${ch}_lam${lam}_B${BUDGET}/seed${SEED}" \
    --skip_existing
}

for lam in ${LAMS}; do
  for ch in ${ROUTERS}; do
    queue run_cond "${ch}" "${lam}"
  done
done
wait_all

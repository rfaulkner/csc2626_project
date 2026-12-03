#!/bin/bash
#SBATCH --job-name=csc2626-noise
#SBATCH --account=rrg-zhijing
#SBATCH --output=/scratch/%u/csc2626/logs/%x_%A_%a.out
#SBATCH --error=/scratch/%u/csc2626/logs/%x_%A_%a.err
#SBATCH --array=0-11
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G

# Noisy language oracle: LANG and ROUTE with z* corrupted with prob p.
# Needs the matching BC checkpoint (10_bc.sh). Default: 4 variants x 3 seeds.
# Submit: bash slurm/fir/submit.sh slurm/fir/30_noisy_oracle.sh

PARALLEL="${PARALLEL:-6}"
source slurm/fir/common.sh
N_SEEDS="${N_SEEDS:-3}" decode_index "${SLURM_ARRAY_TASK_ID:-0}"
readonly BUDGET="${BUDGET:-100}"
readonly LAM="${LAM:-0.1}"
readonly NOISES="${NOISES:-0.1 0.2 0.3}"
readonly BC_DIR="${CKPT_ROOT}/${TASK}_${VARIANT}_seed${SEED}"
[[ -f "${BC_DIR}/bc_ckpt.pt" ]] || { echo "missing BC checkpoint ${BC_DIR}" >&2; exit 1; }

run_cond() {
  local ch="$1" lam="$2" p="$3"
  python run_iil.py \
    --task "${TASK}" --variant "${VARIANT}" --channel "${ch}" \
    --budget "${BUDGET}" --lam "${lam}" --seed "${SEED}" --oracle_noise "${p}" \
    --bc_dir "${BC_DIR}" \
    --out_dir "${RESULTS_ROOT}/${TASK}_${VARIANT}/${ch}_noise${p}_lam${lam}_B${BUDGET}/seed${SEED}" \
    --skip_existing
}

[[ -f "${BC_DIR}/eval0_n100_v2.json" ]] || python run_iil.py --task "${TASK}" --variant "${VARIANT}" \
  --channel bc --budget "${BUDGET}" --lam 0.0 --seed "${SEED}" --bc_dir "${BC_DIR}" \
  --out_dir "${RESULTS_ROOT}/${TASK}_${VARIANT}/bc_lam0.0_B${BUDGET}/seed${SEED}" --skip_existing
for p in ${NOISES}; do
  queue run_cond lang 0.0 "${p}"
  queue run_cond route "${LAM}" "${p}"
done
wait_all

#!/bin/bash
#SBATCH --job-name=csc2626-complex-sweep
#SBATCH --account=rrg-zhijing
#SBATCH --output=/scratch/%u/csc2626/logs/%x_%A_%a.out
#SBATCH --error=/scratch/%u/csc2626/logs/%x_%A_%a.err
#SBATCH --array=0-29
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G

# Full IIL sweep on {clear_stack, drawer} x {semantic, exec, mixed} x 5 seeds (array 0-29).
# Submit: bash slurm/fir/submit.sh slurm/fir/62_complex_sweep.sh

PARALLEL="${PARALLEL:-5}"
source slurm/fir/common.sh

readonly TASKS=(clear_stack clear_stack clear_stack drawer drawer drawer)
readonly VARIANTS=(semantic exec mixed semantic exec mixed)
readonly N_SEEDS="${N_SEEDS:-5}"
readonly IDX="${SLURM_ARRAY_TASK_ID:-0}"
readonly SEED=$((IDX % N_SEEDS))
readonly TV=$((IDX / N_SEEDS))
readonly TASK="${TASKS[${TV}]}"
readonly VARIANT="${VARIANTS[${TV}]}"

readonly DEMO_FILE="${DEMO_DIR:-${WORK}/data_complex}/demos_${TASK}_${VARIANT}.pt"
readonly BC_DIR="${CKPT_ROOT:-${WORK}/checkpoints_complex}/${TASK}_${VARIANT}_seed${SEED}"
readonly OUT_ROOT="${RESULTS_ROOT:-${WORK}/results_complex}"
readonly BUDGET="${BUDGET:-100}"
readonly LAMS="${LAMS:-0.0 0.05 0.1 0.2}"

[[ -f "${DEMO_FILE}" ]] || { echo "missing demos ${DEMO_FILE}" >&2; exit 1; }
[[ -f "${BC_DIR}/bc_ckpt.pt" ]] || { echo "missing BC checkpoint ${BC_DIR}" >&2; exit 1; }

run_cond() {
  local ch="$1" budget="$2" lam="$3"
  # shellcheck disable=SC2086
  python run_iil.py \
    --task "${TASK}" --variant "${VARIANT}" --channel "${ch}" \
    --demos "${DEMO_FILE}" --bc_dir "${BC_DIR}" \
    --budget "${budget}" --lam "${lam}" --seed "${SEED}" \
    --steps_h "${STEPS_H:-1200}" --steps_l "${STEPS_L:-6000}" \
    --out_dir "${OUT_ROOT}/${TASK}_${VARIANT}/${ch}_lam${lam}_B${budget}/seed${SEED}" \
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
wait_all

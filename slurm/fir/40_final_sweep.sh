#!/bin/bash
#SBATCH --job-name=csc2626-final
#SBATCH --account=rrg-zhijing
#SBATCH --output=/scratch/%u/csc2626/logs/%x_%A_%a.out
#SBATCH --error=/scratch/%u/csc2626/logs/%x_%A_%a.err
#SBATCH --array=0-19
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G

# Final sweep on one (task, variant, seed); array index = variant * 5 + seed.
#   B=100: bc, lang, random_lang (λ-invariant) and act, act_label, random_act, route at each λ.
#   B=QUERY_BUDGET (default 25) at λ=0: bc and every channel (matched query count).
# RUN_EXTRA is passed to every run_iil.py call (e.g. flags from the loop fixes).
# Submit via slurm/fir/launch_final.sh, or: bash slurm/fir/submit.sh slurm/fir/40_final_sweep.sh

PARALLEL="${PARALLEL:-6}"
source slurm/fir/common.sh
decode_index "${SLURM_ARRAY_TASK_ID:-0}"
readonly BUDGET="${BUDGET:-100}"
readonly QUERY_BUDGET="${QUERY_BUDGET:-25}"
readonly LAMS="${LAMS:-0.0 0.05 0.1 0.2}"
readonly BC_DIR="${CKPT_ROOT}/${TASK}_${VARIANT}_seed${SEED}"
[[ -f "${BC_DIR}/bc_ckpt.pt" ]] || { echo "missing BC checkpoint ${BC_DIR}" >&2; exit 1; }
echo "gate_aux=${CSC2626_GATE_AUX:-default} mode=${CSC2626_GATE_AUX_MODE:-default} extra=${RUN_EXTRA:-}"

run_cond() {
  local ch="$1" budget="$2" lam="$3"
  # shellcheck disable=SC2086  # RUN_EXTRA is a list of flags
  python run_iil.py \
    --task "${TASK}" --variant "${VARIANT}" --channel "${ch}" \
    --budget "${budget}" --lam "${lam}" --seed "${SEED}" \
    --bc_dir "${BC_DIR}" \
    --out_dir "${RESULTS_ROOT}/${TASK}_${VARIANT}/${ch}_lam${lam}_B${budget}/seed${SEED}" \
    --skip_existing ${RUN_EXTRA:-}
}

# Writes the shared round-0 eval cache before the parallel runs read it.
run_cond bc "${BUDGET}" 0.0
# Longest runs first: ACT-family runs at λ=0 take the most simulator steps.
for lam in ${LAMS}; do
  for ch in act act_label route random_act; do
    queue run_cond "${ch}" "${BUDGET}" "${lam}"
  done
done
for ch in lang random_lang; do
  queue run_cond "${ch}" "${BUDGET}" 0.0
done
if [[ "${QUERY_BUDGET}" != "0" && "${QUERY_BUDGET}" != "${BUDGET}" ]]; then
  queue run_cond bc "${QUERY_BUDGET}" 0.0
  for ch in lang act act_label route random_lang random_act; do
    queue run_cond "${ch}" "${QUERY_BUDGET}" 0.0
  done
fi
wait_all

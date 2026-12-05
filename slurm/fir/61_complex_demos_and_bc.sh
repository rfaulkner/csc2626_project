#!/bin/bash
#SBATCH --job-name=csc2626-complex-bc
#SBATCH --account=rrg-zhijing
#SBATCH --output=/scratch/%u/csc2626/logs/%x_%A_%a.out
#SBATCH --error=/scratch/%u/csc2626/logs/%x_%A_%a.err
#SBATCH --array=0-5
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Collect demos + train N_SEEDS BC checkpoints for {clear_stack, drawer} x {semantic, exec, mixed}.
# Make sure CLIP cache is warmed on a login node first (`bash setup.sh --keep-venv`).
# Submit: bash slurm/fir/submit.sh slurm/fir/61_complex_demos_and_bc.sh

source slurm/fir/common.sh

readonly TASKS=(clear_stack clear_stack clear_stack drawer drawer drawer)
readonly VARIANTS=(semantic exec mixed semantic exec mixed)
readonly DEFAULT_DEMOS=(65 10 50 35 10 30)
readonly IDX="${SLURM_ARRAY_TASK_ID:-0}"
readonly TASK="${TASKS[${IDX}]}"
readonly VARIANT="${VARIANTS[${IDX}]}"
readonly NUM_DEMOS="${NUM_DEMOS:-${DEFAULT_DEMOS[${IDX}]}}"
readonly N_SEEDS="${N_SEEDS:-5}"
readonly DEMO_DIR="${DEMO_DIR:-${WORK}/data_complex}"
readonly CKPT_DIR="${CKPT_ROOT:-${WORK}/checkpoints_complex}"
mkdir -p "${DEMO_DIR}" "${CKPT_DIR}"

readonly DEMO_FILE="${DEMO_DIR}/demos_${TASK}_${VARIANT}.pt"
if [[ ! -f "${DEMO_FILE}" ]]; then
  python collect_demos.py \
    --task "${TASK}" --variant "${VARIANT}" \
    --num_demos "${NUM_DEMOS}" --out "${DEMO_FILE}"
fi

for (( seed = 0; seed < N_SEEDS; seed++ )); do
  # shellcheck disable=SC2086
  python train_bc.py \
    --task "${TASK}" --variant "${VARIANT}" \
    --demos "${DEMO_FILE}" \
    --out_dir "${CKPT_DIR}/${TASK}_${VARIANT}_seed${seed}" \
    --steps_h "${STEPS_H:-1200}" --steps_l "${STEPS_L:-6000}" \
    --skip_existing --seed "${seed}" ${BC_EXTRA:-}
done

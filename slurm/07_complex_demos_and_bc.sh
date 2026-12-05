#!/bin/bash
#SBATCH --job-name=csc2626-complex-bc
#SBATCH --account=aip-rgrosse
#SBATCH --output=slurm/output/%A_%a_%x.out
#SBATCH --error=slurm/output/%A_%a_%x.err
#SBATCH --array=0-5
#SBATCH --time=05:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Killarney: Collect calibrated demos + train 5-seed BC checkpoints for
# {clear_stack, drawer} x {semantic, exec, mixed}.
# Pre-req on login node: bash setup.sh --keep-venv  (warms CLIP cache for new tasks)
# Submit: sbatch --exclude=kn036 slurm/07_complex_demos_and_bc.sh

set -euo pipefail

readonly PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
mkdir -p slurm/output data checkpoints

export HF_HOME="${HF_HOME:-/scratch/${USER}/hf_cache}"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

# shellcheck disable=SC1091
source .venv/bin/activate

readonly TASKS=(clear_stack clear_stack clear_stack drawer drawer drawer)
readonly VARIANTS=(semantic exec mixed semantic exec mixed)
# Empirically calibrated per-variant demo counts (from 07a_calibrate_complex_n.sh)
# targeting 30-60% BC headroom with clean semantic / exec / mixed failure regimes.
readonly DEFAULT_DEMOS=(65 10 50 35 10 30)
readonly IDX="${SLURM_ARRAY_TASK_ID:-0}"
readonly TASK="${TASKS[${IDX}]}"
readonly VARIANT="${VARIANTS[${IDX}]}"
readonly NUM_DEMOS="${NUM_DEMOS:-${DEFAULT_DEMOS[${IDX}]}}"
readonly SEEDS="${SEEDS:-0 1 2 3 4}"

demos_file="data/demos_${TASK}_${VARIANT}.pt"
if [[ ! -f "${demos_file}" ]]; then
  python collect_demos.py \
    --task "${TASK}" --variant "${VARIANT}" \
    --num_demos "${NUM_DEMOS}" --out "${demos_file}"
fi

for seed in ${SEEDS}; do
  # shellcheck disable=SC2086
  python train_bc.py \
    --task "${TASK}" --variant "${VARIANT}" \
    --demos "${demos_file}" \
    --out_dir "checkpoints/${TASK}_${VARIANT}_seed${seed}" \
    --steps_h "${STEPS_H:-1200}" --steps_l "${STEPS_L:-6000}" \
    --skip_existing --seed "${seed}" ${BC_EXTRA:-}
done

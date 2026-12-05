#!/bin/bash
#SBATCH --job-name=csc2626-calib-n
#SBATCH --account=aip-rgrosse
#SBATCH --output=slurm/output/%A_%a_%x.out
#SBATCH --error=slurm/output/%A_%a_%x.err
#SBATCH --array=0-5
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Killarney: Fast 1-seed demo-count (N) calibration across
# {clear_stack, drawer} x {semantic, exec, mixed} for N in {10, 15, 20, 30, 50}.
# Submit: sbatch --exclude=kn036 slurm/07a_calibrate_complex_n.sh

set -euo pipefail

readonly PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
mkdir -p slurm/output

export HF_HOME="${HF_HOME:-/scratch/${USER}/hf_cache}"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

# shellcheck disable=SC1091
source .venv/bin/activate

readonly TASKS=(clear_stack clear_stack clear_stack drawer drawer drawer)
readonly VARIANTS=(semantic exec mixed semantic exec mixed)
readonly IDX="${SLURM_ARRAY_TASK_ID:-0}"
readonly TASK="${TASKS[${IDX}]}"
readonly VARIANT="${VARIANTS[${IDX}]}"
readonly CALIB_DIR="${CALIB_DIR:-/scratch/${USER}/calib_complex}"
mkdir -p "${CALIB_DIR}"

# shellcheck disable=SC2086
python tools/calibrate_complex_n.py \
  --task "${TASK}" --variant "${VARIANT}" \
  --ks ${KS:-10 15 20 30 50} \
  --demos_path "${CALIB_DIR}/demos_${TASK}_${VARIANT}_n50.pt" \
  --out_json "${CALIB_DIR}/calib_${TASK}_${VARIANT}.json" \
  --steps_h "${STEPS_H:-1200}" --steps_l "${STEPS_L:-6000}" \
  --recollect --seed 0

#!/bin/bash
#SBATCH --job-name=csc2626-bc
#SBATCH --account=rrg-zhijing
#SBATCH --output=/scratch/%u/csc2626/logs/%x_%A_%a.out
#SBATCH --error=/scratch/%u/csc2626/logs/%x_%A_%a.err
#SBATCH --array=0-19
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G

# BC pretraining + competence check + gate calibration from the committed demos.
# Array index = variant * 5 + seed over (stack/semantic, stack/exec, sort/semantic, sort/exec).
# Submit: bash slurm/fir/submit.sh slurm/fir/10_bc.sh
# BC_EXTRA is passed to train_bc.py (e.g. "--quantile_h 0.75" for the gate calibration).

source slurm/fir/common.sh
decode_index "${SLURM_ARRAY_TASK_ID:-0}"

# shellcheck disable=SC2086  # BC_EXTRA is a list of flags
python train_bc.py \
  --task "${TASK}" --variant "${VARIANT}" \
  --demos "data/demos_${TASK}_${VARIANT}.pt" \
  --out_dir "${CKPT_ROOT}/${TASK}_${VARIANT}_seed${SEED}" \
  --skip_existing --seed "${SEED}" ${BC_EXTRA:-}

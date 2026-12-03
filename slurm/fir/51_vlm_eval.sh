#!/bin/bash
#SBATCH --job-name=csc2626-vlm-eval
#SBATCH --account=rrg-zhijing
#SBATCH --output=/scratch/%u/csc2626/logs/%x_%j.out
#SBATCH --error=/scratch/%u/csc2626/logs/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Phase B.2: Offline VLM supervisor benchmark on 200 real robot-gated states
# (50 per variant across {stack, sort} x {semantic, exec}) from existing v2 BC ckpts.
#
# Submit:
#   CKPT_ROOT=/scratch/$USER/csc2626/checkpoints_final bash slurm/fir/submit.sh slurm/fir/51_vlm_eval.sh
# Re-evaluate a second model on the same captured images:
#   DATASET_DIR=/scratch/$USER/csc2626/vlm_eval/dataset VLM_MODEL=Qwen/Qwen2.5-VL-3B-Instruct \
#     bash slurm/fir/submit.sh slurm/fir/51_vlm_eval.sh --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1

source slurm/fir/common.sh

readonly VLM_MODEL="${VLM_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
readonly MODEL_SLUG="${VLM_MODEL##*/}"
readonly SCOPE="${VLM_SCOPE:-full}"
readonly OUT_DIR="${VLM_EVAL_OUT:-${WORK}/vlm_eval/${MODEL_SLUG}_${SCOPE}}"
mkdir -p "${OUT_DIR}"

EXTRA_ARGS=()
if [[ -n "${DATASET_DIR:-}" ]]; then
  EXTRA_ARGS+=(--dataset_dir "${DATASET_DIR}")
fi

python tools/eval_vlm_oracle.py \
  --ckpt_root "${CKPT_ROOT}" \
  --seed "${SEED:-0}" \
  --queries_per_variant "${QUERIES_PER_VARIANT:-50}" \
  --vlm_model "${VLM_MODEL}" \
  --vlm_views "${VLM_VIEWS:-front_view,top_view}" \
  --vlm_layout "${VLM_LAYOUT:-stitched}" \
  --vlm_candidate_scope "${SCOPE}" \
  --render_backend "${RENDER_BACKEND:-auto}" \
  --out_dir "${OUT_DIR}" \
  "${EXTRA_ARGS[@]}"

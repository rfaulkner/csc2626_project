#!/bin/bash
#SBATCH --job-name=csc2626-vlm-eval
#SBATCH --account=aip-rgrosse
#SBATCH --output=slurm/output/%j_%x.out
#SBATCH --error=slurm/output/%j_%x.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Killarney offline VLM benchmark on 200 real robot-gated states from repo
# checkpoints/{stack,sort}_{semantic,exec}_seed0.
#
# Submit: sbatch slurm/10_vlm_eval.sh
# Re-eval a second model on the same captured images:
#   DATASET_DIR=results/vlm_eval/Qwen2.5-VL-7B-Instruct_full/dataset \
#   VLM_MODEL=Qwen/Qwen2.5-VL-3B-Instruct sbatch slurm/10_vlm_eval.sh

set -euo pipefail

readonly PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
mkdir -p slurm/output results/vlm_eval

export HF_HOME="${HF_HOME:-/scratch/${USER}/hf_cache}"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

# shellcheck disable=SC1091
source .venv/bin/activate

readonly VLM_MODEL="${VLM_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
readonly MODEL_SLUG="${VLM_MODEL##*/}"
readonly SCOPE="${VLM_SCOPE:-full}"
readonly CKPT_ROOT="${CKPT_ROOT:-checkpoints}"
readonly OUT_DIR="${VLM_EVAL_OUT:-results/vlm_eval/${MODEL_SLUG}_${SCOPE}}"
mkdir -p "${OUT_DIR}"

EXTRA_ARGS=()
if [[ -n "${DATASET_DIR:-}" ]]; then
  EXTRA_ARGS+=(--dataset_dir "${DATASET_DIR}")
fi
if [[ "${VLM_COT:-1}" == "0" ]]; then
  EXTRA_ARGS+=(--no-vlm_cot)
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

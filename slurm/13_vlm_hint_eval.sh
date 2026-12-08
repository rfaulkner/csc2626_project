#!/bin/bash
#SBATCH --job-name=csc2626-vlm-hint-eval
#SBATCH --account=aip-rgrosse
#SBATCH --output=slurm/output/%j_%x.out
#SBATCH --error=slurm/output/%j_%x.err
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Killarney: Fast (~5 min) offline VLM ablation comparing weaker binary gripper
# hint (`binary`: closed/empty) vs stronger color hint (`color`: held cube color)
# on the exact same 200 captured robot-gated states (`separate`, `relevant`, CoT).
#
# Submit: sbatch slurm/13_vlm_hint_eval.sh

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
readonly DATASET_DIR="${DATASET_DIR:-results/vlm_eval/Qwen2.5-VL-7B-Instruct_full/dataset}"
readonly HINTS="${VLM_HINTS:-binary color}"

[[ -f "${DATASET_DIR}/manifest.jsonl" ]] || {
  echo "missing captured offline VLM dataset at ${DATASET_DIR}/manifest.jsonl" >&2
  exit 1
}

for hint in ${HINTS}; do
  sfx=$([[ "${hint}" == "binary" ]] && echo "grip" || echo "held")
  out_dir="results/vlm_eval/7B_v3_cot_${sfx}"
  echo "=== Evaluating offline VLM with gripper_hint=${hint} -> ${out_dir} ==="
  python tools/eval_vlm_oracle.py \
    --dataset_dir "${DATASET_DIR}" \
    --vlm_model "${VLM_MODEL}" \
    --vlm_views "front_view,top_view" \
    --vlm_layout "separate" \
    --vlm_candidate_scope "relevant" \
    --vlm_cot \
    --vlm_gripper_hint "${hint}" \
    --out_dir "${out_dir}"
done

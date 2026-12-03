#!/bin/bash
#SBATCH --job-name=csc2626-vlm-smoke
#SBATCH --account=aip-rgrosse
#SBATCH --output=slurm/output/%j_%x.out
#SBATCH --error=slurm/output/%j_%x.err
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Killarney smoke test for ext/vlm-expert (48GB L40S):
#   1. Tests headless SAPIEN rendering (auto -> gpu or cpu fallback) and saves
#      sample dual-view PNGs from {stack, sort} x {semantic, exec}.
#   2. Loads cached HuggingFace VLM offline (HF_HUB_OFFLINE=1) and runs live
#      inference against oracle_subgoal().
#
# Pre-req on login node: bash tools/download_vlm.sh Qwen/Qwen2.5-VL-7B-Instruct
# Submit:                sbatch slurm/09_vlm_smoke.sh

set -euo pipefail

readonly PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
mkdir -p slurm/output results/vlm_smoke

export HF_HOME="${HF_HOME:-/scratch/${USER}/hf_cache}"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

# shellcheck disable=SC1091
source .venv/bin/activate

readonly VLM_MODEL="${VLM_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
readonly RENDER_BACKEND="${RENDER_BACKEND:-auto}"
readonly OUT_DIR="${OUT_DIR:-results/vlm_smoke/${SLURM_JOB_ID:-local}}"
mkdir -p "${OUT_DIR}"

python - "${VLM_MODEL}" "${RENDER_BACKEND}" "${OUT_DIR}" <<'EOF'
import os
import sys
from envs import make_env
from vlm_expert import VLMOracle, compose_views_image

model_id, render_backend, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
oracle = VLMOracle(
    vocab=[],
    model_id=model_id,
    views=("front_view", "top_view"),
    layout="stitched",
    candidate_scope="full",
    cot=True,
    save_image_dir=out_dir,
    save_max_images=16,
)

for task in ("stack", "sort"):
    for variant in ("semantic", "exec"):
        env = make_env(task, variant=variant, render_backend=render_backend)
        u = env.unwrapped
        env.reset(seed=0)
        views = u.render_views(("front_view", "top_view"))
        stitched = compose_views_image(views, ("front_view", "top_view"), layout="stitched")[0]
        stitched.save(os.path.join(out_dir, f"sample_{task}_{variant}.png"))

        z_true, _ = u.oracle_subgoal()
        z_pred = oracle.query(env)
        print(
            f"[VLM SMOKE] {task}/{variant} backend={u.render_backend} "
            f"g={u.instruction!r} | true={z_true!r} pred={z_pred!r} "
            f"match={z_pred == z_true} lat={oracle.last_meta['vlm_latency_s']:.3f}s"
        )
        env.close()

print("VLM SMOKE SUMMARY:", oracle.stats.summary())
EOF
echo "Saved sample renders and annotated VLM outputs in ${OUT_DIR}"

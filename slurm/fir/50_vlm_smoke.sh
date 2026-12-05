#!/bin/bash
#SBATCH --job-name=csc2626-vlm-smoke
#SBATCH --account=rrg-zhijing
#SBATCH --output=/scratch/%u/csc2626/logs/%x_%j.out
#SBATCH --error=/scratch/%u/csc2626/logs/%x_%j.err
#SBATCH --time=00:45:00
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Phase B.1 smoke test on Fir:
#   1. Tests headless SAPIEN rendering (auto -> gpu or cpu fallback) and saves
#      sample dual-view PNGs from {stack, sort} x {semantic, exec}.
#   2. Loads cached HuggingFace VLM offline (HF_HUB_OFFLINE=1) and runs live
#      inference on each rendered scene against oracle_subgoal().
#
# Pre-req (on login node): bash tools/download_vlm.sh [Qwen/Qwen2.5-VL-7B-Instruct]
# Submit:                  bash slurm/fir/submit.sh slurm/fir/50_vlm_smoke.sh
# For 3B on 10GB slice:    VLM_MODEL=Qwen/Qwen2.5-VL-3B-Instruct bash slurm/fir/submit.sh slurm/fir/50_vlm_smoke.sh --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1

source slurm/fir/common.sh

readonly VLM_MODEL="${VLM_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
readonly RENDER_BACKEND="${RENDER_BACKEND:-auto}"
readonly OUT_DIR="${WORK}/vlm_smoke_${SLURM_JOB_ID:-local}"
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
        rb_used = getattr(u, "render_backend", None) or getattr(getattr(u, "backend", None), "render_backend", render_backend)
        print(
            f"[VLM SMOKE] {task}/{variant} backend={rb_used} "
            f"g={u.instruction!r} | true={z_true!r} pred={z_pred!r} "
            f"match={z_pred == z_true} lat={oracle.last_meta['vlm_latency_s']:.3f}s"
        )
        env.close()

print("VLM SMOKE SUMMARY:", oracle.stats.summary())
EOF
echo "Saved sample renders and annotated VLM outputs in ${OUT_DIR}"

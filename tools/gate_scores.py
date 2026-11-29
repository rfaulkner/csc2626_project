"""Re-calibrate the uncertainty gate of a BC checkpoint at other quantiles.

Runs the same held-out rollouts as gate.calibrate_thresholds (seeds 5000+), keeps the raw
u_h / u_l scores, and writes a thresholds.json for the requested quantiles. The output
directory gets a symlink to the checkpoint (and its cached round-0 eval), so run_iil.py can
use it as --bc_dir without touching the original.

Usage:
  python tools/gate_scores.py --task sort --variant semantic --bc_dir CKPT_DIR \
      --out_dir NEW_DIR --quantile_h 0.75 --quantile_l 0.95
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from envs import NONE_SUBGOAL, make_env  # noqa: E402
from gate import GateThresholds  # noqa: E402
from models import HierarchicalAgent  # noqa: E402


def collect_scores(env, agent, n_episodes: int, seed_offset: int) -> tuple[list, list]:
    """Mirror of the rollout loop in gate.calibrate_thresholds, returning the raw scores."""
    u = env.unwrapped
    u_h_scores, u_l_scores = [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        prev_z, active_z, steps = NONE_SUBGOAL, None, 0
        max_steps = env.spec.max_episode_steps or 220
        while steps < max_steps:
            if active_z is not None and u.is_subgoal_achieved(active_z):
                prev_z = active_z
            state = obs[0].float().cpu()
            active_z, u_h = agent.predict_subgoal(state, u.instruction, prev_z)
            chunk = agent.sample_chunk(state, active_z)
            u_l = agent.diffusion_loss_score(state, active_z, chunk)
            u_h_scores.append(float(u_h))
            u_l_scores.append(float(u_l))
            done = False
            for k in range(agent.exec_steps):
                obs, _, term, trunc, info = env.step(chunk[k].cpu().numpy())
                steps += 1
                if u.is_subgoal_achieved(active_z):
                    prev_z = active_z
                    break
                if (
                    bool(info["success"][0].item())
                    or bool(term[0])
                    or bool(trunc[0])
                    or steps >= max_steps
                ):
                    done = True
                    break
            if done:
                break
    return u_h_scores, u_l_scores


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["stack", "sort"], required=True)
    p.add_argument("--variant", choices=["semantic", "exec"], required=True)
    p.add_argument("--bc_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--quantile_h", type=float, default=0.95)
    p.add_argument("--quantile_l", type=float, default=0.95)
    p.add_argument("--min_tau_h", type=float, default=0.05)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed_offset", type=int, default=5000)
    p.add_argument("--torch_seed", type=int, default=0)
    p.add_argument("--sim_backend", default="physx_cpu")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    scores_path = os.path.join(args.out_dir, "gate_scores.json")
    if os.path.exists(scores_path):
        with open(scores_path, encoding="utf-8") as f:
            saved = json.load(f)
        u_h, u_l = saved["u_h"], saved["u_l"]
    else:
        torch.manual_seed(args.torch_seed)
        agent = HierarchicalAgent.load(os.path.join(args.bc_dir, "bc_ckpt.pt"), device=args.device)
        env = make_env(args.task, variant=args.variant, sim_backend=args.sim_backend)
        u_h, u_l = collect_scores(env, agent, args.episodes, args.seed_offset)
        env.close()
        with open(scores_path, "w", encoding="utf-8") as f:
            json.dump({"u_h": u_h, "u_l": u_l}, f)

    tau_h = max(float(np.quantile(u_h, args.quantile_h)), args.min_tau_h)
    tau_l = float(np.quantile(u_l, args.quantile_l))
    fire = float(np.mean([(a > tau_h) or (b > tau_l) for a, b in zip(u_h, u_l)]))
    GateThresholds(
        tau_h=tau_h,
        tau_l=tau_l,
        quantile_h=args.quantile_h,
        quantile_l=args.quantile_l,
        fire_rate=round(fire, 4),
        min_tau_h=args.min_tau_h,
    ).save(os.path.join(args.out_dir, "thresholds.json"))

    # Reuse the checkpoint and its cached round-0 evaluation.
    for src in [os.path.join(args.bc_dir, "bc_ckpt.pt"), *glob.glob(os.path.join(args.bc_dir, "eval0_n*.json"))]:
        dst = os.path.join(args.out_dir, os.path.basename(src))
        if not os.path.exists(dst):
            os.symlink(os.path.realpath(src), dst)
    print(
        f"{args.bc_dir}: {len(u_h)} decisions, tau_h={tau_h:.3f} (q{args.quantile_h}), "
        f"tau_l={tau_l:.4f} (q{args.quantile_l}), fire_rate={fire:.3f}"
    )


if __name__ == "__main__":
    main()

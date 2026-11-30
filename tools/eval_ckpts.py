"""Re-evaluate saved checkpoints with one evaluator, so different runs are comparable.

train_bc evaluates the in-memory agent right after training, and run_iil evaluates the
loaded checkpoint with a different torch RNG state. This script loads each checkpoint and
runs train_bc.evaluate_policy on the same episode seeds with a fixed torch seed.

Usage:
  python tools/eval_ckpts.py --task stack --variant exec --episodes 200 \
      --out results.json CKPT [CKPT ...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from envs import make_env  # noqa: E402
from models import HierarchicalAgent  # noqa: E402
from train_bc import evaluate_policy  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--task", choices=["stack", "sort"], required=True)
    p.add_argument("--variant", choices=["semantic", "exec"], required=True)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed_offset", type=int, default=10000)
    p.add_argument("--torch_seed", type=int, default=0)
    p.add_argument("--sim_backend", default="physx_cpu")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    results = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            results = json.load(f)
    env = make_env(args.task, variant=args.variant, sim_backend=args.sim_backend)
    for path in args.ckpts:
        if path in results:
            continue
        torch.manual_seed(args.torch_seed)
        agent = HierarchicalAgent.load(path, text_mode="clip", device=args.device)
        metrics = evaluate_policy(env, agent, n_episodes=args.episodes, seed_offset=args.seed_offset)
        results[path] = {**metrics, "episodes": args.episodes, "seed_offset": args.seed_offset}
        print(f"{path}: {json.dumps(metrics)}", flush=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    env.close()


if __name__ == "__main__":
    main()

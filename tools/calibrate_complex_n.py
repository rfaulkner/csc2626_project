"""Fast 1-seed demo-count (N) calibration sweep for complex tasks.

Collects max(ks) demos once (recording `ep_lengths` and trajectory-matched
`prev_z`), then evaluates seed-0 BC across prefix sizes K in `ks` so we can
pick the exact N per (task, variant) in the 35-60% headroom sweet spot.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from collect_demos import collect_demonstrations, slice_demo_dict  # noqa: E402
from envs import COLORS, TASK_IDS, VARIANTS, make_env  # noqa: E402
from models import HierarchicalAgent  # noqa: E402
from train_bc import (  # noqa: E402
    evaluate_policy,
    evaluate_subgoal_competence,
    set_seed,
    train_on_datasets,
    unpack_demo_datasets,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=list(TASK_IDS.keys()), required=True)
    p.add_argument("--variant", choices=list(VARIANTS), required=True)
    p.add_argument("--ks", type=int, nargs="+", default=[10, 15, 20, 30, 50])
    p.add_argument("--demos_path", required=True)
    p.add_argument("--out_json", default=None)
    p.add_argument("--steps_h", type=int, default=1200)
    p.add_argument("--steps_l", type=int, default=6000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_episodes", type=int, default=50)
    p.add_argument("--subgoal_episodes", type=int, default=20)
    p.add_argument("--text_mode", choices=["clip", "hash"], default="clip")
    p.add_argument("--sim_backend", default="physx_cpu")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recollect", action="store_true")
    args = p.parse_args()

    ks = sorted(set(args.ks))
    max_k = max(ks)
    os.makedirs(os.path.dirname(args.demos_path) or ".", exist_ok=True)
    if args.recollect or not os.path.exists(args.demos_path):
        raw = collect_demonstrations(
            args.task,
            args.variant,
            num_demos=max_k,
            seed=0,
            sim_backend=args.sim_backend,
        )
        torch.save(raw, args.demos_path)
    else:
        raw = torch.load(args.demos_path, map_location="cpu", weights_only=True)

    vocab = list(raw["vocab"])
    prev_idxs = raw["dh_prev_idxs"].long()
    clear_counts = {
        z: int((prev_idxs == i).sum().item())
        for i, z in enumerate(vocab)
        if z.startswith("clear ")
    }
    if clear_counts:
        print(f"[{args.task}/{args.variant}] prev_z clear counts: {clear_counts}", flush=True)

    slot_names = tuple(raw.get("slot_names", COLORS))
    extra_state_dim = int(raw.get("extra_state_dim", 0))
    max_clauses = int(raw.get("max_clauses", 2))
    env = make_env(args.task, variant=args.variant, sim_backend=args.sim_backend)

    results = []
    for k in ks:
        set_seed(args.seed)
        sub = slice_demo_dict(raw, k)
        dh, dl = unpack_demo_datasets(sub)
        agent = HierarchicalAgent(
            state_dim=dh["states"].shape[1],
            vocab=vocab,
            horizon=int(raw["horizon"]),
            text_mode=args.text_mode,
            device=args.device,
            slot_names=slot_names,
            extra_state_dim=extra_state_dim,
            max_clauses=max_clauses,
        )
        losses = train_on_datasets(
            agent, dh, dl, steps_h=args.steps_h, steps_l=args.steps_l, batch_size=args.batch_size
        )
        subgoal_sr = evaluate_subgoal_competence(env, agent, n_episodes=args.subgoal_episodes)
        metrics = evaluate_policy(env, agent, n_episodes=args.eval_episodes)
        row = {
            "task": args.task,
            "variant": args.variant,
            "num_demos": k,
            "num_steps": int(len(dh["target_idxs"])),
            "subgoal_success": round(float(subgoal_sr), 4),
            "success": round(float(metrics["success"]), 4),
            "semantic_fail_rate": round(float(metrics["semantic_fail_rate"]), 4),
            "exec_fail_rate": round(float(metrics["exec_fail_rate"]), 4),
            "loss_h": round(float(losses["loss_h"]), 4),
            "loss_l": round(float(losses["loss_l"]), 5),
        }
        results.append(row)
        print(
            f"[CALIB] {args.task}/{args.variant} N={k:2d} |D|={row['num_steps']:5d} "
            f"subgoal_sr={row['subgoal_success']:.3f} bc_sr={row['success']:.3f} "
            f"sem_fail={row['semantic_fail_rate']:.2f} exec_fail={row['exec_fail_rate']:.2f} "
            f"loss_h={row['loss_h']:.3f} loss_l={row['loss_l']:.4f}",
            flush=True,
        )

    env.close()
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

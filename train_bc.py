"""Behavior Cloning pretraining, per-subgoal competence check, and gate calibration."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random

import numpy as np
import torch

from envs import COLORS, NONE_SUBGOAL, TASK_IDS, VARIANTS, make_env
from gate import calibrate_thresholds
from models import HierarchicalAgent


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    base_lr: float,
    eta_min: float = 1e-5,
    warmup_steps: int = 200,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(total_steps, 1)
    warmup = min(warmup_steps, max(total // 10, 0))
    min_ratio = min(eta_min / max(base_lr, 1e-12), 1.0)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return 0.1 + 0.9 * (step / warmup)
        progress = (step - warmup) / max(total - warmup, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _sample_stratified_indices(
    n_total: int,
    n_demos: int,
    batch_size: int,
    corr_frac: float,
    corr_scale: float,
) -> torch.Tensor:
    b = min(batch_size, n_total)
    n_corr = n_total - n_demos
    if n_demos <= 0 or n_corr <= 0 or corr_frac <= 0.0 or b <= 1:
        return torch.randint(0, n_total, (b,))
    p_corr = min(corr_frac, n_corr / (n_corr + max(corr_scale, 1e-6)))
    b_corr = min(b - 1, max(1, int(round(b * p_corr))))
    b_demo = b - b_corr
    demo_idx = torch.randint(0, n_demos, (b_demo,))
    corr_idx = n_demos + torch.randint(0, n_corr, (b_corr,))
    return torch.cat([demo_idx, corr_idx], dim=0)


def train_on_datasets(
    agent: HierarchicalAgent,
    dh: dict,
    dl: dict,
    steps_h: int = 1000,
    steps_l: int = 5000,
    batch_size: int = 256,
    reinit: bool = True,
    train_h: bool = True,
    train_l: bool = True,
    corr_frac_h: float = 0.30,
    corr_scale_h: float = 50.0,
    corr_frac_l: float = 0.30,
    corr_scale_l: float = 300.0,
    lr_scale: float = 1.0,
    warmup_steps: int = 200,
) -> dict[str, float]:
    """Fit normalizers and train selected levels (pi_h, pi_l) on aggregated (D_h, D_l)."""
    loss_h = 0.0
    if train_h and steps_h > 0:
        if reinit:
            # Fit pi_h state normalizer strictly on D_h so D_l takeovers never pollute pi_h.
            agent.normalizer.fit_state(dh["states"])
            agent.reset_high(lr_scale=lr_scale)
        else:
            if agent.normalizer.mean is None:
                agent.normalizer.fit_state(dh["states"])
            agent.reset_high_optimizer(lr_scale=lr_scale)

        sched_h = _make_warmup_cosine_scheduler(
            agent.opt_h,
            total_steps=steps_h,
            base_lr=agent.lr * lr_scale,
            warmup_steps=warmup_steps,
        )

        # Pre-encode unique instructions once for fast pi_h minibatches.
        uniq_instrs = sorted(set(dh["instructions"]))
        instr_embs = agent.encode_instructions(uniq_instrs).cpu()
        instr_map = {ins: i for i, ins in enumerate(uniq_instrs)}
        dh_g_idx = torch.tensor(
            [instr_map[ins] for ins in dh["instructions"]], dtype=torch.long
        )

        nh = len(dh["target_idxs"])
        n_demos_h = int(dh.get("n_demos", nh))
        for _ in range(steps_h):
            idx = _sample_stratified_indices(
                nh, n_demos_h, batch_size, corr_frac_h, corr_scale_h
            )
            loss_h = agent.update_high(
                dh["states"][idx],
                instr_embs[dh_g_idx[idx]],
                dh["prev_idxs"][idx],
                dh["target_idxs"][idx],
            )
            sched_h.step()

    loss_l = 0.0
    if train_l and steps_l > 0:
        if reinit:
            agent.normalizer.fit_action(dl["chunks"])
            agent.reset_low(lr_scale=lr_scale)
        else:
            if agent.normalizer.act_min is None:
                agent.normalizer.fit_action(dl["chunks"])
            agent.reset_low_optimizer(lr_scale=lr_scale, sync_from_ema=True)

        sched_l = _make_warmup_cosine_scheduler(
            agent.opt_l,
            total_steps=steps_l,
            base_lr=agent.lr * lr_scale,
            warmup_steps=warmup_steps,
        )

        nl = len(dl["z_idxs"])
        n_demos_l = int(dl.get("n_demos", nl))
        for _ in range(steps_l):
            idx = _sample_stratified_indices(
                nl, n_demos_l, batch_size, corr_frac_l, corr_scale_l
            )
            loss_l = agent.update_low(
                dl["states"][idx], dl["z_idxs"][idx], dl["chunks"][idx]
            )
            sched_l.step()

    return {"loss_h": loss_h, "loss_l": loss_l}


def evaluate_subgoal_competence(
    env,
    agent: HierarchicalAgent,
    n_episodes: int = 20,
    seed_offset: int = 8000,
) -> float:
    """Measure low-level pi_l per-subgoal completion rate given oracle z*."""
    u = env.unwrapped
    max_steps = env.spec.max_episode_steps or 220
    completed_units, total_units = 0, 0

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        start_stage = int(u.progress_stage()) if hasattr(u, "progress_stage") else 0
        end_stage = int(u.num_progress_stages()) if hasattr(u, "num_progress_stages") else max(len(u.plan), 1)
        ep_total = max(end_stage - start_stage, 1)
        total_units += ep_total
        best_stage = start_stage
        steps = 0
        while steps < max_steps:
            z_star, _ = u.oracle_subgoal()
            if hasattr(u, "progress_stage"):
                best_stage = max(best_stage, int(u.progress_stage()))
            chunk = agent.sample_chunk(obs[0].float().cpu(), z_star)
            done = False
            for k in range(agent.exec_steps):
                obs, _, term, trunc, info = env.step(chunk[k].cpu().numpy())
                steps += 1
                if hasattr(u, "progress_stage"):
                    best_stage = max(best_stage, int(u.progress_stage()))
                if bool(info["success"][0].item()):
                    best_stage = end_stage
                    done = True
                    break
                if bool(term[0]) or bool(trunc[0]) or steps >= max_steps:
                    done = True
                    break
                if u.is_subgoal_achieved(z_star):
                    break
            if done:
                break
        completed_units += max(0, min(best_stage - start_stage, ep_total))

    return completed_units / max(total_units, 1)


def evaluate_policy(
    env,
    agent: HierarchicalAgent,
    n_episodes: int = 50,
    seed_offset: int = 10000,
) -> dict[str, float]:
    """Evaluate autonomous (pi_h, pi_l) and classify failures as semantic vs exec."""
    u = env.unwrapped
    max_steps = env.spec.max_episode_steps or 220
    successes, sem_fails, exec_fails = 0, 0, 0

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        prev_z = NONE_SUBGOAL
        active_z: str | None = None
        steps = 0
        wrong_subgoal_decisions, total_decisions = 0, 0
        succeeded = False

        while steps < max_steps:
            if active_z is not None and u.is_subgoal_achieved(active_z):
                prev_z = active_z
            z_star, _ = u.oracle_subgoal()
            state = obs[0].float().cpu()
            active_z, _ = agent.predict_subgoal(state, u.instruction, prev_z)
            total_decisions += 1
            if active_z != z_star:
                wrong_subgoal_decisions += 1

            chunk = agent.sample_chunk(state, active_z)
            done = False
            for k in range(agent.exec_steps):
                obs, _, term, trunc, info = env.step(chunk[k].cpu().numpy())
                steps += 1
                if bool(info["success"][0].item()):
                    succeeded = True
                    done = True
                    break
                if u.is_subgoal_achieved(active_z):
                    prev_z = active_z
                    break
                if bool(term[0]) or bool(trunc[0]) or steps >= max_steps:
                    done = True
                    break
            if done:
                break

        if succeeded:
            successes += 1
        elif wrong_subgoal_decisions / max(total_decisions, 1) >= 0.35:
            sem_fails += 1
        else:
            exec_fails += 1

    n = max(n_episodes, 1)
    return {
        "success": successes / n,
        "semantic_fail_rate": sem_fails / n,
        "exec_fail_rate": exec_fails / n,
    }


def unpack_demo_datasets(raw: dict) -> tuple[dict, dict]:
    dh_targets = raw["dh_target_idxs"].long()
    dl_zs = raw["dl_z_idxs"].long()
    dh = {
        "states": raw["dh_states"].float(),
        "instructions": list(raw["dh_instructions"]),
        "prev_idxs": raw["dh_prev_idxs"].long(),
        "target_idxs": dh_targets,
        "n_demos": int(len(dh_targets)),
    }
    dl = {
        "states": raw["dl_states"].float(),
        "z_idxs": dl_zs,
        "chunks": raw["dl_chunks"].float(),
        "n_demos": int(len(dl_zs)),
    }
    return dh, dl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=list(TASK_IDS.keys()), default="stack")
    p.add_argument("--variant", choices=list(VARIANTS), default="semantic")
    p.add_argument("--demos", default=None)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--steps_h", type=int, default=1000)
    p.add_argument("--steps_l", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--exec_steps", type=int, default=4)
    p.add_argument("--diffusion_steps", type=int, default=16)
    p.add_argument("--calib_episodes", type=int, default=20)
    p.add_argument("--eval_episodes", type=int, default=50)
    p.add_argument("--quantile_h", type=float, default=0.75)
    p.add_argument("--quantile_l", type=float, default=0.95)
    p.add_argument("--min_tau_h", type=float, default=0.40)
    p.add_argument("--text_mode", choices=["clip", "hash"], default="clip")
    p.add_argument("--sim_backend", default="physx_cpu")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    set_seed(args.seed)
    demos_path = args.demos or f"data/demos_{args.task}_{args.variant}.pt"
    out_dir = args.out_dir or f"checkpoints/{args.task}_{args.variant}_seed{args.seed}"
    if (
        args.skip_existing
        and os.path.exists(os.path.join(out_dir, "bc_ckpt.pt"))
        and os.path.exists(os.path.join(out_dir, "thresholds.json"))
    ):
        print(f"Skipping existing BC checkpoint: {out_dir}")
        return
    os.makedirs(out_dir, exist_ok=True)

    raw = torch.load(demos_path, map_location="cpu", weights_only=True)
    dh, dl = unpack_demo_datasets(raw)
    slot_names = tuple(raw.get("slot_names", COLORS))
    extra_state_dim = int(raw.get("extra_state_dim", 0))
    max_clauses = int(raw.get("max_clauses", 2))

    agent = HierarchicalAgent(
        state_dim=dh["states"].shape[1],
        vocab=list(raw["vocab"]),
        horizon=int(raw["horizon"]),
        exec_steps=args.exec_steps,
        diffusion_steps=args.diffusion_steps,
        text_mode=args.text_mode,
        device=args.device,
        slot_names=slot_names,
        extra_state_dim=extra_state_dim,
        max_clauses=max_clauses,
    )
    losses = train_on_datasets(
        agent, dh, dl, steps_h=args.steps_h, steps_l=args.steps_l, batch_size=args.batch_size
    )

    env = make_env(args.task, variant=args.variant, sim_backend=args.sim_backend)
    subgoal_sr = evaluate_subgoal_competence(
        env, agent, n_episodes=min(20, args.eval_episodes)
    )
    if subgoal_sr < 0.80:
        print(
            f"WARNING: Low-level per-subgoal success is {subgoal_sr:.1%} (<80%); "
            "consider adding demos or training steps before interaction studies."
        )
    metrics = evaluate_policy(env, agent, n_episodes=args.eval_episodes)
    thresholds = calibrate_thresholds(
        env,
        agent,
        n_episodes=args.calib_episodes,
        quantile_h=args.quantile_h,
        quantile_l=args.quantile_l,
        min_tau_h=args.min_tau_h,
    )
    env.close()

    # Invalidate any stale cached Round-0 eval from an earlier BC checkpoint.
    for stale in glob.glob(os.path.join(out_dir, "eval0_n*.json")):
        os.remove(stale)
    agent.save(os.path.join(out_dir, "bc_ckpt.pt"))
    thresholds.save(os.path.join(out_dir, "thresholds.json"))
    summary = {
        **losses,
        "subgoal_success": subgoal_sr,
        **metrics,
        "tau_h": thresholds.tau_h,
        "tau_l": thresholds.tau_l,
        "fire_rate": thresholds.fire_rate,
    }
    with open(os.path.join(out_dir, "bc_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[{args.task}/{args.variant}] BC summary: {json.dumps(summary)}")


if __name__ == "__main__":
    main()

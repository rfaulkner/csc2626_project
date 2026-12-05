"""Failure attribution for autonomous rollouts: semantic (pi_h) vs execution (pi_l).

Replaces the "35% of decisions disagree with the oracle" heuristic in
train_bc.evaluate_policy with two labels per failed episode:

* Root cause (first divergence). Walk the decisions in order and find the first
  persistent error event:
    - a semantic deviation: the learner's subgoal z differs from the oracle z*
      while task progress is intact, or
    - an execution regression: oracle progress (index of z* in the plan) drops
      below the best seen so far, e.g. a dropped cube or knocked-over stack.
  Whichever comes first labels the episode. A failure with neither (timeout with
  z = z* throughout) is execution. After a regression the learner's previous
  subgoal is stale, so the z != z* decisions that follow are consequences of an
  execution error, not semantic errors. The 35% heuristic counts them as semantic.

* Language-fixable (counterfactual). Re-run the same episode seed with pi_h
  replaced by the oracle z* at every decision. If pi_l then succeeds, the failure
  is one a perfect language channel could have fixed.

The main rollouts run first and use the same code path and RNG order as
evaluate_policy, so success rates are identical to the original evaluator.
"""

from __future__ import annotations

import numpy as np

from envs import NONE_SUBGOAL, get_max_steps
from models import HierarchicalAgent


def _stage(u, z_star: str) -> int:
    if hasattr(u, "progress_stage"):
        return int(u.progress_stage())
    plan = list(u.plan)
    return plan.index(z_star) if z_star in plan else 0


def rollout_trace(env, agent: HierarchicalAgent, seed: int, oracle_high: bool = False) -> dict:
    """One autonomous episode; returns success and a per-decision (z, z*, stage) trace."""
    u = env.unwrapped
    max_steps = get_max_steps(env)
    obs, _ = env.reset(seed=seed)
    prev_z = NONE_SUBGOAL
    active_z: str | None = None
    steps = 0
    succeeded = False
    trace: list[tuple[str, str, int]] = []

    while steps < max_steps:
        if active_z is not None and u.is_subgoal_achieved(active_z):
            prev_z = active_z
        z_star, _ = u.oracle_subgoal()
        state = obs[0].float().cpu()
        if oracle_high:
            active_z = z_star
        else:
            active_z, _ = agent.predict_subgoal(state, u.instruction, prev_z)
        trace.append((active_z, z_star, _stage(u, z_star)))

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
    return {"success": succeeded, "trace": trace}


def heuristic_label(trace: list[tuple[str, str, int]], threshold: float = 0.35) -> str:
    """The original train_bc.evaluate_policy rule, kept for comparison."""
    wrong = sum(z != zs for z, zs, _ in trace)
    return "semantic" if wrong / max(len(trace), 1) >= threshold else "exec"


def first_divergence_label(trace: list[tuple[str, str, int]], persist: int = 2) -> str:
    """Root-cause label from the first error event that lasts >= `persist` decisions."""
    best = -1
    sem_run, reg_run = 0, 0
    for z, z_star, stage in trace:
        regressed = stage < best
        best = max(best, stage)
        reg_run = reg_run + 1 if regressed else 0
        sem_run = sem_run + 1 if (z != z_star and not regressed) else 0
        if reg_run >= persist:
            return "exec"
        if sem_run >= persist:
            return "semantic"
    return "exec"


def evaluate_policy_attributed(
    env,
    agent: HierarchicalAgent,
    n_episodes: int = 50,
    seed_offset: int = 10000,
    cf_max: int = 0,
    persist: int = 2,
) -> dict[str, float]:
    """evaluate_policy plus root-cause and counterfactual failure attribution.

    `cf_max` caps how many failed episodes get the oracle-pi_h re-run (0 = none).
    Rates are fractions of all n_episodes; the counterfactual rates are rescaled
    from the re-run subset to all failures.
    """
    runs = [rollout_trace(env, agent, seed_offset + ep) for ep in range(n_episodes)]
    n = max(n_episodes, 1)
    fails = [(ep, r) for ep, r in enumerate(runs) if not r["success"]]
    n_fail = len(fails)

    heur = [heuristic_label(r["trace"]) for _, r in fails]
    div = [first_divergence_label(r["trace"], persist) for _, r in fails]
    out = {
        "success": (n_episodes - n_fail) / n,
        "semantic_fail_rate": heur.count("semantic") / n,
        "exec_fail_rate": heur.count("exec") / n,
        "sem_fail_div": div.count("semantic") / n,
        "exec_fail_div": div.count("exec") / n,
        "sem_fail_cf": float("nan"),
        "exec_fail_cf": float("nan"),
        "cf_n": 0,
        "cf_div_agree": float("nan"),
    }

    if cf_max > 0 and n_fail > 0:
        # Spread the re-run subset evenly over the failures.
        pick = np.unique(np.linspace(0, n_fail - 1, min(cf_max, n_fail)).round().astype(int))
        fixable, agree = 0, 0
        for i in pick:
            ep, _ = fails[i]
            ok = rollout_trace(env, agent, seed_offset + ep, oracle_high=True)["success"]
            fixable += int(ok)
            agree += int(ok == (div[i] == "semantic"))
        frac = fixable / len(pick)
        out.update(
            sem_fail_cf=frac * n_fail / n,
            exec_fail_cf=(1.0 - frac) * n_fail / n,
            cf_n=int(len(pick)),
            cf_div_agree=agree / len(pick),
        )
    return out

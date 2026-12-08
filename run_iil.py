"""Robot-gated interactive imitation learning loop (BC, LANG, ACT, RANDOM-*)."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import json
import os

import numpy as np
import torch

from attribution import evaluate_policy_attributed
from collect_demos import build_chunks_within_subgoal
from envs import NONE_SUBGOAL, TASK_IDS, VARIANTS, get_max_steps, make_env
from expert import LanguageOracle, ScriptedPickPlaceExpert
from gate import GateThresholds
from models import HierarchicalAgent
from train_bc import (
    set_seed,
    train_on_datasets,
    unpack_demo_datasets,
)

CHANNELS = ("bc", "lang", "act", "act_label", "random_lang", "random_act", "route")
# Channels whose first payment on a query is a cost-1 language label.
LANG_FIRST = ("lang", "random_lang", "route")
EVENT_FIELDS = (
    "round", "episode", "step", "u_h", "u_l", "gate_h", "gate_l",
    "z_learner", "z_true", "z_answer", "action", "k_steps", "cost",
    "vlm_latency_s", "vlm_parse_ok",
)


def counterfactual_would_fail(
    cf_env,
    snap: dict,
    agent: HierarchicalAgent,
    prev_z: str,
) -> bool:
    """Roll out unassisted learner from saved state to test if query prevented failure."""
    cu = cf_env.unwrapped
    cu.load_snapshot(snap)
    obs = cu.get_obs()
    max_steps = get_max_steps(cf_env)
    steps = int(cu.elapsed_steps[0].item())
    active_z: str | None = None

    while steps < max_steps:
        if active_z is not None and cu.is_subgoal_achieved(active_z):
            prev_z = active_z
        state = obs[0].float().cpu()
        active_z, _ = agent.predict_subgoal(state, cu.instruction, prev_z)
        chunk = agent.sample_chunk(state, active_z)
        for k in range(agent.exec_steps):
            obs, _, term, trunc, info = cu.step(chunk[k].cpu().numpy())
            steps += 1
            if bool(info["success"][0].item()):
                return False
            if cu.is_subgoal_achieved(active_z):
                prev_z = active_z
                break
            if bool(term[0]) or bool(trunc[0]) or steps >= max_steps:
                return True
    return True


@dataclass
class Takeover:
    """Outcome of one expert action takeover."""

    obs: torch.Tensor
    steps: int  # episode step counter after the takeover
    k_steps: int  # expert steps actually executed (cost = fixed + lam * k_steps)
    subgoal_done: bool
    episode_done: bool
    states: list[torch.Tensor] = field(default_factory=list)
    z_idxs: list[int] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)


def takeover_step_budget(
    round_budget: float, spent: float, lam: float, k_max: int, fixed_cost: float = 1.0
) -> int:
    """Max expert steps affordable after paying `fixed_cost` on top of `spent`."""
    if lam <= 0.0:
        return k_max
    return min(k_max, int((round_budget - spent - fixed_cost + 1e-9) // lam))


def expert_takeover(
    env,
    obs,
    act_expert: ScriptedPickPlaceExpert,
    agent: HierarchicalAgent,
    z_star: str,
    k_budget: int,
    steps: int,
    max_steps: int,
) -> Takeover:
    """Let the scripted expert drive toward `z_star` for at most `k_budget` steps.

    Keeps `z_star` fixed for the takeover so pick takeovers label the full grasp +
    lift trajectory up to `is_picked` (whereas `oracle_subgoal()` flips as soon as
    `held == color`), and place takeovers keep `_act_place`'s settle-retract guard.
    Stops early when `z_star` is achieved, the task succeeds, or the episode ends.
    """
    u = env.unwrapped
    act_expert.reset()
    z_idx = agent.subgoal_to_idx[z_star]
    tk = Takeover(obs=obs, steps=steps, k_steps=0, subgoal_done=False, episode_done=False)
    while tk.k_steps < k_budget and tk.steps < max_steps:
        a_star = act_expert.act(env, z_star)
        tk.states.append(tk.obs[0].float().cpu())
        tk.z_idxs.append(z_idx)
        tk.actions.append(a_star)
        tk.obs, _, term, trunc, info = env.step(a_star)
        tk.steps += 1
        tk.k_steps += 1
        if bool(info["success"][0].item()):
            tk.episode_done = True
            break
        if u.is_subgoal_achieved(z_star):
            tk.subgoal_done = True
            break
        if bool(term[0]) or bool(trunc[0]):
            tk.episode_done = True
            break
    return tk


def run_interaction_round(
    env,
    cf_env,
    agent: HierarchicalAgent,
    gate: GateThresholds,
    lang_oracle: LanguageOracle,
    act_expert: ScriptedPickPlaceExpert,
    dh: dict,
    dl: dict,
    channel: str,
    round_budget: float,
    lam: float,
    k_max: int,
    random_prob: float,
    seed_base: int,
    episodes: int,
    cf_limit: int,
    rng: np.random.RandomState,
    pace: bool = True,
    sticky_lang: bool = True,
) -> dict[str, float]:
    """Collect one round of interactive rollouts and aggregate supervision into Dh/Dl."""
    u = env.unwrapped
    max_steps = get_max_steps(env)
    spent = 0.0
    queries = 0
    cf_checks, cf_true_positives = 0, 0

    new_dh_s, new_dh_g, new_dh_prev, new_dh_tgt = [], [], [], []
    new_dl_s, new_dl_z, new_dl_chunks = [], [], []
    events: list[dict] = []

    min_tk_steps = agent.exec_steps if lam > 0.0 else 0
    min_takeover_cost = 1.0 + lam * min_tk_steps

    def add_label(state: torch.Tensor, prev: str, z: str):
        """Queue a (state, instruction, prev subgoal) -> z example for D_h."""
        new_dh_s.append(state)
        new_dh_g.append(u.instruction)
        new_dh_prev.append(agent.encode_prev_subgoal(prev))
        new_dh_tgt.append(agent.subgoal_to_idx[z])

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        act_expert.reset()
        prev_z = NONE_SUBGOAL
        active_z: str | None = None
        forced_z: str | None = None
        forced_steps = 0
        steps = 0
        # Linear carryover pacing: spread queries across episodes while letting
        # unused budget roll forward and full takeovers finish against round_budget.
        ep_budget_cap = (
            round_budget * (ep + 1) / max(episodes, 1) if pace else round_budget
        )

        while steps < max_steps:
            if active_z is not None and u.is_subgoal_achieved(active_z):
                prev_z = active_z
                if forced_z == active_z:
                    forced_z = None
                    forced_steps = 0
            if forced_z is not None and forced_steps >= k_max:
                forced_z = None
                forced_steps = 0

            state = obs[0].float().cpu()
            u_h = 0.0
            u_l = 0.0
            if forced_z is not None:
                active_z = forced_z
                chunk = agent.sample_chunk(state, active_z)
                can_query = False
            else:
                active_z, u_h = agent.predict_subgoal(state, u.instruction, prev_z)
                chunk = agent.sample_chunk(state, active_z)
                u_l = agent.diffusion_loss_score(state, active_z, chunk)

                if channel == "bc":
                    fire = False
                elif channel.startswith("random_"):
                    fire = bool(rng.rand() < random_prob)
                else:
                    fire = gate.should_query(u_h, u_l)

                min_query_cost = 1.0 if channel in LANG_FIRST else min_takeover_cost
                can_query = fire and (spent + min_query_cost <= ep_budget_cap + 1e-9)

            if can_query:
                if cf_env is not None and cf_checks < cf_limit:
                    snap = u.save_snapshot()
                    cf_checks += 1
                    if counterfactual_would_fail(cf_env, snap, agent, prev_z):
                        cf_true_positives += 1

                queries += 1
                z_true, _ = u.oracle_subgoal()
                event = {
                    "episode": ep,
                    "step": steps,
                    "u_h": round(float(u_h), 5),
                    "u_l": round(float(u_l), 5),
                    "gate_h": int(gate.query_high(u_h)),
                    "gate_l": int(gate.query_low(u_l)),
                    "z_learner": active_z,
                    "z_true": z_true,
                    "z_answer": "",
                    "action": "",
                    "k_steps": 0,
                    "cost": 0.0,
                    "vlm_latency_s": "",
                    "vlm_parse_ok": "",
                }

                def _query_lang() -> str:
                    if hasattr(lang_oracle, "query_from_views"):
                        ans = lang_oracle.query(env, z_learner=active_z)
                    else:
                        ans = lang_oracle.query(env)
                    meta = getattr(lang_oracle, "last_meta", None)
                    if meta:
                        event["vlm_latency_s"] = round(float(meta.get("vlm_latency_s", 0.0)), 4)
                        event["vlm_parse_ok"] = int(meta.get("vlm_parse_ok", 1))
                    return ans

                spent_before = spent
                takeover_z: str | None = None
                if channel in ("lang", "random_lang"):
                    z_star = _query_lang()
                    spent += 1.0
                    add_label(state, prev_z, z_star)
                    event.update(z_answer=z_star, action="lang")
                    active_z = z_star
                    chunk = agent.sample_chunk(state, active_z)
                    if sticky_lang:
                        forced_z = z_star
                        forced_steps = 0
                elif channel == "route":
                    # Language-first routing: always ask for z* (cost 1, label -> D_h).
                    # z* != z means a semantic error, so switch as in LANG. If z* == z
                    # but pi_l is still uncertain, language has ruled out a semantic
                    # error, so escalate to an expert takeover (+1 + lam*k).
                    z_star = _query_lang()
                    spent += 1.0
                    add_label(state, prev_z, z_star)
                    event["z_answer"] = z_star
                    if z_star != active_z:
                        event["action"] = "switch"
                        active_z = z_star
                        chunk = agent.sample_chunk(state, active_z)
                        if sticky_lang:
                            forced_z = z_star
                            forced_steps = 0
                    elif gate.query_low(u_l) and spent + min_takeover_cost <= round_budget + 1e-9:
                        event["action"] = "escalate"
                        # The expert executes the true subgoal even if z* was noisy.
                        takeover_z = z_true
                    else:
                        event["action"] = "confirm"
                else:
                    # Action takeover (act, random_act, act_label).
                    event["action"] = "takeover"
                    if channel == "act_label":
                        add_label(state, prev_z, z_true)
                    takeover_z = z_true

                if takeover_z is not None:
                    k_budget = takeover_step_budget(round_budget, spent, lam, k_max)
                    tk = expert_takeover(
                        env, obs, act_expert, agent, takeover_z, k_budget, steps, max_steps
                    )
                    obs, steps = tk.obs, tk.steps
                    if tk.subgoal_done:
                        prev_z = takeover_z
                        active_z = None
                    spent += 1.0 + lam * tk.k_steps
                    if tk.actions:
                        new_dl_s.append(torch.stack(tk.states, dim=0))
                        new_dl_z.extend(tk.z_idxs)
                        new_dl_chunks.append(
                            build_chunks_within_subgoal(tk.actions, tk.z_idxs, agent.horizon)
                        )
                    event["k_steps"] = tk.k_steps
                    event["cost"] = round(spent - spent_before, 4)
                    events.append(event)
                    if tk.episode_done or steps >= max_steps:
                        break
                    continue
                event["cost"] = round(spent - spent_before, 4)
                events.append(event)

            # Execute learner action chunk.
            done_ep = False
            chunk_steps = 0
            for k in range(agent.exec_steps):
                obs, _, term, trunc, info = env.step(chunk[k].cpu().numpy())
                steps += 1
                chunk_steps += 1
                if bool(info["success"][0].item()):
                    done_ep = True
                    break
                if u.is_subgoal_achieved(active_z):
                    prev_z = active_z
                    if forced_z == active_z:
                        forced_z = None
                        forced_steps = 0
                    break
                if bool(term[0]) or bool(trunc[0]) or steps >= max_steps:
                    done_ep = True
                    break
            if forced_z is not None:
                forced_steps += chunk_steps
            if done_ep:
                break

    if new_dh_s:
        dh["states"] = torch.cat([dh["states"], torch.stack(new_dh_s, dim=0)], dim=0)
        dh["instructions"].extend(new_dh_g)
        dh["prev_idxs"] = torch.cat(
            [dh["prev_idxs"], torch.tensor(new_dh_prev, dtype=torch.long)], dim=0
        )
        dh["target_idxs"] = torch.cat(
            [dh["target_idxs"], torch.tensor(new_dh_tgt, dtype=torch.long)], dim=0
        )
    if new_dl_s:
        dl["states"] = torch.cat([dl["states"], torch.cat(new_dl_s, dim=0)], dim=0)
        dl["z_idxs"] = torch.cat(
            [dl["z_idxs"], torch.tensor(new_dl_z, dtype=torch.long)], dim=0
        )
        dl["chunks"] = torch.cat([dl["chunks"], torch.cat(new_dl_chunks, dim=0)], dim=0)

    precision = cf_true_positives / cf_checks if cf_checks > 0 else float("nan")
    return {
        "round_cost": spent,
        "queries": queries,
        "query_precision": precision,
        "new_dh": len(new_dh_s),
        "new_dl": len(new_dl_z),
        "events": events,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=list(TASK_IDS.keys()), default="stack")
    p.add_argument("--variant", choices=list(VARIANTS), default="semantic")
    p.add_argument("--channel", choices=CHANNELS, required=True)
    p.add_argument("--budget", type=float, default=100.0)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--episodes_per_round", type=int, default=20)
    p.add_argument("--eval_episodes", type=int, default=100)
    p.add_argument("--k_max", type=int, default=45)
    p.add_argument(
        "--pace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pace round budget linearly across episodes with carryover.",
    )
    p.add_argument(
        "--sticky_lang",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hold language-corrected subgoals until achieved or k_max steps.",
    )
    p.add_argument(
        "--reinit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reinitialize modified level weights from scratch each round (vs warm-start).",
    )
    p.add_argument(
        "--finetune_lr_scale",
        type=float,
        default=0.5,
        help="LR multiplier when --no-reinit warm-start fine-tuning is used.",
    )
    p.add_argument(
        "--random_prob",
        type=float,
        default=-1.0,
        help="Random gate firing prob; <0 uses calibrated gate.fire_rate.",
    )
    p.add_argument("--oracle_noise", type=float, default=0.0)
    p.add_argument(
        "--lang_supervisor",
        choices=["oracle", "vlm"],
        default="oracle",
        help="Language supervisor backend: privileged simulator oracle or visual VLM.",
    )
    p.add_argument(
        "--vlm_model",
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="HuggingFace model ID for --lang_supervisor vlm.",
    )
    p.add_argument(
        "--vlm_url",
        default=None,
        help="Optional shared local VLM server URL (e.g. http://127.0.0.1:8765).",
    )
    p.add_argument(
        "--vlm_api_base",
        default=None,
        help="Optional OpenAI-compatible/Gemini API base URL (uses VLM_API_KEY/OPENAI_API_KEY/GEMINI_API_KEY).",
    )
    p.add_argument(
        "--vlm_views",
        default="front_view,top_view",
        help="Comma-separated human render camera views for VLM.",
    )
    p.add_argument(
        "--vlm_layout",
        choices=["stitched", "separate"],
        default="stitched",
        help="Pass multiple camera views stitched side-by-side or as separate images.",
    )
    p.add_argument(
        "--vlm_candidate_scope",
        choices=["full", "relevant"],
        default="full",
        help="Show full vocab Z or instruction-relevant subset to VLM.",
    )
    p.add_argument(
        "--vlm_cot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Request brief visual reasoning lines before Choice letter.",
    )
    p.add_argument(
        "--vlm_gripper_hint",
        choices=["none", "binary", "color"],
        default="none",
        help="Optional proprioceptive gripper hint in VLM prompt (none, binary, color).",
    )
    p.add_argument(
        "--vlm_save_images",
        type=int,
        default=20,
        help="Max annotated query images saved under out_dir/vlm_debug (0 disables).",
    )
    p.add_argument("--steps_h", type=int, default=1000)
    p.add_argument("--steps_l", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--cf_samples_per_round", type=int, default=8)
    p.add_argument(
        "--attr_cf_max",
        type=int,
        default=100,
        help="Failed eval episodes re-run with oracle pi_h (round 0 and final round).",
    )
    p.add_argument(
        "--attr_cf_every_round",
        action="store_true",
        help="Also run the counterfactual attribution on intermediate rounds.",
    )
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--demos", default=None)
    p.add_argument("--bc_dir", default=None)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--text_mode", choices=["clip", "hash"], default="clip")
    p.add_argument("--sim_backend", default="physx_cpu")
    p.add_argument(
        "--render_backend",
        default="none",
        help="ManiSkill render backend (none, auto, gpu, cpu). Auto-promoted to 'auto' for VLM.",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    set_seed(args.seed)
    rng = np.random.RandomState(args.seed + 999)
    demos_path = args.demos or f"data/demos_{args.task}_{args.variant}.pt"
    bc_dir = args.bc_dir or f"checkpoints/{args.task}_{args.variant}_seed{args.seed}"
    if args.lang_supervisor == "vlm":
        hint_sfx = (
            "_grip" if args.vlm_gripper_hint == "binary"
            else ("_held" if args.vlm_gripper_hint == "color" else "")
        )
        sup_suffix = f"_vlm{hint_sfx}"
    elif args.oracle_noise > 0.0:
        sup_suffix = f"_noise{args.oracle_noise:g}"
    else:
        sup_suffix = ""
    out_dir = args.out_dir or (
        f"results/{args.task}_{args.variant}/{args.channel}{sup_suffix}_lam{args.lam:g}_B{args.budget:g}/seed{args.seed}"
    )
    csv_path = os.path.join(out_dir, "metrics.csv")
    if args.skip_existing and os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            if sum(1 for _ in csv.DictReader(f)) >= args.rounds + 1:
                print(f"Skipping completed run: {csv_path}")
                return
    os.makedirs(out_dir, exist_ok=True)

    raw = torch.load(demos_path, map_location="cpu", weights_only=True)
    dh, dl = unpack_demo_datasets(raw)
    agent = HierarchicalAgent.load(
        os.path.join(bc_dir, "bc_ckpt.pt"),
        text_mode=args.text_mode,
        device=args.device,
    )
    gate = GateThresholds.load(os.path.join(bc_dir, "thresholds.json"))
    random_prob = gate.fire_rate if args.random_prob < 0.0 else args.random_prob

    needs_vlm = args.lang_supervisor == "vlm" and args.channel in LANG_FIRST
    render_backend = args.render_backend
    if needs_vlm and render_backend == "none":
        render_backend = "auto"

    env = make_env(
        args.task,
        variant=args.variant,
        sim_backend=args.sim_backend,
        render_backend=render_backend,
    )
    cf_env = (
        make_env(
            args.task,
            variant=args.variant,
            sim_backend=args.sim_backend,
            render_backend="none",
        )
        if args.cf_samples_per_round > 0 and args.channel != "bc"
        else None
    )
    if needs_vlm:
        from vlm_expert import VLMOracle

        vlm_views = tuple(v.strip() for v in args.vlm_views.split(",") if v.strip())
        lang_oracle = VLMOracle(
            agent.vocab,
            model_id=args.vlm_model,
            server_url=args.vlm_url,
            api_base=args.vlm_api_base,
            views=vlm_views,
            layout=args.vlm_layout,
            candidate_scope=args.vlm_candidate_scope,
            cot=args.vlm_cot,
            gripper_hint=args.vlm_gripper_hint,
            device=args.device,
            save_image_dir=(
                os.path.join(out_dir, "vlm_debug") if args.vlm_save_images > 0 else None
            ),
            save_max_images=args.vlm_save_images,
        )
        supervisor_tag = lang_oracle.tag
    else:
        lang_oracle = LanguageOracle(
            agent.vocab, noise_p=args.oracle_noise, seed=args.seed + 77
        )
        supervisor_tag = "oracle"
    act_expert = ScriptedPickPlaceExpert()
    fields = [
        "task",
        "variant",
        "channel",
        "supervisor",
        "lam",
        "budget",
        "oracle_noise",
        "seed",
        "round",
        "cum_cost",
        "queries",
        "query_precision",
        "success",
        "semantic_fail_rate",
        "exec_fail_rate",
        "sem_fail_div",
        "exec_fail_div",
        "sem_fail_cf",
        "exec_fail_cf",
        "cf_n",
        "cf_div_agree",
        "dh_size",
        "dl_size",
    ]

    cum_cost = 0.0
    total_queries = 0
    all_events: list[dict] = []
    # v2: attributed evaluation. Older eval0_n*.json caches lack the new columns
    # and may belong to a different checkpoint, so they are not reused.
    eval0_cache = os.path.join(bc_dir, f"eval0_n{args.eval_episodes}_v2.json")
    if os.path.exists(eval0_cache):
        with open(eval0_cache, "r", encoding="utf-8") as f:
            eval0 = json.load(f)
    else:
        eval0 = evaluate_policy_attributed(
            env, agent, n_episodes=args.eval_episodes, seed_offset=20000,
            cf_max=args.attr_cf_max,
        )
        tmp_cache = f"{eval0_cache}.{os.getpid()}"
        with open(tmp_cache, "w", encoding="utf-8") as f:
            json.dump(eval0, f)
        os.replace(tmp_cache, eval0_cache)
    rows = [
        {
            "task": args.task,
            "variant": args.variant,
            "channel": args.channel,
            "supervisor": supervisor_tag,
            "lam": args.lam,
            "budget": args.budget,
            "oracle_noise": args.oracle_noise,
            "seed": args.seed,
            "round": 0,
            "cum_cost": 0.0,
            "queries": 0,
            "query_precision": float("nan"),
            **eval0,
            "dh_size": len(dh["target_idxs"]),
            "dl_size": len(dl["z_idxs"]),
        }
    ]
    print(f"[Round 0/{args.rounds}] sup={supervisor_tag} cost=0.0 success={eval0['success']:.3f}")

    round_share = args.budget / max(args.rounds, 1)
    for r in range(1, args.rounds + 1):
        if args.channel == "bc":
            r_stats = {"round_cost": 0.0, "queries": 0, "query_precision": float("nan")}
            eval_r = eval0
        else:
            r_stats = run_interaction_round(
                env=env,
                cf_env=cf_env,
                agent=agent,
                gate=gate,
                lang_oracle=lang_oracle,
                act_expert=act_expert,
                dh=dh,
                dl=dl,
                channel=args.channel,
                round_budget=round_share,
                lam=args.lam,
                k_max=args.k_max,
                random_prob=random_prob,
                seed_base=30000 + args.seed * 1000 + r * 100,
                episodes=args.episodes_per_round,
                cf_limit=args.cf_samples_per_round,
                rng=rng,
                pace=args.pace,
                sticky_lang=args.sticky_lang,
            )
            cum_cost += r_stats["round_cost"]
            total_queries += int(r_stats["queries"])
            all_events.extend({"round": r, **e} for e in r_stats["events"])
            train_h = r_stats["new_dh"] > 0
            train_l = r_stats["new_dl"] > 0
            if train_h or train_l:
                train_on_datasets(
                    agent,
                    dh,
                    dl,
                    steps_h=args.steps_h,
                    steps_l=args.steps_l,
                    batch_size=args.batch_size,
                    reinit=args.reinit,
                    train_h=train_h,
                    train_l=train_l,
                    lr_scale=1.0 if args.reinit else args.finetune_lr_scale,
                )
            n_eval = (
                args.eval_episodes
                if r == args.rounds
                else min(args.eval_episodes, 50)
            )
            eval_r = evaluate_policy_attributed(
                env, agent, n_episodes=n_eval, seed_offset=20000,
                cf_max=args.attr_cf_max if (r == args.rounds or args.attr_cf_every_round) else 0,
            )

        row = {
            "task": args.task,
            "variant": args.variant,
            "channel": args.channel,
            "supervisor": supervisor_tag,
            "lam": args.lam,
            "budget": args.budget,
            "oracle_noise": args.oracle_noise,
            "seed": args.seed,
            "round": r,
            "cum_cost": round(cum_cost, 4),
            "queries": total_queries,
            "query_precision": r_stats["query_precision"],
            **eval_r,
            "dh_size": len(dh["target_idxs"]),
            "dl_size": len(dl["z_idxs"]),
        }
        rows.append(row)
        print(
            f"[Round {r}/{args.rounds}] cost={cum_cost:.1f} queries={total_queries} "
            f"prec={r_stats['query_precision']:.2f} success={eval_r['success']:.3f} "
            f"(sem_fail={eval_r['semantic_fail_rate']:.2f}, exec_fail={eval_r['exec_fail_rate']:.2f}; "
            f"root-cause sem={eval_r.get('sem_fail_div', float('nan')):.2f}, "
            f"lang-fixable={eval_r.get('sem_fail_cf', float('nan')):.2f})"
        )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if args.channel != "bc":
        with open(os.path.join(out_dir, "queries.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=EVENT_FIELDS)
            writer.writeheader()
            writer.writerows(all_events)
    if needs_vlm and hasattr(lang_oracle, "stats"):
        vlm_summary = lang_oracle.stats.summary()
        with open(os.path.join(out_dir, "vlm_stats.json"), "w", encoding="utf-8") as f:
            json.dump(vlm_summary, f, indent=2)
        print(f"VLM stats: {json.dumps(vlm_summary)}")
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)
    agent.save(os.path.join(out_dir, "final_ckpt.pt"))

    env.close()
    if cf_env is not None:
        cf_env.close()


if __name__ == "__main__":
    main()

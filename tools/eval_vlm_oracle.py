"""Offline VLM supervisor benchmark on real robot-gated query states.

Mode 1 (capture + eval): loads existing BC checkpoints + calibrated gate
thresholds across `{stack, sort} x {semantic, exec}`, rolls out the BC policy,
captures up to `--queries_per_variant` states where the gate fires, saves the
reusable image benchmark to `--out_dir/dataset`, and scores `VLMOracle` against
`oracle_subgoal()`.

Mode 2 (offline re-eval): pass `--dataset_dir <dir>` to evaluate new VLM models,
views, candidate scopes, or CoT settings on the exact same captured states
without re-running ManiSkill3.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vlm_expert import DEFAULT_VLM_MODEL, GRIPPER_HINT_MODES, VLMOracle  # noqa: E402


def collect_gated_dataset(
    tasks_variants: list[tuple[str, str]],
    ckpt_root: str,
    seed: int,
    queries_per_variant: int,
    views: tuple[str, ...],
    render_backend: str,
    sim_backend: str,
    text_mode: str,
    device: str,
    dataset_dir: str,
) -> list[dict]:
    """Roll out BC checkpoints and save rendered images + ground truth on gated queries."""
    from envs import NONE_SUBGOAL, get_max_steps, make_env
    from gate import GateThresholds
    from models import HierarchicalAgent

    os.makedirs(os.path.join(dataset_dir, "images"), exist_ok=True)
    records: list[dict] = []
    rec_id = 0

    for task, variant in tasks_variants:
        bc_dir = os.path.join(ckpt_root, f"{task}_{variant}_seed{seed}")
        ckpt_path = os.path.join(bc_dir, "bc_ckpt.pt")
        thresh_path = os.path.join(bc_dir, "thresholds.json")
        if not (os.path.exists(ckpt_path) and os.path.exists(thresh_path)):
            print(f"[SKIP] missing BC checkpoint or thresholds in {bc_dir}")
            continue

        agent = HierarchicalAgent.load(ckpt_path, text_mode=text_mode, device=device)
        gate = GateThresholds.load(thresh_path)
        env = make_env(
            task, variant=variant, sim_backend=sim_backend, render_backend=render_backend
        )
        u = env.unwrapped
        max_steps = get_max_steps(env)

        collected = 0
        ep = 0
        while collected < queries_per_variant and ep < 40:
            obs, _ = env.reset(seed=40000 + ep)
            ep += 1
            prev_z = NONE_SUBGOAL
            active_z: str | None = None
            steps = 0
            while steps < max_steps and collected < queries_per_variant:
                if active_z is not None and u.is_subgoal_achieved(active_z):
                    prev_z = active_z
                state = obs[0].float().cpu()
                active_z, u_h = agent.predict_subgoal(state, u.instruction, prev_z)
                chunk = agent.sample_chunk(state, active_z)
                u_l = agent.diffusion_loss_score(state, active_z, chunk)

                if gate.should_query(u_h, u_l):
                    z_true, _ = u.oracle_subgoal()
                    rendered = u.render_views(views)
                    img_paths = {}
                    for v_name, arr in rendered.items():
                        rel = os.path.join("images", f"{rec_id:04d}_{task}_{variant}_{v_name}.png")
                        Image.fromarray(arr).save(os.path.join(dataset_dir, rel))
                        img_paths[v_name] = rel
                    records.append(
                        {
                            "id": rec_id,
                            "task": task,
                            "variant": variant,
                            "episode": ep - 1,
                            "step": steps,
                            "instruction": u.instruction,
                            "vocab": list(u.vocab),
                            "z_learner": active_z,
                            "z_true": z_true,
                            "held_true": u.grasped_color(),
                            "u_h": round(float(u_h), 5),
                            "u_l": round(float(u_l), 5),
                            "gate_h": int(gate.query_high(u_h)),
                            "gate_l": int(gate.query_low(u_l)),
                            "images": img_paths,
                        }
                    )
                    rec_id += 1
                    collected += 1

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
        env.close()
        print(f"[CAPTURE] {task}/{variant}: captured {collected} gated queries over {ep} eps")

    manifest_path = os.path.join(dataset_dir, "manifest.jsonl")
    with open(manifest_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return records


def load_dataset(dataset_dir: str) -> list[dict]:
    manifest_path = os.path.join(dataset_dir, "manifest.jsonl")
    with open(manifest_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_vlm_on_records(
    records: list[dict],
    dataset_dir: str,
    oracle: VLMOracle,
    out_dir: str,
) -> dict:
    """Run VLMOracle on captured records and write summary JSON + Markdown report."""
    os.makedirs(out_dir, exist_ok=True)
    by_tv: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_verb: dict[str, list[int]] = defaultdict(list)
    error_pairs: Counter[tuple[str, str]] = Counter()
    detailed: list[dict] = []

    for rec in records:
        views = {
            v_name: np.asarray(
                Image.open(os.path.join(dataset_dir, rel)).convert("RGB"), dtype=np.uint8
            )
            for v_name, rel in rec["images"].items()
            if v_name in oracle.views
        }
        pred = oracle.query_from_views(
            views=views,
            instruction=rec["instruction"],
            vocab=rec["vocab"],
            z_true=rec["z_true"],
            z_learner=rec.get("z_learner", ""),
            held_color=rec.get("held_true"),
        )
        ok = int(pred == rec["z_true"])
        verb = rec["z_true"].split()[0]
        by_verb[verb].append(ok)
        if not ok:
            error_pairs[(rec["z_true"], pred)] += 1
        row = {
            "id": rec["id"],
            "task": rec["task"],
            "variant": rec["variant"],
            "instruction": rec["instruction"],
            "z_learner": rec.get("z_learner", ""),
            "z_true": rec["z_true"],
            "z_pred": pred,
            "correct": ok,
            "held_true": rec.get("held_true"),
            **oracle.last_meta,
        }
        by_tv[(rec["task"], rec["variant"])].append(row)
        detailed.append(row)

    summary = {
        "model": oracle.model_id,
        "views": list(oracle.views),
        "layout": oracle.layout,
        "candidate_scope": oracle.candidate_scope,
        "cot": oracle.cot,
        "gripper_hint": oracle.gripper_hint,
        **oracle.stats.summary(),
        "by_variant": {},
        "by_verb": {
            v: round(float(np.mean(xs)), 4) for v, xs in sorted(by_verb.items())
        },
        "top_confusions": [
            {"z_true": a, "z_pred": b, "count": c}
            for (a, b), c in error_pairs.most_common(12)
        ],
    }

    md = [
        f"# Offline VLM Supervisor Benchmark ({oracle.model_id})",
        "",
        f"- Views: `{','.join(oracle.views)}` (`{oracle.layout}`), scope=`{oracle.candidate_scope}`, cot=`{oracle.cot}`, gripper_hint=`{oracle.gripper_hint}`",
        f"- Overall accuracy: **{summary['vlm_acc']:.3f}** (implied matched uniform noise p ≈ **{1.0 - summary['vlm_acc']:.3f}**)",
        f"- Parse failure rate: {summary['vlm_parse_fail_rate']:.3f} | Mean latency: **{summary['vlm_mean_latency_s']:.3f}s/query**",
        "",
        "## Accuracy by Task & Variant",
        "",
        "| Task | Variant | N | VLM Acc | Implied Noise p | Learner z != z* | VLM Acc on Wrong z | Mean Latency (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for (task, variant), rows in sorted(by_tv.items()):
        acc = float(np.mean([r["correct"] for r in rows]))
        lat = float(np.mean([r["vlm_latency_s"] for r in rows]))
        wrong_rows = [r for r in rows if r["z_learner"] != r["z_true"]]
        wrong_frac = len(wrong_rows) / max(len(rows), 1)
        acc_on_wrong = (
            float(np.mean([r["correct"] for r in wrong_rows]))
            if wrong_rows
            else float("nan")
        )
        summary["by_variant"][f"{task}/{variant}"] = {
            "n": len(rows),
            "acc": round(acc, 4),
            "implied_noise_p": round(1.0 - acc, 4),
            "learner_wrong_frac": round(wrong_frac, 4),
            "acc_on_learner_wrong": round(acc_on_wrong, 4) if wrong_rows else None,
            "mean_latency_s": round(lat, 4),
        }
        md.append(
            f"| {task} | {variant} | {len(rows)} | {acc:.3f} | {1.0 - acc:.3f} "
            f"| {wrong_frac:.2f} | {acc_on_wrong:.3f} | {lat:.3f} |"
        )

    md.extend(["", "## Accuracy by True Subgoal Verb", ""])
    for v, acc in sorted(summary["by_verb"].items()):
        md.append(f"- `{v}` (n={len(by_verb[v])}): **{acc:.3f}**")

    if summary["top_confusions"]:
        md.extend(["", "## Top Visual Confusions (z_true -> z_pred)", ""])
        for item in summary["top_confusions"]:
            md.append(f"- `{item['z_true']}` -> `{item['z_pred']}`: {item['count']}")

    with open(os.path.join(out_dir, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for row in detailed:
            f.write(json.dumps(row) + "\n")
    with open(os.path.join(out_dir, "vlm_eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "vlm_eval_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_root", default="checkpoints")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--queries_per_variant", type=int, default=50)
    p.add_argument("--dataset_dir", default=None, help="Existing captured dataset dir (skips sim).")
    p.add_argument("--collect_only", action="store_true")
    p.add_argument("--out_dir", default="results/vlm_eval")
    p.add_argument("--vlm_model", default=DEFAULT_VLM_MODEL)
    p.add_argument("--vlm_url", default=None)
    p.add_argument(
        "--vlm_api_base",
        default=None,
        help="Optional OpenAI-compatible/Gemini API base URL.",
    )
    p.add_argument(
        "--tasks_variants",
        default="stack:semantic,stack:exec,sort:semantic,sort:exec",
        help="Comma-separated task:variant pairs to capture (e.g. clear_stack:mixed,drawer:mixed).",
    )
    p.add_argument("--vlm_views", default="front_view,top_view")
    p.add_argument("--vlm_layout", choices=["stitched", "separate"], default="stitched")
    p.add_argument("--vlm_candidate_scope", choices=["full", "relevant"], default="full")
    p.add_argument("--vlm_cot", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--vlm_gripper_hint",
        choices=list(GRIPPER_HINT_MODES),
        default="none",
        help="Optional gripper-state hint in VLM prompt: none, binary (closed/empty), or color (held cube color).",
    )
    p.add_argument("--save_max_images", type=int, default=40)
    p.add_argument("--render_backend", default="auto")
    p.add_argument("--sim_backend", default="physx_cpu")
    p.add_argument("--text_mode", choices=["clip", "hash"], default="clip")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    views = tuple(v.strip() for v in args.vlm_views.split(",") if v.strip())
    dataset_dir = args.dataset_dir or os.path.join(args.out_dir, "dataset")

    if args.dataset_dir and os.path.exists(os.path.join(dataset_dir, "manifest.jsonl")):
        records = load_dataset(dataset_dir)
    else:
        import torch

        dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        pairs = [
            tuple(item.strip().split(":", 1))
            for item in args.tasks_variants.split(",")
            if ":" in item
        ]
        records = collect_gated_dataset(
            pairs,
            ckpt_root=args.ckpt_root,
            seed=args.seed,
            queries_per_variant=args.queries_per_variant,
            views=views,
            render_backend=args.render_backend,
            sim_backend=args.sim_backend,
            text_mode=args.text_mode,
            device=dev,
            dataset_dir=dataset_dir,
        )

    if args.collect_only:
        print(f"Captured {len(records)} gated states in {dataset_dir}.")
        return

    oracle = VLMOracle(
        vocab=[],
        model_id=args.vlm_model,
        server_url=args.vlm_url,
        api_base=args.vlm_api_base,
        views=views,
        layout=args.vlm_layout,
        candidate_scope=args.vlm_candidate_scope,
        cot=args.vlm_cot,
        gripper_hint=args.vlm_gripper_hint,
        device=args.device,
        save_image_dir=os.path.join(args.out_dir, "debug_images") if args.save_max_images > 0 else None,
        save_max_images=args.save_max_images,
    )
    evaluate_vlm_on_records(records, dataset_dir, oracle, args.out_dir)


if __name__ == "__main__":
    main()

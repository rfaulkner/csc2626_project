"""Aggregate Week 3-4 IIL runs (IQM, 95% CI, AUC, Welch t-test) & render plots."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

LAM_INVARIANT = ("bc", "lang", "random_lang")
CHANNEL_ORDER = ("bc", "lang", "act", "act_label", "random_lang", "random_act", "route")
MAIN_CHANNELS = ("bc", "lang", "act", "act_label", "route")
ROUTE_ACTIONS = ("switch", "confirm", "escalate")


def channel_key(row: dict) -> str:
    """Channel name, tagged with supervisor/noise (e.g. lang@p0.2, lang@vlm, lang@vlm_grip)."""
    sup = str(row.get("supervisor") or "oracle").strip()
    if sup.startswith("vlm_grip"):
        return f"{row['channel']}@vlm_grip"
    if sup.startswith("vlm_held"):
        return f"{row['channel']}@vlm_held"
    if sup.startswith("vlm"):
        return f"{row['channel']}@vlm"
    noise = float(row.get("oracle_noise") or 0.0)
    return f"{row['channel']}@p{noise:g}" if noise > 0.0 else row["channel"]


def base_channel(ch: str) -> str:
    return ch.split("@", 1)[0]


def noise_of(ch: str) -> float:
    if "@p" not in ch:
        return 0.0
    return float(ch.split("@p", 1)[1])


def is_vlm_channel(ch: str) -> bool:
    return "@vlm" in ch


def iqm(values: np.ndarray) -> float:
    if len(values) < 4:
        return float(np.mean(values))
    q25, q75 = np.percentile(values, [25, 75])
    mid = values[(values >= q25) & (values <= q75)]
    return float(np.mean(mid)) if len(mid) else float(np.mean(values))


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    if len(values) <= 1:
        v = float(values[0]) if len(values) else float("nan")
        return v, v
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def normalized_auc(costs: list[float], succs: list[float], budget: float) -> float:
    xs = np.minimum(np.array(costs, dtype=np.float64), budget)
    ys = np.array(succs, dtype=np.float64)
    if budget <= 0 or len(xs) < 2:
        return float(ys[-1])
    if xs[-1] < budget:
        xs = np.append(xs, budget)
        ys = np.append(ys, ys[-1])
    return float(np.sum(0.5 * (ys[:-1] + ys[1:]) * np.diff(xs)) / budget)


def load_runs(results_root: str) -> dict[tuple, dict[int, list[dict]]]:
    grouped: dict[tuple, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    pattern = os.path.join(results_root, "**", "metrics.csv")
    for path in sorted(glob.glob(pattern, recursive=True)):
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (
                    row["task"],
                    row["variant"],
                    channel_key(row),
                    float(row["lam"]),
                    float(row["budget"]),
                )
                grouped[key][int(row["seed"])].append(row)
    for seeds in grouped.values():
        for s in seeds:
            seeds[s].sort(key=lambda r: int(r["round"]))

    # Broadcast lambda-invariant runs (bc, lang, random_lang at lam=0, with or
    # without oracle noise) across all lambdas for the same (task, variant, budget).
    lams_by_tvb: dict[tuple, set[float]] = defaultdict(set)
    invariant_by_tvb: dict[tuple, set[str]] = defaultdict(set)
    for tk, vr, ch, lm, bg in list(grouped.keys()):
        lams_by_tvb[(tk, vr, bg)].add(lm)
        if base_channel(ch) in LAM_INVARIANT and lm == 0.0:
            invariant_by_tvb[(tk, vr, bg)].add(ch)
    for (tk, vr, bg), lams in lams_by_tvb.items():
        for ch in invariant_by_tvb[(tk, vr, bg)]:
            src = grouped.get((tk, vr, ch, 0.0, bg))
            if not src:
                continue
            for lm in lams:
                if (tk, vr, ch, lm, bg) not in grouped:
                    grouped[(tk, vr, ch, lm, bg)] = src
    return grouped


def plot_cost_curves(grouped: dict, out_dir: str):
    panels = sorted({(k[0], k[1], k[3], k[4]) for k in grouped})
    for task, variant, lam, budget in panels:
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        for ch in CHANNEL_ORDER:
            seed_runs = grouped.get((task, variant, ch, lam, budget))
            if not seed_runs:
                continue
            n_rounds = min(len(r) for r in seed_runs.values())
            mean_c = np.mean(
                [[float(r[i]["cum_cost"]) for i in range(n_rounds)] for r in seed_runs.values()],
                axis=0,
            )
            if ch == "bc":
                mean_c = np.linspace(0.0, budget, n_rounds)
            succ_mat = np.array(
                [[float(r[i]["success"]) for i in range(n_rounds)] for r in seed_runs.values()]
            )
            mean_s = succ_mat.mean(axis=0)
            lo_s = np.array([bootstrap_ci(succ_mat[:, i])[0] for i in range(n_rounds)])
            hi_s = np.array([bootstrap_ci(succ_mat[:, i])[1] for i in range(n_rounds)])
            ls = "--" if ch.startswith("random") or ch == "bc" else "-"
            ax.plot(mean_c, mean_s, marker="o", linestyle=ls, label=ch.upper())
            if len(seed_runs) > 1 and ch != "bc":
                ax.fill_between(mean_c, lo_s, hi_s, alpha=0.18)
        ax.set_xlabel("Cumulative Supervision Cost")
        ax.set_ylabel("Eval Success Rate")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"{task} ({variant}) — λ={lam:g}, B={budget:g}")
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(
            os.path.join(out_dir, f"curve_{task}_{variant}_lam{lam:g}_B{budget:g}.png"),
            dpi=160,
        )
        plt.close(fig)


def _ordered_variants(variants: set[str]) -> list[str]:
    pref = ["semantic", "exec", "mixed"]
    ordered = [v for v in pref if v in variants]
    ordered.extend(sorted(v for v in variants if v not in pref))
    return ordered or ["semantic", "exec"]


def plot_lambda_sweeps(summary_by_key: dict, out_dir: str):
    tb_pairs = sorted({(k[0], k[3]) for k in summary_by_key})
    for task, budget in tb_pairs:
        lams = sorted({k[2] for k in summary_by_key if k[0] == task and k[3] == budget})
        if len(lams) < 2:
            continue
        variants = _ordered_variants({k[1] for k in summary_by_key if k[0] == task and k[3] == budget})
        fig, axes = plt.subplots(1, len(variants), figsize=(4.4 * len(variants), 3.5), sharey=True)
        axes_list = [axes] if len(variants) == 1 else list(axes)
        for ax, variant in zip(axes_list, variants):
            for ch in MAIN_CHANNELS:
                xs, ys, los, his = [], [], [], []
                for lm in lams:
                    row = summary_by_key.get((task, variant, lm, budget, ch))
                    if row:
                        xs.append(lm)
                        ys.append(row["final_iqm"])
                        los.append(row["ci95_lo"])
                        his.append(row["ci95_hi"])
                if xs:
                    ls = "--" if ch == "bc" else "-"
                    ax.plot(xs, ys, marker="o", linestyle=ls, label=ch.upper())
                    ax.fill_between(xs, los, his, alpha=0.15)
            ax.set_title(f"{task} — {variant}")
            ax.set_xlabel("Takeover Step Cost Weight λ")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True, alpha=0.3)
        axes_list[0].set_ylabel("Final Success (IQM)")
        axes_list[-1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"lambda_sweep_{task}_B{budget:g}.png"), dpi=160)
        plt.close(fig)


def plot_failure_breakdowns(summary_by_key: dict, out_dir: str):
    tlb = sorted({(k[0], k[2], k[3]) for k in summary_by_key})
    for task, lam, budget in tlb:
        variants = _ordered_variants(
            {k[1] for k in summary_by_key if k[0] == task and k[2] == lam and k[3] == budget}
        )
        fig, axes = plt.subplots(1, len(variants), figsize=(4.2 * len(variants), 3.4), sharey=True)
        axes_list = [axes] if len(variants) == 1 else list(axes)
        any_bars = False
        for ax, variant in zip(axes_list, variants):
            chans, sems, execs = [], [], []
            for ch in MAIN_CHANNELS:
                row = summary_by_key.get((task, variant, lam, budget, ch))
                if row:
                    total_fail = row["semantic_fail"] + row["exec_fail"]
                    sem = row["sem_fail_div"] if not np.isnan(row["sem_fail_div"]) else row["semantic_fail"]
                    chans.append(ch.upper())
                    sems.append(sem)
                    execs.append(total_fail - sem)
            if chans:
                any_bars = True
                x = np.arange(len(chans))
                ax.bar(x, sems, width=0.55, label="Semantic fail (z ≠ z*)")
                ax.bar(x, execs, width=0.55, bottom=sems, label="Execution fail (z = z*)")
                ax.set_xticks(x)
                ax.set_xticklabels(chans, fontsize=8)
            ax.set_title(f"{task} ({variant}) — λ={lam:g}")
            ax.set_ylim(0.0, 1.02)
            ax.grid(True, axis="y", alpha=0.3)
        if any_bars:
            axes_list[0].set_ylabel("Failure Rate")
            axes_list[-1].legend(frameon=False, fontsize=8)
            fig.tight_layout()
            fig.savefig(
                os.path.join(out_dir, f"failure_breakdown_{task}_lam{lam:g}_B{budget:g}.png"),
                dpi=160,
            )
        plt.close(fig)


def plot_noise_sweeps(grouped: dict, summary_by_key: dict, out_dir: str):
    """Final success vs language-oracle noise p for LANG and ROUTE (one figure per task, λ, B).

    Each curve uses only the seeds present at every noise level (including p=0), so the
    points compare the same seeds even when the noise sweep ran fewer seeds than the main runs.
    """
    settings = sorted({(k[0], k[3], k[4]) for k in grouped if "@p" in k[2]})
    for task, lam, budget in settings:
        variants = _ordered_variants(
            {k[1] for k in grouped if k[0] == task and k[3] == lam and k[4] == budget}
        )
        fig, axes = plt.subplots(1, len(variants), figsize=(4.4 * len(variants), 3.5), sharey=True)
        axes_list = [axes] if len(variants) == 1 else list(axes)
        for ax, variant in zip(axes_list, variants):
            for base in ("lang", "route"):
                conds = {
                    noise_of(k[2]): runs
                    for k, runs in grouped.items()
                    if (k[0], k[1], k[3], k[4]) == (task, variant, lam, budget)
                    and base_channel(k[2]) == base
                    and not is_vlm_channel(k[2])
                }
                if not conds:
                    continue
                common = sorted(set.intersection(*(set(runs) for runs in conds.values())))
                if not common:
                    continue
                xs = sorted(conds)
                vals = [np.array([float(conds[p][s][-1]["success"]) for s in common]) for p in xs]
                cis = [bootstrap_ci(v) for v in vals]
                ax.plot(xs, [v.mean() for v in vals], marker="o", label=f"{base.upper()} (n={len(common)})")
                ax.fill_between(xs, [c[0] for c in cis], [c[1] for c in cis], alpha=0.15)
            ref = summary_by_key.get((task, variant, lam, budget, "act"))
            if ref:
                ax.axhline(ref["final_mean"], color="gray", linestyle=":", label="ACT (p=0)")
            ax.set_title(f"{task} — {variant}")
            ax.set_xlabel("Language Oracle Noise p")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True, alpha=0.3)
        axes_list[0].set_ylabel("Final Success (mean)")
        axes_list[-1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"noise_sweep_{task}_lam{lam:g}_B{budget:g}.png"), dpi=160)
        plt.close(fig)


def is_recovery_switch(z_learner: str, z_true: str) -> bool:
    """Learner wants to place/stack but the oracle says pick: the cube is not held
    (missed grasp or drop) and the learner's previous-subgoal memory is stale."""
    return z_learner.split()[:1] in (["stack"], ["put"]) and z_true.split()[:1] == ["pick"]


def plot_route_decisions(route_actions: dict, out_dir: str):
    """Stacked bars of ROUTE switch (recovery vs other) / confirm / escalate per variant."""
    for lam, budget in sorted({(k[3], k[4]) for k in route_actions if "@p" not in k[2]}):
        keys = sorted(k for k in route_actions if k[2] == "route" and (k[3], k[4]) == (lam, budget))
        if not keys:
            continue
        labels = [f"{k[0]}\n{k[1]}" for k in keys]
        ra = [route_actions[k] for k in keys]
        rec = np.array([r["switch"] * np.nan_to_num(r["recovery_of_switch"]) for r in ra])
        oth = np.array([r["switch"] for r in ra]) - rec
        conf = np.array([r["confirm"] for r in ra])
        esc = np.array([r["escalate"] for r in ra])
        x = np.arange(len(keys))
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        bottom = np.zeros(len(keys))
        for vals, lab in (
            (rec, "Switch: recovery (cube not held)"),
            (oth, "Switch: other wrong subgoal"),
            (conf, "Confirm (continue)"),
            (esc, "Escalate to takeover"),
        ):
            ax.bar(x, vals, bottom=bottom, width=0.6, label=lab)
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Fraction of ROUTE queries")
        ax.set_ylim(0, 1.0)
        ax.set_title(f"ROUTE decisions — λ={lam:g}, B={budget:g}")
        ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"route_decisions_lam{lam:g}_B{budget:g}.png"), dpi=160)
        plt.close(fig)


def load_route_actions(results_root: str) -> dict[tuple, dict[str, float]]:
    """Fraction of ROUTE queries that switched / confirmed / escalated, per condition."""
    counts: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    pattern = os.path.join(results_root, "**", "queries.csv")
    for path in sorted(glob.glob(pattern, recursive=True)):
        mpath = os.path.join(os.path.dirname(path), "metrics.csv")
        if not os.path.exists(mpath):
            continue
        with open(mpath, "r", encoding="utf-8") as f:
            meta = next(csv.DictReader(f), None)
        if meta is None or meta["channel"] != "route":
            continue
        key = (meta["task"], meta["variant"], channel_key(meta), float(meta["lam"]), float(meta["budget"]))
        with open(path, "r", encoding="utf-8") as f:
            for ev in csv.DictReader(f):
                counts[key][ev["action"]] += 1
                counts[key]["_wrong"] += int(ev["z_learner"] != ev["z_true"])
                if ev["action"] == "switch" and is_recovery_switch(ev["z_learner"], ev["z_true"]):
                    counts[key]["_recovery"] += 1
    out = {}
    for key, c in counts.items():
        n = sum(c[a] for a in ROUTE_ACTIONS)
        if n:
            out[key] = {
                "n": n,
                **{a: c[a] / n for a in ROUTE_ACTIONS},
                "learner_wrong": c["_wrong"] / n,
                "recovery_of_switch": c["_recovery"] / c["switch"] if c["switch"] else float("nan"),
            }
    return out


def load_query_timing(results_root: str) -> dict[tuple, dict[str, float]]:
    """How queries spread over the episodes of a round, per condition (from queries.csv).

    Returns per condition: mean distinct episodes that received a query per round,
    mean index of the last queried episode, and the fraction of queries made in the
    first quarter of the round's episodes.
    """
    acc: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    pattern = os.path.join(results_root, "**", "queries.csv")
    for path in sorted(glob.glob(pattern, recursive=True)):
        mpath = os.path.join(os.path.dirname(path), "metrics.csv")
        cpath = os.path.join(os.path.dirname(path), "config.json")
        if not os.path.exists(mpath):
            continue
        with open(mpath, "r", encoding="utf-8") as f:
            meta = next(csv.DictReader(f), None)
        if meta is None:
            continue
        n_eps = 20
        if os.path.exists(cpath):
            with open(cpath, "r", encoding="utf-8") as f:
                n_eps = int(json.load(f).get("episodes_per_round", 20))
        key = (meta["task"], meta["variant"], channel_key(meta), float(meta["lam"]), float(meta["budget"]))
        by_round: dict[int, list[int]] = defaultdict(list)
        with open(path, "r", encoding="utf-8") as f:
            for ev in csv.DictReader(f):
                by_round[int(ev["round"])].append(int(ev["episode"]))
        for eps in by_round.values():
            acc[key]["distinct"].append(len(set(eps)))
            acc[key]["last"].append(max(eps))
            acc[key]["early"].append(float(np.mean([e < n_eps / 4 for e in eps])))
    return {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in acc.items()}


def welch(a: np.ndarray | None, b: np.ndarray | None) -> tuple[float, float] | None:
    if a is None or b is None or len(a) < 2 or len(b) < 2:
        return None
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    return float(t_stat), float(p_val)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--out_dir", default="results/summary")
    args = p.parse_args()

    grouped = load_runs(args.results_dir)
    if not grouped:
        print(f"No metrics.csv files found under {args.results_dir}.")
        return
    os.makedirs(args.out_dir, exist_ok=True)

    summary_rows = []
    summary_by_key: dict[tuple, dict] = {}
    final_by_cond: dict[tuple, np.ndarray] = {}

    for (task, variant, channel, lam, budget), seed_runs in sorted(grouped.items()):
        finals, aucs, sems, execs, precs = [], [], [], [], []
        sem_div, sem_cf = [], []
        for rows in seed_runs.values():
            costs = [float(r["cum_cost"]) for r in rows]
            succs = [float(r["success"]) for r in rows]
            finals.append(succs[-1])
            aucs.append(normalized_auc(costs, succs, budget))
            sems.append(float(rows[-1]["semantic_fail_rate"]))
            execs.append(float(rows[-1]["exec_fail_rate"]))
            if rows[-1].get("sem_fail_div") not in (None, ""):
                sem_div.append(float(rows[-1]["sem_fail_div"]))
            if rows[-1].get("sem_fail_cf") not in (None, "", "nan"):
                sem_cf.append(float(rows[-1]["sem_fail_cf"]))
            p_vals = [
                float(r["query_precision"])
                for r in rows[1:]
                if r["query_precision"] != "nan" and not np.isnan(float(r["query_precision"]))
            ]
            if p_vals:
                precs.append(float(np.mean(p_vals)))

        arr = np.array(finals, dtype=np.float64)
        final_by_cond[(task, variant, lam, budget, channel)] = arr
        ci_lo, ci_hi = bootstrap_ci(arr)
        row = {
            "task": task,
            "variant": variant,
            "channel": channel,
            "lam": lam,
            "budget": budget,
            "n_seeds": len(arr),
            "final_mean": round(float(arr.mean()), 4),
            "final_iqm": round(iqm(arr), 4),
            "ci95_lo": round(ci_lo, 4),
            "ci95_hi": round(ci_hi, 4),
            "auc_mean": round(float(np.mean(aucs)), 4),
            "semantic_fail": round(float(np.mean(sems)), 4),
            "exec_fail": round(float(np.mean(execs)), 4),
            # Root-cause (first divergence) and language-fixable (counterfactual) semantic
            # failure rates; NaN for runs logged before attribution.py existed.
            "sem_fail_div": round(float(np.mean(sem_div)), 4) if sem_div else float("nan"),
            "sem_fail_cf": round(float(np.mean(sem_cf)), 4) if sem_cf else float("nan"),
            "query_precision": round(float(np.mean(precs)), 4) if precs else float("nan"),
        }
        summary_rows.append(row)
        summary_by_key[(task, variant, lam, budget, channel)] = row

    out_csv = os.path.join(args.out_dir, "summary.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Write concise Markdown report + Welch's t-tests for Week 4.
    md_lines = [
        "# Experiment Summary (LANG vs ACT vs ROUTE)",
        "",
        "Sem Fail / Exec Fail use the original 35% heuristic. Sem (root) is the first-divergence",
        "label and Sem (lang-fix) the oracle-pi_h counterfactual from attribution.py.",
        "",
        "| Task | Variant | Channel | λ | B | Seeds | Final IQM | Mean [95% CI] | AUC | Sem Fail | Exec Fail | Sem (root) | Sem (lang-fix) | Query Prec |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| {r['task']} | {r['variant']} | {r['channel'].upper()} | {r['lam']:g} | {r['budget']:g} "
            f"| {r['n_seeds']} | {r['final_iqm']:.3f} | {r['final_mean']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}] "
            f"| {r['auc_mean']:.3f} | {r['semantic_fail']:.2f} | {r['exec_fail']:.2f} "
            f"| {r['sem_fail_div']:.2f} | {r['sem_fail_cf']:.2f} | {r['query_precision']:.2f} |"
        )

    settings = sorted({(k[0], k[1], k[2], k[3]) for k in final_by_cond})
    ttest_lines = []
    for task, variant, lam, budget in settings:
        a = final_by_cond.get((task, variant, lam, budget, "lang"))
        b = final_by_cond.get((task, variant, lam, budget, "act"))
        res = welch(a, b)
        if res is not None:
            t_stat, p_val = res
            line = (
                f"- **{task}/{variant}** (λ={lam:g}, B={budget:g}): "
                f"LANG={a.mean():.3f} vs ACT={b.mean():.3f} → t={t_stat:.3f}, p={p_val:.4f}"
            )
            ttest_lines.append(line)
            print(line)
    if ttest_lines:
        md_lines.extend(["", "## Welch's t-Tests (LANG vs ACT)", "", *ttest_lines])

    # RQ3: does ROUTE match the better of LANG and ACT in each variant?
    route_lines = []
    for task, variant, lam, budget in settings:
        rt = final_by_cond.get((task, variant, lam, budget, "route"))
        if rt is None:
            continue
        parts = [f"ROUTE={rt.mean():.3f}"]
        best_name, best_mean = None, -1.0
        for other in ("lang", "act"):
            arr = final_by_cond.get((task, variant, lam, budget, other))
            if arr is None:
                continue
            res = welch(rt, arr)
            p_txt = f", p={res[1]:.4f}" if res is not None else ""
            parts.append(f"{other.upper()}={arr.mean():.3f}{p_txt}")
            if arr.mean() > best_mean:
                best_name, best_mean = other.upper(), float(arr.mean())
        gap = f" → gap to best ({best_name}) = {rt.mean() - best_mean:+.3f}" if best_name else ""
        route_lines.append(f"- **{task}/{variant}** (λ={lam:g}, B={budget:g}): " + ", ".join(parts) + gap)
    if route_lines:
        md_lines.extend(["", "## ROUTE vs LANG / ACT (Welch's t-test vs ROUTE)", "", *route_lines])

    # RQ2 support: how the three failure labels compare on the BC policy (round 0).
    attr_rows = []
    for task, variant in sorted({(k[0], k[1]) for k in grouped}):
        r0 = [
            runs[0]
            for (tk, vr, ch, _, _), seeds in grouped.items()
            if (tk, vr, ch) == (task, variant, "bc")
            for runs in seeds.values()
        ]
        # bc runs are broadcast across lambdas; keep one row per seed.
        r0 = list({r["seed"]: r for r in r0}.values())
        r0 = [r for r in r0 if r.get("sem_fail_div") not in (None, "")]
        if not r0:
            continue
        def m(col):
            vals = [float(r[col]) for r in r0 if r.get(col) not in (None, "", "nan")]
            return float(np.mean(vals)) if vals else float("nan")
        attr_rows.append(
            f"| {task} | {variant} | {len(r0)} | {m('success'):.2f} | {m('semantic_fail_rate'):.2f} "
            f"| {m('sem_fail_div'):.2f} | {m('sem_fail_cf'):.2f} | {m('cf_div_agree'):.2f} |"
        )
    if attr_rows:
        md_lines.extend([
            "",
            "## BC failure attribution (round 0, mean over seeds)",
            "",
            "Semantic failure rate under each label, as a fraction of all eval episodes.",
            "Agree = fraction of re-run failures where the root-cause and language-fixable labels match.",
            "",
            "| Task | Variant | Seeds | Success | Sem (35% rule) | Sem (root) | Sem (lang-fix) | Agree |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            *attr_rows,
        ])

    route_actions = load_route_actions(args.results_dir)
    if route_actions:
        md_lines.extend([
            "",
            "## ROUTE decisions per query",
            "",
            "Recovery = share of switches where the learner wanted to place/stack a cube it is not",
            "holding (missed grasp or drop, stale previous-subgoal memory).",
            "",
            "| Task | Variant | Channel | λ | B | Queries | Switch | Confirm | Escalate | Learner z ≠ z* | Recovery |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for (tk, vr, ch, lm, bg), ra in sorted(route_actions.items()):
            md_lines.append(
                f"| {tk} | {vr} | {ch.upper()} | {lm:g} | {bg:g} | {ra['n']} | {ra['switch']:.2f} "
                f"| {ra['confirm']:.2f} | {ra['escalate']:.2f} | {ra['learner_wrong']:.2f} "
                f"| {ra['recovery_of_switch']:.2f} |"
            )

    timing = load_query_timing(args.results_dir)
    if timing:
        md_lines.extend([
            "",
            "## Query timing within a round",
            "",
            "Distinct = episodes per round that received at least one query. Last = index of the",
            "last queried episode (0-based). Early = fraction of queries in the first quarter of episodes.",
            "",
            "| Task | Variant | Channel | λ | B | Distinct | Last | Early |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for (tk, vr, ch, lm, bg), t in sorted(timing.items()):
            md_lines.append(
                f"| {tk} | {vr} | {ch.upper()} | {lm:g} | {bg:g} | {t['distinct']:.1f} "
                f"| {t['last']:.1f} | {t['early']:.2f} |"
            )

    vlm_rows = [r for r in summary_rows if is_vlm_channel(r["channel"])]
    if vlm_rows:
        md_lines.extend([
            "",
            "## VLM Supervisor Summary",
            "",
            "| Task | Variant | Channel | λ | B | Seeds | VLM Mean [95% CI] | Oracle Mean | ACT Mean |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in vlm_rows:
            base = base_channel(r["channel"])
            orc = summary_by_key.get((r["task"], r["variant"], r["lam"], r["budget"], base))
            act_r = summary_by_key.get((r["task"], r["variant"], r["lam"], r["budget"], "act"))
            orc_s = f"{orc['final_mean']:.3f}" if orc else "n/a"
            act_s = f"{act_r['final_mean']:.3f}" if act_r else "n/a"
            md_lines.append(
                f"| {r['task']} | {r['variant']} | {r['channel'].upper()} | {r['lam']:g} | {r['budget']:g} "
                f"| {r['n_seeds']} | {r['final_mean']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}] "
                f"| {orc_s} | {act_s} |"
            )

    report_path = os.path.join(args.out_dir, "week4_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Wrote {out_csv} and {report_path} ({len(summary_rows)} rows).")

    plot_cost_curves(grouped, args.out_dir)
    plot_lambda_sweeps(summary_by_key, args.out_dir)
    plot_failure_breakdowns(summary_by_key, args.out_dir)
    plot_noise_sweeps(grouped, summary_by_key, args.out_dir)
    if vlm_rows:
        plot_vlm_comparison(summary_by_key, args.out_dir)
    if route_actions:
        plot_route_decisions(route_actions, args.out_dir)


def plot_vlm_comparison(summary_by_key: dict, out_dir: str):
    """Bar comparison of BC, Oracle, VLM, and ACT across (task, lam, budget)."""
    settings = sorted({(k[0], k[2], k[3]) for k in summary_by_key if is_vlm_channel(k[4])})
    compare = (
        "bc",
        "lang",
        "lang@vlm",
        "lang@vlm_grip",
        "lang@vlm_held",
        "route",
        "route@vlm",
        "route@vlm_grip",
        "route@vlm_held",
        "act",
    )
    for task, lam, budget in settings:
        variants = _ordered_variants(
            {k[1] for k in summary_by_key if k[0] == task and k[2] == lam and k[3] == budget}
        )
        fig, axes = plt.subplots(1, len(variants), figsize=(4.7 * len(variants), 3.6), sharey=True)
        axes_list = [axes] if len(variants) == 1 else list(axes)
        any_bars = False
        for ax, variant in zip(axes_list, variants):
            labels, means, err_lo, err_hi = [], [], [], []
            for ch in compare:
                row = summary_by_key.get((task, variant, lam, budget, ch))
                if not row:
                    continue
                labels.append(ch.upper())
                m = row["final_mean"]
                means.append(m)
                err_lo.append(max(0.0, m - row["ci95_lo"]))
                err_hi.append(max(0.0, row["ci95_hi"] - m))
            if labels:
                any_bars = True
                x = np.arange(len(labels))
                ax.bar(x, means, yerr=[err_lo, err_hi], capsize=3, width=0.6)
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
            ax.set_title(f"{task} ({variant}) — λ={lam:g}, B={budget:g}")
            ax.set_ylim(0.0, 1.02)
            ax.grid(True, axis="y", alpha=0.3)
        if any_bars:
            axes_list[0].set_ylabel("Final Success (Mean ± 95% CI)")
            fig.tight_layout()
            fig.savefig(
                os.path.join(out_dir, f"vlm_comparison_{task}_lam{lam:g}_B{budget:g}.png"),
                dpi=160,
            )
        plt.close(fig)


if __name__ == "__main__":
    main()

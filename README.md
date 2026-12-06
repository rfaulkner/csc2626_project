# Language or Action? Robot-Gated Interactive Imitation Learning

Codebase, benchmarks, and experimental results for **Language or Action?**, a study of robot-gated interactive imitation learning (IIL) in ManiSkill3 comparing **language subgoal corrections (`LANG`)**, **action takeovers (`ACT`)**, and **language-first adaptive routing (`ROUTE`)** under a shared two-level uncertainty gate and matched supervision budgets.

## Overview

A hierarchical tabletop manipulation policy pairs a high-level transformer subgoal predictor $\pi_h(z \mid s, g, z_{\text{prev}})$ with a FiLM-conditioned diffusion low-level policy $\pi_l(a \mid s, z)$. During deployment, a shared two-level uncertainty gate

$$q(s) = \mathbb{I}\!\left[u_h(s) > \tau_h \;\lor\; u_l(s) > \tau_l\right]$$

fires when either high-level subgoal entropy $u_h$ or low-level Diff-DAgger diffusion loss $u_l$ exceeds its 95th-percentile threshold calibrated on held-out BC rollouts. Under a fixed per-round supervision budget $B/R$, we compare how the supervisor should respond:

- **`LANG` (cost $c_z = 1$)**: Returns the ground-truth (or VLM-inferred) language subgoal $z_t^*$, switches the robot's active subgoal, and adds $(s_t, g, z_{\text{prev}}, z_t^*)$ to $D_h$.
- **`ACT` (cost $c_a = 1 + \lambda k$)**: Hands control to a closed-loop scripted expert for up to $k \le 45$ steps toward $z_t^*$ and adds visited transitions to $D_l$. Setting $\lambda = 0$ matches query count; $\lambda > 0$ charges per-step takeover effort.
- **`ROUTE` (cost $1$ or $2 + \lambda k$)**: Queries language first as a cheap diagnostic. If $z_t^* \neq z_t$, it switches subgoals at cost $1$; if $z_t^* = z_t$ and $u_l(s_t) > \tau_l$, it escalates to an action takeover; otherwise it confirms and continues.
- **Controls & Ablations**: `BC` (no interaction), `ACT+LABEL` (takeover plus subgoal label to train both $\pi_h$ and $\pi_l$), `RANDOM-LANG` / `RANDOM-ACT` (random querying at the calibrated firing rate), and **`LANG@VLM` / `ROUTE@VLM`** replacing the symbolic oracle with a zero-shot Vision-Language Model (`Qwen/Qwen2.5-VL-7B-Instruct`).

## Benchmarks & Experimental Protocol

All tasks run on a simulated Franka Panda arm in ManiSkill3 with end-effector delta-position control, evaluated over $R=5$ interactive rounds ($M=20$ training episodes/round) and 100 shared evaluation seeds after the final round.

| Task (`--task`) | Environment | Stages | Subgoal Vocab | Max Steps | Variants |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `stack` | `OrderedStack-v0` | 4 | 16 | 220 | `semantic`, `exec` |
| `sort` | `ColorSort-v0` | 4 | 16 | 220 | `semantic`, `exec` |
| `clear_stack` | `ClearAndStack-v0` | 6 (blocker clearing + stack) | 20 | 380 | `semantic`, `exec`, `mixed` |
| `drawer` | `DrawerOrganize-v0` | 5–6 (open/store/close + stack) | 28 | 380 | `semantic`, `exec`, `mixed` |

- **Variants**: `semantic` randomizes multi-clause instructions and adds distractor cubes; `exec` fixes the instruction while tightening cube/bin geometry and adding mid-episode perturbations; `mixed` combines both.
- **Experimental sweeps** (all aggregated under `results/summary/`):
  1. **Core benchmark** (`stack`, `sort`): 5 seeds across $\lambda \in \{0, 0.05, 0.1, 0.2\}$ at $B=100$, plus budget scaling $B \in \{25, 300\}$ at $\lambda=0$ (600 runs).
  2. **Multi-stage benchmark** (`clear_stack`, `drawer`): 5 seeds across `semantic`, `exec`, and `mixed` at $B=100$, $\lambda \in \{0, 0.05, 0.1, 0.2\}$ with calibrated per-variant BC demo counts (570 runs).
  3. **Zero-shot VLM supervisor** (`Qwen/Qwen2.5-VL-7B-Instruct`): 200-state offline dual-view benchmark across 5 prompt/layout/CoT ablations, plus a 3-seed online IIL sweep (`LANG@VLM`, `ROUTE@VLM`) on `stack` and `sort` at $B=100$, $\lambda \in \{0, 0.1\}$ (36 runs).

## Topline Results

### 1. Supervision Channel Selection Follows the Failure Mix

Mean final evaluation success rate at $B=100$ (5 seeds per condition; **bold** marks the best channel among `BC`, `LANG`, `ACT`, `ROUTE` at $\lambda=0$ and $\lambda=0.1$):

| Task / Variant | BC | LANG | ACT ($\lambda=0$) | ACT ($\lambda=0.1$) | ROUTE ($\lambda=0$) | ROUTE ($\lambda=0.1$) | LANG vs. ACT ($\lambda=0$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sort / semantic` | 0.506 | **0.774** | 0.522 | 0.526 | 0.672 | 0.614 | $p = 0.0002$ (LANG) |
| `sort / exec` | 0.600 | 0.570 | **0.770** | **0.776** | 0.694 | 0.680 | $p = 0.0014$ (ACT) |
| `stack / semantic` | 0.516 | **0.578** | 0.418 | 0.476 | 0.552 | 0.558 | $p = 0.0112$ (LANG) |
| `stack / exec` | 0.354 | 0.578 | **0.614** | 0.464 | 0.574 | 0.572 | $p = 0.2229$ (n.s.) |
| `drawer / semantic` | 0.704 | 0.856 | 0.708 | 0.692 | **0.894** | **0.880** | $p = 0.0159$ (LANG) |
| `drawer / exec` | 0.472 | 0.444 | **0.806** | 0.556 | 0.662 | **0.574** | $p = 0.0001$ (ACT) |
| `drawer / mixed` | 0.522 | 0.710 | 0.550 | 0.546 | **0.724** | 0.554 | $p = 0.0021$ (LANG) |
| `clear_stack / semantic` | 0.350 | 0.340 | 0.344 | 0.324 | 0.330 | 0.332 | $p = 0.8873$ (n.s.) |
| `clear_stack / exec` | 0.422 | 0.436 | **0.676** | **0.488** | 0.558 | 0.474 | $p = 0.0134$ (ACT) |
| `clear_stack / mixed` | 0.242 | 0.216 | 0.248 | 0.244 | 0.210 | 0.224 | $p = 0.4104$ (n.s.) |

Key findings:

- **Clear semantic vs. execution crossover**: Across `sort`, `stack`, and `drawer`, `LANG` significantly outperforms `ACT` on every `semantic` variant ($p \le 0.016$) and on `drawer/mixed` ($0.710$ vs. $0.530\text{--}0.550$, $p \le 0.0055$ across all $\lambda$). Conversely, `ACT` significantly outperforms `LANG` on `sort/exec` ($p=0.0014$), `drawer/exec` ($p=0.0001$), and `clear_stack/exec` ($p=0.0134$ at $\lambda=0$, $p=0.0144$ at $\lambda=0.05$).
- **Adaptive routing (`ROUTE`) generalizes across regimes**: On `drawer/semantic`, `ROUTE` outperforms both single channels across all $\lambda \in \{0, 0.05, 0.1, 0.2\}$ (`0.866–0.894`, $p \le 0.0006$ vs. `ACT`). On `drawer/mixed` ($\lambda=0$), `ROUTE` reaches `0.724` ($p=0.0005$ vs. `ACT`) while balancing switches (29–34%) and escalations (24–31%). As takeover cost increases ($\lambda \ge 0.1$), `ROUTE` matches or beats `ACT` on `drawer/exec` (`0.574` vs. `0.556` at $\lambda=0.1$) and `stack/exec` (`0.606` vs. `0.512` at $\lambda=0.2$).
- **Drop-recovery via language (`stack/exec`)**: Even with a fixed instruction, dropped cubes leave $\pi_h$ stuck on a stale `stack` subgoal; cheap language switches resolve these recoveries at cost 1 (87–95% of `ROUTE` switches on `stack/exec` are re-pick recoveries), narrowing the gap between `LANG` (`0.578`) and `ACT` (`0.614` at $\lambda=0$, dropping to `0.464` at $\lambda=0.1$).
- **Combinatorial budget boundary (`clear_stack`)**: With 120 blocker-clearing task combinations and a 6-stage horizon, $B=100$ (20 queries/round) is insufficient to shift `clear_stack/semantic` (`0.32–0.34`) or `clear_stack/mixed` (`0.21–0.25`) above BC, whereas `clear_stack/exec` (fixed order) still shows a clear `ACT` advantage (`0.676` vs. `0.436`).

![ColorSort lambda sweep](results/summary/lambda_sweep_sort_B100.png)

![DrawerOrganize lambda sweep across semantic, exec, and mixed variants](results/summary/lambda_sweep_drawer_B100.png)

![DrawerOrganize semantic vs execution failure breakdown](results/summary/failure_breakdown_drawer_lam0_B100.png)

### 2. Zero-Shot VLM Supervisor (`Qwen2.5-VL-7B-Instruct`)

We evaluate `Qwen/Qwen2.5-VL-7B-Instruct` offline on 200 real robot-gated dual-view RGB states (`front_view`, `top_view`) and online inside the closed-loop IIL sweep (`B=100`, 3 seeds).

- **Offline benchmark ablations (200 states)**: Switching from a single stitched image with the full vocabulary (`0.435` accuracy) to separate dual views with task-relevant candidate scoping and a 4-line grasp-verification CoT prompt boosts zero-shot accuracy to **`0.625`** (`0.0%` parse failures, `0.69s/query`), outperforming No-CoT (`0.450`) by `+17.5 pp`. Accuracy is strong on `pick` subgoals (`0.761`) but near zero on `put` (`0.045`) and `stack` (`0.000`) due to gripper-hold ambiguity and Step-1 completion blindness.

Online final success at $B=100$, $\lambda=0.1$ (3 seeds for VLM; 5 seeds for Oracle/BC/ACT):

| Task / Variant | Offline VLM Acc | BC | LANG@Oracle | LANG@VLM | ROUTE@Oracle | ROUTE@VLM | ACT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stack / exec` | 0.800 | 0.354 | 0.578 | 0.390 | 0.572 | **0.537** | 0.464 |
| `stack / semantic` | 0.380 | 0.516 | 0.578 | 0.300 | 0.558 | 0.307 | 0.476 |
| `sort / semantic` | 0.740 | 0.506 | 0.774 | 0.233 | 0.614 | 0.243 | 0.526 |
| `sort / exec` | 0.580 | 0.600 | 0.570 | 0.200 | 0.680 | 0.253 | 0.776 |

Key findings:

- **Aligned VLM bias + escalation works (`stack/exec`)**: At $\lambda=0.1$, `ROUTE@VLM` reaches **`0.537`** (`[0.500, 0.600]`), outperforming both `ACT` (`0.464`) and `LANG@VLM` (`0.390`) and approaching `ROUTE@Oracle` (`0.572`). The VLM's `pick`-bias aligns with drop-recovery queries (73% recovery switches), while action escalation repairs execution failures.
- **Structured visual errors are worse than uniform noise**: Despite `0.740` offline accuracy on `sort/semantic` (comparable to 26% uniform noise), coherent visual confusions (`put -> pick`, Step-1 completion blindness) systematically poison $\pi_h$ during retraining, collapsing `LANG@VLM` (`0.233`) and `ROUTE@VLM` (`0.243`) well below `BC` (`0.506`). On `sort/exec`, spurious VLM switches jump to 52–55% (vs. 7–16% for Oracle), suppressing needed action escalations.

![VLM vs Oracle comparison on OrderedStack at lambda=0.1, B=100](results/summary/vlm_comparison_stack_lam0.1_B100.png)

![VLM vs Oracle comparison on ColorSort at lambda=0.1, B=100](results/summary/vlm_comparison_sort_lam0.1_B100.png)

## Repository Structure

| Path | Description |
| :--- | :--- |
| `envs.py` | Four ManiSkill3 tabletop tasks (`OrderedStack-v0`, `ColorSort-v0`, `ClearAndStack-v0`, `DrawerOrganize-v0`), `semantic`/`exec`/`mixed` variants, snapshot restore, and dual-view RGB camera rendering. |
| `expert.py` | Ground-truth `LanguageOracle` ($z_t^*$) and closed-loop Cartesian `ScriptedPickPlaceExpert` with release/regrasp recovery and articulated drawer manipulation. |
| `models.py` | Frozen CLIP `TextEncoder`, `HighLevelTransformer` $\pi_h(z \mid s, g, z_{\text{prev}})$, and dynamic-slot FiLM diffusion policy `FiLMDiffusionNet` $\pi_l(a \mid s, z)$. |
| `gate.py` | Shared two-level uncertainty gate ($u_h$ entropy + $u_l$ Diff-DAgger diffusion loss) and held-out threshold calibration. |
| `attribution.py` | Root-cause (first-divergence) and counterfactual (oracle-$\pi_h$) semantic vs. execution failure attribution. |
| `vlm_expert.py` | Zero-shot multi-view VLM supervisor (`VLMOracle`) supporting local HuggingFace models (`Qwen2.5-VL`), shared HTTP inference, and OpenAI-compatible endpoints. |
| `collect_demos.py` | Collects scripted demonstrations segmented into $D_h$ and $D_l$ with trajectory `prev_z` tracking. |
| `train_bc.py` | Pretrains $(\pi_h, \pi_l)$ via behavior cloning, runs round-0 attribution, and calibrates $(\tau_h, \tau_l)$. |
| `run_iil.py` | Runs multi-round budgeted IIL across all channels (`bc`, `lang`, `act`, `act_label`, `route`, `random_lang`, `random_act`) with oracle, noisy-oracle, or VLM supervision. |
| `plot_results.py` | Aggregates seeds into `results/summary/summary.csv`, markdown summary tables (mean, IQM, 95% bootstrap CI, AUC, Welch's $t$-tests), and all summary figures. |
| `tools/` | Utilities: `eval_vlm_oracle.py` (offline VLM benchmark), `vlm_server.py` (shared GPU VLM HTTP server), `calibrate_complex_n.py`, and `download_vlm.sh`. |
| `tests/` | Unit tests for multi-stage environment/policy logic (`test_complex_tasks_logic.py`) and VLM prompt/parsing/backends (`test_vlm_expert.py`). |
| `slurm/` | Slurm scripts for Killarney L40S (`slurm/*.sh`) and Fir H100 (`slurm/fir/*.sh`) sweeps. |

## Setup & Reproduction

### Environment Setup

On a Compute Canada / Alliance **login node** (creates `.venv`, configures modules, and pre-caches ManiSkill3 assets + CLIP text embeddings for offline compute nodes):

```bash
bash setup.sh
source .venv/bin/activate
```

Local setup with `uv`:

```bash
uv venv --python 3.11 .venv
uv pip install -p .venv -r requirements.txt
source .venv/bin/activate
```

To pre-cache `Qwen/Qwen2.5-VL-7B-Instruct` weights for offline VLM runs:

```bash
bash tools/download_vlm.sh
```

### Running Experiments (CLI)

```bash
# 1. Collect demonstrations and train + calibrate initial BC checkpoint
python collect_demos.py --task drawer --variant mixed --num_demos 30
python train_bc.py --task drawer --variant mixed --seed 0

# 2. Run matched-budget IIL across channels (B=100, R=5 rounds, M=20 eps/round)
for ch in bc lang act act_label route random_lang random_act; do
  python run_iil.py --task drawer --variant mixed --channel "$ch" --budget 100 --lam 0.1 --seed 0
done

# 3. Evaluate offline VLM accuracy on 200 robot-gated states
python tools/eval_vlm_oracle.py \
  --vlm_model Qwen/Qwen2.5-VL-7B-Instruct \
  --vlm_layout separate --vlm_candidate_scope relevant --vlm_cot \
  --out_dir results/vlm_eval/7B_v3_cot

# 4. Run online VLM-guided IIL (optionally via shared tools/vlm_server.py --port 8765)
python run_iil.py \
  --task stack --variant exec --channel route \
  --lang_supervisor vlm --vlm_model Qwen/Qwen2.5-VL-7B-Instruct \
  --vlm_layout separate --vlm_candidate_scope relevant --vlm_cot \
  --budget 100 --lam 0.1 --seed 0

# 5. Regenerate aggregated tables, statistical tests, and figures -> results/summary/
python plot_results.py --results_dir results --out_dir results/summary

# 6. Run unit tests
python -m unittest discover -s tests -v
```

### Slurm Cluster Scripts (`slurm/`)

| Script | Sweep |
| :--- | :--- |
| `slurm/01_collect_and_bc.sh` | Demos + 5-seed BC + gate calibration for `stack` and `sort` (`--array=0-3`). |
| `slurm/03_sweep_act_lang.sh`, `slurm/05_sweep_route_b300.sh` | Full 5-seed `stack`/`sort` IIL sweeps across $\lambda \in \{0, 0.05, 0.1, 0.2\}$ and $B \in \{25, 100, 300\}$. |
| `slurm/07_complex_demos_and_bc.sh` | Calibrated demos + 5-seed BC for `clear_stack` and `drawer` across `semantic`/`exec`/`mixed` (`--array=0-5`). |
| `slurm/08_complex_sweep.sh` | Full 5-seed `clear_stack`/`drawer` IIL sweep at $B=100$, $\lambda \in \{0, 0.05, 0.1, 0.2\}$ (`--array=0-29`). |
| `slurm/10_vlm_eval.sh` | 200-state offline dual-view VLM benchmark. |
| `slurm/11_vlm_iil_sweep.sh` | 3-seed online `LANG@VLM` and `ROUTE@VLM` sweep with a shared local `tools/vlm_server.py` (`--array=0-11`). |

Equivalent H100 scripts for the Fir cluster live under `slurm/fir/`.

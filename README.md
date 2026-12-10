# Language or Action? Robot-Gated Interactive Imitation Learning

Codebase, benchmarks, and experimental results for **Language or Action? Comparing Correction Channels for Robot-Gated Interactive Imitation Learning under a Supervision Budget**, a study in ManiSkill3 comparing **language subgoal corrections (`LANG`)**, **action takeovers (`ACT`)**, and **language-first adaptive routing (`ROUTE`)** under a shared two-level uncertainty gate and matched supervision budgets.

## Overview

A hierarchical tabletop manipulation policy pairs a high-level transformer subgoal predictor $\pi_h(z \mid s, g, z_{\text{prev}})$ with a FiLM-conditioned diffusion low-level policy $\pi_l(a \mid s, z)$. Both levels are initialized via behavior cloning (BC) on scripted demonstrations segmented into subgoal phases from ground-truth simulator state. During deployment, a shared two-level uncertainty gate

$$q(s) = \mathbb{I}\!\left[u_h(s) > \tau_h \;\lor\; u_l(s) > \tau_l\right]$$

fires when either high-level subgoal entropy $u_h$ or low-level Diff-DAgger diffusion loss $u_l$ exceeds thresholds calibrated once per seed on 20 held-out BC rollouts: $\tau_h = \max(q_{0.75}(u_h), 0.40)$ (75th percentile floored at $0.40$ nats above $\pi_h$'s label-smoothing baseline to avoid false triggers when $\pi_h$ is confident) and $\tau_l = q_{0.95}(u_l)$ (95th percentile). Under a per-round budget $B/R$ paced linearly across episodes with carryover (and sticky language switches / action takeovers capped at $k_{\max} = 45$ steps), we compare how the supervisor responds:

- **`LANG` (cost $c_z = 1$)**: Returns the ground-truth (or VLM-inferred) language subgoal $z_t^*$, latches onto $z_t^*$ until completion or $k_{\max}$ steps, and adds $(s_t, g, z_{\text{prev}}, z_t^*)$ to $D_h$.
- **`ACT` (cost $c_a = 1 + \lambda k$)**: Hands control to a closed-loop scripted expert for up to $k \le 45$ steps toward $z_t^*$ and adds visited transitions to $D_l$. Here $\lambda$ is the per-step takeover cost weight: $\lambda = 0$ matches query count, while $\lambda > 0$ charges per-step teleoperation effort.
- **`ROUTE` (cost $1$ or $2 + \lambda k$)**: Queries language first as a cheap diagnostic. If $z_t^* \neq z_t$, it switches subgoals at cost $1$; if $z_t^* = z_t$ and $u_l(s_t) > \tau_l$, it escalates to an action takeover; otherwise it confirms and continues.
- **Controls & Imperfect Language Supervisors**: `BC` (no interaction), `ACT+LABEL` (takeover plus subgoal label to train both $\pi_h$ and $\pi_l$), `RANDOM-LANG` / `RANDOM-ACT` (random querying at the calibrated firing rate), **uniform noisy language oracle** (`--oracle_noise` $\varepsilon \in \{0.1, 0.2, 0.3, 0.5\}$), and **zero-shot VLM supervisors** (`Qwen/Qwen2.5-VL-7B-Instruct`) without hints (`@VLM`) or with proprioceptive gripper-state text hints (`@VLM_GRIP` binary occupancy, `@VLM_HELD` held cube color).

After each round, modified levels are retrained from scratch on the aggregated datasets with stratified correction oversampling (reserving up to 30% of each minibatch for interactive corrections).

## Benchmarks & Experimental Protocol

All tasks run on a simulated 7-DoF Franka Panda arm in ManiSkill3 with 4-DoF end-effector delta-position control (`pd_ee_delta_pos`, CPU PhysX), evaluated over $R=5$ interactive training rounds ($M=20$ training episodes/round) and 100 autonomous held-out evaluation episodes after the final round.

| Task (`--task`) | Environment | Subgoals / Ep | Subgoal Vocab ($|\mathcal{Z}|$) | Max Steps | Variants |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `stack` | `OrderedStack-v0` | 4 | 16 | 220 | `semantic`, `exec` |
| `sort` | `ColorSort-v0` | 4 | 16 | 220 | `semantic`, `exec` |
| `clear_stack` | `ClearAndStack-v0` | 4–8 (0–2 blockers + stack) | 20 | 380 | `semantic`, `exec`, `mixed` |
| `drawer` | `DrawerOrganize-v0` | 5–6 (open/store/close + stack) | 28 | 380 | `semantic`, `exec`, `mixed` |

- **Variants**: `semantic` randomizes multi-clause instructions and adds distractor cubes; `exec` fixes the instruction while tightening cube/bin geometry and adding mid-episode perturbations; `mixed` combines both.
- **Completed experimental sweeps** (1,414 total IIL runs aggregated under `results/summary/`):
  1. **Core benchmark** (`stack`, `sort`): 5 seeds across $\lambda \in \{0, 0.05, 0.1, 0.2\}$ at $B=100$, plus budget scaling $B \in \{25, 300\}$ at $\lambda=0$ (600 runs).
  2. **Complex multi-stage benchmark** (`clear_stack`, `drawer`): 5 seeds across `semantic`, `exec`, and `mixed` at $B=100$, $\lambda \in \{0, 0.05, 0.1, 0.2\}$ with calibrated per-variant BC demo counts (570 runs).
  3. **Uniform noisy-oracle sweep** (`stack`, `sort`): 5 seeds across label corruption rates $\varepsilon \in \{0.1, 0.2, 0.3, 0.5\}$ at $B=100$ for `LANG` ($\lambda=0$) and `ROUTE` ($\lambda=0.1$) (160 runs).
  4. **Zero-shot VLM supervisor** (`Qwen/Qwen2.5-VL-7B-Instruct`): 200-state offline dual-view benchmark across 7 prompt/layout/CoT/gripper-hint ablations, plus 3-seed online IIL sweeps on `stack` and `sort` at $B=100$ for unhinted VLM (`@VLM`, 36 runs) and proprioceptive gripper-hinted VLM (`@VLM_GRIP` binary and `@VLM_HELD` color, 48 runs; 84 VLM runs total).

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

- **Clear semantic vs. execution crossover**: Across `sort`, `stack`, and `drawer`, `LANG` significantly outperforms `ACT` on every `semantic` variant ($p \le 0.016$) and on `drawer/mixed` ($0.710$ vs. $0.530\text{--}0.550$, $p \le 0.0055$ across all $\lambda$). Conversely, `ACT` significantly outperforms `LANG` on `sort/exec` ($p=0.0014$), `drawer/exec` ($p=0.0001$), and `clear_stack/exec` ($p=0.0134$ at $\lambda=0$, $p=0.0144$ at $\lambda=0.05$). On `stack/semantic`, `ACT` degrades monotonically with budget ($0.516 \to 0.442 \to 0.418 \to 0.370$ across $B \in \{0, 25, 100, 300\}$).
- **Adaptive routing (`ROUTE`) generalizes across regimes (with a cost-blindness trade-off)**: On `drawer/semantic`, `ROUTE` beats both single channels across all $\lambda \in \{0, 0.05, 0.1, 0.2\}$ (`0.866–0.894`, $p \le 0.0006$ vs. `ACT`). On `drawer/mixed` ($\lambda=0$), `ROUTE` reaches `0.724` ($p=0.0005$ vs. `ACT`), though long articulated takeovers (25–31 steps) starve $\pi_h$ at $\lambda \ge 0.1$ (`0.554`). At $\lambda \ge 0.1$, `ROUTE` matches or beats `ACT` on `drawer/exec` (`0.574` vs. `0.556` at $\lambda=0.1$) and `stack/exec` (`0.606` vs. `0.512` at $\lambda=0.2$).
- **Drop-recovery via language (`stack/exec`)**: Even with a fixed instruction, dropped cubes leave $\pi_h$ stuck on a stale `stack` subgoal; cheap language switches resolve these recoveries at cost 1 (87–95% of `ROUTE` switches on `stack/exec` are re-pick recoveries), narrowing the gap between `LANG` (`0.578`) and `ACT` (`0.614` at $\lambda=0$, dropping to `0.464` at $\lambda=0.1$).
- **Combinatorial budget boundary (`clear_stack`)**: With 144 order–blocker layout configurations and a 4–8 subgoal horizon, $B=100$ (20 queries/round) is insufficient to shift flat-state $\pi_h$ on `clear_stack/semantic` (`0.32–0.34`) or `clear_stack/mixed` (`0.21–0.25`) above BC, whereas `clear_stack/exec` (fixed order) still shows a clear `ACT` advantage (`0.676` vs. `0.436`).

![ColorSort lambda sweep](results/summary/lambda_sweep_sort_B100.png)

![DrawerOrganize lambda sweep across semantic, exec, and mixed variants](results/summary/lambda_sweep_drawer_B100.png)

![DrawerOrganize semantic vs execution failure breakdown](results/summary/failure_breakdown_drawer_lam0_B100.png)

### 2. Imperfect Language Supervision: Noisy Oracle vs. Zero-Shot VLM (`Qwen2.5-VL-7B-Instruct`)

We stress-test language supervision under (i) isotropic uniform label corruption ($\varepsilon \in \{0.1, 0.2, 0.3, 0.5\}$) and (ii) a zero-shot `Qwen/Qwen2.5-VL-7B-Instruct` supervisor on dual-view RGB images (`front_view`, `top_view`; 0.0% parse failures across all offline and online queries, `0.68–0.86 s/query`), both unhinted (`@VLM`) and augmented with proprioceptive gripper state in text (`@VLM_GRIP` binary occupancy, `@VLM_HELD` held cube color).

- **Offline 200-state VLM benchmark**: Moving from stitched full-vocabulary (`0.435`) to separate views, task-relevant candidates, and 4-line CoT lifts zero-shot accuracy to **`0.625`** (`pick` `0.761`, `put` `0.045`, `stack` `0.000`). Adding proprioceptive gripper hints directly fixes grasp-hold ambiguity, lifting accuracy to **`0.695`** (`Grip`, `put` `0.636`) and **`0.740`** (`Held`, `put` `0.682`, `stack` `0.267`, `sort/semantic` `1.000`).

Online final success at $B=100$ ($\lambda=0$ for `LANG`, $\lambda=0.1$ for `ROUTE`/`ACT`; 3 VLM seeds, 5 BC/ACT/Oracle seeds; $\varepsilon_{\text{on}}$ is the empirical online error rate on gated queries):

| Task / Variant | BC | ACT | L@VLM | L@Grip | L@Held | R@VLM | R@Grip | R@Held | Online $\varepsilon_{\text{on}}$ (L / R: none$\to$held) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sort / semantic` | 0.506 | 0.526 | 0.233 | 0.457 | 0.500 | 0.243 | 0.453 | 0.487 | 0.82$\to$0.45 / 0.79$\to$0.37 |
| `sort / exec` | 0.600 | **0.776** | 0.200 | 0.317 | 0.343 | 0.253 | 0.373 | 0.420 | 0.45$\to$0.25 / 0.53$\to$0.39 |
| `stack / semantic` | 0.516 | 0.476 | 0.300 | 0.470 | 0.460 | 0.307 | 0.470 | 0.407 | 0.89$\to$0.60 / 0.84$\to$0.52 |
| `stack / exec` | 0.354 | 0.464 | 0.390 | 0.517 | 0.437 | 0.537 | 0.580 | **0.600** | 0.42$\to$0.31 / 0.26$\to$0.18 |

Key findings:

- **Uniform noise degrades gracefully up to $\varepsilon = 0.3$**: `LANG`($\varepsilon=0.3$) still beats `BC` on `sort/semantic` (`0.594` vs. `0.506`, $p=0.050$) and `stack/exec` (`0.568` vs. `0.354`, $p=0.0008$), because isotropic label errors average out across rounds.
- **Online distribution shift amplifies unhinted VLM blind spots**: Although the unhinted VLM scores `0.625` offline (`0.740` on `sort/semantic`), it predicts `pick` on nearly 100% of held-object states (`0.0%` online accuracy on `put`/`stack`), which make up 63–75% of online gated queries on semantic variants. Online error therefore spikes to $\varepsilon_{\text{on}} = 0.82\text{--}0.89$, collapsing performance below `BC`.
- **Proprioceptive gripper hints recover +12 to +27 pts across every cell**: Injecting binary (`Grip`) or color (`Held`) gripper state cuts $\varepsilon_{\text{on}}$ by 11–42 pts, eliminating semantic collapse (`sort/semantic` `0.233 -> 0.500`, $p=0.020$; `stack/semantic` `0.300 -> 0.470`/`0.460`, $p \le 0.058$). On `stack/exec`, `ROUTE@VLM_HELD` reaches **`0.600`** ($p=0.0007$ vs. `BC`, $p=0.038$ vs. `ROUTE`($\varepsilon=0.3$)), matching Oracle `ROUTE` (`0.572`, $p=0.29$) and outperforming `ACT` (`0.464`).
- **Structured errors remain worse than matched *online* uniform noise**: Even after proprioceptive hints bring online error down to $\varepsilon_{\text{on}} = 0.25$ (`sort/exec`) and $\varepsilon_{\text{on}} = 0.31$ (`stack/exec`), `LANG@VLM_HELD` (`0.343` and `0.437`) still significantly underperforms uniform `LANG`($\varepsilon=0.3$) (`0.448`, $p=0.015$; `0.568`, $p=0.007$) because remaining errors concentrate deterministically on task-progress blindness (74/74 `sort/exec` errors mislabel `pick green` as `pick red`), systematically overwriting Step-2 behavior.

![VLM vs Oracle comparison on OrderedStack at lambda=0.1, B=100](results/summary/vlm_comparison_stack_lam0.1_B100.png)

![VLM vs Oracle comparison on ColorSort at lambda=0.1, B=100](results/summary/vlm_comparison_sort_lam0.1_B100.png)

## Compute Infrastructure

All experiments ran on Digital Research Alliance of Canada Slurm clusters using single-GPU nodes: primarily NVIDIA L40S (48 GB VRAM, 4–6 CPU cores, 32–40 GB RAM) on Killarney, supplemented by NVIDIA H100 MIG slices (`1g.10gb` and `2g.20gb`, 2–8 CPU cores, 16–48 GB RAM) on Fir. Running 3–4 conditions concurrently per L40S, each 5-round IIL run averaged ~8–15 min on core tasks, ~15–25 min on complex tasks, and ~18 min with a co-located `Qwen2.5-VL-7B-Instruct` server (~250–350 GPU-hours total across all 1,414 IIL runs, BC checkpoints, and offline VLM evaluations).

## Repository Structure

| Path | Description |
| :--- | :--- |
| `envs.py` | Four ManiSkill3 tabletop tasks (`OrderedStack-v0`, `ColorSort-v0`, `ClearAndStack-v0`, `DrawerOrganize-v0`), `semantic`/`exec`/`mixed` variants, snapshot restore, and dual-view RGB camera rendering. |
| `expert.py` | Ground-truth / noisy `LanguageOracle` ($z_t^*$) and closed-loop Cartesian `ScriptedPickPlaceExpert` with release/regrasp recovery and articulated drawer manipulation. |
| `models.py` | Frozen CLIP `TextEncoder`, `HighLevelTransformer` $\pi_h(z \mid s, g, z_{\text{prev}})$, and dynamic-slot FiLM diffusion policy `FiLMDiffusionNet` $\pi_l(a \mid s, z)$. |
| `gate.py` | Shared two-level uncertainty gate ($u_h$ entropy + $u_l$ Diff-DAgger diffusion loss) and held-out threshold calibration ($\tau_h = \max(q_{0.75}, 0.40)$, $\tau_l = q_{0.95}$). |
| `attribution.py` | Root-cause (first-divergence) and counterfactual (oracle-$\pi_h$) semantic vs. execution failure attribution. |
| `vlm_expert.py` | Zero-shot multi-view VLM supervisor (`VLMOracle`) with optional proprioceptive gripper hints (`none`, `binary`, `color`), supporting local HuggingFace models (`Qwen2.5-VL`), shared HTTP inference, and OpenAI-compatible endpoints. |
| `collect_demos.py` | Collects scripted demonstrations segmented into $D_h$ and $D_l$ with trajectory `prev_z` tracking. |
| `train_bc.py` | Pretrains $(\pi_h, \pi_l)$ via behavior cloning, runs round-0 attribution, and calibrates $(\tau_h, \tau_l)$. |
| `run_iil.py` | Runs multi-round budgeted IIL across all channels (`bc`, `lang`, `act`, `act_label`, `route`, `random_lang`, `random_act`) with oracle, noisy-oracle, or VLM supervision. |
| `plot_results.py` | Aggregates seeds into `results/summary/summary.csv`, markdown summary tables (mean, IQM, 95% bootstrap CI, AUC, Welch's $t$-tests), and all summary figures. |
| `tools/` | Utilities: `eval_vlm_oracle.py` (offline VLM benchmark), `vlm_server.py` (shared GPU VLM HTTP server), `render_task_gallery.py` (ManiSkill3 1×4 task render gallery), `calibrate_complex_n.py`, and `download_vlm.sh`. |
| `tests/` | Unit tests for multi-stage environment/policy logic (`test_complex_tasks_logic.py`) and VLM prompt/parsing/gripper-hint/backend logic (`test_vlm_expert.py`). |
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

# 3. Run uniform noisy-oracle control (e.g., corruption rate epsilon=0.3)
python run_iil.py --task sort --variant semantic --channel lang --oracle_noise 0.3 --budget 100 --lam 0.0 --seed 0

# 4. Evaluate offline VLM accuracy on 200 robot-gated states (with optional gripper hint: none|binary|color)
python tools/eval_vlm_oracle.py \
  --vlm_model Qwen/Qwen2.5-VL-7B-Instruct \
  --vlm_layout separate --vlm_candidate_scope relevant --vlm_cot \
  --vlm_gripper_hint color \
  --out_dir results/vlm_eval/7B_v3_cot_held

# 5. Run online VLM-guided IIL (optionally via shared tools/vlm_server.py --port 8765)
python run_iil.py \
  --task stack --variant exec --channel route \
  --lang_supervisor vlm --vlm_model Qwen/Qwen2.5-VL-7B-Instruct \
  --vlm_layout separate --vlm_candidate_scope relevant --vlm_cot \
  --vlm_gripper_hint color \
  --budget 100 --lam 0.1 --seed 0

# 6. Regenerate aggregated tables, statistical tests, and figures -> results/summary/
python plot_results.py --results_dir results --out_dir results/summary

# 7. Run unit tests
python -m unittest discover -s tests -v
```

### Slurm Cluster Scripts (`slurm/`)

| Script | Sweep |
| :--- | :--- |
| `slurm/01_collect_and_bc.sh` | Demos + 5-seed BC + gate calibration for `stack` and `sort` (`--array=0-3`). |
| `slurm/03_sweep_act_lang.sh`, `slurm/05_sweep_route_b300.sh` | Full 5-seed `stack`/`sort` IIL sweeps across $\lambda \in \{0, 0.05, 0.1, 0.2\}$ and $B \in \{25, 100, 300\}$. |
| `slurm/07_complex_demos_and_bc.sh` | Calibrated demos + 5-seed BC for `clear_stack` and `drawer` across `semantic`/`exec`/`mixed` (`--array=0-5`). |
| `slurm/08_complex_sweep.sh` | Full 5-seed `clear_stack`/`drawer` IIL sweep at $B=100$, $\lambda \in \{0, 0.05, 0.1, 0.2\}$ (`--array=0-29`). |
| `slurm/10_vlm_eval.sh`, `slurm/13_vlm_hint_eval.sh` | 200-state offline dual-view VLM benchmarks (unhinted prompt/layout/CoT ablations and `binary`/`color` gripper hints). |
| `slurm/11_vlm_iil_sweep.sh`, `slurm/14_vlm_hint_iil_sweep.sh` | 3-seed online VLM IIL sweeps (`@VLM`, `@VLM_GRIP`, `@VLM_HELD`) with a shared local `tools/vlm_server.py` (`--array=0-11`). |
| `slurm/12_noisy_oracle.sh` | 5-seed uniform noisy-oracle sweep ($\varepsilon \in \{0.1, 0.2, 0.3, 0.5\}$) for `LANG` and `ROUTE` (`--array=0-19`). |

Equivalent H100 MIG scripts for the Fir cluster live under `slurm/fir/`.

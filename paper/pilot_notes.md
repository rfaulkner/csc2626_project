# ROUTE pilot (pre-fix loop), 2026-11-27

Setup: our own BC checkpoints (4 variants x 5 seeds), B=100, 5 rounds x 20 episodes,
Ryan's loop as of `5bd35e6` plus ROUTE, query logs and the new failure attribution.
These numbers are for checking the code and planning only. The final runs need Ryan's
loop fixes (budget-aware gate, sticky corrections, oversampling).

Outputs: `/scratch/dyyjkd/csc2626/results_yj`, report and plots in
`/scratch/dyyjkd/csc2626/summary_yj` (`week4_report.md`, `route_decisions_*.png`, `curve_*.png`).
Regenerate with `sbatch slurm/fir/summarize.sh` or
`python plot_results.py --results_dir /scratch/dyyjkd/csc2626/results_yj --out_dir /scratch/dyyjkd/csc2626/summary_yj`.

## Final success, mean of 5 seeds

| Variant | BC | LANG | ACT λ=0 | ACT λ=0.1 | ROUTE λ=0 | ROUTE λ=0.1 |
|---|---|---|---|---|---|---|
| stack/semantic | 0.44 | **0.47** | 0.32 | 0.34 | 0.42 | 0.42 |
| stack/exec | 0.15 | 0.38 | 0.44 | **0.50** | 0.42 | 0.41 |
| sort/semantic | 0.20 | 0.20 | **0.25** | 0.19 | 0.22 | 0.22 |
| sort/exec | 0.52 | 0.53 | 0.52 | **0.54** | 0.53 | 0.50 |

- The stack pattern from Ryan's runs replicates on fresh checkpoints: LANG wins semantic, ACT wins exec.
- ROUTE sits between the two in both stack variants, 0.02 to 0.09 below the better channel. No ROUTE difference is significant (Welch p > 0.3).
- On stack/exec at λ=0.1, ROUTE has the highest area under the cost curve (0.38 vs ACT 0.29, LANG 0.27). ACT catches up only in the last round.
- Sort is flat for every channel, as in Ryan's runs.

## ROUTE routes as intended

Escalations are 28-37% of ROUTE queries in the exec variants vs 15-18% in the semantic variants.

## Most language corrections are recovery, not reordering

89-97% of ROUTE switches in the exec variants (and 66-76% in stack/semantic) are the learner
trying to place or stack a cube it is not holding. After a missed grasp or a drop, pi_h's
previous-subgoal input still says the pick is done, so it moves on to the next subgoal.
pi_h never sees this situation in the demos. Consequences:

- LANG helps on stack/exec (0.15 -> 0.38) even though the root-cause attribution finds no
  semantic errors there. Language fixes the downstream high-level error that an execution failure causes.
- For the paper this is a finding: execution failures create high-level errors that a cheap
  language answer can repair. It also blurs the "semantic vs execution variant" design.
- Possible fixes if we want cleaner variants (Ryan's call): demos that include drop-and-regrasp
  recovery so pi_h learns `prev = pick c, c not held -> pick c`; or reset prev_z when the
  picked cube is no longer held (uses a privileged predicate, so less clean).

## Failure attribution (BC, round 0)

| Variant | Success | Sem (35% rule) | Sem (root cause) | Sem (language-fixable) |
|---|---|---|---|---|
| stack/semantic | 0.44 | 0.51 | 0.35 | 0.42 |
| stack/exec | 0.15 | 0.32 | 0.00 | 0.31 |
| sort/semantic | 0.20 | 0.78 | 0.73 | 0.76 |
| sort/exec | 0.52 | 0.27 | 0.00 | 0.19 |

- The 35% rule labels 27-32% of exec-variant episodes semantic. By root cause, all of them start as execution failures.
- About 30% of stack/exec episodes are still language-fixable (the recovery effect above).
- On sort/semantic all three labels agree (91% episode-level agreement). The failures there are genuine high-level errors.

## Gate spends the budget early (Ryan's problem 1)

LANG and ROUTE spend 94-100% of each round's queries in the first 5 of 20 episodes and reach
only 1.6-3.5 distinct episodes per round. ACT at λ=0 spreads over 6-10 episodes because takeovers
use up time steps. The `Query timing within a round` table in the report tracks this, so it
can check the budget-aware gate fix directly.

## Training collapses (Ryan's problem 4): diagnosed

Collapsed rounds (success near 0) are 97-100% execution failures with near-zero
language-fixable share, so pi_l breaks, not pi_h. The cause is pi_l's learned slot gate.
`FiLMDiffusionNet` sees the state only through two soft-selected slots (4 cubes + a goal
anchor) chosen by a softmax on the subgoal embedding. Some training runs settle on a gate
that leaves the cube out of a pick subgoal (e.g. "pick red cube" -> slots green/blue).
pi_l then cannot find the cube. The diffusion loss looks normal (stack/exec BC seed 3:
loss 0.027, the same as healthy seeds, but per-subgoal success 0.03).

Evidence: over all 172 final pilot checkpoints, the 6 collapsed ones all have a pick
subgoal whose cube is in neither slot, and none of the 166 healthy ones do. The same holds
for the 20 BC checkpoints (only stack/exec seed 3 is collapsed and flagged). ACT and ROUTE
retrain pi_l on new data every round, so they hit the bad gate more often. It is not
specific to takeover data: one BC run (demos only) also collapsed.

Check any checkpoint with:
`python tools/check_slot_gate.py --demos data/demos_stack_exec.pt CKPT ...`

Suggested fix (Ryan's call): supervise the gate with the objects the subgoal names, an
auxiliary cross-entropy on `slot_gate` logits (pick c -> src=dst=c; stack x on y -> src=x,
dst=y; put x in b bin -> src=x, dst=anchor). This uses only the subgoal text and the fixed
slot order, not privileged state. Hard-wiring the parsed selection is the simpler alternative.

## Noisy oracle (3 seeds, pre-fix loop)

Final success, collapsed runs excluded (n in parentheses where < 3):

| Variant | Channel | p=0 | p=0.1 | p=0.2 | p=0.3 |
|---|---|---|---|---|---|
| stack/semantic | LANG | 0.46 | 0.56 | 0.49 | 0.50 |
| stack/semantic | ROUTE λ=0.1 | 0.39 | 0.48 | 0.44 | 0.44 |
| stack/exec | LANG | 0.32 | 0.30 | 0.32 | 0.25 |
| stack/exec | ROUTE λ=0.1 | 0.61 (2) | 0.58 | 0.57 | 0.51 |
| sort/semantic | LANG | 0.23 | 0.23 (2) | 0.21 | 0.22 |
| sort/semantic | ROUTE λ=0.1 | 0.24 | 0.18 | 0.19 (2) | 0.23 (2) |
| sort/exec | LANG | 0.56 | 0.60 | 0.54 | 0.53 |
| sort/exec | ROUTE λ=0.1 | 0.55 | 0.53 | 0.55 | 0.60 |

Noise up to p=0.3 has little effect so far. The only consistent trend is ROUTE on stack/exec
(0.61 -> 0.51). This is expected with the current loop. Noisy labels are under 1% of D_h
(about 100 labels vs 6,400 demo examples), and a wrong switch lasts one 4-step chunk before
pi_h re-predicts. Re-run this sweep after the sticky-correction and oversampling fixes,
when a wrong answer will have more weight.

## Slot-gate fix A/B (branch `slot-gate-fix`, commit 617f431)

Prototype of the fix above: an auxiliary cross-entropy on the `slot_gate` logits
(weight 0.1, `CSC2626_GATE_AUX`), targets parsed from the subgoal text. Full replica of
the pilot: new BC checkpoints, 4 variants x 5 seeds, same loop, same eval seeds.
Outputs in `/scratch/dyyjkd/csc2626/{checkpoints,results,summary}_gatefix`.

Collapses (rounds 1-5 with success <= 0.05 / collapsed final checkpoints), stack/exec:

| | BC | LANG | ACT λ=0 | ACT λ=0.1 | ROUTE λ=0 | ROUTE λ=0.1 |
|---|---|---|---|---|---|---|
| original | 5/1 | 0/0 | 7/1 | 5/0 | 4/1 | 2/1 |
| gate fix | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

No variant has a collapsed round with the fix, and all 120 gate-fix final checkpoints pass
`tools/check_slot_gate.py`. With the fix, place subgoals also select the held cube and the
target ("stack red on green" -> red/green). Before, even healthy checkpoints often
selected only one of them ("stack blue on red" -> green/green on stack/exec).

BC round 0 (100 eval episodes, mean of 5 seeds; p is a paired t-test over seeds):

| Variant | original | gate fix | p |
|---|---|---|---|
| stack/semantic | 0.44 | 0.37 | 0.17 |
| stack/exec | 0.15 | 0.36 | 0.02 |
| sort/semantic | 0.20 | 0.21 | 0.45 |
| sort/exec | 0.52 | 0.49 | 0.19 |

Final success after 5 rounds (mean of 5 seeds):

| Variant | BC | LANG | ACT λ=0 | ACT λ=0.1 | ROUTE λ=0 | ROUTE λ=0.1 |
|---|---|---|---|---|---|---|
| stack/semantic | 0.37 | 0.39 | 0.29 | 0.36 | 0.39 | 0.40 |
| stack/exec | 0.36 | 0.54 | **0.58** | 0.53 | 0.55 | 0.56 |
| sort/semantic | 0.21 | 0.22 | 0.25 | 0.24 | 0.22 | 0.23 |
| sort/exec | 0.49 | 0.54 | 0.53 | 0.51 | **0.56** | 0.52 |

- stack/exec improves for every channel (+0.03 to +0.21). The ACT lead over LANG there
  mostly disappears (λ=0: 0.58 vs 0.54, p=0.10; λ=0.1: 0.53 vs 0.54).
- stack/semantic: LANG beats ACT at λ=0 (0.39 vs 0.29, p=0.014). BC and LANG are 0.07-0.08
  lower than in the original pilot. Not significant over seeds, but see the weight sweep below.
- ROUTE is within 0.03 of the best channel in every variant and cost setting.
- ROUTE escalates less on stack/exec (14-15% of queries vs 33-37% before) and confirms more
  (35-36% vs 16-25%). Recovery switches are still 94-95% of its switches there.
- The language-fixable share of BC failures on stack/exec is unchanged (0.34 vs 0.31). So the
  stale-subgoal recovery effect is not caused by the gate bug.

Implication: once pi_l stops collapsing, stack/exec no longer separates the channels. Most
of its remaining failures are language-fixable recovery cases. If we want an exec variant
where ACT clearly wins, the recovery fix (regrasp demos or resetting prev_z) matters more now.

### Which subgoals to supervise, and how strongly (BC only)

All 120 BC checkpoints re-evaluated with one evaluator (`tools/eval_ckpts.py`, 200 episodes
from seed 10000, fixed torch seed). Mean success over 5 seeds; p is a paired t-test vs no
supervision. "full" supervises src and dst for every subgoal; "pick" supervises only pick
subgoals; "dst" supervises pick subgoals and only the dst slot of place subgoals (weight 0.1).

| Variant | none | full w=0.03 | full w=0.1 | full w=0.3 | pick | dst |
|---|---|---|---|---|---|---|
| stack/semantic | 0.44 | 0.40 | 0.35 | 0.35 | **0.50** | 0.49 |
| stack/exec | 0.15 | 0.43 | **0.45** | 0.44 | 0.33 | 0.34 |
| sort/semantic | 0.19 | 0.19 | 0.19 | 0.20 | 0.20 | 0.20 |
| sort/exec | 0.51 | 0.47 | 0.47 | 0.49 | 0.49 | **0.53** |
| mean | 0.32 | 0.37 | 0.37 | 0.37 | 0.38 | **0.39** |

- Every version fixes stack/exec (full +0.28 to +0.30, pick/dst +0.18/+0.19, all p <= 0.04).
  No checkpoint in any version collapses.
- Full supervision costs 0.04-0.09 on stack/semantic (p = 0.02 at w=0.03 and 0.03 at w=0.3).
  Forcing src to the held cube helps on the small exec cubes and hurts on stack/semantic.
- pick and dst have no loss in any variant (stack/semantic +0.05/+0.06, n.s.).
- The weight matters little (0.03 to 0.3 within 0.05 everywhere).

Recommendation for the final runs: dst mode (`CSC2626_GATE_AUX_MODE=dst`). It is the minimal
fix (the named target must be in the dst slot), has the best mean, and does not trade one
variant against another. It is now the default on `slot-gate-fix`.

### Pilot with dst mode

Same pilot (4 variants x 5 seeds, original loop), BC checkpoints from the dst sweep.
Outputs in `/scratch/dyyjkd/csc2626/{results,summary}_gatedst`. No collapsed round in any run.

Final success, mean of 5 seeds:

| Variant | BC | LANG | ACT λ=0 | ACT λ=0.1 | ROUTE λ=0 | ROUTE λ=0.1 |
|---|---|---|---|---|---|---|
| stack/semantic | 0.51 | **0.55** | 0.29 | 0.48 | 0.50 | 0.47 |
| stack/exec | 0.29 | 0.35 | 0.56 | **0.59** | 0.54 | 0.54 |
| sort/semantic | 0.19 | 0.21 | 0.23 | 0.23 | 0.22 | 0.23 |
| sort/exec | 0.53 | **0.55** | 0.52 | 0.53 | 0.54 | 0.53 |

- The stack variants now separate the channels as designed. LANG beats ACT on stack/semantic
  (λ=0: 0.55 vs 0.29, p=0.0003; λ=0.1: 0.55 vs 0.48, p=0.21). ACT beats LANG on stack/exec
  (0.56 vs 0.35, p=0.005; 0.59 vs 0.35, p=0.002).
- ROUTE is close to the better channel in both: 0.01-0.04 below ACT on stack/exec (n.s.) and
  0.06-0.08 below LANG on stack/semantic (n.s.). It beats LANG on stack/exec (p <= 0.008) and
  ACT λ=0 on stack/semantic (p=0.002).
- ROUTE escalates more in exec variants: 18-25% of queries on stack/exec vs 12-13% on
  stack/semantic, and 29-34% on sort/exec vs 10-11% on sort/semantic.
- With full supervision LANG gained +0.18 on stack/exec; with dst only +0.06, although the BC
  language-fixable share is similar (0.34 vs 0.39). LANG's own final language-fixable share
  stays at 0.35 here, so its D_h corrections did not teach pi_h the recovery. This may change
  with sticky corrections and oversampling.
- Sort is still flat for every channel.

### Noisy oracle with dst mode (3 seeds, original loop)

Final success (seeds 0-2; p=0 is the dst pilot restricted to the same seeds):

| Variant | Channel | p=0 | p=0.1 | p=0.2 | p=0.3 |
|---|---|---|---|---|---|
| stack/semantic | LANG | 0.56 | 0.55 | 0.56 | 0.54 |
| stack/semantic | ROUTE λ=0.1 | 0.46 | 0.52 | 0.50 | 0.51 |
| stack/exec | LANG | 0.31 | 0.37 | 0.30 | 0.31 |
| stack/exec | ROUTE λ=0.1 | 0.54 | 0.45 | 0.45 | 0.40 |
| sort/semantic | LANG | 0.20 | 0.22 | 0.20 | 0.21 |
| sort/semantic | ROUTE λ=0.1 | 0.25 | 0.20 | 0.19 | 0.23 |
| sort/exec | LANG | 0.56 | 0.55 | 0.50 | 0.51 |
| sort/exec | ROUTE λ=0.1 | 0.54 | 0.52 | 0.58 | 0.56 |

Same picture as the sweep on the old checkpoints. LANG is unaffected (noisy labels are under 1%
of D_h). ROUTE on stack/exec is the only clear trend (0.54 -> 0.40). There a wrong answer
triggers a switch away from a correct subgoal instead of a confirm or an escalation. At p=0.3,
58% of its queries are switches but the learner was wrong in only 42%. The escalation share
falls from 18% to 14-17%. This is the expected weakness of language-first routing. Re-run after
the sticky-correction and oversampling fixes, which give each answer more weight.
Plots: `/scratch/dyyjkd/csc2626/summary_gatedst/noise_sweep_*.png`.

## Final sweep: ready to launch

`slurm/fir/launch_final.sh` chains BC (20 checkpoints) -> final sweep -> summary, all from one
frozen code snapshot. Per (variant, seed) the sweep runs 26 conditions: at B=100, bc, lang and
random_lang, plus act, act_label, random_act and route at λ in {0, 0.05, 0.1, 0.2}; at B=25 and
λ=0, bc and all six channels. A smoke test (1 round, tiny training) ran all 26 conditions and
the report in under 5 minutes.

Launch once Ryan's loop fixes and the gate fix are merged into the branch we run from:

    TAG=final CSC2626_GATE_AUX_MODE=dst RUN_EXTRA="<new loop flags, if any>" \
        bash slurm/fir/launch_final.sh

Outputs go to `/scratch/$USER/csc2626/{checkpoints,results,summary}_final`. Expected cost:
about 2 h per array task on a 1g.10gb MIG slice, 20 tasks.

## Ryan's `ryan/policy-fixes` (1b78f3c): BC with and without the gate loss

His branch adds all-cube geometry to pi_l (his fix for the dead-slot collapse), clause-aligned
instruction tokens for pi_h, stratified correction upweighting, 0.95 gate quantiles with a
tau_h floor, and an easier sort/exec (no action noise, bin_tol 0.0135 -> 0.018, expert put
tolerance 0.015 -> 0.008). It merges into `route` with no conflicts. The gate loss needs one
change on his models (`_encode_subgoal` instead of `z_mlp`); that is branch
`slot-gate-on-policy-fixes` (his commit + the three gate commits + e46d168).

BC success, `tools/eval_ckpts.py` (200 episodes from seed 10000, torch seed 0), mean of 5 seeds.
"main" columns are the earlier checkpoints of the original models, evaluated the same way.
p-values are paired t-tests over seeds.

| Variant | main | main + dst | policy-fixes | policy-fixes + dst | dst effect on policy-fixes |
|---|---|---|---|---|---|
| stack/semantic | 0.44 | 0.49 | 0.34 | **0.50** | +0.16 (p=0.009) |
| stack/exec | 0.15 | 0.34 | 0.23 | **0.35** | +0.12 (p=0.006) |
| sort/semantic | 0.19 | 0.20 | 0.42 | **0.44** | +0.01 (p=0.14) |
| sort/exec | 0.51 | 0.53 | 0.96 | **0.97** | +0.01 (p=0.41) |

- The gate loss is still needed. Without it, policy-fixes is worse than main on stack/semantic
  (0.34 vs 0.44, p=0.03). With it, both stack variants match main + dst (p>0.7).
- The all-cube input removes hard misses (0 pick subgoals miss their cube in all 20 checkpoints),
  but 4 of 5 stack/exec checkpoints still miss a place target. With dst there are none.
- The clause-aligned instruction encoding fixes sort/semantic: 0.19 -> 0.42 (p=0.0001).
- sort/exec is now nearly solved by BC (0.96-0.97, 1-2% semantic failures). No channel can
  improve it, so it no longer tests the channels. It needs a harder setting (test below).
- Calibrated gate fire rate is 9% of decisions on every variant (was about 20-25%). Label
  smoothing in pi_h raises tau_h well above the 0.05 floor (0.33-1.8).

### Which sort/exec change removed the headroom

BC on policy-fixes + dst gate loss, 5 seeds, train_bc's own evaluation (100 episodes). The demos are
the committed ones from Nov 25 in every row. Expert success comes from collecting 40 fresh demos
with the scripted expert and its new 0.008 put tolerance.

| Action noise | bin_tol | BC success | Expert success |
|---|---|---|---|
| 0 (policy-fixes) | 0.018 (policy-fixes) | 0.98 | not measured |
| 0.048 | 0.018 | 0.73 | 91% |
| 0 | 0.0135 | 0.83 | 100% |
| 0.048 (original) | 0.0135 (original) | 0.47 | 85% |

Both changes made the task easier, and together they leave no headroom. Restoring the original
noise and tolerance while keeping the expert fix (put tolerance 0.008 < bin_tol) gives BC 0.47,
close to the old 0.51. That keeps sort/exec an execution-heavy variant with room to improve and
matches the setup text in the draft. Ryan's call, since envs.py is his area.

## Pilot on the new code (policy-fixes + dst gate loss), original loop

Code: `route` + `ryan/policy-fixes` + gate loss (test branch `test/merge-ryan`, snapshot 8a039f3).
This includes his upweighting, 0.95 gate and pi_h changes, but not budget pacing or sticky LANG
(not written yet). sort/exec uses the original noise 0.048 and bin_tol 0.0135 with his expert
fix. BC checkpoints from the A/B above. 5 seeds, B=100. Each task (6 conditions) took about 30 min.
Results: `/scratch/dyyjkd/csc2626/results_v2`, report in `summary_v2/week4_report.md`.

Final success (mean of 5 seeds). In parentheses: old dst pilot on the original models.

| Variant | BC | LANG | ACT λ0 | ACT λ0.1 | ROUTE λ0 | ROUTE λ0.1 |
|---|---|---|---|---|---|---|
| stack/semantic | 0.54 (0.51) | 0.55 (0.55) | 0.46 (0.29) | 0.46 (0.48) | 0.54 (0.50) | 0.54 (0.47) |
| stack/exec | 0.33 (0.29) | **0.62** (0.35) | 0.58 (0.56) | 0.60 (0.59) | **0.64** (0.54) | 0.59 (0.54) |
| sort/semantic | 0.50 (0.19) | 0.50 (0.21) | 0.54 (0.23) | 0.54 (0.23) | 0.54 (0.22) | 0.51 (0.23) |
| sort/exec | 0.48 (0.53) | 0.49 (0.55) | 0.53 (0.52) | 0.47 (0.53) | 0.47 (0.54) | 0.48 (0.53) |

- stack/exec: every channel beats BC (paired p: LANG 0.005, ACT λ0 0.02, ROUTE λ0 0.002). LANG
  now matches ACT (+0.04, p=0.52). In the old pilot ACT won here by 0.21.
- Nothing else beats BC. stack/semantic: LANG +0.01, ROUTE +0.00, ACT λ0 -0.08 (p=0.10).
  sort/semantic: all within 0.04 (p>0.28). sort/exec: all within 0.04 (p>0.43).
- Budgets are matched: runs spend 92-100 of B=100, except ACT λ0 on stack/exec (72) and
  sort/semantic (81).
- Queries still bunch early. LANG reaches 3-5 distinct episodes per round of 20, and the last
  queried episode is 3-8 (problem 1).

Why LANG works on stack/exec. Of the queries where the learner's subgoal was wrong, 89% are
recovery: the learner wants to place a cube it no longer holds and the answer is to pick it
again. The same holds on sort/exec (87%), but there only 0.20 of BC episodes are
language-fixable (vs 0.40 on stack/exec). On the semantic variants recovery is 43-52% of the
wrong subgoals, and true choice errors make up the rest (wrong cube to pick 30-33%, wrong place
target 9-21%). Language labels fix a repeated pattern like re-picking more easily than
instruction-specific choices. For RQ2, the language-fixable label predicts where LANG helps
(stack/exec), while the root-cause label calls stack/exec failures 100% execution.

### Ablation: correction upweighting off (CSC2626_CORR_FRAC_H/L=0)

| Variant | LANG on / off | ACT λ0 on / off | ROUTE λ0 on / off |
|---|---|---|---|
| stack/semantic | 0.55 / 0.51 | 0.46 / 0.48 | 0.54 / 0.51 |
| stack/exec | 0.62 / 0.54 | 0.58 / 0.67 | 0.64 / 0.59 |
| sort/semantic | 0.50 / 0.51 | 0.54 / 0.53 | 0.54 / 0.55 |
| sort/exec | 0.49 / 0.51 | 0.53 / 0.56 | 0.47 / 0.50 |

No difference is significant (all p>0.12). Upweighting is not what made LANG work on stack/exec:
LANG still reaches 0.54 without it, against 0.35 on the original models. The gain comes from his
other changes, most likely the pi_h regularization (dropout, label smoothing, state noise).

### More budget does not help the semantic variants (B=300)

| Variant | BC | LANG B100 / B300 | ACT λ0 B100 / B300 | ROUTE λ0 B100 / B300 |
|---|---|---|---|---|
| stack/semantic | 0.54 | 0.55 / 0.52 | 0.46 / 0.40 (p=0.04 vs BC) | 0.54 / 0.50 |
| stack/exec | 0.33 | 0.62 / 0.63 | 0.58 / 0.58 | 0.64 / 0.62 |
| sort/semantic | 0.50 | 0.50 / 0.51 | 0.54 / 0.54 | 0.54 / 0.53 |

At B=300 the gate does not fire often enough to spend the budget (LANG uses 208-260, ACT 89-133).

### Diagnostic: language labels at every decision

LANG with the gate always firing and B=5000: pi_h gets the oracle subgoal at nearly every decision
of every interactive episode (3,300-3,700 labels per run).

| Variant | BC | LANG B100 | Full labels | Lang-fixable failures (BC -> full) |
|---|---|---|---|---|
| stack/semantic | 0.54 | 0.55 | **0.70** (p=0.046) | 0.29 -> 0.15 |
| stack/exec | 0.33 | 0.62 | **0.68** (p<0.001) | 0.40 -> 0.20 |
| sort/semantic | 0.50 | 0.50 | **0.97** (p<0.001) | 0.48 -> 0.01 |

pi_h can learn from on-policy language labels: sort/semantic reaches 0.76 after one round
(about 650 labels) and 0.97 after five. The language channel is not the bottleneck on the
semantic variants. The labels the gate collects are too few and too poorly targeted.

### The gate misses most wrong subgoals

Round-1 decisions of the full-label runs (pi_h is still the BC policy), with the real BC
thresholds applied after the fact:

| Variant | Learner wrong | Gate fires | Wrong decisions caught | P(wrong given fire) | AUROC u_h / u_l |
|---|---|---|---|---|---|
| stack/semantic | 34% | 10% | 27% (u_h alone 9%) | 86% | 0.81 / 0.74 |
| stack/exec | 18% | 6% | 26% (u_h alone 8%) | 83% | 0.82 / 0.87 |
| sort/semantic | 25% | 3% | 6% (u_h alone 4%) | 46% | 0.81 / 0.53 |

u_h ranks wrong subgoals well (AUROC 0.81 everywhere). The 0.95 quantile makes it fire too
rarely: at a 5% fire rate it catches 13% of wrong subgoals, at 15% it catches 34-58%, and at 25%
it catches 52-71%. On sort/semantic u_l carries no information about subgoal errors (AUROC
0.53), so the OR gate spends LANG queries on decisions where the subgoal is right.

### Targeting: LANG gated on u_h only, tau_h at the 75th percentile

tau_h set per seed to the 75th percentile of round-1 u_h in the full-label runs (0.49-1.14,
against 0.95-quantile values of 1.46-1.89); u_l does not trigger queries. 5 seeds.

| Variant | BC | LANG default gate B100 / B300 | LANG u_h q75 B100 / B300 |
|---|---|---|---|
| stack/semantic | 0.54 | 0.55 / 0.52 | 0.57 / 0.58 |
| sort/semantic | 0.50 | 0.50 / 0.51 | 0.56 / **0.69** |

- sort/semantic at B=300: 0.69 vs 0.51 with the default gate (p=0.014) and vs BC 0.50 (p=0.005).
  The u_h gate spends the whole budget (300 vs 208) on decisions where pi_h is uncertain.
- stack/semantic does not move at these budgets (p>0.38), although full labels reach 0.70.
- So on the semantic variants the gate decides whether LANG helps at all. Options for the
  final sweep (problem 1): lower the u_h quantile to about 0.75, pace queries over the round,
  and add a larger budget (B=300) next to B=100.

### Noise-free sort/exec settings (Ryan keeps action noise off)

Ryan confirmed that dropping the action noise is deliberate and recollected the sort/exec demos
under his settings (6d8c3ec). His BC on them: 0.97. BC (policy-fixes + dst gate loss) on his new
demos, no action noise, 5 seeds, train_bc evaluation (100 episodes):

| bin_tol | Pushes (prob / vel) | BC success | Expert success |
|---|---|---|---|
| 0.018 (his) | 0.045 / 0.075 (his) | 0.97 (his run) | not measured |
| 0.0135 | 0.045 / 0.075 | 0.92 | 100% |
| 0.010 | 0.045 / 0.075 | **0.71** | 87% |
| 0.018 | 0.09 / 0.10 | 0.99 | 100% |
| 0.0135 | 0.09 / 0.10 | 0.93 | 100% |

Stronger pushes change nothing. Pushes only nudge cubes resting on the table, and a closed-loop
policy re-targets them. Without noise, only a tighter tolerance makes the task harder:
bin_tol 0.010 leaves BC at 0.71 with the expert at 87%. For comparison, the original noise
(0.048) with bin_tol 0.0135 gave BC 0.47 with the expert at 85%.

## Gate pilot: pacing and a lower u_h quantile

Code: `test/merge-ryan` plus a TEST ONLY linear pacing rule (9abdd84, `CSC2626_PACE=1`). By the
end of episode e a run may have spent at most (e+1)/20 of the round budget, and unused share
carries over. This stands in for Ryan's budget-aware gate. Thresholds come from
`tools/gate_scores.py` on the same 20 calibration rollouts per checkpoint, with tau_l at q0.95
in every row. λ=0, 5 seeds, the BC checkpoints above. sort/exec is noise-free with bin_tol 0.010
(BC 0.72 on run_iil's evaluation). Outputs: `results_gate3_{q95,q75,q75m40}`, table from
`sweeps/analyze_gate3.py` (both in `/scratch/dyyjkd/csc2626`).

Final success, B=100 / B=300. "q75, floor" means tau_h = max(q0.75, 0.4). On the semantic
variants every q0.75 threshold is already above 0.4, so the floor changes nothing there.

| Variant | BC | Gate | LANG | ACT | ROUTE |
|---|---|---|---|---|---|
| stack/semantic | 0.54 | q95, unpaced (pilot above) | 0.55 / 0.52 | 0.46 / 0.40 | 0.54 / 0.50 |
| | | q95, paced | 0.50 / 0.49 | 0.47 / 0.44 | 0.51 / 0.45 |
| | | q75 (= q75, floor), paced | 0.55 / **0.63** | 0.41 / 0.36 | 0.56 / 0.53 |
| stack/exec | 0.33 | q95, unpaced | 0.62 / 0.63 | 0.58 / 0.58 | 0.64 / 0.62 |
| | | q95, paced | 0.62 / 0.61 | 0.65 / 0.69 | 0.65 / 0.58 |
| | | q75, paced | 0.53 / 0.60 | 0.62 / 0.65 | 0.55 / 0.53 |
| | | q75, floor, paced | 0.65 / 0.65 | 0.62 / 0.68 | 0.62 / 0.56 |
| sort/semantic | 0.50 | q95, unpaced | 0.50 / 0.51 | 0.54 / 0.54 | 0.54 / 0.53 |
| | | q95, paced | 0.54 / 0.59 | 0.54 / 0.54 | 0.54 / 0.64 |
| | | q75 (= q75, floor), paced | **0.70 / 0.78** | 0.52 / 0.54 | 0.67 / 0.77 |
| sort/exec (bin_tol 0.010) | 0.72 | q95, paced | 0.73 / 0.62 | 0.63 / 0.62 | 0.64 / 0.66 |
| | | q75, paced | 0.74 / 0.70 | 0.65 / 0.68 | 0.63 / 0.61 |
| | | q75, floor, paced | 0.74 / 0.65 | 0.66 / 0.68 | 0.63 / 0.63 |

- Pacing spreads the queries. LANG now queries 13-20 of the 20 episodes in a round (3-5 without
  pacing). It spends 91-100% of B=100 and 76-100% of B=300.
- On the semantic variants the lower quantile is what makes LANG work. sort/semantic: LANG 0.70
  at B=100 (p=0.03 vs BC) and 0.78 at B=300 (p=0.003). stack/semantic: 0.63 at B=300 (p=0.09).
  With q95 and pacing they stay at 0.49-0.59.
- With q75 (floor), LANG beats ACT on both semantic variants. stack/semantic: +0.14 at B=100
  (paired p=0.04) and +0.27 at B=300 (p=0.002). sort/semantic: +0.18 (p=0.009) and +0.24
  (p=0.001). ACT stays at or below BC there (stack/semantic B=300: 0.36, p=0.007 vs BC).
- Entropy floor. With label smoothing 0.05, a confident pi_h still has about 0.29 nats of
  entropy. On the exec variants 95% of calibration decisions sit below 0.35, so q0.75 lands at
  about 0.30 and the u_h gate fires at random among confident decisions. On stack/exec only 13%
  of LANG queries then hit a wrong subgoal (38% at q95), and LANG drops to 0.53. A floor of 0.4
  restores it (0.65 / 0.65) and cuts the exec fire rate from 26-29% to 5-20%. The current
  min_tau_h=0.05 is below the floor and has no effect.
- stack/exec: every channel helps by about the same amount (LANG - ACT: +0.02, p=0.49 at B=100;
  -0.03, p=0.50 at B=300).
- sort/exec at bin_tol 0.010: no channel beats BC, and ACT and ROUTE fall below it (ACT -0.04 to
  -0.10, ROUTE -0.06 to -0.11). 85% of ACT takeovers are on pick subgoals, because u_l peaks while grasping, but the
  failures at this tolerance are placement misses. More expert pick data does not fix them.
- ROUTE follows LANG on the semantic variants (within 0.03, except stack/semantic B=300: -0.10,
  p=0.25). It does not beat the best single channel on any variant.

Suggested final gate: tau_h = max(q0.75, 0.4), tau_l = q0.95, pacing within each round
(Ryan's budget-aware gate), and B=300 next to B=100.

### Noisy oracle under the suggested gate

Job 7224079 (`sweeps/noise3.sh`, analysis `sweeps/analyze_noise3.py`). Same gate and pacing as
above (tau_h = max(q0.75, 0.4), tau_l = q0.95), lambda 0, 5 seeds. With probability p the oracle
returns a uniformly random wrong subgoal. p=0 is the gate pilot run. ACT does not use the
language oracle, so its noise-free value is the reference. Preliminary: sticky LANG (Ryan) will
change how long a wrong answer stays active.

Final success, p = 0 / 0.1 / 0.2 / 0.3:

| Variant | B | BC | ACT | LANG | ROUTE | ROUTE escalate share (p=0 / 0.3) |
|---|---|---|---|---|---|---|
| stack/semantic | 100 | 0.54 | 0.41 | .55 / .52 / .52 / .54 | .56 / .49 / .52 / .49 | 0.20 / 0.12 |
| stack/semantic | 300 | 0.54 | 0.36 | .63 / .55 / .50 / **.41** | .53 / .47 / .44 / .45 | 0.10 / 0.05 |
| sort/semantic | 100 | 0.50 | 0.52 | .70 / .69 / .67 / .62 | .67 / .66 / .61 / .54 | 0.26 / 0.17 |
| sort/semantic | 300 | 0.50 | 0.54 | .78 / .72 / .60 / **.54** | .77 / .73 / .61 / .57 | 0.16 / 0.09 |
| stack/exec | 100 | 0.33 | 0.62 | .65 / .60 / .60 / .56 | .62 / .59 / .62 / .62 | 0.45 / 0.27 |
| stack/exec | 300 | 0.33 | 0.68 | .65 / .63 / .54 / .59 | .56 / .59 / .60 / .60 | 0.38 / 0.18 |
| sort/exec | 100 | 0.72 | 0.66 | .74 / .75 / .68 / .69 | .63 / .66 / .63 / .66 | 0.98 / 0.60 |
| sort/exec | 300 | 0.72 | 0.68 | .65 / .68 / .63 / .60 | .63 / .59 / .55 / .50 | 0.90 / 0.50 |

- Noise removes the language gain on the semantic variants, and more budget makes it worse.
  At B=300 and p=0.3, LANG falls by 0.22 on stack/semantic (paired p<0.001, now 0.14 below BC,
  p=0.011) and by 0.24 on sort/semantic (p=0.005, back to ACT's 0.54). At B=100 the same noise
  costs LANG at most 0.07 (p≥0.14), because fewer wrong labels enter D_h.
- p=0.1 keeps most of the gain (sort/semantic 0.72 at B=300). LANG stays above ACT up to p=0.2 on
  both semantic variants (B=300: 0.50 vs 0.36 and 0.60 vs 0.54).
- ROUTE is not more robust than LANG on the semantic variants. It loses about as much (sort/semantic
  B=300: -0.20, p=0.022), since a wrong answer that differs from the learner's subgoal triggers
  the same harmful switch.
- On stack/exec ROUTE does not lose anything (0.59-0.62 at B=100, 0.56-0.60 at B=300). A wrong answer there
  mostly costs an escalation (escalate share 0.45 -> 0.27 at B=100), and the expert still drives
  toward the true subgoal. LANG loses 0.06-0.09 (p≥0.11).
- sort/exec: noise turns ROUTE's escalations into wrong switches (escalate share 0.90 -> 0.50 at
  B=300), and ROUTE falls to 0.50 (-0.13 vs p=0, p=0.013).

## Final noisy-oracle sweep (final code, Ryan's v2 checkpoints)

Job 7410936, `slurm/fir/30_noisy_oracle.sh` from snapshot 88a42c8 (f19aadd plus the script and
Ryan's 15-demo `data/demos_sort_exec.pt`). Checkpoints: Ryan's `bc_checkpoints_v2` (20 dirs,
tau_h = max(q0.75, 0.4), tau_l = q0.95). LANG and ROUTE at lambda 0, B=100 and B=300,
p in {0.1, 0.2, 0.3}, 5 seeds, into `/scratch/dyyjkd/csc2626/results_final_noise`. All 240 runs
finished 5 rounds. BC is the round-0 evaluation stored with each checkpoint
(`eval0_n100_v2.json`). p=0 comes from Ryan's main sweep and is not in this table yet
(`sweeps/analyze_final_noise.py --p0_root <his results>` adds it).

Final success, p = 0.1 / 0.2 / 0.3, and p=0.3 minus BC (paired t-test over seeds):

| Variant | B | BC | LANG | LANG p=0.3 - BC | ROUTE | ROUTE p=0.3 - BC | ROUTE escalate share (p=0.1 / 0.3) |
|---|---|---|---|---|---|---|---|
| stack/semantic | 100 | 0.52 | .54 / .51 / .55 | +0.04 (p=0.41) | .49 / .54 / .51 | -0.01 (p=0.89) | 0.12 / 0.07 |
| stack/semantic | 300 | 0.52 | .57 / .55 / .51 | -0.01 (p=0.75) | .51 / .48 / .40 | -0.11 (p=0.048) | 0.08 / 0.04 |
| sort/semantic | 100 | 0.51 | .67 / .63 / .58 | +0.07 (p=0.050) | .56 / .56 / .57 | +0.07 (p=0.22) | 0.20 / 0.18 |
| sort/semantic | 300 | 0.51 | .76 / .71 / .61 | +0.10 (p=0.092) | .71 / .59 / .50 | -0.01 (p=0.89) | 0.16 / 0.11 |
| stack/exec | 100 | 0.35 | .58 / .52 / .54 | +0.18 (p=0.023) | .60 / .55 / .58 | +0.23 (p=0.024) | 0.37 / 0.23 |
| stack/exec | 300 | 0.35 | .55 / .51 / .52 | +0.17 (p=0.019) | .59 / .54 / .48 | +0.13 (p=0.10) | 0.27 / 0.17 |
| sort/exec | 100 | 0.60 | .53 / .49 / .43 | -0.17 (p=0.001) | .64 / .71 / .56 | -0.04 (p=0.43) | 0.57 / 0.45 |
| sort/exec | 300 | 0.60 | .52 / .49 / .36 | -0.24 (p=0.004) | .67 / .53 / .47 | -0.13 (p=0.010) | 0.46 / 0.32 |

- More noise lowers LANG on sort/semantic, and more so at B=300 (0.76 to 0.61 from p=0.1 to
  p=0.3, paired p=0.008). ROUTE drops further there (0.71 to 0.50, p=0.006).
- sort/exec: noisy language answers push LANG below BC at every noise level (0.53 at p=0.1,
  0.36 at p=0.3 and B=300). The instruction order is fixed in this variant, so the learner's
  subgoal is usually right and a wrong answer can only hurt. Sticky LANG then holds the wrong
  subgoal for up to 45 steps.
- stack/exec: both channels stay well above BC at every noise level (0.48-0.60 vs 0.35).
- As in the pilot, noise lowers ROUTE's escalate share (wrong answers that differ from the
  learner's subgoal become switches).

### With p=0 from Ryan's main sweep (e9b2044)

`sweeps/analyze_final_noise.py --p0_root /scratch/dyyjkd/csc2626/results_ryan_final`.
LANG at p = 0 / 0.3, and the paired change:

| Variant | B=100 | B=300 |
|---|---|---|
| stack/semantic | 0.58 / 0.55 (-0.02, p=0.49) | 0.58 / 0.51 (-0.07, p=0.10) |
| sort/semantic | 0.77 / 0.58 (-0.20, p<0.001) | 0.85 / 0.61 (-0.25, p=0.001) |
| stack/exec | 0.58 / 0.54 (-0.04, p=0.24) | 0.62 / 0.52 (-0.10, p=0.09) |
| sort/exec | 0.57 / 0.43 (-0.14, p=0.004) | 0.59 / 0.36 (-0.23, p=0.010) |

- On sort/semantic, 30% wrong answers shrink LANG's lead over ACT from 0.25 to 0.06 at B=100
  (ACT 0.52) and from 0.32 to 0.07 at B=300 (ACT 0.54).
- ROUTE loses as much or more: sort/semantic B=300 0.80 to 0.50 (p<0.001), sort/exec B=300 0.75
  to 0.47 (p<0.001). Its escalate share on sort/exec falls from 0.71 to 0.45 (B=100) and from
  0.62 to 0.32 (B=300).

## Final main sweep (Ryan, e9b2044)

598 of 600 runs (missing: stack/semantic ROUTE B=300 seed 0, stack/exec RANDOM_ACT B=25 seed 1).
Extracted to `/scratch/dyyjkd/csc2626/results_ryan_final`. Chart:
`sweeps/plot_channel_bars.py --root <that dir> --tag final --budget 100` (also 300, 25).
Final success at lambda 0, LANG / ACT / ROUTE, BC in the second column. LANG - ACT with paired p.

| Variant | BC | B=25 | B=100 | B=300 | LANG - ACT at B=100 | at B=300 |
|---|---|---|---|---|---|---|
| stack/semantic | 0.52 | .53 / .44 / .52 | .58 / .42 / .55 | .58 / .37 / .54 | +0.16 (p=0.025) | +0.23 (p<0.001) |
| sort/semantic | 0.51 | .58 / .52 / .50 | .77 / .52 / .67 | .85 / .54 / .80 | +0.25 (p<0.001) | +0.32 (p=0.001) |
| stack/exec | 0.35 | .51 / .46 / .50 | .58 / .61 / .57 | .62 / .63 / .56 | -0.04 (p=0.15) | -0.01 (p=0.92) |
| sort/exec | 0.60 | .60 / .74 / .67 | .57 / .77 / .69 | .59 / .80 / .75 | -0.20 (p=0.003) | -0.20 (p=0.003) |

- The winner follows the failure type. LANG wins on both semantic variants, and ACT stays at
  or below BC there. ACT wins on sort/exec, where LANG does not improve on BC. On stack/exec all
  three channels lift BC from 0.35 to about 0.6.
- ROUTE never beats the better single channel, but it stays within 0.10 of it at B=100 (largest
  gap: sort/semantic, 0.67 vs 0.77) and within 0.07 at B=300. The wrong single channel costs
  up to 0.25 at B=100 (ACT on sort/semantic) and 0.32 at B=300.

### BC failure attribution (final checkpoints, round-0 evaluation, mean over 5 seeds)

Share of failed episodes labeled semantic under each rule (seed range in parentheses), next to
the LANG - ACT gap at B=100 from the table above:

| Variant | BC failures | Threshold rule (35%) | Root cause | Language-fixable (counterfactual) | LANG - ACT, B=100 |
|---|---|---|---|---|---|
| sort/semantic | 0.49 | 0.95 (0.93-1.00) | 0.95 (0.94-0.98) | 0.95 (0.92-0.98) | +0.25 |
| stack/semantic | 0.48 | 0.82 (0.76-0.88) | 0.37 (0.22-0.47) | 0.67 (0.56-0.75) | +0.16 |
| stack/exec | 0.65 | 0.48 (0.38-0.52) | 0.00 | 0.56 (0.51-0.66) | -0.04 |
| sort/exec | 0.40 | 0.42 (0.30-0.55) | 0.00 | 0.18 (0.09-0.30) | -0.20 |

- The language-fixable share orders the four variants exactly as the LANG - ACT gap does
  (4 points, so only a rank agreement, not a test). The threshold rule gives the same order, but
  it calls 42-48% of exec failures semantic although the root cause never is. The root-cause
  label ties the two exec variants at 0.
- On stack/exec, oracle subgoals alone would fix 56% of BC failures even though the root cause
  is never semantic. After a drop the learner keeps its stale subgoal, and the oracle points it
  back to the right step. This fits LANG matching ACT there.
- On sort/exec only 18% are language-fixable, and ACT wins by 0.20.

## One-shot routers vs the cascade (branch `router`, 6ada445; job 9175217)

ROUTE always asks for language first and escalates only when z* = z and the low-level gate fires.
Two routers pick LANG or ACT per gated query, both on the final checkpoints, B=100, 5 seeds:
- `route_oracle`: LANG if the learner's subgoal is wrong, else takeover (wrong-subgoal oracle).
- `route_learned`: round 1 runs the cascade; later rounds use a logistic regression on
  [u_h/tau_h, u_l/tau_l, gate bits, place verb, step fraction, interactions], refit after every round.
At lambda 0 a takeover costs 1, the same as a LANG query, so ROUTE's escalation (cost 2) is the only
price difference. `sweeps/analyze_routers.py`.

Final success at lambda 0 (paired t-test over seeds):

| Variant | LANG | ACT | ROUTE | Oracle router | Learned router |
|---|---|---|---|---|---|
| stack/semantic | 0.58 | 0.42 | 0.55 | 0.46 (vs ROUTE p=0.06) | 0.44 (p=0.07) |
| sort/semantic | 0.77 | 0.52 | 0.67 | 0.59 (p=0.04) | 0.64 (p=0.24) |
| stack/exec | 0.58 | 0.61 | 0.57 | 0.56 (p=0.63) | 0.62 (p=0.17) |
| sort/exec | 0.57 | 0.77 | 0.69 | 0.70 (p=0.80) | 0.75 (p=0.02) |

Labels added over rounds 1-5 (mean per seed), D_h / D_l steps:

| Variant | LANG | ACT | ROUTE | Oracle | Learned |
|---|---|---|---|---|---|
| stack/semantic | 94 / 0 | 0 / 2547 | 89 / 217 | 43 / 1603 | 62 / 973 |
| sort/semantic | 94 / 0 | 0 / 2584 | 81 / 308 | 39 / 1386 | 51 / 1032 |
| stack/exec | 86 / 0 | 0 / 1285 | 66 / 612 | 34 / 1412 | 47 / 1156 |
| sort/exec | 94 / 0 | 0 / 1723 | 57 / 752 | 12 / 1542 | 26 / 1354 |

- The wrong-subgoal oracle is not a ceiling. On the semantic variants it loses to ROUTE (sort/semantic
  0.59 vs 0.67) and to LANG (0.59 vs 0.77, p=0.005). It sends the 60% of gated queries whose subgoal
  is already right to ACT, so it adds half as many high-level labels as ROUTE (39 vs 81). ROUTE's
  "confirm" answers are labels at states where the high-level policy is uncertain, and they help
  even though they change no action. Extra takeover data does not help there (ACT is worst).
- On sort/exec, skipping the language check helps. The learned router reaches 0.75 vs ROUTE 0.69
  (p=0.019) and is within 0.02 of ACT (0.77, p=0.34). It sends 80% of rounds 2-5 queries to ACT
  (ROUTE escalates 69% of its queries but pays 2 each, so it gets 32 takeovers per seed vs 62).
- The learned router matches the oracle's choice on 65-82% of queries (rounds 2-5), rising over
  rounds (sort/exec 0.73 in round 2 to 0.89 in round 5). It beats the oracle on sort/semantic and
  both exec variants, again because it sends more queries to LANG.
- So the right routing target is not "is the subgoal wrong" but which label improves the policy
  more. Language labels at uncertain states are worth asking for even when the subgoal is right.

Lambda 0.1 (job 9175217) is not a fair test: the routers checked takeover cost against the paced
per-episode cap while ROUTE escalation checks the round budget, so 37-51% of router queries fell back
to LANG. Fixed in 7a64cfe (no effect at lambda 0); lambda 0.1 rerun is job 9678993
-> results_router_l01.

## VLM supervisor vs uniform oracle noise (Ryan d98a895; noise jobs 9174540/9174541)

Same checkpoints (round-0 success identical per seed). VLM runs have 3 seeds; noise runs 5.
Online error = share of LANG answers with z_answer != z_true. Hints: binary = holding or not,
color = color of the held cube (Ryan's dirs `_grip` and `_held`). `sweeps/analyze_vlm_vs_noise.py`.

Uniform noise, LANG lambda 0, 5 seeds: p = 0 / 0.1 / 0.2 / 0.3 / 0.5 / 0.8

| Variant | BC | LANG |
|---|---|---|
| stack/semantic | 0.52 | .58 / .54 / .51 / .55 / .50 / .41 |
| sort/semantic | 0.51 | .77 / .67 / .63 / .58 / .49 / .40 |
| stack/exec | 0.35 | .58 / .58 / .52 / .54 / .47 / .39 |
| sort/exec | 0.60 | .57 / .53 / .49 / .43 / .34 / .23 |

LANG@VLM (3 seeds) vs LANG with uniform noise at the same error (interpolated, seeds 0-2):

| Variant | Hint | VLM error | LANG@VLM | Uniform, same error | Oracle |
|---|---|---|---|---|---|
| stack/semantic | none | 0.89 | 0.30 | 0.44 | 0.59 |
| | binary | 0.50 | 0.47 | 0.52 | |
| | color | 0.60 | 0.46 | 0.49 | |
| sort/semantic | none | 0.82 | 0.23 | 0.40 | 0.75 |
| | binary | 0.49 | 0.46 | 0.48 | |
| | color | 0.45 | 0.50 | 0.48 | |
| stack/exec | none | 0.42 | 0.39 | 0.51 | 0.58 |
| | binary | 0.26 | 0.52 | 0.54 | |
| | color | 0.31 | 0.44 | 0.54 | |
| sort/exec | none | 0.45 | 0.20 | 0.37 | 0.61 |
| | binary | 0.26 | 0.32 | 0.47 | |
| | color | 0.25 | 0.34 | 0.48 | |

- Without hints the VLM is worse than uniform noise at the same error on every variant (by
  0.12-0.17). Its errors are systematic: it answers "pick" on every put/stack state, so the
  high-level policy learns one consistent wrong label there. Uniform noise spreads errors over
  several wrong subgoals, so the correct label stays the plurality.
- Hints cut the put/stack error from 1.00 to 0.32-0.50 (semantic) and 0.00-0.14 (sort/exec).
  On the semantic variants hinted VLM then matches uniform noise at its error (within 0.05).
- On the exec variants hinted VLM stays below the uniform curve (sort/exec 0.32-0.34 vs
  0.47-0.48). The remaining errors are mostly on pick (which cube), again systematic.
- Uniform noise at p=0.8 drops LANG below BC on stack/semantic (0.41 vs 0.52), sort/semantic
  (0.40 vs 0.51) and sort/exec (0.23 vs 0.60).

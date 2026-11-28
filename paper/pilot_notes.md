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

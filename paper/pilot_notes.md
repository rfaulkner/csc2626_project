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

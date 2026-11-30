#!/bin/bash
# Final pipeline on Fir: BC (20 checkpoints) -> final sweep (20 tasks) -> summary.
# Each stage runs from the same frozen code snapshot (see submit.sh). The sweep waits on
# afterany, so one failed BC seed only fails its own sweep task (re-run it with --array=N).
#   TAG=final bash slurm/fir/launch_final.sh
# Outputs: /scratch/$USER/csc2626/{checkpoints,results,summary}_${TAG}.
# Extra environment (gate fix mode, BC_EXTRA, RUN_EXTRA, LAMS, ...) is passed through --export=ALL.

set -euo pipefail
readonly REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly TAG="${TAG:-final}"
readonly W="/scratch/${USER}/csc2626"
export CKPT_ROOT="${W}/checkpoints_${TAG}" RESULTS_ROOT="${W}/results_${TAG}" SUMMARY_DIR="${W}/summary_${TAG}"
readonly EXP="--export=ALL"

sub() { bash "${REPO_ROOT}/slurm/fir/submit.sh" "$@" | tail -1 | awk '{print $NF}'; }
bc=$(sub slurm/fir/10_bc.sh --parsable "${EXP}")
sweep=$(sub slurm/fir/40_final_sweep.sh --parsable "${EXP}" --dependency="afterany:${bc}")
plot=$(sub slurm/fir/summarize.sh --parsable "${EXP}" --dependency="afterany:${sweep}")
echo "TAG=${TAG}: BC=${bc} -> SWEEP=${sweep} -> SUMMARY=${plot}"
echo "outputs: ${CKPT_ROOT} ${RESULTS_ROOT} ${SUMMARY_DIR}"

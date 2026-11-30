#!/bin/bash
# Shared setup for Fir jobs. Sourced by slurm/fir/*.sh.
# Heavy outputs go to /scratch because /project (def-zhijing) is near its file quota.

set -euo pipefail

readonly PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
readonly WORK="${WORK:-/scratch/${USER}/csc2626}"
readonly CKPT_ROOT="${CKPT_ROOT:-${WORK}/checkpoints_yj}"
readonly RESULTS_ROOT="${RESULTS_ROOT:-${WORK}/results_yj}"
cd "${PROJECT_DIR}"
mkdir -p "${WORK}/logs" "${CKPT_ROOT}" "${RESULTS_ROOT}"

export HF_HOME="${HF_HOME:-/scratch/${USER}/hf_cache}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# shellcheck disable=SC1091
source .venv/bin/activate

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} array=${SLURM_ARRAY_TASK_ID:-none} commit=$(git rev-parse --short HEAD 2>/dev/null || cat GIT_COMMIT 2>/dev/null)"

# Run up to PARALLEL commands concurrently; call `wait_all` at the end.
PARALLEL="${PARALLEL:-3}"
FAILED=0
queue() {
  while (( $(jobs -rp | wc -l) >= PARALLEL )); do
    wait -n || FAILED=$((FAILED + 1))
  done
  "$@" &
}
wait_all() {
  while (( $(jobs -rp | wc -l) > 0 )); do
    wait -n || FAILED=$((FAILED + 1))
  done
  if (( FAILED > 0 )); then
    echo "${FAILED} run(s) failed" >&2
    exit 1
  fi
}

# Array index -> (task, variant, seed), seed fastest. N_SEEDS defaults to 5.
decode_index() {
  local idx="$1" n_seeds="${N_SEEDS:-5}"
  local tasks=(stack stack sort sort) variants=(semantic exec semantic exec)
  SEED=$((idx % n_seeds))
  local tv=$((idx / n_seeds))
  TASK="${tasks[${tv}]}"
  VARIANT="${variants[${tv}]}"
}

#!/bin/bash
# Freeze the committed code into /scratch and submit a Fir script from that copy,
# so later edits in the repo cannot leak into queued or running jobs.
#   bash slurm/fir/submit.sh slurm/fir/20_route_pilot.sh [extra sbatch args...]
# Refuses to run with uncommitted changes to tracked files (ALLOW_DIRTY=1 overrides).
# Excludes known-bad GPU nodes unless the caller passes its own --exclude
# (fc10713: CUDA_ERROR_UNKNOWN on its MIG slice; fc10715: jobs hang at startup).

set -euo pipefail

readonly REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly SCRIPT="$1"
shift

if [[ -z "${ALLOW_DIRTY:-}" ]] && ! git -C "${REPO_ROOT}" diff --quiet HEAD; then
  echo "Uncommitted changes in ${REPO_ROOT}; commit first or set ALLOW_DIRTY=1." >&2
  exit 1
fi

readonly SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"
readonly SNAP="/scratch/${USER}/csc2626/code/${SHA}"
if [[ ! -d "${SNAP}" ]]; then
  mkdir -p "${SNAP}.tmp"
  git -C "${REPO_ROOT}" archive HEAD -- . ':(exclude)results' ':(exclude)checkpoints' \
    | tar -x -C "${SNAP}.tmp"
  ln -s "$(readlink -f "${REPO_ROOT}/.venv")" "${SNAP}.tmp/.venv"
  echo "${SHA}" > "${SNAP}.tmp/GIT_COMMIT"
  mv "${SNAP}.tmp" "${SNAP}"
fi
mkdir -p "/scratch/${USER}/csc2626/logs"

EXCLUDE_ARGS=()
if [[ " $* " != *" --exclude"* ]]; then
  EXCLUDE_ARGS=(--exclude="${BAD_NODES:-fc10713,fc10715}")
fi

cd "${SNAP}"
echo "Submitting ${SCRIPT} from ${SNAP}"
sbatch "${EXCLUDE_ARGS[@]}" "$@" "${SCRIPT}"

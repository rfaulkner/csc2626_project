#!/bin/bash
#SBATCH --job-name=csc2626-vlm-hint-iil
#SBATCH --account=aip-rgrosse
#SBATCH --output=slurm/output/%A_%a_%x.out
#SBATCH --error=slurm/output/%A_%a_%x.err
#SBATCH --array=0-11
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G

# Killarney: Online VLM IIL sweep with proprioceptive gripper hints (`binary` and
# `color`), matched to the best offline VLM config (`separate`, `relevant`, CoT).
# Default: 4 core variants x 3 seeds (array 0-11), B=100, LANG(lam=0) + ROUTE(lam=0.1).
#
# Submit both hints: sbatch slurm/14_vlm_hint_iil_sweep.sh
# Submit one hint:   sbatch --export=ALL,VLM_HINTS=color slurm/14_vlm_hint_iil_sweep.sh

set -euo pipefail

readonly PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
mkdir -p slurm/output results

export HF_HOME="${HF_HOME:-/scratch/${USER}/hf_cache}"
export HF_HUB_OFFLINE=1
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# shellcheck disable=SC1091
source .venv/bin/activate

readonly TASKS=(stack stack sort sort)
readonly VARIANTS=(semantic exec semantic exec)
readonly N_SEEDS="${N_SEEDS:-3}"
readonly IDX="${SLURM_ARRAY_TASK_ID:-0}"
readonly SEED=$((IDX % N_SEEDS))
readonly TV=$((IDX / N_SEEDS))
readonly TASK="${TASKS[${TV}]}"
readonly VARIANT="${VARIANTS[${TV}]}"

readonly VLM_MODEL="${VLM_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
readonly BUDGET="${BUDGET:-100}"
readonly LAMS="${LAMS:-0.1}"
readonly HINTS="${VLM_HINTS:-binary color}"
readonly SCOPE="${VLM_SCOPE:-relevant}"
readonly VLM_LAYOUT="${VLM_LAYOUT:-separate}"
readonly CKPT_ROOT="${CKPT_ROOT:-checkpoints}"
readonly RESULTS_ROOT="${RESULTS_ROOT:-results}"
readonly PARALLEL="${PARALLEL:-3}"
readonly BC_DIR="${CKPT_ROOT}/${TASK}_${VARIANT}_seed${SEED}"
[[ -f "${BC_DIR}/bc_ckpt.pt" ]] || { echo "missing BC checkpoint ${BC_DIR}" >&2; exit 1; }

readonly PORT=$((8865 + (${SLURM_ARRAY_TASK_ID:-0} % 100)))
readonly VLM_URL="http://127.0.0.1:${PORT}"

sleep $(( (${SLURM_ARRAY_TASK_ID:-0} % 6) * 4 ))
python tools/vlm_server.py --model "${VLM_MODEL}" --host 127.0.0.1 --port "${PORT}" &
readonly SERVER_PID=$!
trap 'kill "${SERVER_PID}" 2>/dev/null || true' EXIT

for _ in $(seq 1 240); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "VLM server exited prematurely" >&2
    exit 1
  fi
  if python -c "import urllib.request; urllib.request.build_opener(urllib.request.ProxyHandler({})).open('${VLM_URL}/health', timeout=2)" 2>/dev/null; then
    break
  fi
  sleep 2
done
python -c "import urllib.request; urllib.request.build_opener(urllib.request.ProxyHandler({})).open('${VLM_URL}/health', timeout=5)"

FAILED=0
queue() {
  while (( $(jobs -rp | wc -l) >= PARALLEL + 1 )); do
    wait -n || FAILED=$((FAILED + 1))
  done
  "$@" &
}

run_vlm() {
  local ch="$1" lam="$2" hint="$3"
  local sfx
  sfx=$([[ "${hint}" == "binary" ]] && echo "grip" || echo "held")
  # shellcheck disable=SC2086
  python run_iil.py \
    --task "${TASK}" --variant "${VARIANT}" --channel "${ch}" \
    --lang_supervisor vlm --vlm_model "${VLM_MODEL}" --vlm_url "${VLM_URL}" \
    --vlm_layout "${VLM_LAYOUT}" --vlm_cot \
    --vlm_candidate_scope "${SCOPE}" --vlm_gripper_hint "${hint}" \
    --render_backend "${RENDER_BACKEND:-auto}" \
    --budget "${BUDGET}" --lam "${lam}" --seed "${SEED}" \
    --bc_dir "${BC_DIR}" \
    --out_dir "${RESULTS_ROOT}/${TASK}_${VARIANT}/${ch}_vlm_${sfx}_lam${lam}_B${BUDGET}/seed${SEED}" \
    --skip_existing ${RUN_EXTRA:-}
}

for hint in ${HINTS}; do
  queue run_vlm lang 0.0 "${hint}"
  for lam in ${LAMS}; do
    queue run_vlm route "${lam}" "${hint}"
  done
done

for pid in $(jobs -rp); do
  [[ "${pid}" == "${SERVER_PID}" ]] && continue
  wait "${pid}" || FAILED=$((FAILED + 1))
done
if (( FAILED > 0 )); then
  echo "${FAILED} run(s) failed" >&2
  exit 1
fi

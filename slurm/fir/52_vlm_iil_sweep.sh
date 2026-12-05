#!/bin/bash
#SBATCH --job-name=csc2626-vlm-iil
#SBATCH --account=rrg-zhijing
#SBATCH --output=/scratch/%u/csc2626/logs/%x_%A_%a.out
#SBATCH --error=/scratch/%u/csc2626/logs/%x_%A_%a.err
#SBATCH --array=0-11
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G

# Phase B.4: VLM-guided LANG & ROUTE IIL sweep on existing v2 BC checkpoints.
# Default: 4 variants x 3 seeds (array 0-11; pass --array=0-19 and N_SEEDS=5 for 5 seeds).
# Starts ONE local tools/vlm_server.py per job so parallel workers share GPU VRAM.
#
# Submit:
#   CKPT_ROOT=/scratch/$USER/csc2626/checkpoints_final \
#   RESULTS_ROOT=/scratch/$USER/csc2626/results_vlm \
#   bash slurm/fir/submit.sh slurm/fir/52_vlm_iil_sweep.sh

PARALLEL="${PARALLEL:-3}"
source slurm/fir/common.sh
N_SEEDS="${N_SEEDS:-3}" decode_index "${SLURM_ARRAY_TASK_ID:-0}"

readonly VLM_MODEL="${VLM_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
readonly BUDGET="${BUDGET:-100}"
readonly LAMS="${LAMS:-0.0 0.1}"
readonly SCOPE="${VLM_SCOPE:-full}"
readonly BC_DIR="${CKPT_ROOT}/${TASK}_${VARIANT}_seed${SEED}"
[[ -f "${BC_DIR}/bc_ckpt.pt" ]] || { echo "missing BC checkpoint ${BC_DIR}" >&2; exit 1; }

readonly PORT=$((8765 + (${SLURM_ARRAY_TASK_ID:-0} % 100)))
readonly VLM_URL="http://127.0.0.1:${PORT}"

python tools/vlm_server.py --model "${VLM_MODEL}" --host 127.0.0.1 --port "${PORT}" &
readonly SERVER_PID=$!
trap 'kill "${SERVER_PID}" 2>/dev/null || true' EXIT

# Wait up to 480s for VLM weights to load before launching run_iil workers.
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

run_vlm() {
  local ch="$1" lam="$2"
  # shellcheck disable=SC2086
  python run_iil.py \
    --task "${TASK}" --variant "${VARIANT}" --channel "${ch}" \
    --lang_supervisor vlm --vlm_model "${VLM_MODEL}" --vlm_url "${VLM_URL}" \
    --vlm_candidate_scope "${SCOPE}" --render_backend "${RENDER_BACKEND:-auto}" \
    --budget "${BUDGET}" --lam "${lam}" --seed "${SEED}" \
    --bc_dir "${BC_DIR}" \
    --out_dir "${RESULTS_ROOT}/${TASK}_${VARIANT}/${ch}_vlm_lam${lam}_B${BUDGET}/seed${SEED}" \
    --skip_existing ${RUN_EXTRA:-}
}

WORKER_PIDS=()
for pair in "lang:0.0" $(for lam in ${LAMS}; do echo "route:${lam}"; done); do
  ch="${pair%%:*}"
  lam="${pair#*:}"
  while (( $(jobs -rp | wc -l) >= PARALLEL + 1 )); do
    wait -n || FAILED=$((FAILED + 1))
  done
  run_vlm "${ch}" "${lam}" &
  WORKER_PIDS+=($!)
done
for pid in "${WORKER_PIDS[@]}"; do
  wait "${pid}" || FAILED=$((FAILED + 1))
done
if (( FAILED > 0 )); then
  echo "${FAILED} run(s) failed" >&2
  exit 1
fi

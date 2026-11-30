#!/bin/bash
#SBATCH --job-name=csc2626-smoke
#SBATCH --account=rrg-zhijing
#SBATCH --output=slurm/output/%j_%x.out
#SBATCH --error=slurm/output/%j_%x.err
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

# Fir smoke test: GPU code path + offline compute node + miniature end-to-end run.
# Submit from the repo root:  sbatch slurm/00_smoke_fir.sh
# Override account:           sbatch --account=def-rgrosse slurm/00_smoke_fir.sh

set -euo pipefail

readonly PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p slurm/output

export HF_HOME="${HF_HOME:-/scratch/${USER}/hf_cache}"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

# shellcheck disable=SC1091
source .venv/bin/activate

echo "=== [1/3] GPU check"
nvidia-smi -L
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, '->', torch.cuda.get_device_name(0))"

echo "=== [2/3] Offline CLIP cache covers every phrase (else models.py silently falls back to hash)"
python - <<'EOF'
from envs import BIN_COLORS, COLORS, SORT_VOCAB, STACK_VOCAB
from models import TextEncoder

stack_g = [f"stack {b} on {a}, then {c} on {b}" for a in COLORS for b in COLORS for c in COLORS if len({a, b, c}) == 3]
sort_g = [f"put {c1} cube in {b1} bin, then {c2} cube in {b2} bin"
          for c1 in COLORS for c2 in COLORS if c1 != c2
          for b1 in BIN_COLORS for b2 in BIN_COLORS if b1 != b2]
phrases = STACK_VOCAB + SORT_VOCAB + stack_g + sort_g
enc = TextEncoder(cache_path="data/clip_cache.pt", mode="clip", device="cuda")
missing = [p for p in phrases if p not in enc._cache]
assert not missing, f"{len(missing)} phrases missing from CLIP cache, e.g. {missing[:3]}"
enc.encode(phrases)
assert enc.mode == "clip", "TextEncoder fell back to hash mode"
print(f"OK: {len(phrases)} phrases cached, mode={enc.mode}")
EOF

echo "=== [3/3] Miniature end-to-end run (demos -> BC -> IIL -> plots)"
SMOKE_DIR="/scratch/${USER}/smoke_gpu_${SLURM_JOB_ID:-local}" bash slurm/launch_week4.sh --smoke
echo "SMOKE TEST PASSED"

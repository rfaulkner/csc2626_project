#!/bin/bash
# Run on a Fir LOGIN node (has internet) to pre-cache HuggingFace VLM weights
# into /scratch/$USER/hf_cache for offline Slurm compute nodes (HF_HUB_OFFLINE=1).
#
# Usage:
#   bash tools/download_vlm.sh                              # default Qwen2.5-VL-7B-Instruct
#   bash tools/download_vlm.sh Qwen/Qwen2.5-VL-3B-Instruct  # compact 10GB-slice model

set -euo pipefail

readonly MODEL_ID="${1:-Qwen/Qwen2.5-VL-7B-Instruct}"
export HF_HOME="${HF_HOME:-/scratch/${USER}/hf_cache}"
mkdir -p "${HF_HOME}"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

python - "${MODEL_ID}" <<'EOF'
import sys
import transformers
from huggingface_hub import snapshot_download
from packaging.version import Version

model_id = sys.argv[1]
ver = Version(transformers.__version__)
print(f"transformers={ver} target_model={model_id}")
if "Qwen2.5-VL" in model_id:
    if ver < Version("4.49.0"):
        raise SystemExit(
            f"ERROR: {model_id} requires transformers>=4.49.0,<5 (found {ver}). "
            "Upgrade inside .venv on login node with: pip install -U 'transformers>=4.49.0,<5' pillow"
        )
    try:
        import torchvision  # noqa: F401
    except ImportError as err:
        raise SystemExit(
            f"ERROR: {model_id} AutoProcessor requires torchvision. "
            "Install inside .venv on login node with: pip install --no-index torchvision"
        ) from err

path = snapshot_download(repo_id=model_id)
print(f"Cached {model_id} -> {path}")
EOF

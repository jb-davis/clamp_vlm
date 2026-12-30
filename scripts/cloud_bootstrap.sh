#!/usr/bin/env bash
set -euo pipefail

# Vast.ai / Linux CUDA container bootstrap script for clamp-vlm.
# Usage:
#   /opt/clamp-vlm/scripts/cloud_bootstrap.sh [/workspace/tartandrive2_packed.tar]

export CLAMP_DATA_ROOT="${CLAMP_DATA_ROOT:-/workspace/data}"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export CLAMP_RUNS_DIR="${CLAMP_RUNS_DIR:-/workspace/runs}"
export CLAMP_HF_DATASET_REPO="${CLAMP_HF_DATASET_REPO:-Jbrophy/clamp-tartandrive2-packed}"
export TOKENIZERS_PARALLELISM=false
export PATH="/opt/clamp-vlm/.venv/bin:${PATH}"

TAR_PATH="${1:-${CLAMP_TAR_PATH:-/workspace/tartandrive2_packed.tar}}"

mkdir -p "${CLAMP_DATA_ROOT}" "${HF_HOME}" "${CLAMP_RUNS_DIR}"

echo "=== clamp-vlm cloud bootstrap ==="
echo "  CLAMP_DATA_ROOT       = ${CLAMP_DATA_ROOT}"
echo "  HF_HOME               = ${HF_HOME}"
echo "  CLAMP_RUNS_DIR        = ${CLAMP_RUNS_DIR}"
echo "  CLAMP_HF_DATASET_REPO = ${CLAMP_HF_DATASET_REPO}"

if [[ ! -f "${CLAMP_DATA_ROOT}/manifest.jsonl" || ! -f "${CLAMP_DATA_ROOT}/splits.json" ]]; then
  if [[ ! -f "${TAR_PATH}" && -n "${CLAMP_HF_DATASET_REPO}" ]]; then
    echo "Downloading tartandrive2_packed.tar from HF dataset ${CLAMP_HF_DATASET_REPO} -> ${TAR_PATH} ..."
    python - "${CLAMP_HF_DATASET_REPO}" "${TAR_PATH}" <<'PY'
import shutil
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_id, dst_str = sys.argv[1], sys.argv[2]
cached = hf_hub_download(repo_id=repo_id, filename="tartandrive2_packed.tar", repo_type="dataset")
dst = Path(dst_str)
dst.parent.mkdir(parents=True, exist_ok=True)
if Path(cached).resolve() != dst.resolve():
    shutil.copyfile(cached, dst)
print(f"Downloaded to {dst} ({dst.stat().st_size / 1e9:.2f} GB)")
PY
  fi
  if [[ -f "${TAR_PATH}" ]]; then
    echo "Extracting ${TAR_PATH} -> ${CLAMP_DATA_ROOT} ..."
    tar -xf "${TAR_PATH}" -C "${CLAMP_DATA_ROOT}"
  else
    echo "ERROR: Incomplete or missing dataset at ${CLAMP_DATA_ROOT} (need both manifest.jsonl and splits.json) and ${TAR_PATH} does not exist." >&2
    echo "Set HF_TOKEN + CLAMP_HF_DATASET_REPO or upload tartandrive2_packed.tar to ${TAR_PATH} and re-run." >&2
    exit 1
  fi
else
  echo "Dataset already extracted at ${CLAMP_DATA_ROOT}"
fi

echo "=== Environment & GPU Check ==="
nvidia-smi || true
python - <<'PY'
import json
import os
from pathlib import Path
import torch
import transformers
import peft
import clamp
from clamp.dataset import resolve_posix_relpath

print(
    f"Python/Torch : torch={torch.__version__}, cuda={torch.version.cuda}, "
    f"cuda_avail={torch.cuda.is_available()}, transformers={transformers.__version__}, peft={peft.__version__}"
)
if torch.cuda.is_available():
    print(
        f"GPU          : {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)"
    )

root = Path(os.environ["CLAMP_DATA_ROOT"])
manifest = root / "manifest.jsonl"
splits = root / "splits.json"
assert manifest.is_file(), f"Missing {manifest}"
assert splits.is_file(), f"Missing {splits}"

sp = json.loads(splits.read_text(encoding="utf-8"))
assert sp.get("num_train_forward_samples", 0) > 0, f"No forward training samples in {splits}"

first_row = None
last_row = None
n_rows = 0
with manifest.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        if first_row is None:
            first_row = json.loads(line)
        last_row = line
        n_rows += 1

assert first_row is not None and last_row is not None, "Empty manifest.jsonl"
last_parsed = json.loads(last_row)
for label, row in (("first", first_row), ("last", last_parsed)):
    p0 = resolve_posix_relpath(root, row["img_prev"])
    p1 = resolve_posix_relpath(root, row["img_curr"])
    assert p0.is_file() and p1.is_file(), f"Missing {label} frame JPEGs: {p0}, {p1}"

print(
    f"Dataset OK   : total_rows={n_rows}, train_fwd={sp.get('num_train_forward_samples')}, "
    f"val_fwd={sp.get('num_val_forward_samples')}, "
    f"train_seqs={len(sp.get('train_seqs', []))}, val_seqs={len(sp.get('val_seqs', []))}"
)
PY

echo ""
echo "Ready! Suggested commands:"
echo "  cd /opt/clamp-vlm"
echo "  python scripts/02_overfit_32.py --model qwen3-vl-2b --train-mode lora --encoding bspline_6int"
echo "  python scripts/03_train_sft.py --model qwen3-vl-2b --subset 1000 --train-mode lora --encoding bspline_6int"

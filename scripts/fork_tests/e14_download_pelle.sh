#!/bin/bash
# E14: download TinyStories (CDLA-Sharing-1.0, public, not gated) to Pelle project storage.
# Run on a LOGIN node (compute nodes have no internet), from the directory that holds e14_lm.py:
#   bash e14_download_pelle.sh <your-project>
# Downloads exactly two files, pinned to one dataset version, into /proj/<project>/e14/raw, and checks them
# against the hashes Hugging Face lists for that version (checked 26 Dec 2026). Nothing else is downloaded or
# installed. Writes only under /proj/<project>/e14/. Deletes nothing.
set -euo pipefail
PROJECT="${1:?usage: bash e14_download_pelle.sh <your-project>}"
[[ -d "/proj/${PROJECT}" ]] || { echo "no such project folder: /proj/${PROJECT}"; exit 1; }
VENV="/proj/${PROJECT}/venvs/order-role"
[[ -f "$VENV/bin/activate" ]] || { echo "venv not found: $VENV"; exit 1; }
RAW="/proj/${PROJECT}/e14/raw"; mkdir -p "$RAW"
export HF_HOME="/proj/${PROJECT}/e14/hf_home"   # keep Hugging Face's small cache out of your home quota
source "$VENV/bin/activate"
python -c "import torch, tokenizers, huggingface_hub" || { echo "venv lacks a package: tell Claude, do not install"; exit 1; }
REV=f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
python - "$RAW" "$REV" <<'PY'
import sys
from huggingface_hub import hf_hub_download
for f in ('TinyStories-valid.txt', 'TinyStories-train.txt'):
    print(hf_hub_download('roneneldan/TinyStories', f, repo_type='dataset', revision=sys.argv[2], local_dir=sys.argv[1]), flush=True)
PY
cd "$RAW"
cat > SHA256SUMS <<'SUMS'
c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f  TinyStories-train.txt
94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4  TinyStories-valid.txt
SUMS
sha256sum -c SHA256SUMS
ls -la "$RAW"; df -h "/proj/${PROJECT}" | tail -1
echo "DOWNLOAD OK"

#!/bin/bash
# OTR-26 (exploratory, dev): head search from an earlier depth (course review R1). One job per model:
#   1. OTR-09 head scan with --head-from 0.30 (frozen scans used 0.55), standard failing/working questions
#   2. OTR-19 removal of the NEW top-20 on dev
#   3. OTR-19 removal of the FROZEN top-20 on dev (same items, for a like-for-like comparison)
# Usage: sbatch -A <proj> --gpus=h100:<n> -t <time> scripts/slurm/otr26_pelle.sbatch <model> <frozen otr09 file> <role layer> [model flags]
#SBATCH -J otr26
#SBATCH -p gpu
#SBATCH --gpus=h100:1
#SBATCH -t 04:00:00
#SBATCH -o results/slurm-otr26-%j.out
set -euo pipefail
MODEL="${1:?model}"; FROZEN="${2:?frozen otr09 file}"; LAYER="${3:?role layer}"; shift 3
source "${ORDER_ROLE_VENV:-/proj/${SLURM_JOB_ACCOUNT}/venvs/order-role}/bin/activate"
export HF_HOME="${HF_HOME:-/proj/${SLURM_JOB_ACCOUNT}/hf_cache}"
export HF_HUB_OFFLINE=1
OUT=results/headfrom30_dev
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv
S="${MODEL//\//__}"
python scripts/otr09_answer_patching.py --model "$MODEL" "$@" --chat-template --split dev \
  --instruction "Reply with one name only." --seed 2026 --layers "$LAYER" --head-from 0.30 --out-dir "$OUT/scan"
NEW=$(ls -t "$OUT"/scan/otr09_"${S}"_dev_*.json | head -1)
echo "new head ranking: $NEW"
python scripts/otr19_head_knockout.py --model "$MODEL" "$@" --chat-template --split dev \
  --rank-from "$NEW" --n-per 32 --n-random 5 --out-dir "$OUT/ko_new"
python scripts/otr19_head_knockout.py --model "$MODEL" "$@" --chat-template --split dev \
  --rank-from "results/$FROZEN" --n-per 32 --n-random 5 --out-dir "$OUT/ko_frozen"

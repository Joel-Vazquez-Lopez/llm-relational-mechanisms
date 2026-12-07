#!/bin/bash
# OTR-20 head attention on UPPMAX Pelle (one H100; 70B: --gpus=h100:2 and --device-map auto).
# Submitted by scripts/slurm/otr20_submit.sh.
#
#SBATCH -J otr20
#SBATCH -p gpu
#SBATCH --gpus=h100:1
#SBATCH -t 01:00:00
#SBATCH -o results/slurm-otr20-%j.out

set -euo pipefail
MODEL="${1:?usage: sbatch -A <project> scripts/slurm/otr20_pelle.sbatch <hf-model-id> [extra args]}"
shift

# shellcheck disable=SC1091
source "${ORDER_ROLE_VENV:-/proj/${SLURM_JOB_ACCOUNT}/venvs/order-role}/bin/activate"
export HF_HOME="${HF_HOME:-/proj/${SLURM_JOB_ACCOUNT}/hf_cache}"
export HF_HUB_OFFLINE=1   # compute nodes read the cache populated on the login node

mkdir -p results
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/otr20_head_attention.py --model "$MODEL" "$@"

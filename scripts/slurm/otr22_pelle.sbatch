#!/bin/bash
# OTR-22 cross-construction transfer of the OTR-17 role direction, on UPPMAX Pelle
# (one H100; 70B-class: --gpus=h100:2 --device-map auto). Submitted by scripts/slurm/otr22_submit.sh.
#SBATCH -J otr22
#SBATCH -p gpu
#SBATCH --gpus=h100:1
#SBATCH -t 02:00:00
#SBATCH -o results/slurm-otr22-%j.out

set -euo pipefail
MODEL="${1:?usage: sbatch -A <project> scripts/slurm/otr22_pelle.sbatch <hf-model-id> [extra args]}"
shift

# shellcheck disable=SC1091
source "${ORDER_ROLE_VENV:-/proj/${SLURM_JOB_ACCOUNT}/venvs/order-role}/bin/activate"
export HF_HOME="${HF_HOME:-/proj/${SLURM_JOB_ACCOUNT}/hf_cache}"
export HF_HUB_OFFLINE=1   # compute nodes read the cache populated on the login node

mkdir -p results
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/otr22_direction_transfer.py --model "$MODEL" "$@"

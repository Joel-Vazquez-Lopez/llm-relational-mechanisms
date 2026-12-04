#!/bin/bash
# OTR-18 (role geometry: where name states sit along the OTR-17 role/order axes) on dev, seven models.
# One layer per model: the frozen role layer (FREEZE.md, FREEZE_70B.md), same as OTR-17's first layer.
# Capture only (no edits are run), so jobs are shorter than OTR-17; model loading dominates for 70B.
# Exploratory: nothing here is pre-registered.
#     bash scripts/slurm/otr18_dev_submit.sh            # prints the commands only (dry run)
#     bash scripts/slurm/otr18_dev_submit.sh --submit   # submits them
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ACCT="uppmax2026-1-225"
SUBMIT=0; [[ "${1:-}" == "--submit" ]] && SUBMIT=1
INSTR="Reply with one name only."

# model | extra flags | frozen role layer | GPUs | time
MODELS=(
  "google/gemma-4-31B-it||28|1|01:00:00"
  "Qwen/Qwen3.8-27B|--no-thinking|29|1|01:00:00"
  "microsoft/phi-4||15|1|00:45:00"
  "allenai/Olmo-3.1-32B-Instruct||18|1|01:00:00"
  "ibm-granite/granite-4.2-30b|--no-thinking|37|1|01:00:00"
  "meta-llama/Llama-3.3-70B-Instruct|--device-map auto|34|2|01:30:00"
  "Qwen/Qwen2.5-72B-Instruct|--device-map auto|48|2|01:30:00"
)

for row in "${MODELS[@]}"; do
  IFS='|' read -r M X LAYER G T <<< "$row"
  read -r -a XA <<< "$X"
  CMD=(sbatch -A "$ACCT" --gpus="h100:$G" -t "$T" scripts/slurm/otr18_pelle.sbatch "$M" "${XA[@]}"
       --chat-template --split dev --instruction "$INSTR" --layer "$LAYER")
  printf 'OTR-18 %s:' "$M"; printf ' %q' "${CMD[@]}"; echo
  [[ $SUBMIT == 1 ]] && "${CMD[@]}"
done
[[ $SUBMIT == 1 ]] || echo "(dry run: nothing submitted)"

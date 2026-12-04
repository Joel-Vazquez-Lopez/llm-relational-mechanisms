#!/bin/bash
# OTR-17 (is the role code on the names a direction the answer uses?) on dev for all seven models.
# The first layer is each model's frozen role layer (FREEZE.md, FREEZE_70B.md); the others are a coarse
# grid at about 15/30/45/60/75% depth. Exploratory: nothing here is pre-registered.
#     bash scripts/slurm/otr17_dev_submit.sh            # prints the commands only (dry run)
#     bash scripts/slurm/otr17_dev_submit.sh --submit   # submits them
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ACCT="uppmax2026-1-225"
SUBMIT=0; [[ "${1:-}" == "--submit" ]] && SUBMIT=1
INSTR="Reply with one name only."

# model | extra flags | layers (frozen role layer first) | GPUs | time
MODELS=(
  "google/gemma-4-31B-it||28,9,18,36,45|1|03:00:00"
  "Qwen/Qwen3.8-27B|--no-thinking|29,10,19,38,48|1|03:00:00"
  "microsoft/phi-4||15,6,12,18,24,30|1|02:00:00"
  "allenai/Olmo-3.1-32B-Instruct||18,10,29,38,48|1|03:00:00"
  "ibm-granite/granite-4.2-30b|--no-thinking|37,10,19,29,48|1|03:00:00"
  "meta-llama/Llama-3.3-70B-Instruct|--device-map auto|34,12,24,48,60|2|04:00:00"
  "Qwen/Qwen2.5-72B-Instruct|--device-map auto|48,12,24,36,60|2|04:00:00"
)

for row in "${MODELS[@]}"; do
  IFS='|' read -r M X LAYERS G T <<< "$row"
  read -r -a XA <<< "$X"
  CMD=(sbatch -A "$ACCT" --gpus="h100:$G" -t "$T" scripts/slurm/otr17_pelle.sbatch "$M" "${XA[@]}"
       --chat-template --split dev --instruction "$INSTR" --layers "$LAYERS")
  printf 'OTR-17 %s:' "$M"; printf ' %q' "${CMD[@]}"; echo
  [[ $SUBMIT == 1 ]] && "${CMD[@]}"
done
[[ $SUBMIT == 1 ]] || echo "(dry run: nothing submitted)"

#!/bin/bash
# OTR-18 multi-layer (role geometry across depth) on dev, seven models. Same five depths as OTR-17
# (frozen role layer first). Capture only; one pass per batch, axes refitted at each layer.
# Exploratory: nothing here is pre-registered.
#     bash scripts/slurm/otr18ml_dev_submit.sh            # prints the commands only (dry run)
#     bash scripts/slurm/otr18ml_dev_submit.sh --submit   # submits them
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ACCT="uppmax2026-1-225"
SUBMIT=0; [[ "${1:-}" == "--submit" ]] && SUBMIT=1
INSTR="Reply with one name only."

# model | extra flags | layers (as OTR-17) | GPUs | time
MODELS=(
  "google/gemma-4-31B-it||28,9,18,36,45|1|01:15:00"
  "Qwen/Qwen3.8-27B|--no-thinking|29,10,19,38,48|1|01:15:00"
  "microsoft/phi-4||15,6,12,18,24,30|1|01:00:00"
  "allenai/Olmo-3.1-32B-Instruct||18,10,29,38,48|1|01:15:00"
  "ibm-granite/granite-4.2-30b|--no-thinking|37,10,19,29,48|1|01:15:00"
  "meta-llama/Llama-3.3-70B-Instruct|--device-map auto|34,12,24,48,60|2|01:45:00"
  "Qwen/Qwen2.5-72B-Instruct|--device-map auto|48,12,24,36,60|2|01:45:00"
)

for row in "${MODELS[@]}"; do
  IFS='|' read -r M X LAYERS G T <<< "$row"
  read -r -a XA <<< "$X"
  CMD=(sbatch -A "$ACCT" --gpus="h100:$G" -t "$T" scripts/slurm/otr18_pelle.sbatch "$M" "${XA[@]}"
       --chat-template --split dev --instruction "$INSTR" --layers "$LAYERS")
  printf 'OTR-18ml %s:' "$M"; printf ' %q' "${CMD[@]}"; echo
  [[ $SUBMIT == 1 ]] && "${CMD[@]}"
done
[[ $SUBMIT == 1 ]] || echo "(dry run: nothing submitted)"

#!/bin/bash
# OTR-21 head faithfulness (exploratory, development data only) on the seven paper models, with each
# model's frozen top-20 heads (FREEZE.md §4, FREEZE_70B.md §2). Run on a Pelle login node, from the repo root:
#     bash scripts/slurm/otr21_submit.sh            # dry run: prints the commands
#     bash scripts/slurm/otr21_submit.sh --submit   # submit
# Outputs: results/faithfulness_dev/. Job IDs: docs/order_to_role/faithfulness_attempts.md
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ACCT="uppmax2026-1-225"
SUBMIT=0; [[ "${1:-}" == "--submit" ]] && SUBMIT=1
LOG=docs/order_to_role/faithfulness_attempts.md
OUT="results/faithfulness_dev"
COMMIT=$(git rev-parse --short HEAD)

# model | frozen dev OTR-09 file (--rank-from) | extra flags | GPUs | time
MODELS=(
  "google/gemma-4-31B-it|otr09_google__gemma-4-31B-it_dev_20261118T164326.json||1|03:00:00"
  "Qwen/Qwen3.8-27B|otr09_Qwen__Qwen3.8-27B_dev_20261118T162630.json|--no-thinking|1|03:00:00"
  "microsoft/phi-4|otr09_microsoft__phi-4_dev_20261119T093535.json||1|02:00:00"
  "allenai/Olmo-3.1-32B-Instruct|otr09_allenai__Olmo-3.1-32B-Instruct_dev_20261119T095922.json||1|03:00:00"
  "ibm-granite/granite-4.2-30b|otr09_ibm-granite__granite-4.2-30b_dev_20261119T140015.json|--no-thinking|1|03:00:00"
  "meta-llama/Llama-3.3-70B-Instruct|otr09_meta-llama__Llama-3.3-70B-Instruct_dev_20261127T121453.json|--device-map auto|2|06:00:00"
  "Qwen/Qwen2.5-72B-Instruct|otr09_Qwen__Qwen2.5-72B-Instruct_dev_20261127T121538.json|--device-map auto|2|06:00:00"
)

[[ $SUBMIT == 1 ]] && { mkdir -p "$OUT"; [[ -f "$LOG" ]] || printf '| time | commit | model | job id | status |\n|---|---|---|---|---|\n' > "$LOG"; }

for row in "${MODELS[@]}"; do
  IFS='|' read -r M R X G T <<< "$row"
  [[ -f "results/$R" ]] || { echo "missing frozen head file results/$R"; exit 1; }
  read -r -a XA <<< "$X"
  CMD=(sbatch -A "$ACCT" --gpus="h100:$G" -t "$T" scripts/slurm/otr21_pelle.sbatch "$M" "${XA[@]}"
       --chat-template --rank-from "results/$R" --n-per 64 --n-random 5 --out-dir "$OUT")
  printf 'OTR-21 %s:' "$M"; printf ' %q' "${CMD[@]}"; echo
  if [[ $SUBMIT == 1 ]]; then
    out=$("${CMD[@]}")
    echo "  $out"
    echo "| $(date '+%Y-%m-%d %H:%M') | $COMMIT | $M | ${out##* } | submitted |" >> "$LOG"
  fi
done
[[ $SUBMIT == 1 ]] || echo "(dry run: nothing submitted)"

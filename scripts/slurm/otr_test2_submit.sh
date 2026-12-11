#!/bin/bash
# OTR-21 block R of FREEZE_TEST2.md. Run from this checkout on the login node.
#   bash scripts/slurm/otr_test2_submit.sh           # prints seven commands only
#   bash scripts/slurm/otr_test2_submit.sh --submit  # user submits after checklist
# Heads, resources and model flags match otr21_submit.sh. Means remain dev folds
# 0-2; only evaluation changes to test2 (32 per construction, seed 2026).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ACCT="uppmax2026-1-225"
SUBMIT=0
case "${1:-}" in
  "") [[ $# == 0 ]] || { echo "usage: $0 [--submit]" >&2; exit 2; } ;;
  --submit) [[ $# == 1 ]] || { echo "usage: $0 [--submit]" >&2; exit 2; }; SUBMIT=1 ;;
  *) echo "usage: $0 [--submit]" >&2; exit 2 ;;
esac
LOG=docs/order_to_role/test2_attempts.md
OUT="results/faithfulness_test2"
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

# Check every reference before any submission, so a missing file cannot cause a partial batch.
for row in "${MODELS[@]}"; do
  IFS='|' read -r M R X G T <<< "$row"
  [[ -f "results/$R" ]] || { echo "missing frozen head file results/$R" >&2; exit 1; }
done
if [[ $SUBMIT == 1 ]]; then
  mkdir -p "$OUT"
  [[ -f "$LOG" ]] || printf '| time | commit | model | job id | status |\n|---|---|---|---|---|\n' > "$LOG"
fi

for row in "${MODELS[@]}"; do
  IFS='|' read -r M R X G T <<< "$row"
  CMD=(sbatch -A "$ACCT" --gpus="h100:$G" -t "$T" scripts/slurm/otr21_pelle.sbatch "$M")
  if [[ -n "$X" ]]; then
    read -r -a XA <<< "$X"
    CMD+=("${XA[@]}")
  fi
  CMD+=(--chat-template --rank-from "results/$R" --split test2 --n-per 32 --seed 2026
       --k 20 --n-random 5 --n-boot 2000 --out-dir "$OUT")
  printf 'OTR-21 test2 %s:' "$M"; printf ' %q' "${CMD[@]}"; echo
  if [[ $SUBMIT == 1 ]]; then
    out=$("${CMD[@]}")
    echo "  $out"
    echo "| $(date '+%Y-%m-%d %H:%M') | $COMMIT | $M | ${out##* } | submitted |" >> "$LOG"
  fi
done
[[ $SUBMIT == 1 ]] || echo "(dry run: nothing submitted)"

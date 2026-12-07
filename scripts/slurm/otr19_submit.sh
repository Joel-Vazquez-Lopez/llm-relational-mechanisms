#!/bin/bash
# OTR-19 head knockout on the seven paper models, with each model's frozen top-20 heads (FREEZE.md §4,
# FREEZE_70B.md §2). Run on a Pelle login node, from the repository root:
#     bash scripts/slurm/otr19_submit.sh dev              # dry run: prints the commands
#     bash scripts/slurm/otr19_submit.sh dev --submit     # development run (exploratory)
#     bash scripts/slurm/otr19_submit.sh test1 --submit   # ONLY after FREEZE_KNOCKOUT.md is committed and pushed
# Outputs: results/knockout_<split>/. Job IDs: docs/order_to_role/knockout_attempts.md
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ACCT="uppmax2026-1-225"
SPLIT="${1:?usage: otr19_submit.sh <dev|test1> [--submit]}"
SUBMIT=0; [[ "${2:-}" == "--submit" ]] && SUBMIT=1
LOG=docs/order_to_role/knockout_attempts.md
OUT="results/knockout_${SPLIT}"
FREEZE=docs/order_to_role/FREEZE_KNOCKOUT.md

case "$SPLIT" in
  dev) ;;
  test1)
    [[ -f "$FREEZE" ]] || { echo "missing $FREEZE: freeze the claims before opening test1"; exit 1; }
    git ls-files --error-unmatch "$FREEZE" >/dev/null 2>&1 || { echo "$FREEZE is not committed"; exit 1; }
    git diff --quiet HEAD -- "$FREEZE" || { echo "$FREEZE has uncommitted changes"; exit 1; }
    ls results/knockout_test1/otr19_*.json >/dev/null 2>&1 && { echo "test1 knockout results already exist; test1 is run once"; exit 1; }
    ;;
  *) echo "split must be dev or test1"; exit 1 ;;
esac
COMMIT=$(git rev-parse --short HEAD)
NPER=32; [[ "$SPLIT" == dev ]] && NPER=64   # dev: more items, folds 0-2 give the head means, 3-4 are evaluated

# model | frozen dev OTR-09 file (--rank-from) | extra flags | GPUs | time
MODELS=(
  "google/gemma-4-31B-it|otr09_google__gemma-4-31B-it_dev_20261118T164326.json||1|01:00:00"
  "Qwen/Qwen3.8-27B|otr09_Qwen__Qwen3.8-27B_dev_20261118T162630.json|--no-thinking|1|01:00:00"
  "microsoft/phi-4|otr09_microsoft__phi-4_dev_20261119T093535.json||1|00:45:00"
  "allenai/Olmo-3.1-32B-Instruct|otr09_allenai__Olmo-3.1-32B-Instruct_dev_20261119T095922.json||1|01:00:00"
  "ibm-granite/granite-4.2-30b|otr09_ibm-granite__granite-4.2-30b_dev_20261119T140015.json|--no-thinking|1|01:00:00"
  "meta-llama/Llama-3.3-70B-Instruct|otr09_meta-llama__Llama-3.3-70B-Instruct_dev_20261127T121453.json|--device-map auto|2|02:00:00"
  "Qwen/Qwen2.5-72B-Instruct|otr09_Qwen__Qwen2.5-72B-Instruct_dev_20261127T121538.json|--device-map auto|2|02:00:00"
)

[[ $SUBMIT == 1 ]] && { mkdir -p "$OUT"; [[ -f "$LOG" ]] || printf '| time | commit | split | model | job id | status |\n|---|---|---|---|---|---|\n' > "$LOG"; }

for row in "${MODELS[@]}"; do
  IFS='|' read -r M R X G T <<< "$row"
  [[ -f "results/$R" ]] || { echo "missing frozen head file results/$R"; exit 1; }
  read -r -a XA <<< "$X"
  CMD=(sbatch -A "$ACCT" --gpus="h100:$G" -t "$T" scripts/slurm/otr19_pelle.sbatch "$M" "${XA[@]}"
       --chat-template --rank-from "results/$R" --split "$SPLIT" --n-per "$NPER" --n-random 5 --out-dir "$OUT")
  printf 'OTR-19 %s %s:' "$SPLIT" "$M"; printf ' %q' "${CMD[@]}"; echo
  if [[ $SUBMIT == 1 ]]; then
    out=$("${CMD[@]}")
    echo "  $out"
    echo "| $(date '+%Y-%m-%d %H:%M') | $COMMIT | $SPLIT | $M | ${out##* } | submitted |" >> "$LOG"
  fi
done
[[ $SUBMIT == 1 ]] || echo "(dry run: nothing submitted)"

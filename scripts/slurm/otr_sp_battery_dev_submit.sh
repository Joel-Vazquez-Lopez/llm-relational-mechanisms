#!/bin/bash
# Stranded-preposition battery on seven models (exploratory, dev; docs/order_to_role/SP_BATTERY_PREDICTIONS.md).
# Run ONCE, on a Pelle login node, from the repository root, after SP_BATTERY_PREDICTIONS.md is committed and pushed:
#     bash scripts/slurm/otr_sp_battery_dev_submit.sh            # prints the commands only (dry run)
#     bash scripts/slurm/otr_sp_battery_dev_submit.sh --submit   # submits them and logs the job IDs
# Same settings as the main one-name generation runs; all 17,712 SP 1.1.0 dev items per model.
# Outputs go to results/sp_battery_dev/. Job IDs: docs/order_to_role/sp_battery_attempts.md
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ACCT="uppmax2026-1-225"
SUBMIT=0; [[ "${1:-}" == "--submit" ]] && SUBMIT=1
PRED=docs/order_to_role/SP_BATTERY_PREDICTIONS.md
LOG=docs/order_to_role/sp_battery_attempts.md
OUT=results/sp_battery_dev
INSTR="Reply with one name only."
N=17712

[[ -f "$PRED" ]] || { echo "missing $PRED"; exit 1; }
git ls-files --error-unmatch "$PRED" >/dev/null 2>&1 || { echo "$PRED is not committed; commit and push it first"; exit 1; }
git diff --quiet HEAD -- "$PRED" || { echo "$PRED has uncommitted changes; commit the predictions first"; exit 1; }
COMMIT=$(git rev-parse --short HEAD)

# model | extra flags | GPUs | time
MODELS=(
  "google/gemma-4-31B-it||1|03:00:00"
  "Qwen/Qwen3.8-27B|--no-thinking|1|03:00:00"
  "microsoft/phi-4||1|02:00:00"
  "allenai/Olmo-3.1-32B-Instruct||1|03:00:00"
  "ibm-granite/granite-4.2-30b|--no-thinking|1|03:00:00"
  "meta-llama/Llama-3.3-70B-Instruct|--device-map auto|2|06:00:00"
  "Qwen/Qwen2.5-72B-Instruct|--device-map auto|2|06:00:00"
)

[[ $SUBMIT == 1 ]] && { mkdir -p "$OUT"; [[ -f "$LOG" ]] || printf '| time | commit | job | id | status |\n|---|---|---|---|---|\n' > "$LOG"; }

for row in "${MODELS[@]}"; do
  IFS='|' read -r M X G T <<< "$row"
  read -r -a XA <<< "$X"
  CMD=(sbatch -A "$ACCT" --gpus="h100:$G" -t "$T" scripts/slurm/otrgen_pelle.sbatch "$M" "${XA[@]}"
       --chat-template --stimuli sp --split dev --n "$N" --instruction "$INSTR" --out-dir "$OUT")
  printf 'SP %s:' "$M"; printf ' %q' "${CMD[@]}"; echo
  if [[ $SUBMIT == 1 ]]; then
    out=$("${CMD[@]}")
    echo "  $out"
    echo "| $(date '+%Y-%m-%d %H:%M') | $COMMIT | SP $M | ${out##* } | submitted |" >> "$LOG"
  fi
done
[[ $SUBMIT == 1 ]] || echo "(dry run: nothing submitted)"

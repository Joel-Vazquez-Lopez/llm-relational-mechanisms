#!/bin/bash
# OTR-24 (exploratory, development data only): question-first vs sentence-first prompts, seven models.
#     bash scripts/slurm/otr24_dev_submit.sh            # dry run: 14 commands
#     bash scripts/slurm/otr24_dev_submit.sh --submit
# Outputs: results/qfirst_dev/<order>/. Job IDs: docs/order_to_role/test3_attempts.md (dev rows).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ACCT="uppmax2026-1-225"
SUBMIT=0; [[ "${1:-}" == "--submit" ]] && SUBMIT=1
LOG=docs/order_to_role/test3_attempts.md
COMMIT=$(git rev-parse --short HEAD)
# model | extra flags | GPUs | time
MODELS=(
  "google/gemma-4-31B-it||1|01:30:00"
  "Qwen/Qwen3.8-27B|--no-thinking|1|01:30:00"
  "microsoft/phi-4||1|01:00:00"
  "allenai/Olmo-3.1-32B-Instruct||1|01:30:00"
  "ibm-granite/granite-4.2-30b|--no-thinking|1|01:30:00"
  "meta-llama/Llama-3.3-70B-Instruct|--device-map auto|2|03:00:00"
  "Qwen/Qwen2.5-72B-Instruct|--device-map auto|2|03:00:00"
)
[[ $SUBMIT == 1 ]] && { [[ -f "$LOG" ]] || printf '| time | commit | model | job | split | job id |\n|---|---|---|---|---|---|\n' > "$LOG"; }
for row in "${MODELS[@]}"; do
  IFS='|' read -r M X G T <<< "$row"
  XA=(); [[ -n "$X" ]] && read -r -a XA <<< "$X"
  for ORDER in sentence-first question-first; do
    CMD=(sbatch -A "$ACCT" --gpus="h100:$G" -t "$T" scripts/slurm/otr24_pelle.sbatch "$M" "${XA[@]}"
         --order "$ORDER" --chat-template --split dev --instruction "Reply with one name only." --seed 2026
         --out-dir "results/qfirst_dev/$ORDER")
    printf 'OTR-24 %s %s:' "$M" "$ORDER"; printf ' %q' "${CMD[@]}"; echo
    if [[ $SUBMIT == 1 ]]; then
      out=$("${CMD[@]}"); echo "  $out"
      echo "| $(date '+%Y-%m-%d %H:%M') | $COMMIT | $M | OTR-24 $ORDER | dev | ${out##* } |" >> "$LOG"
    fi
  done
done
[[ $SUBMIT == 1 ]] || echo "(dry run: nothing submitted)"

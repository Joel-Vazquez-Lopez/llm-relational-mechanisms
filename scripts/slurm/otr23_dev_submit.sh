#!/bin/bash
# OTR-23 stage A (development data only): head scan on the ORDINARY contrast, to pick the control heads
# for the head baseline (FREEZE_TEST3.md, block Y). Same OTR-09 scan as the frozen heads, other questions:
#   base   "Who did someone {lemma}?"   (patient question)
#   source "Who {past} someone?"        (agent question)
#     bash scripts/slurm/otr23_dev_submit.sh            # dry run
#     bash scripts/slurm/otr23_dev_submit.sh --submit
# Then: python scripts/otr23_control_heads.py ; commit results/headbase_dev/ ; then otr23_submit.sh test3
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ACCT="uppmax2026-1-225"
SUBMIT=0; [[ "${1:-}" == "--submit" ]] && SUBMIT=1
OUT=results/headbase_dev
LOG=docs/order_to_role/test3_attempts.md
COMMIT=$(git rev-parse --short HEAD)

# model | extra flags | frozen role layer | GPUs | time
MODELS=(
  "google/gemma-4-31B-it||28|1|01:30:00"
  "Qwen/Qwen3.8-27B|--no-thinking|29|1|01:30:00"
  "microsoft/phi-4||15|1|01:00:00"
  "allenai/Olmo-3.1-32B-Instruct||18|1|01:30:00"
  "ibm-granite/granite-4.2-30b|--no-thinking|37|1|01:30:00"
  "meta-llama/Llama-3.3-70B-Instruct|--device-map auto|34|2|03:00:00"
  "Qwen/Qwen2.5-72B-Instruct|--device-map auto|48|2|03:00:00"
)
if [[ $SUBMIT == 1 ]]; then
  mkdir -p "$OUT"
  [[ -f "$LOG" ]] || printf '| time | commit | model | job | split | job id |\n|---|---|---|---|---|---|\n' > "$LOG"
fi
for row in "${MODELS[@]}"; do
  IFS='|' read -r M X LAYER G T <<< "$row"
  CMD=(sbatch -A "$ACCT" --gpus="h100:$G" -t "$T" scripts/slurm/otr09_pelle.sbatch "$M")
  if [[ -n "$X" ]]; then read -r -a XA <<< "$X"; CMD+=("${XA[@]}"); fi
  CMD+=(--chat-template --split dev --instruction "Reply with one name only." --seed 2026 --layers "$LAYER"
        --base-question "Who did someone {lemma}?" --source-question "Who {past} someone?" --out-dir "$OUT")
  printf 'OTR-23A %s:' "$M"; printf ' %q' "${CMD[@]}"; echo
  if [[ $SUBMIT == 1 ]]; then
    out=$("${CMD[@]}"); echo "  $out"
    echo "| $(date '+%Y-%m-%d %H:%M') | $COMMIT | $M | OTR-23A control scan | dev | ${out##* } |" >> "$LOG"
  fi
done
[[ $SUBMIT == 1 ]] || echo "(dry run: nothing submitted)"

#!/bin/bash
# OTR-22 (FREEZE_TEST3.md, block X): does the role direction transfer across construction families?
# Two directions per model: fit on {active, passive} -> evaluate on {object_cleft, by_cleft}, and the reverse.
# Layer = each model's frozen role layer only. Split: test3 (sealed until FREEZE_TEST3.md is committed).
#   bash scripts/slurm/otr22_submit.sh test3            # dry run: prints the 14 commands
#   bash scripts/slurm/otr22_submit.sh test3 --submit   # submits them
#   bash scripts/slurm/otr22_submit.sh dev --submit     # optional exploratory dev run (same code)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ACCT="uppmax2026-1-225"
SPLIT="${1:?usage: $0 <dev|test3> [--submit]}"
SUBMIT=0; [[ "${2:-}" == "--submit" ]] && SUBMIT=1
case "$SPLIT" in dev|test3) ;; *) echo "split must be dev or test3" >&2; exit 2 ;; esac
if [[ "$SPLIT" == test3 ]]; then
  [[ -f docs/order_to_role/FREEZE_TEST3.md ]] || { echo "commit docs/order_to_role/FREEZE_TEST3.md first" >&2; exit 1; }
  for f in scripts/otr22_direction_transfer.py docs/order_to_role/FREEZE_TEST3.md results/headbase_dev/otr23_control_heads.json; do
    git ls-files --error-unmatch "$f" >/dev/null 2>&1 || { echo "$f is not committed (FREEZE_TEST3: all of block X and Y first)" >&2; exit 1; }
    git diff --quiet HEAD -- "$f" || { echo "$f has uncommitted changes" >&2; exit 1; }
  done
fi
INSTR="Reply with one name only."
OUT="results/otr22_${SPLIT}"
LOG=docs/order_to_role/test3_attempts.md
COMMIT=$(git rev-parse --short HEAD)

# model | extra flags | frozen role layer | GPUs | time
MODELS=(
  "google/gemma-4-31B-it||28|1|02:00:00"
  "Qwen/Qwen3.8-27B|--no-thinking|29|1|02:00:00"
  "microsoft/phi-4||15|1|01:30:00"
  "allenai/Olmo-3.1-32B-Instruct||18|1|02:00:00"
  "ibm-granite/granite-4.2-30b|--no-thinking|37|1|02:00:00"
  "meta-llama/Llama-3.3-70B-Instruct|--device-map auto|34|2|03:00:00"
  "Qwen/Qwen2.5-72B-Instruct|--device-map auto|48|2|03:00:00"
)
DIRECTIONS=("active,passive|object_cleft,by_cleft" "object_cleft,by_cleft|active,passive")

if [[ $SUBMIT == 1 ]]; then
  mkdir -p "$OUT"
  [[ -f "$LOG" ]] || printf '| time | commit | model | fit -> eval | split | job id |\n|---|---|---|---|---|---|\n' > "$LOG"
fi
for row in "${MODELS[@]}"; do
  IFS='|' read -r M X LAYER G T <<< "$row"
  for d in "${DIRECTIONS[@]}"; do
    IFS='|' read -r FIT EV <<< "$d"
    CMD=(sbatch -A "$ACCT" --gpus="h100:$G" -t "$T" scripts/slurm/otr22_pelle.sbatch "$M")
    if [[ -n "$X" ]]; then read -r -a XA <<< "$X"; CMD+=("${XA[@]}"); fi
    CMD+=(--chat-template --split "$SPLIT" --instruction "$INSTR" --layers "$LAYER" --seed 2026
         --fit-constructions "$FIT" --eval-constructions "$EV" --out-dir "$OUT")
    printf 'OTR-22 %s %s -> %s:' "$M" "$FIT" "$EV"; printf ' %q' "${CMD[@]}"; echo
    if [[ $SUBMIT == 1 ]]; then
      out=$("${CMD[@]}"); echo "  $out"
      echo "| $(date '+%Y-%m-%d %H:%M') | $COMMIT | $M | $FIT -> $EV | $SPLIT | ${out##* } |" >> "$LOG"
    fi
  done
done
[[ $SUBMIT == 1 ]] || echo "(dry run: nothing submitted)"

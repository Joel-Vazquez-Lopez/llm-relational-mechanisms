#!/bin/bash
# Full-sentence addendum on test0 (docs/order_to_role/FREEZE_FULLSENTENCE.md). Run ONCE, on a Pelle login node,
# from the repository root, after FREEZE_FULLSENTENCE.md is committed and pushed:
#     bash scripts/slurm/otr_fullsentence_test0_submit.sh            # prints the commands only (dry run)
#     bash scripts/slurm/otr_fullsentence_test0_submit.sh --submit   # submits them and logs the job IDs
# Same settings as the frozen test0 C1 generation runs except the instruction. Outputs go to
# results/fullsentence_test0/ so the frozen scorer never sees them. Job IDs: docs/order_to_role/fullsentence_attempts.md
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ACCT="uppmax2026-1-225"
SUBMIT=0; [[ "${1:-}" == "--submit" ]] && SUBMIT=1
FREEZE=docs/order_to_role/FREEZE_FULLSENTENCE.md
LOG=docs/order_to_role/fullsentence_attempts.md
OUT=results/fullsentence_test0
INSTR="Answer with a full sentence."
FAIL='Who was someone {past} by?'
WORK='Who was the {ing} done by?'

[[ -f "$FREEZE" ]] || { echo "missing $FREEZE"; exit 1; }
git ls-files --error-unmatch "$FREEZE" >/dev/null 2>&1 || { echo "$FREEZE is not committed; commit and push it first"; exit 1; }
git diff --quiet HEAD -- "$FREEZE" || { echo "$FREEZE has uncommitted changes; commit the freeze first"; exit 1; }
COMMIT=$(git rev-parse --short HEAD)

# model | extra flags | GPUs | time
MODELS=(
  "google/gemma-4-31B-it||1|00:40:00"
  "Qwen/Qwen3.8-27B|--no-thinking|1|00:40:00"
  "microsoft/phi-4||1|00:30:00"
  "allenai/Olmo-3.1-32B-Instruct||1|00:40:00"
  "ibm-granite/granite-4.2-30b|--no-thinking|1|00:40:00"
  "meta-llama/Llama-3.3-70B-Instruct|--device-map auto|2|01:00:00"
  "Qwen/Qwen2.5-72B-Instruct|--device-map auto|2|01:00:00"
)

[[ $SUBMIT == 1 ]] && { mkdir -p "$OUT"; [[ -f "$LOG" ]] || printf '| time | commit | job | id | status |\n|---|---|---|---|---|\n' > "$LOG"; }

for row in "${MODELS[@]}"; do
  IFS='|' read -r M X G T <<< "$row"
  read -r -a XA <<< "$X"
  for Q in fail work; do
    if [[ $Q == fail ]]; then TPL="$FAIL"; else TPL="$WORK"; fi
    CMD=(sbatch -A "$ACCT" --gpus="h100:$G" -t "$T" scripts/slurm/otrgen_pelle.sbatch "$M" "${XA[@]}"
         --chat-template --split test0 --n 512 --instruction "$INSTR" --question-template "$TPL"
         --question-role agent --out-dir "$OUT")
    printf 'FS %s %s:' "$Q" "$M"; printf ' %q' "${CMD[@]}"; echo
    if [[ $SUBMIT == 1 ]]; then
      out=$("${CMD[@]}")
      echo "  $out"
      echo "| $(date '+%Y-%m-%d %H:%M') | $COMMIT | FS $Q $M | ${out##* } | submitted |" >> "$LOG"
    fi
  done
done
[[ $SUBMIT == 1 ]] || echo "(dry run: nothing submitted)"

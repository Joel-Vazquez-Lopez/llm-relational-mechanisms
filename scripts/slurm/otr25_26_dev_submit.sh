#!/bin/bash
# Course-review follow-ups, development data only (exploratory):
#   OTR-25 question reading (rephrase + forced-choice reading probe + answer), 7 jobs
#   OTR-26 head search from 30% depth + removal of new vs frozen heads, 7 jobs
#     bash scripts/slurm/otr25_26_dev_submit.sh            # dry run: 14 commands
#     bash scripts/slurm/otr25_26_dev_submit.sh --submit
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ACCT="uppmax2026-1-225"
SUBMIT=0; [[ "${1:-}" == "--submit" ]] && SUBMIT=1
LOG=docs/order_to_role/test3_attempts.md
COMMIT=$(git rev-parse --short HEAD)
# model | extra flags | role layer | GPUs | time OTR-25 | time OTR-26 | frozen dev OTR-09 file
MODELS=(
  "google/gemma-4-31B-it||28|1|02:00:00|03:00:00|otr09_google__gemma-4-31B-it_dev_20261118T164326.json"
  "Qwen/Qwen3.8-27B|--no-thinking|29|1|02:00:00|03:00:00|otr09_Qwen__Qwen3.8-27B_dev_20261118T162630.json"
  "microsoft/phi-4||15|1|01:30:00|02:00:00|otr09_microsoft__phi-4_dev_20261119T093535.json"
  "allenai/Olmo-3.1-32B-Instruct||18|1|02:00:00|03:00:00|otr09_allenai__Olmo-3.1-32B-Instruct_dev_20261119T095922.json"
  "ibm-granite/granite-4.2-30b|--no-thinking|37|1|02:00:00|03:00:00|otr09_ibm-granite__granite-4.2-30b_dev_20261119T140015.json"
  "meta-llama/Llama-3.3-70B-Instruct|--device-map auto|34|2|04:00:00|06:00:00|otr09_meta-llama__Llama-3.3-70B-Instruct_dev_20261127T121453.json"
  "Qwen/Qwen2.5-72B-Instruct|--device-map auto|48|2|04:00:00|06:00:00|otr09_Qwen__Qwen2.5-72B-Instruct_dev_20261127T121538.json"
)
[[ $SUBMIT == 1 ]] && { [[ -f "$LOG" ]] || printf '| time | commit | model | job | split | job id |\n|---|---|---|---|---|---|\n' > "$LOG"; }
run() {
  local label="$1"; shift
  printf '%s:' "$label"; printf ' %q' "$@"; echo
  if [[ $SUBMIT == 1 ]]; then
    out=$("$@"); echo "  $out"
    echo "| $(date '+%Y-%m-%d %H:%M') | $COMMIT | ${label#* } | ${label%% *} | dev | ${out##* } |" >> "$LOG"
  fi
}
for row in "${MODELS[@]}"; do
  IFS='|' read -r M X LAYER G T25 T26 RF <<< "$row"
  XA=(); [[ -n "$X" ]] && read -r -a XA <<< "$X"
  run "OTR-25 $M" sbatch -A "$ACCT" --gpus="h100:$G" -t "$T25" \
      scripts/slurm/otr25_pelle.sbatch "$M" "${XA[@]}" --chat-template
  run "OTR-26 $M" sbatch -A "$ACCT" --gpus="h100:$G" -t "$T26" scripts/slurm/otr26_pelle.sbatch "$M" "$RF" "$LAYER" "${XA[@]}"
done
[[ $SUBMIT == 1 ]] || echo "(dry run: nothing submitted)"

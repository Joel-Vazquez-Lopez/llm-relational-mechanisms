#!/bin/bash
# OTR-23 stage B (FREEZE_TEST3.md, block Y): head baseline on test3. Per model, three jobs:
#   repair    OTR-09: frozen top-20 vs control20 (and random heads) patched from the working into the
#             failing question, on the same items (paired)
#   ko-frozen OTR-19: mean-ablate the frozen top-20
#   ko-ctrl   OTR-19: mean-ablate control20
#     bash scripts/slurm/otr23_submit.sh test3            # dry run
#     bash scripts/slurm/otr23_submit.sh test3 --submit   # only after the freeze AND the control heads are committed
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ACCT="uppmax2026-1-225"
SPLIT="${1:?usage: $0 <dev|test3> [--submit]}"
SUBMIT=0; [[ "${2:-}" == "--submit" ]] && SUBMIT=1
case "$SPLIT" in dev|test3) ;; *) echo "split must be dev or test3" >&2; exit 2 ;; esac
CTRL=results/headbase_dev/otr23_control_heads.json
[[ -f "$CTRL" ]] || { echo "missing $CTRL: run stage A and scripts/otr23_control_heads.py first" >&2; exit 1; }
if [[ "$SPLIT" == test3 ]]; then
  for f in docs/order_to_role/FREEZE_TEST3.md "$CTRL"; do
    git ls-files --error-unmatch "$f" >/dev/null 2>&1 || { echo "$f is not committed" >&2; exit 1; }
    git diff --quiet HEAD -- "$f" || { echo "$f has uncommitted changes" >&2; exit 1; }
  done
fi
INSTR="Reply with one name only."
OUT="results/headbase_${SPLIT}"
LOG=docs/order_to_role/test3_attempts.md
COMMIT=$(git rev-parse --short HEAD)

# model | extra flags | frozen role layer | GPUs | time | frozen dev OTR-09 file
MODELS=(
  "google/gemma-4-31B-it||28|1|01:30:00|otr09_google__gemma-4-31B-it_dev_20261118T164326.json"
  "Qwen/Qwen3.8-27B|--no-thinking|29|1|01:30:00|otr09_Qwen__Qwen3.8-27B_dev_20261118T162630.json"
  "microsoft/phi-4||15|1|01:00:00|otr09_microsoft__phi-4_dev_20261119T093535.json"
  "allenai/Olmo-3.1-32B-Instruct||18|1|01:30:00|otr09_allenai__Olmo-3.1-32B-Instruct_dev_20261119T095922.json"
  "ibm-granite/granite-4.2-30b|--no-thinking|37|1|01:30:00|otr09_ibm-granite__granite-4.2-30b_dev_20261119T140015.json"
  "meta-llama/Llama-3.3-70B-Instruct|--device-map auto|34|2|03:00:00|otr09_meta-llama__Llama-3.3-70B-Instruct_dev_20261127T121453.json"
  "Qwen/Qwen2.5-72B-Instruct|--device-map auto|48|2|03:00:00|otr09_Qwen__Qwen2.5-72B-Instruct_dev_20261127T121538.json"
)
if [[ $SUBMIT == 1 ]]; then
  mkdir -p "$OUT"
  [[ -f "$LOG" ]] || printf '| time | commit | model | job | split | job id |\n|---|---|---|---|---|---|\n' > "$LOG"
fi
run() {  # label, command...
  local label="$1"; shift
  printf 'OTR-23 %s:' "$label"; printf ' %q' "$@"; echo
  if [[ $SUBMIT == 1 ]]; then
    out=$("$@"); echo "  $out"
    echo "| $(date '+%Y-%m-%d %H:%M') | $COMMIT | ${label%% *} | ${label#* } | $SPLIT | ${out##* } |" >> "$LOG"
  fi
}
for row in "${MODELS[@]}"; do
  IFS='|' read -r M X LAYER G T RF <<< "$row"
  [[ -f "results/$RF" ]] || { echo "missing frozen head file results/$RF" >&2; exit 1; }
  S="${M//\//__}"
  CF="results/headbase_dev/otr23_control_${S}.json"
  [[ -f "$CF" ]] || { echo "missing $CF" >&2; exit 1; }
  HEADS=$(python3 -c "import json,sys; print(','.join(json.load(open(sys.argv[1]))['head_scan']['top20']))" "$CF")
  XA=(); [[ -n "$X" ]] && read -r -a XA <<< "$X"
  SB=(sbatch -A "$ACCT" --gpus="h100:$G" -t "$T")
  run "$M repair" "${SB[@]}" scripts/slurm/otr09_pelle.sbatch "$M" "${XA[@]}" --chat-template --split "$SPLIT" \
      --instruction "$INSTR" --seed 2026 --rank-from "results/$RF" --skip-scan --n-random 5 --layers "$LAYER" \
      --heads "$HEADS" --out-dir "$OUT/repair"
  run "$M ko-frozen" "${SB[@]}" scripts/slurm/otr19_pelle.sbatch "$M" "${XA[@]}" --chat-template --split "$SPLIT" \
      --rank-from "results/$RF" --n-per 32 --n-random 5 --out-dir "$OUT/ko_frozen"
  run "$M ko-ctrl" "${SB[@]}" scripts/slurm/otr19_pelle.sbatch "$M" "${XA[@]}" --chat-template --split "$SPLIT" \
      --rank-from "$CF" --n-per 32 --n-random 5 --out-dir "$OUT/ko_control"
done
[[ $SUBMIT == 1 ]] || echo "(dry run: nothing submitted)"

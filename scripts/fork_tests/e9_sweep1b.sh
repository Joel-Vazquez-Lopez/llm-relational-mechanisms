#!/bin/zsh
# E9 stage 1b (EXPERIMENTS_PLAN.md): d=512, no warm-up, spikes counted after step 500; then stage 2 if the rule picks an LR.
cd "$(dirname "$0")"; P=${PYTHON:-python3}
export E9_D=512 E9_WARM=0 E9_DETECT=500 E9_END=6000 E9_SWEEP=$PWD/runs/e9/sweep1b E9_STAGE2=$PWD/runs/e9/stage2b
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 60; done   # wait for the given process (E10/E11)
mkdir -p $E9_SWEEP
for lr in 3e-2 1e-1 3e-1; do
  for s in 1 2; do
    $P e9_spikes.py --seed $s --lr $lr --end 6000 --out $E9_SWEEP/lr${lr}_s$s > $E9_SWEEP/lr${lr}_s$s.log 2>&1 &
  done
  wait
done
LR=$($P e9_stage2.py pick | tee runs/e9/pick1b.out | sed -n 's/^chosen LR: \([0-9.e-]*\)$/\1/p'); cat runs/e9/pick1b.out
if [ -n "$LR" ]; then $P e9_stage2.py run $LR && $P e9_stage2.py analyse; fi
df -h ~ | tail -1

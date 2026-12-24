#!/bin/zsh
# E9 stage 1 (plan in EXPERIMENTS_PLAN.md): LR sweep, 4 LRs x 2 seeds x 4,000 steps. Starts after E7 has finished.
cd "$(dirname "$0")"; P=${PYTHON:-python3}
while pgrep -f "e7.py" >/dev/null; do sleep 60; done
mkdir -p runs/e9/sweep
for lr in 3e-3 1e-2 3e-2 1e-1; do
  for s in 1 2; do
    $P e9_spikes.py --seed $s --lr $lr --end 4000 --out runs/e9/sweep/lr${lr}_s$s > runs/e9/sweep/lr${lr}_s$s.log 2>&1 &
  done
  wait
done
for f in runs/e9/sweep/*/events.json; do echo "$f $(cat $f)"; done

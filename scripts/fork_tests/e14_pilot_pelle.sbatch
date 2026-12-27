#!/bin/bash
# E14 stage 0 (pilot gate) on UPPMAX Pelle: one GPU, one job, 16 seeds in sequence.
# Submit from the directory that holds e14_lm.py and e14_gate.py, giving the project twice:
#   sbatch -A <your-project> e14_pilot_pelle.sbatch <your-project>
# Needs e14_download_pelle.sh first (it must have printed DOWNLOAD OK). Steps: (1) train the tokenizer and write
# token files (once; skipped if done), (2) 16 seeds x 3,000 steps, evaluated every 50 steps, (3) the pre-stated
# gate (e14_gate.py). Writes only under /proj/<project>/e14/ and the job's own log file in this directory.
# Expected cost: about 1-2 GPU-minutes per seed plus about 20 minutes of preparation; 4 hours is a ceiling.
# Report actual use afterwards with: sacct -j <jobid> --format=JobID,Elapsed,AllocTRES%60
#
#SBATCH -J e14pilot
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH -o e14-pilot-%j.out
set -euo pipefail
PROJECT="${1:?usage: sbatch -A <project> e14_pilot_pelle.sbatch <project>}"
P="/proj/${PROJECT}"; E="$P/e14"
[[ -f e14_lm.py && -f e14_gate.py ]] || { echo "submit from the folder with e14_lm.py"; exit 1; }
[[ -f "$E/raw/TinyStories-train.txt" && -f "$E/raw/SHA256SUMS" ]] || { echo "run e14_download_pelle.sh first"; exit 1; }
source "$P/venvs/order-role/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv
[[ -f "$E/data/meta.json" ]] || python e14_lm.py prep --train "$E/raw/TinyStories-train.txt" \
    --valid "$E/raw/TinyStories-valid.txt" --out "$E/data"
mkdir -p "$E/runs/pilot"
for s in $(seq 1401 1416); do
  R="$E/runs/pilot/s$s"
  [[ -f "$R/done" ]] && continue
  [[ -d "$R" ]] && mv "$R" "$R.incomplete.$(date +%s)"   # keep a half-finished seed instead of deleting it
  python e14_lm.py train --data "$E/data" --seed "$s" --end 3000 --out "$R"
done
python e14_gate.py "$E/runs/pilot"
du -sh "$E/data" "$E/runs"

# E14 stage 0 (pilot gate): STOP, gate not met (27 Dec 2026)

Job 8473309 on Pelle (uppmax2026-1-225), 1 x L40S, 8 cores: COMPLETED, exit 0, elapsed 00:19:23
(sacct; TotalCPU 38:55, MaxRSS 4.4 GB). 16/16 seeds (1401-1416) finished 3,000 steps; no errors in the log.
Output: `/proj/uppmax2026-1-225/e14/runs/pilot/` (gate.json, per-seed eval.jsonl), tokens 891 MB in `e14/data`.

Gate (`e14_gate.py`, rules fixed before the run):
| Check | Result |
|---|---|
| every seed has an onset | FAIL (0/16) |
| onset CV >= 0.20 | FAIL (no onsets) |
| theta - median step-100 acc >= 0.20 | FAIL (theta 0.0001; median acc step 100 = 0.0, step 3000 = 0.0001) |
Verdict: STOP and report. Stage 1 does not run.

What happened: copy accuracy stayed at chance (1/7,936 = 0.00013) in every seed through step 3,000, while held-out
text loss fell normally (about 6.6 -> 2.3). By step 3,000 the second copy's loss is only 0.2-0.5 nats below the
first copy's (e.g. s1401: 11.84 vs 12.31), and both are above uniform (ln 8192 = 9.0): the probe's random ids are
tokens the model has learned to treat as very unlikely.
Likely reasons (not tested): 3,000 steps x 64 x 256 = 49M tokens is far fewer than where induction heads usually
form; and a probe of uniformly random BPE ids (256-8,191) is out of distribution for a text model this small.
Any redesign (longer runs, a different probe) is a new pre-stated design and needs Joel's approval, as with E5/E8.

## E14 spike (exploratory, 27 Dec 2026): 1B tokens, still no copying
Job 8474016, 1 x L40S, COMPLETED in 00:32:52 (sacct), seeds 1491-1492, 61,000 steps (1.0B tokens), script unchanged.
Text loss kept falling (2.48 at 2k -> 1.79 at 61k). Copy accuracy stayed at 0.0003-0.0016 in both seeds (chance
0.00013): no jump. The second copy's loss falls about 1 nat below the first copy's by ~16k steps and stays there
(both still above uniform, ~11 vs ~12 nats). So repetition helps a little, early and gradually, with no plateau and
no abrupt rise. Reading: with this probe, this model does not show an induction jump even at 20x the pilot's data.
The probe's uniformly random BPE ids (mostly rare tokens) are the main suspect; untested. No checkpoint was saved.

## E14 spike 2 (exploratory, 27 Dec 2026): three probes, still no copying
Job 8474419, 1 x L40S, COMPLETED in 00:09:58 (sacct), seed 1493, 30,000 steps (~490M tokens), `--probes all`,
weights saved every 5,000 steps (171 MB, `e14/runs/spike2/s1493`). Text loss 5.07 (step 100) -> 1.85.
| step | orig copy acc | freq: 2nd / 1st copy | text: 2nd / 1st copy |
|---|---|---|---|
| 1,000 | 0.0001 | 0.0007 / 0.0003 | 0.397 / 0.396 |
| 10,000 | 0.0004 | 0.0026 / 0.0003 | 0.532 / 0.495 |
| 30,000 | 0.0008 | 0.0043 / 0.0006 | 0.551 / 0.505 |
No probe shows a plateau then a jump. Seeing a story passage again helps by only ~4-5 points (a working induction
mechanism would copy most of a repeated 64-token passage), and the gain grows slowly from step ~2,000 and flattens.
Reading: this 4-layer model on TinyStories does not form a usable copying mechanism within 0.5-1B tokens, under any
of the three probes. Induction in LMs is usually reported after a few billion tokens; reaching that here would cost
roughly 5x-10x the spikes per run, before any fork test.

# E12 results: interventions on role binding (26 Dec 2026)

Analysis: `python3 e12_role.py analyse` -> `runs/e12/analyse.out`, pre-stated rules
(sign test p < .01; clock kept rho >= 0.70, erased rho <= 0.30; censored tied at top).
108/108 children done; driver ended 16:04.

| Arm | Median change (updates) | Shorter / longer | Sign p | rho | Effect | Clock |
|---|---|---|---|---|---|---|
| LR bump | +15,200 | 1 / 8 | 0.039 | 0.56 | no clear effect (fails p<.01) | partly kept |
| Reinit layer 1 | -6,400 | 9 / 2 | 0.065 | 0.66 | no clear effect | partly kept |
| Reinit layer 3 | -1,600 | 7 / 2 | 0.180 | 0.87 | no clear effect | kept |

Against the predictions: no arm passes the effect criterion, and no arm erases the order.
Unlike induction (LR bump x3 sped up 12/0), the LR bump on role binding tends to *slow* exit
(8 of 9 untied parents later), though not at p < .01. Reinit layer 1 leans faster and only
partly keeps the order (0.66, just under 0.70), unlike induction where it erased it (0.01).

## Disk-full check (done)
The disk filled at about 13:47 (`all.log`: 10 messages, all at 13:47:06, all about the MPS
graph cache, none from our code; no Python tracebacks). Checked afterwards: all 1,955 step files
parse as JSON, and every child has an unbroken series of evaluations from 27,200 to its last
step. The results above stand.

Per-parent medians are in `runs/e12/analyse.out` (in the repo: `logs/e12/analyse.out`).

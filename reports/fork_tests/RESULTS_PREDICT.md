# Can we tell early which runs will be slow? (exploratory, 23 Dec 2026; existing data only, no new runs)

Origins runs seen on the plateau (n = 56; 4 never exit by 102.4k, ranked last at 153.6k). Exit times include E1.
Spearman correlations:

| Early signal | vs plateau entry | vs exit time | vs time on plateau (dwell) |
|---|---:|---:|---:|
| event mass at 6.4k | −0.89 (p < 1e-19) | −0.58 (p < 1e-5) | −0.24 (p = .08) |

Measured at plateau entry, vs dwell: role probe (best layer) −0.14 (p = .30); probe at step 0 +0.16 (p = .25);
event mass −0.13 (p = .35); collapse +0.23 (p = .09); event accuracy −0.07 (p = .62). Entry time vs dwell +0.23 (p = .08).

**Reading.** How fast a run learns the event predicts when it reaches the plateau almost perfectly, and so part
of when it exits. How long it then stays is not predicted by anything we measure, consistent with the constant
exit rate. Caveat: dwell CV is 0.69 (a pure exponential gives ≈ 1); doubling checkpoints and interval censoring make
this inconclusive. The fork test (copy a plateau run, continue with different data orders) would test it directly.

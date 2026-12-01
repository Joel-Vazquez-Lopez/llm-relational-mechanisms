# Figures

## For the paper (PDF in `paper/`, ACL widths, 6–7.5 pt type)

| Paper slot | File | What it shows | Data |
|:--|:--|:--|:--|
| Fig. 1 (full width) | `paper/fig0_schematic.pdf` | The account: role on the names → “by” sets what to fetch → handover heads read the names by role | none (a drawing; edit freely) |
| Fig. 2 (column) | `paper/fig1b_failing_question_test0.pdf` | Working vs failing question on held-out names, seven models, 95% family-bootstrap intervals | test0 generation (C1) |
| Fig. 3 (full width) | `paper/fig7_heldout_forest.pdf` | Every frozen claim on test0: estimate, interval and pass threshold per model | test0 scorer output |
| Fig. 4 (full width) | `paper/fig3b_question_to_answer.pdf` | Whole-question swap, answer-position patch and “by” damage across depth, seven models | dev (OTR-13, OTR-14) |
| Fig. 5 (column) | `paper/fig8_head_repair.pdf` | Frozen top-20 heads vs 20 random heads (C5), plus BX / Spanish / Galician | test0 |

## Appendix

`paper/fig2b_role_code_by_layer.pdf` (role / function / order across depth with role intervals), `paper/fig4b_layer_order.pdf` (frozen layers per model), the per-model pages in `per_model/`, `fig6_otr16_mediation.svg`, and the five-model web figures `fig1`–`fig5`.

## Web versions (SVG, used by the hub pages)

- `fig1`–`fig5`: five core models, built by `analysis/build_results.py` (byte-for-byte reproducible; unchanged).
- `fig1b`–`fig4b`, `per_model/`: seven models, `analysis/figures_seven.py`.
- `fig0`, `fig7`, `fig8` and everything in `paper/`: `analysis/figures_paper.py`.
- `fig6`: `analysis/dev_intervals.py`.

Rebuild from the repository root:

```bash
python papers/order-to-role/analysis/figures_seven.py --results results --out papers/order-to-role/results
python papers/order-to-role/analysis/figures_paper.py --results results --out papers/order-to-role/results
```

SVGs differ between runs only in the random element IDs that matplotlib writes.

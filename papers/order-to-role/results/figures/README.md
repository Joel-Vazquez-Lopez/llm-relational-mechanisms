# Figures

## For the paper (PDF in `paper/`, ACL widths, 6–7.5 pt type)

Every figure uses the same model order: Gemma, Qwen3.8, phi-4, OLMo, Granite, then the 70B addendum (Llama 70B, Qwen2.5 72B).

| Paper slot | File | What it shows | Data | Caption must say |
|:--|:--|:--|:--|:--|
| Fig. 1 (full width) | `paper/fig0_schematic.pdf` | Working vs failing question on the same sentence: same role code on the names, “by” sets which role to fetch, ~20 heads read the names by role; patching turns Frank ✗ into Daniel ✓ | none (a drawing) | illustrative example |
| Fig. 2 (full width) | `paper/fig2b_role_code_by_layer.pdf` | Role vs grammatical function vs order on the names across depth, seven models, role intervals | dev (OTR-03) | development data; confirmed on test0 by C2 |
| Fig. 3 (full width) | `paper/fig7_heldout_forest.pdf` | Every frozen claim on held-out names: estimate, 95% interval, pass threshold | test0 scorer output | 70B models are a separate addendum; phi-4 C5 fails a control |
| Fig. 4 (full width) | `paper/fig3b_question_to_answer.pdf` | Whole-question swap, answer-position patch and “by” damage across depth | dev (OTR-13, OTR-14) | development data; damage above 1 means the swap overshoots the gap (Granite, OLMo) |
| Fig. 5 (column) | `paper/fig8_head_repair.pdf` | Frozen top-20 heads vs 20 random heads (C5), plus BX / Spanish / Galician | test0 | repair = share of the working–failing margin restored |

## Appendix

`paper/fig1b_failing_question_test0.pdf` (working vs failing accuracy on test0 with intervals; the drop itself is C1 in Fig. 3), `paper/fig4b_layer_order.pdf` (frozen layers per model), the per-model pages in `per_model/`, `fig6_otr16_mediation.svg`, and the five-model web figures `fig1`–`fig5`.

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

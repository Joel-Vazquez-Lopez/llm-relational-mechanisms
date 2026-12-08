# Publication figures (Paper II), inventory

Visual revision only. Data, intervals, axis limits, conditions and model order are unchanged: every figure
is drawn from the same readers as its original (`build_results`, `figures_seven`, `figures_paper`,
`fig_otr17_role_direction`, `fig_otr18_compass`, the OTR-20 results and the full-sentence / battery tables).
The originals stay where they were. Style: `analysis/pubstyle.py`. Script: `analysis/figures_publication.py`.
Side-by-side comparisons at printed width: `comparison/<name>_compare.png` (`analysis/publication_comparison.py`).

Rebuild from the repository root:

```bash
python papers/order-to-role/analysis/figures_publication.py --results results --out papers/order-to-role/results
python papers/order-to-role/analysis/publication_comparison.py
```

| Figure | Paper slot | Width | Original | Data |
|:--|:--|:--|:--|:--|
| `fig_method_overview` | main, Methods | text (6.30 in) | new (approved design) | none (schematic) |
| `fig2b_role_code_by_layer` | main | text | `paper/fig2b_role_code_by_layer.pdf` | dev, OTR-03 |
| `fig7_heldout_forest` | main | text | `paper/fig7_heldout_forest.pdf` | test0 scorer output |
| `fig3b_question_to_answer` | main or appendix | text | `paper/fig3b_question_to_answer.pdf` | dev, OTR-13/14 |
| `fig8_head_repair` | main | column (3.03 in) | `paper/fig8_head_repair.pdf` | test0 (C5) |
| `fig10_otr17_role_direction` | main | text | `fig10_otr17_role_direction.pdf` | dev, OTR-17 |
| `fig13_otr18_compass_Gemma` | main | column | `fig13_otr18_compass_Gemma.pdf` | dev, OTR-18 |
| `fig13_otr18_compass_all` | appendix (geometry) | text | `fig13_otr18_compass_all.pdf` | dev, OTR-18 |
| `fig1b_failing_question_test0` | appendix | column | `paper/fig1b_failing_question_test0.pdf` | test0 |
| `fig4b_layer_order` | appendix | column | `paper/fig4b_layer_order.pdf` | frozen dev layers |
| `fig16_otr20_attention` | appendix (attention) | text | `fig16_otr20_attention.pdf` | dev, OTR-20 |
| `fig14_fullsentence` | appendix | text | `fig14_fullsentence.pdf` | test0 addendum |
| `fig15_sp_battery` | appendix (families) | text | `fig15_sp_battery.pdf` | dev, battery |

Not regenerated (not publication figures): `fig0_schematic` (replaced by the method overview), the five-model
web figures `fig1`–`fig5`, the per-model pages, and the exploratory OTR-18 geometry, edit-size and
progression plots.

## Semantic colours (all figures)

| Colour | Meaning |
|:--|:--|
| blue #4477AA | thematic role; the agent / correct name; working question; frozen heads; claims that pass |
| vermilion #BB4433 | the patient / wrong name; failing question; "by"; claims that fail |
| charcoal #555555 / #222222 | mention order / focus; answer-position patch; handover; active agent control |
| grey #999999, pale #CCCCCC | grammatical function; random heads; one-name baseline; references and ranges |
| green #228833, purple #AA3377 | object cleft, by-cleft (compass only; constructions are categories, not outcomes) |

Line styles and markers repeat each distinction (solid / dashed / dash-dot lines; filled, open, square and
diamond markers), so the figures read in greyscale.

## What changed, per figure

- **All:** serif type matching the manuscript (Liberation Serif, Times metrics; STIX maths), drawn at printed
  ACL width so type is 6.3–7.4 pt as printed; thin axes (0.5 pt), light grids, white backgrounds; regular-weight
  panel titles; legends without frames; uniform CI shading (same hue, low alpha); embedded TrueType fonts.
- **fig2b:** role blue with its band, order charcoal solid, function grey dashed; frozen role layer dotted; legend
  includes the frozen-layer line.
- **fig3b:** question swap grey, answer patch charcoal, "by" damage vermilion dash-dot; frozen handover dotted.
- **fig7:** pass blue circles, fail vermilion diamonds; the key cell gains a small legend.
- **fig8:** random heads as open grey circles, frozen heads filled; transfer sets as open charcoal markers;
  thinner range lines.
- **fig10:** role direction blue, order direction charcoal (was orange), reference pale grey.
- **fig13:** constructions in blue (passive), charcoal (active), green (object cleft), purple (by-cleft); the
  original used orange for the by-cleft, which here is reserved for failing / patient. Labels in italics.
- **fig1b, fig16, fig14, fig15:** working / agent blue, failing / patient vermilion; patient markers are squares
  (fig16) so agent and patient differ in shape too.
- **fig4b:** "by" peak open vermilion circle, role peak blue circle, handover charcoal square.

## For approval (not implemented: would change structure or content)

1. `fig3b` and `fig2b` repeat the y-axis label on both rows; a single shared label would save a little width.
2. `fig7` shows C4 as text in the eighth cell; a small dot plot of frozen vs observed layer would make the
   eighth cell a data panel, but it would add a visual element not in the original.
3. `fig1b` prints a value above every bar; the values are in the appendix table, so they could be dropped.
4. `fig13_otr18_compass_all` labels x ticks at −10, 0, 10 only (to avoid overlap between panels); the axis limits
   are unchanged.

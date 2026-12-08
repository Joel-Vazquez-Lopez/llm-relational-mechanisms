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

| Colour / mark | Meaning |
|:--|:--|
| blue #4477AA, filled circle | thematic role; working question; frozen heads; claims that pass; the agent where agent = correct |
| vermilion #BB4433, diamond / dash-dot | failing question; "by"; claims that fail (open diamond) |
| charcoal #555555 / #222222 | mention order / focus; answer-position patch; handover (square); active agent control |
| grey #999999, pale #CCCCCC | grammatical function (dashed); random heads (open circle); one-name baseline; references |
| agent vs patient (fig16) | agent blue filled circle, patient charcoal open square: roles are names, not outcomes |
| green #228833, purple #AA3377 | object cleft, by-cleft (compass only; constructions are categories) |

Blue and vermilion have almost the same lightness (L* 49 and 46), so every blue/vermilion contrast is also
carried by marker shape or line style. Simulated deuteranopia and protanopia keep blue (blue) and vermilion
(olive) apart; green and vermilion would merge under deuteranopia, which is why green appears only in the
compass, where vermilion is not used and every construction is labelled directly.

## Refinement pass (8 Dec): what changed

- **Hierarchy:** bold panel headings (Liberation Serif has no semibold); primary curves 1.5 pt, comparison
  curves 1.0 pt, reference lines 0.6–0.8 pt; confidence bands at alpha 0.22 (visible in print).
- **Type:** body 7 pt, ticks / legends / notes 6.5 pt everywhere (was 6.3); annotation grey darkened to #444.
- **fig2b, fig3b:** one shared y-axis label and one shared x-axis label; whole-question swap now dashed and
  darker grey, so it separates from the answer-position curve in greyscale; frozen layers 0.7 pt dotted.
- **fig7:** fail marker is an open diamond (shape and fill both differ from pass); thresholds 0.8 pt; bold C4
  heading. Optional alternative `fig7_heldout_forest_alt_c4` (for approval) replaces the C4 text with a small
  panel of frozen vs observed handover depth, and moves the key below the figure.
- **fig8:** phi-4's control failure uses the same diamond as in fig7.
- **fig16:** patient attention as charcoal open squares instead of vermilion, so the patient is not coded as
  wrong (it is the correct answer to the patient question).
- **Method overview:** all three headings bold at one size; the h_l row labels and the Delta formula removed
  (the arrow label and "Measure: change in preference for Daniel" carry them); lighter annotation boxes in (c);
  legend reduced to the three graphical conventions (the working / failing colours are labelled in the panels).

## Quality-control audit

- Every PDF rendered at its printed width and inspected; no clipping or overlapping text remains.
- Values and intervals come from the original readers unchanged; fig1b re-asserts its accuracies against the
  frozen scorer, fig7/fig8 read the confirmatory tables directly.
- Fonts: all embedded (TrueType), text selectable in every PDF (checked with pdffonts / pdftotext).
- Page sizes: column figures 3.03 in, full-width figures 6.30 in.

## Remaining concerns

- At 6.5 pt the smallest labels are at the lower end of comfortable; they match the ACL norm for figures.
- fig2b/fig3b y ticks are now labelled at whole units where the panel is short (axis limits unchanged).
- The compass arrows encode depth by transparency; in greyscale the construction is identified by its label.

## For approval (not implemented)

1. Use `fig7_heldout_forest_alt_c4` instead of `fig7_heldout_forest`.
2. Drop the value labels above the bars in fig1b (the numbers are in the appendix table).

## First pass (8 Dec): what changed, per figure (superseded where the refinement pass differs)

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
- **fig1b, fig14, fig15:** working blue, failing vermilion. (fig16: see the refinement pass.)
- **fig4b:** "by" peak open vermilion circle, role peak blue circle, handover charcoal square.

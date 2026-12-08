#!/usr/bin/env python
"""Publication versions of the Paper II figures in the shared style (pubstyle.py).

Visual revision only. Every number comes from the same readers as the original figures (build_results,
figures_seven, figures_paper, fig_otr17_role_direction, fig_otr18_compass, otr20 results, the full-sentence
and battery tables), with the same model order, conditions, axis limits and intervals. The originals are
left in place; the new versions are written to results/figures/publication/ as PDF (vector, embedded
fonts) and PNG previews, drawn at ACL column (3.03 in) or text (6.30 in) width.

    python papers/order-to-role/analysis/figures_publication.py --results results --out papers/order-to-role/results
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import figures_seven as F  # noqa: E402  (imports build_results as F.B)
import figures_paper as P  # noqa: E402
import fig_otr17_role_direction as R17  # noqa: E402
import fig_otr18_compass as C18  # noqa: E402
import pubstyle as S  # noqa: E402

B = F.B
plt = S.plt
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BIG = ("Llama 70B", "Qwen2.5 72B")


def model_y(order, gap=0.6):
    """Row positions top to bottom, with a gap before the 70B addendum (as in the originals)."""
    return {m: (len(order) - 1 - i) - (gap if m in BIG else 0) for i, m in enumerate(order)}


# ----------------------------------------------------------------------------- depth curves (fig2b, fig3b)
def depth_grid(curves, kind, out, name):
    fig, axes = plt.subplots(2, 4, figsize=(S.TEXT_W, 2.85), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.025, hspace=0.05)
    flat = axes.ravel()
    for ax, (label, slug, nL, role, by, ho) in zip(flat, B.MODELS):
        c = curves[slug]
        ax.axhline(0, color=S.PALE, lw=S.LW_REF, zorder=1)
        if kind == "role":
            dx = [layer / nL for layer in c["layers"]]
            ax.fill_between(dx, c["role_lo"], c["role_hi"], color=S.BLUE, alpha=S.CI_ALPHA, lw=0, zorder=2)
            ax.plot(dx, c["function"], color=S.GREY, lw=S.LW_SECONDARY, ls=(0, (2.4, 1.4)), label="grammatical function",
                    zorder=3)
            ax.plot(dx, c["order"], color=S.MID, lw=S.LW_SECONDARY, label="mention order / focus", zorder=3)
            ax.plot(dx, c["role"], color=S.BLUE, lw=S.LW_PRIMARY, label="thematic role", zorder=4)
            ax.axvline(role / nL, color=S.BLUE, lw=0.7, ls=(0, (1, 1.3)), zorder=1)
        else:
            px = [layer / nL for layer in c["p_layers"]]
            ax.fill_between(px, c["swap_question_lo"], c["swap_question_hi"], color=S.GREY, alpha=S.CI_ALPHA + 0.04,
                            lw=0, zorder=2)
            ax.plot(px, c["swap_question"], color="#8A8A8A", lw=1.3, ls=(0, (4, 1.5)), label="swap the whole question",
                    zorder=3)
            ax.fill_between(px, c["swap_answer_lo"], c["swap_answer_hi"], color=S.MID, alpha=S.CI_ALPHA - 0.04, lw=0,
                            zorder=2)
            ax.plot(px, c["swap_answer"], color=S.MID, lw=S.LW_PRIMARY - 0.1, label="patch the answer position", zorder=4)
            bx = [layer / nL for layer in c["by_layers"]]
            ax.plot(bx, c["by_damage"], color=S.VERMILION, lw=1.2, ls=(0, (4, 1.2, 1, 1.2)),
                    label="\u201cby\u201d from the failing question (damage)", zorder=4)
            ax.axvline(ho / nL, color=S.CHARCOAL, lw=0.7, ls=(0, (1, 1.3)), zorder=1)
            ax.set_ylim(-0.1, 1.65)
        S.title(ax, label + ("*" if F.is_big(slug) else ""))
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["in", "50%", "out"])
        S.grid(ax, "y")
    fig.supylabel("transplant coefficient (logits)" if kind == "role" else "share of the working\u2013failing gap",
                  fontsize=S.FS)
    fig.supxlabel("relative depth", fontsize=S.FS)
    h, lab = flat[0].get_legend_handles_labels()
    leg = flat[-1]
    leg.axis("off")
    if kind == "role":
        h, lab = h[::-1], lab[::-1]
        h.append(Line2D([], [], color=S.BLUE, lw=0.7, ls=(0, (1, 1.3))))
        lab.append("frozen role layer")
    else:
        h.append(Line2D([], [], color=S.CHARCOAL, lw=0.7, ls=(0, (1, 1.3))))
        lab.append("frozen handover layer")
    leg.legend(h, lab, loc="center left", bbox_to_anchor=(0.0, 0.58), fontsize=S.FS_S, handlelength=2.0)
    leg.text(0.02, 0.08, "* 70B addendum (separate freeze)", fontsize=S.FS_S, color=S.TEXT2, transform=leg.transAxes)
    S.save(fig, out, name)


# ----------------------------------------------------------------------------- held-out claims (fig7)
def forest(out_dir, out, name, c4_panel=False):
    """Held-out claims C1-C3, C5-C8 as estimate and 95% interval against the pass threshold; the eighth cell
    shows C4. C4 passes when the first sampled layer with residual repair >= .5 lies within +-2 layers of
    the frozen handover layer AND repair stays < .5 at every sampled layer up to frozen - 4 (FREEZE.md §3).
    c4_panel=True (preferred) draws frozen vs observed handover depth; the observed layer equals the frozen
    layer exactly in all seven models. c4_panel=False keeps the text-based cell."""
    rows, _ = P.load_tables(out_dir)
    order = P.ORDER
    ys = model_y(order)
    fig, axes = plt.subplots(2, 4, figsize=(S.TEXT_W, 3.25), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.04, hspace=0.08)
    flat = axes.ravel()
    for ax, (cid, _t, fld, cifld, thr, xlab) in zip(flat, P.CLAIMS):
        for m in order:
            c = rows[m].get(cid, {})
            y = ys[m]
            if fld not in c:
                ax.text(thr + 0.03, y, "no claim", fontsize=S.FS_S, color=S.TEXT2, va="center", ha="left",
                        style="italic")
                continue
            lo, hi = c[cifld]
            ok = c["verdict"] == "PASS"
            col = S.BLUE if ok else S.VERMILION
            ax.plot([lo, hi], [y, y], color=col, lw=1.1, zorder=3)
            ax.plot([c[fld]], [y], marker="o" if ok else "D", ms=3.6 if ok else 3.6, color=col, zorder=4, ls="",
                    mfc=col if ok else "white", mew=1.0)
            if not ok:
                ax.text(hi, y + 0.45, "fail (control)" if cid == "C5" else "fail", fontsize=S.FS_S - 0.3,
                        color=S.VERMILION, ha="right", va="center")
        ax.axvline(thr, color=S.CHARCOAL, lw=0.8, ls=(0, (3, 1.8)), zorder=2)
        S.title(ax, P.PAPER_TITLE[cid])
        ax.set_xlabel(xlab, fontsize=S.FS_S + 0.2)
        ax.set_yticks([ys[m] for m in order], order if ax in (flat[0], flat[4]) else [""] * len(order))
        ax.set_ylim(min(ys.values()) - 0.7, len(order) - 0.3)
        ax.axhline((ys["Granite"] + ys["Llama 70B"]) / 2, color=S.PALE, lw=0.5)
        ax.tick_params(axis="y", length=0)
        S.grid(ax, "x")
        lo_x, hi_x = ax.get_xlim()
        ax.set_xlim(min(lo_x, thr - 0.05 * (hi_x - lo_x)), hi_x)
        ax.spines["left"].set_visible(False)
    k = flat[-1]
    leg_handles = [Line2D([], [], color=S.BLUE, marker="o", ms=3.6, lw=1.1, label="passes"),
                   Line2D([], [], color=S.VERMILION, marker="D", ms=3.6, mfc="white", mew=1.0, lw=1.1, label="fails"),
                   Line2D([], [], color=S.CHARCOAL, lw=0.8, ls=(0, (3, 1.8)), label="pass threshold")]
    if c4_panel:
        # optional alternative (for approval): frozen vs observed handover layer as relative depth
        n_layers = {B.SHORT[slug]: nL for _, slug, nL, *_ in B.MODELS}
        for m in order:
            c = rows[m]["C4"]
            y = ys[m]
            fz, ob = 100 * c["frozen"] / n_layers[m], 100 * c["first_crossing"] / n_layers[m]
            ax_ = k
            ax_.plot([fz], [y], marker="o", ms=5.0, mfc="white", mec=S.CHARCOAL, mew=0.9, ls="", zorder=3)
            ax_.plot([ob], [y], marker="o", ms=2.4, color=S.BLUE if c["verdict"] == "PASS" else S.VERMILION, ls="",
                     zorder=4)
        S.title(k, "C4 handover layer")
        k.set_yticks([ys[m] for m in order], [""] * len(order))
        k.set_ylim(min(ys.values()) - 0.7, len(order) - 0.3)
        k.set_xlim(30, 90)
        k.axhline((ys["Granite"] + ys["Llama 70B"]) / 2, color=S.PALE, lw=0.5)
        k.tick_params(axis="y", length=0)
        k.spines["left"].set_visible(False)
        S.grid(k, "x")
        k.set_xlabel("relative depth (%)", fontsize=S.FS_S + 0.2)
        k.legend(handles=[Line2D([], [], marker="o", ms=5.0, mfc="white", mec=S.CHARCOAL, mew=0.9, ls="",
                                 label="frozen"),
                          Line2D([], [], marker="o", ms=2.4, color=S.BLUE, ls="", label="observed")],
                 loc="upper left", fontsize=S.FS_S, handletextpad=0.2, borderaxespad=0.1)
        fig.legend(handles=leg_handles, loc="outside lower center", ncol=3, fontsize=S.FS_S)
    else:
        k.axis("off")
        c4 = [f"{m}: L{rows[m]['C4']['first_crossing']}" for m in order]
        k.text(0, 1.0, "C4 handover at the frozen layer", fontsize=S.FS_T, color=S.CHARCOAL, va="top", weight="bold")
        k.text(0, 0.87, "passes in 7 of 7 models\n" + ", ".join(c4[:3]) + ",\n" + ", ".join(c4[3:5]) + ",\n"
               + ", ".join(c4[5:]), fontsize=S.FS_S, color=S.TEXT2, va="top", linespacing=1.25)
        k.legend(handles=leg_handles, loc="lower left", bbox_to_anchor=(0, 0.13), fontsize=S.FS_S, labelspacing=0.15)
        k.text(0, -0.04, "Held-out name pairs (test set 0).\nBelow the thin line: 70B addendum.", fontsize=S.FS_S,
               color=S.TEXT2, va="bottom", linespacing=1.25)
    S.save(fig, out, name)


# ----------------------------------------------------------------------------- head repair (fig8)
def heads(out_dir, out, name):
    rows, extra = P.load_tables(out_dir)
    order = P.ORDER
    ys = model_y(order)
    fig, ax = plt.subplots(figsize=(S.COL_W, 2.55), layout="constrained")
    marks = (("bx-transitive", "^", "BX"), ("es", "s", "Spanish"), ("gl", "D", "Galician"))
    for m in order:
        y = ys[m]
        c = rows[m]["C5"]
        ax.plot([c["random"], c["top"]], [y, y], color=S.PALE, lw=1.2, zorder=1)
        ax.plot([c["random"]], [y], marker="o", ms=3.4, mfc="white", mec=S.GREY, mew=0.8, ls="", zorder=3)
        ok = c["verdict"] == "PASS"
        ax.plot([c["top"]], [y], marker="o" if ok else "D", ms=4.0, color=S.BLUE if ok else S.VERMILION, ls="", zorder=4)
        for tag, mk, _ in marks:
            e = extra[tag].get(m, {}).get("C5")
            if e and e.get("top") is not None:
                ax.plot([e["top"]], [y], marker=mk, ms=2.8, mfc="white", mec=S.CHARCOAL, mew=0.6, ls="", zorder=5)
    ax.set_yticks([ys[m] for m in order], order)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.08, 1.0)
    ax.set_ylim(min(ys.values()) - 0.6, len(order) - 0.4)
    ax.axvline(0, color=S.PALE, lw=0.5)
    ax.axhline((ys["Granite"] + ys["Llama 70B"]) / 2, color=S.PALE, lw=0.5)
    S.grid(ax, "x")
    ax.set_xlabel("share of the failing answer repaired (test set 0)")
    h = [Line2D([], [], marker="o", ms=3.8, color=S.BLUE, ls="", label="frozen top-20 heads, English"),
         Line2D([], [], marker="o", ms=3.4, mfc="white", mec=S.GREY, mew=0.8, ls="", label="20 random heads, same layers"),
         Line2D([], [], marker="D", ms=4.0, color=S.VERMILION, ls="", label="phi-4: fails a C5 control")]
    h += [Line2D([], [], marker=mk, ms=2.8, mfc="white", mec=S.CHARCOAL, mew=0.6, ls="", label=f"top-20 on {lab}")
          for _, mk, lab in marks]
    fig.legend(handles=h, loc="outside lower center", ncol=2, fontsize=S.FS_S - 0.2, columnspacing=0.8)
    S.save(fig, out, name)


# ----------------------------------------------------------------------------- behaviour on test0 (fig1b)
def behaviour(out_dir, res, out, name):
    core = json.load(open(os.path.join(out_dir, "confirmatory", "test0_core.json")))["table"]
    big = json.load(open(os.path.join(out_dir, "confirmatory", "test0_70b_core.json")))["table"]
    rows = []
    rng = np.random.default_rng(2026)
    for label, slug, *_ in B.MODELS:
        t = (big if F.is_big(slug) else core)[F.CONF_KEY[slug]]["C1"]
        acc = F.test0_accuracy(res, slug, rng)
        assert abs(acc["working"][0] - t["working"]) < 1e-9 and abs(acc["failing"][0] - t["failing"]) < 1e-9
        rows.append((B.SHORT[slug], acc, F.is_big(slug)))
    rows.sort(key=lambda r: S.MODELS.index(r[0]))
    x = np.arange(len(rows)) + np.array([0.6 if r[2] else 0 for r in rows])
    fig, ax = plt.subplots(figsize=(S.COL_W, 2.15), layout="constrained")
    w = 0.36
    plt.rcParams["hatch.color"] = "white"
    plt.rcParams["hatch.linewidth"] = 0.6
    for xi, (_, acc, _) in zip(x, rows):
        for dx_, key, col, hatch in ((-w / 2 - 0.01, "working", S.BLUE, None),
                                     (w / 2 + 0.01, "failing", S.VERMILION, "////")):
            m, lo, hi = acc[key]
            ax.bar(xi + dx_, 100 * m, w, color=col, hatch=hatch, lw=0, zorder=2)
            ax.plot([xi + dx_] * 2, [100 * lo, 100 * hi], color=S.CHARCOAL, lw=0.6, zorder=3)
    table = os.path.join(out_dir, "tables", "behaviour_test0.csv")
    with open(table, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["model", "working", "working_ci_low", "working_ci_high", "failing", "failing_ci_low",
                     "failing_ci_high"])
        for name_, acc, _ in rows:
            wr.writerow([name_] + [f"{v:.4f}" for k in ("working", "failing") for v in acc[k]])
    ax.axvline((x[4] + x[5]) / 2, color=S.PALE, lw=0.5)
    ax.text((x[4] + x[5]) / 2 + 0.1, 106, "70B addendum", fontsize=S.FS_S - 0.5, color=S.TEXT2)
    ax.set_xticks(x, [r[0] for r in rows], rotation=35, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("agent named (test set 0)")
    S.grid(ax, "y")
    ax.legend(handles=[Patch(facecolor=S.BLUE, lw=0, label="working: Who was the V-ing done by?"),
                       Patch(facecolor=S.VERMILION, hatch="////", lw=0, label="failing: Who was someone V-ed by?")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, fontsize=S.FS_S - 0.2, handlelength=1.0)
    S.save(fig, out, name)


# ----------------------------------------------------------------------------- frozen layers (fig4b)
def layer_order(pipe, out, name):
    rows = sorted(pipe, key=lambda r: S.MODELS.index(r["model"]))
    ys = model_y([r["model"] for r in rows], gap=0.5)
    fig, ax = plt.subplots(figsize=(S.COL_W, 2.2), layout="constrained")
    for r in rows:
        y = ys[r["model"]]
        R, Bd, H = 100 * r["role_depth"], 100 * r["by_depth"], 100 * r["handover_depth"]
        ax.plot([min(R, Bd), H], [y, y], color=S.PALE, lw=1.0, zorder=1)
        ax.plot([Bd], [y], marker="o", ms=4.2, mfc="white", mec=S.VERMILION, mew=0.9, ls="", zorder=3)
        ax.plot([R], [y], marker="o", ms=3.4, color=S.BLUE, ls="", zorder=4)
        ax.plot([H], [y], marker="s", ms=3.4, color=S.CHARCOAL, ls="", zorder=4)
        ax.text(H + 3, y, f"L{r['handover_layer']} of {r['n_layers']}", va="center", fontsize=S.FS_S - 0.3,
                color=S.TEXT2)
    ax.axhline((ys["Granite"] + ys["Llama 70B"]) / 2, color=S.PALE, lw=0.5)
    ax.set_yticks([ys[r["model"]] for r in rows], [r["model"] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["input", "25%", "50%", "75%", "output"])
    ax.set_ylim(min(ys.values()) - 0.6, len(rows) - 0.3)
    S.grid(ax, "x")
    ax.set_xlabel("relative depth (frozen development layers)")
    ax.legend(handles=[Line2D([], [], marker="o", ms=4.2, mfc="white", mec=S.VERMILION, mew=0.9, ls="",
                              label="“by” peak"),
                       Line2D([], [], marker="o", ms=3.4, color=S.BLUE, ls="", label="role peak"),
                       Line2D([], [], marker="s", ms=3.4, color=S.CHARCOAL, ls="", label="answer handover")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=S.FS_S, columnspacing=0.9)
    S.save(fig, out, name)


# ----------------------------------------------------------------------------- role direction (fig10)
def role_direction(res, out, name):
    rows = R17.collect(res)
    get = {(r["model"], r["group"], r["edit"]): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(S.TEXT_W, 2.45), sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(wspace=0.05)
    ys = np.arange(len(R17.ORDER_MODELS))[::-1]
    h = 0.25
    xmax = max(r["hi"] for r in rows) * 1.05
    cols = {"reference": S.PALE, "swap_role_k1": S.BLUE, "swap_order": S.MID}
    for ax, (g, sub) in zip(axes, zip(R17.GROUPS, ("first name is the agent", "agent marked by the construction"))):
        for i, m in enumerate(R17.ORDER_MODELS):
            y = ys[i]
            ax.barh(y + h, get[(m, g, "reference")]["movement"], height=h * 0.86, color=cols["reference"], zorder=2)
            for j, key in enumerate(("swap_role_k1", "swap_order")):
                r = get[(m, g, key)]
                yy = y - j * h
                ax.barh(yy, r["movement"], height=h * 0.86, color=cols[key], zorder=3)
                ax.plot([r["lo"], r["hi"]], [yy, yy], color=S.CHARCOAL, lw=0.6, zorder=4)
        ax.axvline(0, color=S.AXIS, lw=0.5, zorder=1)
        S.title(ax, g)
        S.note(ax, 1.0, 1.035, sub, ha="right", va="bottom")
        ax.set_xlim(min(-1.5, min(r["lo"] for r in rows) * 1.1), xmax)
        S.grid(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("answer moves toward the other name (logits)")
    axes[0].set_yticks(ys, R17.ORDER_MODELS)
    fig.legend([Patch(color=cols[k]) for k, _ in R17.EDITS], [lab for _, lab in R17.EDITS],
               loc="outside lower center", ncol=3, fontsize=S.FS_S, handlelength=1.0)
    S.save(fig, out, name)


# ----------------------------------------------------------------------------- compass (fig13)
# construction colours (compass only): neutral, blue, orange, purple; chosen to stay apart at print size
CCOL = {"active": "#2B2B2B", "passive": S.BLUE, "object_cleft": "#CC7A00", "by_cleft": "#AA3377"}
# direct labels use a slightly darker orange so the small italic text reaches 4.5:1 contrast on white
CLAB = {**CCOL, "object_cleft": "#A86400"}


def compass_panel(ax, rows, labels=False):
    for c in C18.CONS:
        rc = sorted((r for r in rows if r["construction"] == c), key=lambda r: r["layer"])
        n = len(rc)
        for i, r in enumerate(rc):
            alpha = 0.35 + 0.65 * i / max(n - 1, 1)
            ax.annotate("", xy=(r["role_sep_sd"], r["order_sep_sd"]), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=CCOL[c], lw=0.7 + 0.5 * (i == n - 1), alpha=alpha,
                                        mutation_scale=5.5, shrinkA=0, shrinkB=0))
        if labels:
            x, y = C18.LABEL_POS[c]
            ax.text(x, y, C18.CONS_LABEL[c], color=CLAB[c], fontsize=S.FS_S + 0.3, ha="center", va="center",
                    style="italic")
    ax.axhline(0, color=S.GRIDC, lw=0.5, zorder=0)
    ax.axvline(0, color=S.GRIDC, lw=0.5, zorder=0)
    ax.set_xlim(-10, 20)
    ax.set_ylim(-23, 23)


def compass(res, out):
    by_model = {}
    for f in sorted(glob.glob(os.path.join(res, "otr18ml_*_dev_*.json"))):
        d = json.load(open(f))
        by_model[C18.short(d["model"])] = C18.compass_rows(d)
    fig, ax = plt.subplots(figsize=(S.COL_W, 2.7), layout="constrained")
    compass_panel(ax, by_model["Gemma"], labels=True)
    ax.set_xlabel(r"role separation (SD; agent further $\rightarrow$)")
    ax.set_ylabel(r"order separation (SD; agent earlier $\uparrow$)")
    S.note(ax, 0.02, 0.02, "faint = early layers, dark = late", ha="left", va="bottom")
    S.save(fig, out, "fig13_otr18_compass_Gemma")
    models = [m for m in C18.ORDER if m in by_model]
    fig, axs = plt.subplots(2, 4, figsize=(S.TEXT_W, 3.1), sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.03, hspace=0.06)
    axs = axs.ravel()
    for ax, m in zip(axs, models):
        compass_panel(ax, by_model[m])
        S.title(ax, m)
        ax.set_xticks([-10, 0, 10])
    for ax in axs[len(models):]:
        ax.axis("off")
    axs[-1].legend(handles=[Line2D([], [], color=CCOL[c], lw=1.2, label=C18.CONS_LABEL[c]) for c in C18.CONS],
                   loc="center", fontsize=S.FS_S, title="construction", title_fontsize=S.FS_S)
    fig.supxlabel(r"role separation (SD; agent further $\rightarrow$)", fontsize=S.FS)
    fig.supylabel(r"order separation (SD; agent earlier $\uparrow$)", fontsize=S.FS)
    S.save(fig, out, "fig13_otr18_compass_all")


# ----------------------------------------------------------------------------- attention (fig16)
def attention(res, out, name):
    import otr20_summary as A20
    runs = {}
    for f in glob.glob(os.path.join(res, "attention_dev", "otr20_*.json")):
        d = json.load(open(f))
        runs[A20.SHORT.get(d["model"].split("/")[-1], d["model"])] = d["summary"]
    models = [m for m in A20.ORDER if m in runs]
    fig, axes = plt.subplots(1, len(A20.CONDS), figsize=(S.TEXT_W, 1.85), sharey=True, layout="constrained")
    fig.get_layout_engine().set(wspace=0.04)
    for ax, (c, t) in zip(axes, A20.CONDS):
        for y, m in enumerate(models):
            s = runs[m].get(c)
            if not s:
                continue
            A, Pn = s["top_attn_agent"], s["top_attn_patient"]
            ax.plot([A, Pn], [y, y], color=S.PALE, lw=1.0, zorder=1)
            ax.plot([A], [y], marker="o", ms=3.8, color=S.BLUE, ls="", zorder=3)
            ax.plot([Pn], [y], marker="s", ms=3.4, mfc="white", mec=S.MID, mew=1.0, ls="", zorder=3)
        S.title(ax, t)
        S.grid(ax, "x")
        ax.set_xlim(0, 0.3)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(models)), models)
    axes[0].invert_yaxis()
    fig.supxlabel("mean attention of the frozen top-20 heads from the answer position", fontsize=S.FS)
    fig.legend(handles=[Line2D([], [], marker="o", ms=3.8, ls="", color=S.BLUE, label="to the agent’s name"),
                        Line2D([], [], marker="s", ms=3.4, ls="", mfc="white", mec=S.MID, mew=1.0,
                               label="to the patient’s name")],
               loc="outside upper right", ncol=2, fontsize=S.FS_S)
    S.save(fig, out, name)


# ----------------------------------------------------------------------------- full sentence, battery (fig14, fig15)
def dot_axis(ax, n, xlim):
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, n - 0.4)
    ax.invert_yaxis()
    S.grid(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def fullsentence(tables, out, name):
    import fig_frontpage as FP
    S.apply()  # fig_frontpage sets its own rcParams on import
    rows = {FP.SHORT[r["model"]]: r for r in csv.DictReader(open(os.path.join(tables, "fullsentence_test0.csv")))}
    models = [m for m in FP.ORDER if m in rows]
    fig, ax = plt.subplots(figsize=(S.TEXT_W, 2.15), layout="constrained")
    for y, m in enumerate(models):
        r = rows[m]
        one, full, sens = float(r["fs1_one"]), float(r["fs1_full"]), float(r["sens_full"])
        ax.plot([one, full], [y, y], color=S.PALE, lw=1.0, zorder=1)
        ax.plot([one], [y], marker="o", ms=3.4, color=S.GREY, ls="", zorder=3)
        ax.plot([full], [y], marker="o", ms=3.8, color=S.BLUE, ls="", zorder=4)
        if abs(sens - full) > 0.03:
            ax.plot([sens], [y], marker="o", ms=4.0, mfc="white", mec=S.BLUE, mew=0.9, ls="", zorder=2)
        note = {"PASS": "predicted gain: held", "no gain": "predicted no gain: held", "none": "no prediction"}[r["prediction"]]
        if m == "Llama 70B":
            note = "no prediction; replies scored ambiguous"
        ax.text(1.04, y, note, va="center", fontsize=S.FS_S, color=S.TEXT2, transform=ax.get_yaxis_transform())
    dot_axis(ax, len(models), (0, 1.02))
    ax.set_yticks(range(len(models)), models)
    ax.set_xlabel("accuracy under the failing question (held-out name pairs)")
    ax.legend(handles=[Line2D([], [], marker="o", ms=3.4, ls="", color=S.GREY, label="one name"),
                       Line2D([], [], marker="o", ms=3.8, ls="", color=S.BLUE, label="full sentence (frozen scorer)"),
                       Line2D([], [], marker="o", ms=4.0, ls="", mfc="white", mec=S.BLUE, mew=0.9,
                              label="full sentence, statement patterns credited")],
              ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=S.FS_S)
    S.save(fig, out, name)


def battery(tables, out, name):
    import fig_frontpage as FP
    S.apply()
    rows = {r["model"]: r for r in csv.DictReader(open(os.path.join(tables, "sp_battery_dev.csv")))}
    models = [m for m in FP.ORDER if m in rows]
    fig, ax = plt.subplots(figsize=(S.TEXT_W, 2.25), layout="constrained")
    for y, m in enumerate(models):
        v = {k: float(rows[m][k]) for k in ("stranded_obl_active", "agent_ctrl_active", "pass_agent_active",
                                            "pass_agent_passive")}
        ax.plot([v["pass_agent_active"], v["agent_ctrl_active"]], [y, y], color=S.PALE, lw=1.0, zorder=1)
        ax.plot([v["stranded_obl_active"]], [y - 0.18], marker="s", ms=3.0, color=S.BLUE, ls="", zorder=3)
        ax.plot([v["agent_ctrl_active"]], [y], marker="o", ms=3.4, color=S.CHARCOAL, ls="", zorder=4)
        ax.plot([v["pass_agent_active"]], [y], marker="o", ms=3.8, color=S.VERMILION, ls="", zorder=5)
        ax.plot([v["pass_agent_passive"]], [y + 0.18], marker="o", ms=3.6, mfc="white", mec=S.VERMILION, mew=0.9,
                ls="", zorder=3)
    dot_axis(ax, len(models), (0.4, 1.02))
    ax.set_yticks(range(len(models)), models)
    ax.set_xlabel("accuracy (development data, exploratory)")
    ax.legend(handles=[
        Line2D([], [], marker="s", ms=3.0, ls="", color=S.BLUE, label="stranded to/for/from question"),
        Line2D([], [], marker="o", ms=3.4, ls="", color=S.CHARCOAL, label="active agent question"),
        Line2D([], [], marker="o", ms=3.8, ls="", color=S.VERMILION, label="passive by-phrase question, active sentence"),
        Line2D([], [], marker="o", ms=3.6, ls="", mfc="white", mec=S.VERMILION, mew=0.9,
               label="same question, passive sentence")],
        ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=S.FS_S)
    S.save(fig, out, name)


def method_overview(pub):
    """The approved schematic, drawn by its own script into the publication directory."""
    import fig_method_overview as MO
    import matplotlib.pyplot as _plt
    MO.main_args = None
    argv = sys.argv
    try:
        sys.argv = ["fig_method_overview.py", "--out", pub]
        MO.main()
    finally:
        sys.argv = argv
        _plt.close("all")
    for ext in ("svg",):
        p = os.path.join(pub, f"fig_method_overview.{ext}")
        if os.path.exists(p):
            os.remove(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="papers/order-to-role/results")
    ap.add_argument("--pub", default=None, help="output directory (default: <out>/figures/publication)")
    a = ap.parse_args()
    pub = a.pub or os.path.join(a.out, "figures", "publication")
    F.extend()
    S.apply()
    _, rc_curves = B.role_code(a.results)
    F.add_role_bands(a.results, rc_curves)
    pipe, pipe_curves = B.pipeline(a.results)
    S.apply()  # build_results sets its own rcParams on import; re-apply ours
    depth_grid(rc_curves, "role", pub, "fig2b_role_code_by_layer")
    depth_grid(pipe_curves, "pipe", pub, "fig3b_question_to_answer")
    forest(a.out, pub, "fig7_heldout_forest", c4_panel=True)       # preferred (approved 8 Dec)
    forest(a.out, pub, "fig7_heldout_forest_text_c4")               # earlier text-based C4 cell, kept
    heads(a.out, pub, "fig8_head_repair")
    behaviour(a.out, a.results, pub, "fig1b_failing_question_test0")
    layer_order(pipe, pub, "fig4b_layer_order")
    role_direction(a.results, pub, "fig10_otr17_role_direction")
    compass(a.results, pub)
    attention(a.results, pub, "fig16_otr20_attention")
    tables = os.path.join(a.out, "tables")
    fullsentence(tables, pub, "fig14_fullsentence")
    battery(tables, pub, "fig15_sp_battery")
    method_overview(pub)
    print("wrote publication figures to", pub)


if __name__ == "__main__":
    main()

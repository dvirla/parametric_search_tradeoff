"""
Mechanism map: does a perturbation move the LEVEL of search, or the SLOPE that
ties search to the model's own uncertainty?

  x = level shift  (b_is_cue)      -- change in search calls at equal entropy
  y = slope change (b_interaction) -- change in calls per bit of entropy

One point per (dataset, model, perturbation) cell from
analyze_cue_suppression_mechanism.py. The paper's claim is that the level moves
almost everywhere while the slope survives; this figure has to make that visible.

WHAT CHANGED, AND WHY (the previous version undercut its own caption):

* ALL 197 CELLS, 6 models x 3 datasets. The old figure drew 4 models x 2
  datasets = 122 cells and its caption said "122 combinations" -- but the main
  text already quotes the full set (58/70 FRAMES, 67/73 MedQA, 50/54 HotpotQA).
  The figure, not the text, was behind. HotpotQA had no panel at all.

* SHARED Y-AXIS. The two old panels autoscaled to +-3 and +-0.3 with nothing
  marking the 10x difference, so MedQA looked tight purely because its axis was
  ten times finer. Adding the two missing models also widens MedQA's true range
  to -1.55..0.38 -- the old "tight cloud" was a subsetting artifact as much as a
  scaling one.

* THE PRESERVED BAND IS DRAWN. The caption asserted "most points cluster near
  the horizontal line" while every labelled outlier pulled the eye the other
  way. The shaded band is +-0.441, the 90th percentile of |slope change| among
  cells that are NOT FDR-significant. It is a clean separator: zero of the 22
  significant cells fall inside it, and it excludes only 18 of 175
  non-significant ones.

* NO PER-POINT TEXT. Twelve labelled points in a 1.9in panel collided into
  illegibility. The exceptions are enumerated in the companion table this script
  writes (mechanism_exceptions.csv / .md) -- the scatter shows the distribution,
  the table names the cells.

* COLOURBLIND-SAFE. Okabe-Ito palette plus a distinct marker per model; the old
  red-vs-green pair is a direct deuteranopia failure and its two blues differed
  only in lightness.

Usage:
    uv run python scripts/make_cue_suppression_mechanism_figure.py
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import cue_names as cn  # noqa: E402

cn.apply_paper_style()
import matplotlib.pyplot as plt  # noqa: E402

OUT_DIR = os.path.join(REPO, "results", "cue_suppression_mechanism")

# Okabe-Ito, colourblind-safe, each paired with a distinct marker so model
# identity survives grayscale as well.
MODEL_STYLE = {
    "gemma4_31b":             ("#0072B2", "o"),
    "gpt-oss_120b":           ("#E69F00", "s"),
    "gpt-oss_20b":            ("#56B4E9", "^"),
    "nemotron-3-nano_30b":    ("#009E73", "D"),
    "nemotron-cascade-2_30b": ("#CC79A7", "v"),
    "qwen3.5_122b":           ("#D55E00", "P"),
}
DATASETS = ["frames", "medqa", "hotpotqa"]
DATASET_LABELS = {"frames": "FRAMES", "medqa": "MedQA", "hotpotqa": "HotpotQA"}
BAND_PCTL = 0.90   # of |slope change| among non-significant cells


def perturbation_label(cue):
    ph = cue.split("_", 1)[0] if "_" in cue else ""
    return cn.CUE_LABEL_SHORT.get(cn.cue_key(ph, cue), cn.strip_phrasing(cue).upper())


def main():
    d = pd.read_csv(os.path.join(OUT_DIR, "cue_suppression_mechanism.csv"))
    d["sig"] = d.q_slope_change < 0.05
    band = float(d.loc[~d.sig, "slope_change"].abs().quantile(BAND_PCTL))
    inside_sig = int((d.loc[d.sig, "slope_change"].abs() <= band).sum())
    outside_ns = int((d.loc[~d.sig, "slope_change"].abs() > band).sum())

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(cn.FULL_WIDTH, 2.45),
                             sharey=True, sharex=True, constrained_layout=True)
    handles, seen = [], set()
    for ax, ds in zip(axes, DATASETS):
        sub = d[d.dataset == ds]
        ax.axhspan(-band, band, color="#9e9e9e", alpha=0.20, lw=0, zorder=0)
        ax.axhline(0, color="#777777", lw=0.7, ls="--", zorder=1)
        ax.axvline(0, color="#777777", lw=0.7, ls="--", zorder=1)
        for model, (col, mk) in MODEL_STYLE.items():
            pts = sub[sub.model == model]
            if pts.empty:
                continue
            ns, sg = pts[~pts.sig], pts[pts.sig]
            ax.scatter(ns.level_shift, ns.slope_change, color=col, marker=mk,
                       s=13, alpha=0.40, edgecolors="none", zorder=2)
            h = ax.scatter(sg.level_shift, sg.slope_change, color=col, marker=mk,
                           s=34, alpha=0.95, edgecolors="black", linewidths=0.6,
                           zorder=3, label=cn.model_label(model))
            if model not in seen:
                seen.add(model)
                handles.append(ax.scatter([], [], color=col, marker=mk, s=26,
                                          edgecolors="black", linewidths=0.5,
                                          label=cn.model_label(model)))
        n_sig, n_tot = int(sub.sig.sum()), len(sub)
        # The count goes INSIDE the panel: at 1.9in wide the titles ran into each
        # other when they carried it.
        ax.set_title(DATASET_LABELS[ds], fontsize=8)
        ax.annotate(f"{n_sig}/{n_tot} slope-significant", xy=(0.04, 0.96),
                    xycoords="axes fraction", ha="left", va="top", fontsize=6.8,
                    color="#555555")
        ax.set_xlabel("Level shift\n($\\Delta$ search calls at equal entropy)", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Slope change\n($\\Delta$ calls per bit of entropy)", fontsize=7)
    # The band gets a legend entry rather than an in-axes label: every in-panel
    # position that is free on one dataset is occupied on another.
    from matplotlib.patches import Patch
    handles.append(Patch(facecolor="#9e9e9e", alpha=0.35, edgecolor="none",
                         label=f"slope preserved (±{band:.2f})"))

    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.8, frameon=False,
               bbox_to_anchor=(0.5, -0.21), handletextpad=0.3, columnspacing=1.1)

    for ext in ("pdf", "png"):
        p = os.path.join(OUT_DIR, f"cue_suppression_mechanism_map.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print("Wrote", p)
    plt.close(fig)

    # ── companion table: the cells the scatter deliberately does not label ──────
    exc = d[d.sig].copy()
    exc["perturbation"] = exc.cue.map(perturbation_label)
    # Recover the phrasing prefix. Both phrasings of the same template collapse
    # to one perturbation name, so without this column the table reads as though
    # it has duplicate rows (e.g. terse_query and verbose_query -> STRUCTURED FORM).
    exc["phrasing"] = exc.cue.map(
        lambda c: next((pfx[:-1] for pfx in cn.PHRASING_PREFIXES if c.startswith(pfx)), "--"))
    exc["model_label"] = exc.model.map(cn.model_label)
    exc = exc.sort_values(["dataset", "model", "perturbation", "phrasing"])
    cols = ["dataset", "model_label", "perturbation", "phrasing", "level_shift",
            "slope_change", "slope_ratio", "mechanism"]
    exc[cols].to_csv(os.path.join(OUT_DIR, "mechanism_exceptions.csv"), index=False)
    with open(os.path.join(OUT_DIR, "mechanism_exceptions.md"), "w") as f:
        f.write("| Dataset | Model | Perturbation | Phrasing | Level shift | Slope change | Slope ratio | Mechanism |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for _, r in exc.iterrows():
            f.write(f"| {DATASET_LABELS[r.dataset]} | {r.model_label} | {r.perturbation} | "
                    f"{r.phrasing} | {r.level_shift:+.2f} | {r.slope_change:+.2f} | "
                    f"{r.slope_ratio:.2f} | {r.mechanism} |\n")

    print(f"\nBand = ±{band:.3f} (p{int(BAND_PCTL*100)} of |slope change| among non-significant cells)")
    print(f"  significant cells inside the band : {inside_sig} of {int(d.sig.sum())}")
    print(f"  non-significant cells outside it  : {outside_ns} of {int((~d.sig).sum())}")
    print(f"\nCells plotted: {len(d)} ({d.model.nunique()} models x {d.dataset.nunique()} datasets)")
    for ds in DATASETS:
        s = d[d.dataset == ds]
        print(f"  {DATASET_LABELS[ds]:9s} {int(s.sig.sum()):2d}/{len(s):3d} slope-significant")
    print("\nExceptions concentrate in two models:")
    for (ds, m), g in d[d.sig].groupby(["dataset", "model"]):
        mech = g.mechanism.str.split(" (", regex=False).str[0].mode().iat[0]
        print(f"  {DATASET_LABELS[ds]:9s} {cn.model_label(m):22s} {len(g):2d} cells   {mech}")
    print(f"\nWrote {OUT_DIR}/mechanism_exceptions.{{csv,md}}")


if __name__ == "__main__":
    main()

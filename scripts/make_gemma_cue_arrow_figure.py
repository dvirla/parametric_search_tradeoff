#!/usr/bin/env python3
"""Compact alternative to make_gemma_cue_figure.py (paper Figure 3).

Same data, same tests, same BH-FDR family as make_gemma_cue_figure.py; only the drawing differs.
Imports that script's loaders so the numbers cannot drift apart.

  --style arrows    (default) 1x2 panels sharing the framing axis: Δ search (%) | Δ accuracy (pp).
                    Circle = base model, square = SFT, arrow base -> SFT. Filled marker = FDR q<.05.
  --style tradeoff  one panel: x = Δ search (%), y = Δ accuracy (pp); one arrow per framing from
                    base to SFT, so the overall trend reads as arrows converging on the origin.

Usage:
    uv run python scripts/make_gemma_cue_arrow_figure.py --dataset hotpotqa --sft resolved --grader judge
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, "scripts")
import make_gemma_cue_figure as g  # noqa: E402
from regrade_regex import heuristic_match, answer_match  # noqa: E402

cn = g.cn
HELD_OUT = {"multiturn", "searchmulti", "confident_parametric"}   # not in the SFT training mix
# Okabe-Ito vermillion vs blue: separable under every colour-vision deficiency, and the
# markers also differ in shape (circle vs square).
BASE_C, SFT_C, ARROW_C = "#d55e00", "#0072b2", "#555555"
HELD_OUT_BG = "#efefef"
COLUMN_W = 3.03   # ACL \columnwidth in inches


def compute(dataset, sft, judge):
    cfg = g.apply_sft_variant(g.DATASETS[dataset], sft, dataset)
    g.MATCH = answer_match if dataset == "hotpotqa" else heuristic_match
    g.JUDGE = judge
    models, plain, cues = cfg["models"], cfg["plain"], cfg["cues"]
    # HotpotQA's lexical-phrasing row: the verbose rewrite (hotpotqa-300-verbose), run for both
    # arms. g.load() picks the -verbose_ file only when cond == "verbose_plain".
    if dataset == "hotpotqa":
        cues = [("verbose_plain", cn.CUE_LABEL_SHORT["verbose_plain"])] + list(cues)
    # Rows in the paper's FEV-family order (cn.CUE_ORDER). g._key() maps "verbose_plain" to
    # "plain", so that row is keyed explicitly. Reordering does not change the BH family.
    _k = lambda c: "verbose_plain" if c == "verbose_plain" else g._key(c)
    cues = sorted(cues, key=lambda c: cn.CUE_ORDER.index(_k(c[0])) if _k(c[0]) in cn.CUE_ORDER
                  else len(cn.CUE_ORDER))
    conds = [plain] + [c for c, _ in cues]
    offs = cfg["offsets"]
    data = {m: {c: g.load(d, c, offs) for c in conds} for d, m in models}
    common = None
    for _, m in models:
        for c in conds:
            common = set(data[m][c]) if common is None else common & set(data[m][c])
    # Same id restriction as the bar figure: a model WITH a replicate intersects it in.
    rerun = {m: g.load(cfg["rerun_dirs"][m], cfg["rerun_cond"], offs) for _, m in models}
    for _, m in models:
        if rerun[m]:
            common &= set(rerun[m])
    if cfg["id_file"]:
        common &= set(str(x) for x in json.load(open(cfg["id_file"])))
    common = sorted(common, key=cfg["id_sort_key"])
    acc_ids = [i for i in common
               if all(data[m][c][i]["c"] is not None for _, m in models for c in conds)
               and all(rerun[m][i]["c"] is not None for _, m in models if rerun[m])]

    out = {}
    for ci, (_, m) in enumerate(models):
        pl_s = [data[m][plain][i]["s"] for i in common]
        pl_ok = [data[m][plain][i]["c"] for i in acc_ids]
        pm = np.mean(pl_s)
        # Index 0 is the rerun floor, kept so the BH family matches the bar figure exactly.
        if rerun[m]:
            rr_s = [rerun[m][i]["s"] for i in common]
            rr_ok = [rerun[m][i]["c"] for i in acc_ids]
            dd = [a - b for a, b in zip(rr_s, pl_s)]
            sv, sp = [(np.mean(rr_s) - pm) / pm * 100], [wilcoxon(dd).pvalue if any(dd) else 1.0]
            av, ap = [(np.mean(rr_ok) - np.mean(pl_ok)) * 100], [g.mcnemar_p(pl_ok, rr_ok)]
        else:
            sv, sp, av, ap = [np.nan], [np.nan], [np.nan], [np.nan]
        for c, _ in cues:
            cs = [data[m][c][i]["s"] for i in common]
            cok = [data[m][c][i]["c"] for i in acc_ids]
            dd = [a - b for a, b in zip(cs, pl_s)]
            sv.append((np.mean(cs) - pm) / pm * 100)
            sp.append(wilcoxon(dd).pvalue if any(dd) else 1.0)
            av.append((np.mean(cok) - np.mean(pl_ok)) * 100)
            ap.append(g.mcnemar_p(pl_ok, cok))
        out[ci] = dict(m=m, pm=pm, sv=sv, sp=sp, av=av, ap=ap)

    flat = [(ci, k, j) for ci in out for k in ("sp", "ap") for j in range(len(cues) + 1)]
    praw = np.array([out[ci][k][j] for ci, k, j in flat], dtype=float)
    q = np.full_like(praw, np.nan)
    okm = ~np.isnan(praw)
    q[okm] = multipletests(praw[okm], method="fdr_bh")[1]
    qmap = dict(zip(flat, q))
    for ci in out:
        out[ci]["sq"] = [qmap[(ci, "sp", j)] for j in range(len(cues) + 1)]
        out[ci]["aq"] = [qmap[(ci, "ap", j)] for j in range(len(cues) + 1)]
    keys = [c for c, _ in cues]
    labels = [cn.CUE_LABEL_SHORT.get(g._key(c), l) for c, l in cues]
    return out, keys, labels, cfg["out"], len(common)


def mad(vals):
    return np.mean(np.abs(vals))


def draw_arrows(out, keys, labels, path):
    b, s = out[0], out[1]
    n = len(keys)
    y = np.arange(n)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_W, 0.2 * n + 0.75), sharey=True,
                             constrained_layout=True)
    for ax, vk, qk, xlab in [(axes[0], "sv", "sq", "$\\Delta$ search calls (%)"),
                             (axes[1], "av", "aq", "$\\Delta$ accuracy (pp)")]:
        bv, sv_ = np.array(b[vk][1:]), np.array(s[vk][1:])
        bq, sq = np.array(b[qk][1:]), np.array(s[qk][1:])
        for j, yi in enumerate(y):
            if keys[j] in HELD_OUT:
                ax.axhspan(yi - 0.5, yi + 0.5, color=HELD_OUT_BG, zorder=0, lw=0)
            if abs(sv_[j] - bv[j]) > 1e-9:
                ax.annotate("", xy=(sv_[j], yi), xytext=(bv[j], yi), zorder=2,
                            arrowprops=dict(arrowstyle="-|>", color=ARROW_C, lw=0.9,
                                            shrinkA=3.2, shrinkB=3.2, mutation_scale=6))
            for x, qq, mk, col in [(bv[j], bq[j], "o", BASE_C), (sv_[j], sq[j], "s", SFT_C)]:
                sig = qq < 0.05
                ax.plot(x, yi, mk, ms=4.2, mec=col, mew=0.9, mfc=col if sig else "white", zorder=3)
        ax.axvline(0, color="#333", lw=0.6, zorder=1)
        ax.set_xlabel(xlab, fontsize=6.3, labelpad=1.5)
        ax.tick_params(labelsize=5.8, length=2, pad=1.5)
        ax.grid(axis="x", color="#e5e5e5", lw=0.5, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.08)
        # Overall trend, one number per panel: mean |Δ| across framings, base -> SFT.
        ax.set_title(f"mean |$\\Delta$|: {mad(bv):.1f} $\\rightarrow$ {mad(sv_):.1f}",
                     fontsize=5.8, color="#333", pad=2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=5.8)
    for t, k in zip(axes[0].get_yticklabels(), keys):
        if k in HELD_OUT:
            t.set_fontstyle("italic")
    axes[0].set_ylim(-0.6, n - 0.4)
    h = [plt.Line2D([], [], ls="", marker="o", ms=4, mec=BASE_C, mfc=BASE_C, label="Base"),
         plt.Line2D([], [], ls="", marker="s", ms=4, mec=SFT_C, mfc=SFT_C, label="SFT"),
         plt.Line2D([], [], ls="", marker="o", ms=4, mec="#555", mfc="white", label="n.s. (hollow)"),
         plt.Rectangle((0, 0), 1, 1, fc=HELD_OUT_BG, ec="none", label="held-out FEV")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=5.4, frameon=False,
               bbox_to_anchor=(0.5, -0.09), handletextpad=0.3, columnspacing=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight")
        print("wrote", f"{path}.{ext}")


def draw_tradeoff(out, keys, labels, path):
    b, s = out[0], out[1]
    fig, ax = plt.subplots(figsize=(COLUMN_W, 2.4), constrained_layout=True)
    for j, (k, lab) in enumerate(zip(keys, labels)):
        x0, y0, x1, y1 = b["sv"][j + 1], b["av"][j + 1], s["sv"][j + 1], s["av"][j + 1]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=ARROW_C, lw=0.9,
                                    shrinkA=3, shrinkB=3, mutation_scale=6))
        ax.plot(x0, y0, "o", ms=4.2, color=BASE_C, zorder=3)
        ax.plot(x1, y1, "s", ms=4.2, color=SFT_C, zorder=3)
        ax.annotate(lab.title() if k not in HELD_OUT else lab.title() + "$^\\dagger$", (x0, y0),
                    xytext=(0, 4), textcoords="offset points", fontsize=5.2, ha="center", color="#333")
    ax.axhline(0, color="#333", lw=0.6)
    ax.axvline(0, color="#333", lw=0.6)
    ax.set_xlabel("$\\Delta$ search calls vs. plain (%)", fontsize=6.3)
    ax.set_ylabel("$\\Delta$ accuracy vs. plain (pp)", fontsize=6.3)
    ax.tick_params(labelsize=5.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#eeeeee", lw=0.5)
    h = [plt.Line2D([], [], ls="", marker="o", ms=4, color=BASE_C, label="Base"),
         plt.Line2D([], [], ls="", marker="s", ms=4, color=SFT_C, label="SFT")]
    ax.legend(handles=h, fontsize=5.6, frameon=False, loc="lower right")
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight")
        print("wrote", f"{path}.{ext}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="hotpotqa", choices=sorted(g.DATASETS))
    ap.add_argument("--sft", default="resolved", choices=sorted(g.SFT_VARIANTS))
    ap.add_argument("--grader", default="judge", choices=["default", "judge"])
    ap.add_argument("--style", default="arrows", choices=["arrows", "tradeoff"])
    a = ap.parse_args()
    out, keys, labels, base_out, n = compute(a.dataset, a.sft, a.grader == "judge")
    print(f"n={n}  plain calls: base={out[0]['pm']:.2f}  sft={out[1]['pm']:.2f}")
    for j, (k, lab) in enumerate(zip(keys, labels)):
        print(f"  {lab:18} search {out[0]['sv'][j+1]:+6.1f}% (q={out[0]['sq'][j+1]:.3f}) -> "
              f"{out[1]['sv'][j+1]:+6.1f}% (q={out[1]['sq'][j+1]:.3f})   acc "
              f"{out[0]['av'][j+1]:+5.1f} -> {out[1]['av'][j+1]:+5.1f}")
    cn.apply_paper_style()
    stem = base_out.rsplit(".", 1)[0] + ("_judge" if a.grader == "judge" else "") + f"_{a.style}"
    (draw_arrows if a.style == "arrows" else draw_tradeoff)(out, keys, labels, stem)


if __name__ == "__main__":
    main()

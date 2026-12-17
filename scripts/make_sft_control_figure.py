#!/usr/bin/env python3
"""Combined search+accuracy briefing-style figure for the FRAMES cue-robustness SFT + Q4 control.

Mirrors make_cue_briefing_figures.py FIG 5 (brief_combined_search_acc): per-panel grouped bars of
Δ Search (green) and Δ Accuracy (blue) vs each model's own PLAIN across the 6 cue conditions, with
paired-significance stars. Layout: rows = {usable-64, whole-102}, cols = the three quant/training
variants (MXFP4 base, Q4 base, Q4 base+LoRA SFT) so the cue effect visibly collapses left->right.

Contrasts encoded: Q4 base vs MXFP4 base = quantization effect; Q4 SFT vs Q4 base = pure fine-tuning.
"""
import json, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'src'))
import cue_names as cn   # canonical labels -- see src/cue_names.py
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, binomtest
sys.path.insert(0, "scripts")
from regrade_regex import heuristic_match
from judge_grades import judge_correct

# --grader judge: accuracy from the Llama-3.1-70B judge (results/judge_llama31_70b/per_row.csv);
# writes brief_combined_sft_control_judge.{pdf,png}. Search counts are unaffected.
JUDGE = "--grader" in sys.argv and sys.argv[sys.argv.index("--grader") + 1] == "judge"

plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10})

BASE = "results/frames_cue_eval_test"
MODELS = [  # (dir, panel label)
    ("gpt-oss_20b", "MXFP4 base"),
    ("gpt-oss-vanilla-q4km", "Q4 base"),
    ("gpt-oss-frames-robust-q4km", "Q4 base+LoRA (SFT)"),
]
PLAIN = "verbose_plain"
# Labels match make_aggregate_cue_tradeoff_figure.py's get_label() (the paper's Figure 1) exactly,
# so the same cue reads identically across every figure in the paper.
# Labels come from src/cue_names.py; keep the canonical order.
_CONDS = ["terse_plain", "verbose_polite", "verbose_natural", "verbose_elaborate",
          "verbose_query", "verbose_direct"]
def _key(c):
    return "terse_plain" if c.endswith("terse_plain") else cn.strip_phrasing(c)
CUES = sorted(((c, cn.CUE_LABEL_SHORT[_key(c)]) for c in _CONDS),
              key=lambda t: cn.CUE_ORDER.index(_key(t[0])))
CONDS = [PLAIN] + [c for c, _ in CUES]
SEARCH_C, ACC_C = "#4daf4a", "#377eb8"


def load(model, cond):
    f = glob.glob(f"{BASE}/{model}/*_{cond}.json")[0]
    recs = json.load(open(f))
    d = {}
    for r in recs:
        eid = str(r["example_id"]); gold = r.get("correct_answer"); resp = r.get("sampler_response") or ""
        if JUDGE:
            c = judge_correct(f, eid)
        else:
            c = bool(heuristic_match(gold, resp)) if gold is not None else None
        d[eid] = {"search": r.get("sampler_search_calls"), "correct": c}
    return d


def stars(p):
    if p is None or np.isnan(p): return ""
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else ""


def mcnemar_p(base_ok, cue_ok):
    """Exact McNemar on paired correctness (discordant pairs)."""
    b = sum(1 for x, y in zip(base_ok, cue_ok) if x and not y)
    c = sum(1 for x, y in zip(base_ok, cue_ok) if y and not x)
    n = b + c
    if n == 0: return 1.0
    return binomtest(min(b, c), n, 0.5).pvalue


def main():
    data = {m: {c: load(m, c) for c in CONDS} for m, _ in MODELS}
    all_ids = set(str(x) for x in json.load(open("data/sft/frames/test_ids.json")))
    usable = set(str(x) for x in json.load(open("data/sft/frames/usable_test_ids.json")))

    # Only the whole-set row is plotted. The two rowsets differ by subsetting, not
    # by arm, and at three columns each extra row halved the panel height while the
    # canonical perturbation names need the horizontal room.
    rowsets = [("Whole set (102)", all_ids)]
    N = len(MODELS)

    # HORIZONTAL bars, and the two metrics on SEPARATE rows.
    #   - The canonical names (NEUTRAL REWRITE, STRUCTURED FORM, ANSWER-ONLY) are
    #     far longer than the old ones; rotated under a 1.5in panel and repeated
    #     across three columns they overlapped into unreadable mush. Horizontal
    #     bars print them once, upright, on a shared y-axis.
    #   - Delta search (%) and delta accuracy (pp) were adjacent bars on ONE axis,
    #     so a -50% bar and a -50pp bar drew at identical height despite being
    #     different quantities. One row each, sharex within the row.
    fig, axes = plt.subplots(2, N, figsize=(cn.FULL_WIDTH, 3.5),
                             constrained_layout=True, sharey=True, sharex="row")

    rlabel, idset = rowsets[0]
    common = set(idset)
    for m, _ in MODELS:
        for c in CONDS:
            common &= set(data[m][c].keys())
    if JUDGE:  # drop ids with an unparsed judge reply in any cell
        common &= {i for i in common
                   if all(data[m][c][i]["correct"] is not None for m, _ in MODELS for c in CONDS)}
    common = sorted(common, key=int)
    y = np.arange(len(CUES))[::-1]

    for cidx, (m, mlabel) in enumerate(MODELS):
        pl_s = [data[m][PLAIN][i]["search"] for i in common]
        pl_ok = [data[m][PLAIN][i]["correct"] for i in common]
        pl_mean = np.mean(pl_s)
        s_vals, s_ps, a_vals, a_ps = [], [], [], []
        for cond, _ in CUES:
            cu_s = [data[m][cond][i]["search"] for i in common]
            cu_ok = [data[m][cond][i]["correct"] for i in common]
            s_vals.append((np.mean(cu_s) - pl_mean) / pl_mean * 100)
            diffs = [a - b for a, b in zip(cu_s, pl_s)]
            s_ps.append(wilcoxon(diffs).pvalue if any(diffs) else 1.0)
            a_vals.append((np.mean(cu_ok) - np.mean(pl_ok)) * 100)
            a_ps.append(mcnemar_p(pl_ok, cu_ok))
        print(f"  [{mlabel}] n={len(common)} plain acc={np.mean(pl_ok):.3f}  "
              f"mean acc over plain+cues={np.mean([np.mean([data[m][c][i]['correct'] for i in common]) for c in CONDS]):.3f}")
        for (cond, lab), sv_, sp_, av_, ap_ in zip(CUES, s_vals, s_ps, a_vals, a_ps):
            print(f"    {lab:22} dSearch={sv_:+7.1f}%{stars(sp_):3}  dAcc={av_:+6.1f}pp{stars(ap_)}")

        for row, vals, ps, colour in [(0, s_vals, s_ps, SEARCH_C), (1, a_vals, a_ps, ACC_C)]:
            ax = axes[row][cidx]
            ax.barh(y, vals, 0.66, color=colour, edgecolor="#333333", linewidth=0.5)
            span = (max(vals) - min(vals)) or 1
            for yi, v, pv in zip(y, vals, ps):
                ax.text(v + (0.04 * span if v >= 0 else -0.04 * span), yi,
                        f"{v:+.0f}{stars(pv)}", va="center",
                        ha="left" if v >= 0 else "right", fontsize=5.8, color="#123")
            ax.axvline(0, color="#333", lw=0.8)
            ax.margins(x=0.34)   # room for the value label outside the longest bar
            ax.set_yticks(y)
            if cidx == 0:
                ax.set_yticklabels([lab for _, lab in CUES], fontsize=6.5)
            ax.tick_params(labelsize=6.5)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(mlabel, fontsize=7.5)
            if cidx == 0:
                ax.set_ylabel("$\\Delta$ " + (cn.SEARCH_PCT_LABEL if row == 0
                                             else "judge accuracy (pp)" if JUDGE
                                             else cn.METRIC_LABEL["regex"]), fontsize=6.5)
    fig.suptitle(f"{rlabel}: $\\Delta$ vs each arm's own plain", fontsize=7, y=1.03,
                 color="#555555")
    out = ("results/frames_cue_eval_test_regrade/brief_combined_sft_control"
           + ("_judge" if JUDGE else "") + ".png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ("pdf", "png"):
        path = out.rsplit(".", 1)[0] + "." + ext
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print("wrote", path)


if __name__ == "__main__":
    main()

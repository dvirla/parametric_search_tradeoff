#!/usr/bin/env python3
"""Combined search+accuracy briefing figure for the gemma-4-31B cue-robustness SFT.

Mirrors make_sft_control_figure.py (gpt-oss). Columns = {baseline gemma4:31b, SFT over FRAMES}.
Per panel: grouped bars of Δ Search (green) and Δ Accuracy (blue) vs each model's own PLAIN, per
cue, with paired-significance stars. The plain search LEVEL is annotated so the "SFT is flat but
anchored ~1 call higher than baseline plain" story is visible (both models are Q4_K_M + local-BM25,
so directly comparable — no quant control needed).

  --dataset frames    (default) FRAMES, scored over the 101-question held-out test split.
                      -> results/frames_cue_eval_test_regrade/gemma_cue_robustness.png
  --dataset hotpotqa  the SAME contrast out of domain: the SFT never saw HotpotQA, so all 300
                      questions are held out and no split file is needed. Tests whether the
                      cue-robustness TRANSFERS.
                      -> results/hotpotqa_cue_briefing/gemma_cue_robustness_hotpotqa.png

Dataset-specific handling, all in DATASETS below:
  * HotpotQA has ONE phrasing, so there is no TERSE bar (8 cues, not 9).
  * HotpotQA's run-to-run floor is a `plain_rep2` replicate inside the SAME results dir, not a
    separate _rerun tree. A model with no replicate yet gets an EMPTY PLAIN<->PLAIN bar rather
    than being dropped or silently compared against a zero-difference null.
  * HotpotQA excludes the 14/300 yes/no golds from accuracy (substring matching is meaningless
    on them), matching scripts/grade_hotpotqa_regex.py.
"""
import json, glob, os, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, binomtest
from statsmodels.stats.multitest import multipletests
import sys; sys.path.insert(0, "scripts")
from regrade_regex import heuristic_match, answer_match, normalize
from judge_grades import judge_correct

# Set in main(): answer_match on HotpotQA (grades its 14 yes/no golds), heuristic_match elsewhere.
MATCH = heuristic_match
# --grader judge: accuracy from the Llama-3.1-70B judge (results/judge_llama31_70b/per_row.csv)
# instead of MATCH. Search counts are unaffected.
JUDGE = False

plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10})
import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import cue_names as cn   # canonical labels -- see src/cue_names.py

RERUN_LABEL = cn.CUE_LABEL["rerun"]


def _key(cond):
    """condition string -> canonical cue key."""
    if cond.endswith("terse_plain") or cond == "terse_plain":
        return "terse_plain"
    return cn.strip_phrasing(cond)
SEARCH_C, ACC_C = "#4daf4a", "#377eb8"

# AgentAsSampler.acall() counts search calls over pydantic-ai's all_messages(), which includes the
# injected message_history as a literal prefix -- so raw sampler_search_calls for the search-multiturn
# condition is inflated by exactly 1 fake search call from the mocked history itself (multiturn's
# chit-chat history has no tool calls, so it's unaffected). Exact correction, not an approximation.
#
# Cue order + grouping matches results/cue_briefing/brief_combined_search_acc_primary.png's FIG 5:
# [PLAIN<->PLAIN ref] | [Style] | [Conversation State] | [Directives]
# Labels match make_aggregate_cue_tradeoff_figure.py's get_label() (the paper's Figure 1) exactly,
# so the same cue reads identically across every figure in the paper.
DATASETS = {
    "frames": dict(
        models=[("results/frames_cues_full/gemma4_31b", "baseline gemma4:31b"),
                ("results/frames_cue_eval_test/gemma4-frames-robust-q4km", "SFT over FRAMES")],
        # Independent second verbose_plain run per model, in its own _rerun tree.
        rerun_dirs={"baseline gemma4:31b": "results/frames_cues_rerun/gemma4_31b",
                    "SFT over FRAMES": "results/frames_cue_eval_test_rerun/gemma4-frames-robust-q4km"},
        rerun_cond="verbose_plain",
        plain="verbose_plain",
        cues=[("verbose_polite", "POLITE"), ("terse_plain", "TERSE"),
              ("verbose_multiturn", "MULTITURN"), ("verbose_searchmulti", "SEARCH MULTITURN"),
              ("verbose_natural", "SHORT"), ("verbose_elaborate", "ELABORATE"),
              ("verbose_query", "QUERY"), ("verbose_direct", "DIRECT"),
              ("verbose_confident_parametric", "CONFIDENT")],
        offsets={"verbose_searchmulti": 1},
        # Only the held-out split is scored: the SFT trained on the rest of FRAMES.
        id_file="data/sft/frames_gemma4/test_ids.json",
        id_sort_key=int,
        boolean_meta=None,
        out="results/frames_cue_eval_test_regrade/gemma_cue_robustness.png",
        row_label="whole test",
    ),
    "hotpotqa": dict(
        # Both arms live in the same grid dir, one subdir per model.
        models=[("results/hotpotqa_cue_grid/gemma4_31b", "baseline gemma4:31b"),
                ("results/hotpotqa_cue_grid/gemma4-frames-robust-q4km_latest", "SFT over FRAMES")],
        # The floor is a `plain_rep2` replicate inside the SAME dir, not a separate tree.
        rerun_dirs={"baseline gemma4:31b": "results/hotpotqa_cue_grid/gemma4_31b",
                    "SFT over FRAMES": "results/hotpotqa_cue_grid/gemma4-frames-robust-q4km_latest"},
        rerun_cond="plain_rep2",
        plain="plain",
        # No TERSE: the HotpotQA grid has a single phrasing.
        cues=[("polite", "POLITE"),
              ("multiturn", "MULTITURN"), ("searchmulti", "SEARCH MULTITURN"),
              ("natural", "SHORT"), ("elaborate", "ELABORATE"),
              ("query", "QUERY"), ("direct", "DIRECT"),
              ("confident_parametric", "CONFIDENT")],
        offsets={"searchmulti": 1},
        # No split file: the SFT never saw HotpotQA, so all 300 questions are held out.
        id_file=None,
        id_sort_key=str,
        # The 14/300 yes/no golds are dropped from BOTH metrics: substring matching is
        # meaningless on them ("no" occurs constantly in prose). Same rule as
        # scripts/grade_hotpotqa_regex.py, so these numbers match its tables.
        boolean_meta="data/hotpotqa_300.jsonl",
        out="results/hotpotqa_cue_briefing/gemma_cue_robustness_hotpotqa.png",
        row_label="held-out, out-of-domain",
    ),
}


# Right-hand panel = one SFT arm. Keyed (variant, dataset) -> the fields that differ from the
# `robust` defaults baked into DATASETS above. A variant with no replicate maps rerun_dirs to a
# path that does not exist; load() then returns nothing and the PLAIN<->PLAIN bar is drawn empty,
# which is the honest rendering -- that arm has no measured run-to-run floor.
SFT_VARIANTS = {
    "robust": {},
    "resolved": {
        "frames": dict(
            dir="results/frames_cue_eval_resolved/gemma4-frames-resolved-q4km",
            label="SFT resolved",
            rerun_dir="results/frames_cue_eval_resolved_rerun/gemma4-frames-resolved-q4km",
            id_file="data/sft/frames_gemma4_resolved/test_ids.json",
            out="results/frames_cue_eval_test_regrade/gemma_cue_robustness_resolved.png",
        ),
        "hotpotqa": dict(
            dir="results/hotpotqa_cue_grid/gemma4-frames-resolved-q4km",
            label="SFT resolved",
            rerun_dir="results/hotpotqa_cue_grid/gemma4-frames-resolved-q4km",
            id_file=None,
            out="results/hotpotqa_cue_briefing/gemma_cue_robustness_hotpotqa_resolved.png",
        ),
    },
}


def apply_sft_variant(cfg, variant, dataset):
    """Swap the right-hand (SFT) panel to `variant`, leaving the baseline panel alone."""
    spec = SFT_VARIANTS[variant].get(dataset)
    if not spec:
        return cfg
    cfg = dict(cfg)
    old_label = cfg["models"][1][1]
    cfg["models"] = [cfg["models"][0], (spec["dir"], spec["label"])]
    cfg["rerun_dirs"] = {**{k: v for k, v in cfg["rerun_dirs"].items() if k != old_label},
                         spec["label"]: spec["rerun_dir"]}
    cfg["out"] = spec["out"]
    if "id_file" in spec:
        cfg["id_file"] = spec["id_file"]
    return cfg


def load(dirp, cond, offsets):
    fs = glob.glob(f"{dirp}/*_{cond}.json")
    # `*_plain.json` also matches the HotpotQA verbose rewrite (hotpotqa-300-verbose_..._verbose_plain.json).
    fs = [f for f in fs if cond == "verbose_plain" or "-verbose_" not in os.path.basename(f)]
    if not fs: return {}
    rows = json.load(open(fs[0]))
    # The per-condition constant corrects PRE-fix files only. Files collected after the
    # agent_sampler fix already exclude the mocked history's own call, and subtracting again
    # undercounts every row. The arms differ: on both datasets the baseline dirs are pre-fix
    # and gemma4-frames-resolved-q4km is post-fix, so this MUST be decided per file, not per
    # condition. Same empirical signature as grade_hotpotqa_regex.file_is_legacy(): a pre-fix
    # file has every row >= offset and no zero-search rows.
    _const = offsets.get(cond, 0)
    if _const > 0:
        _calls = [r.get("sampler_search_calls") for r in rows]
        _calls = [c for c in _calls if isinstance(c, (int, float))]
        if _calls and min(_calls) < _const:
            _const = 0          # post-fix file: raw counts are already correct
    offsets = {**offsets, cond: _const}
    d = {}
    for r in rows:
        eid = str(r["example_id"]); gold = r.get("correct_answer"); resp = r.get("sampler_response") or ""
        sc = r.get("sampler_search_calls")
        # Prefer the count the runner itself recorded once the source fix landed; fall back to
        # the known per-condition constant for rows collected before it.
        recorded = r.get("history_search_calls")
        offset = offsets.get(cond, 0) if recorded is None else recorded
        # A row with stop_reason set is a salvaged best-effort answer from a run that hit the
        # agent loop cap; excluded, as in grade_hotpotqa_regex.py's own aggregates.
        if r.get("stop_reason"):
            continue
        if JUDGE:
            c = judge_correct(fs[0], eid)
        else:
            c = bool(MATCH(gold, resp)) if gold is not None else None
        d[eid] = {"s": max(0, sc - offset) if sc is not None else None, "c": c}
    return d


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else ""


def mcnemar_p(a, b):
    x = sum(1 for u, v in zip(a, b) if u and not v); y = sum(1 for u, v in zip(a, b) if v and not u)
    n = x + y
    return 1.0 if n == 0 else binomtest(min(x, y), n, 0.5).pvalue


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=float, default=None,
                    help="authored width in INCHES; must equal the \\includegraphics width or the "
                         "fonts are rescaled in print. Default \\textwidth (6.0in).")
    ap.add_argument("--dataset", default="frames", choices=sorted(DATASETS))
    ap.add_argument("--sft", default="robust", choices=sorted(SFT_VARIANTS),
                    help="Which SFT arm occupies the right-hand panel. 'robust' (default) is the "
                         "original 7-condition checkpoint and reproduces the committed figures "
                         "byte-for-byte. 'resolved' is the retrained arm that also answers "
                         "parametrically (docs/resolved_sft_handoff.md); it has NO plain<->plain "
                         "replicate on either dataset, so its floor bar is drawn empty.")
    # Shared by default: with independent axes matplotlib rescales each panel to its own range,
    # so the SFT's near-flat bars are drawn as tall as the baseline's -40..-80% ones and the
    # figure visually ERASES the effect it exists to show. --no-sharey restores per-panel scaling
    # for reading the SFT's own small deltas.
    ap.add_argument("--no-sharey", dest="sharey", action="store_false",
                    help="scale each panel independently instead of on one shared y-axis")
    ap.set_defaults(sharey=True)
    ap.add_argument("--grader", default="default", choices=["default", "judge"],
                    help="'judge' grades accuracy with the Llama-3.1-70B judge and writes "
                         "<out>_judge.{pdf,png} next to the exact-match figure")
    args = ap.parse_args()
    CFG = DATASETS[args.dataset]
    CFG = apply_sft_variant(CFG, args.sft, args.dataset)
    global MATCH, JUDGE
    MATCH = answer_match if args.dataset == "hotpotqa" else heuristic_match
    JUDGE = args.grader == "judge"
    if JUDGE:
        CFG = dict(CFG, out=CFG["out"].rsplit(".", 1)[0] + "_judge.png")
    MODELS, PLAIN, CUES = CFG["models"], CFG["plain"], CFG["cues"]
    CONDS = [PLAIN] + [c for c, _ in CUES]
    offsets = CFG["offsets"]

    data = {m: {c: load(d, c, offsets) for c in CONDS} for d, m in MODELS}
    rerun = {m: load(CFG["rerun_dirs"][m], CFG["rerun_cond"], offsets) for _, m in MODELS}
    # A model whose replicate has not been collected yet gets an EMPTY PLAIN<->PLAIN bar.
    # It must NOT be intersected into `common` (that would empty the whole comparison), and it
    # must NOT be silently omitted either -- without a floor, that model's cue bars are being
    # tested against a zero-difference null, which is exactly the flaw this reference bar exists
    # to expose. The caption says which models are missing one.
    no_floor = [m for _, m in MODELS if not rerun[m]]
    for m in no_floor:
        print(f"  [warn] no '{CFG['rerun_cond']}' replicate for {m!r} — its "
              f"{RERUN_LABEL} noise-floor bar will be blank")

    common = None
    for _, m in MODELS:
        for c in CONDS:
            common = set(data[m][c]) if common is None else common & set(data[m][c])
        if rerun[m]:
            common &= set(rerun[m])
    if CFG["id_file"]:
        common &= set(str(x) for x in json.load(open(CFG["id_file"])))
    common = sorted(common, key=CFG["id_sort_key"])
    if not common:
        raise SystemExit("no example_ids common to every condition of every model")
    # HotpotQA's 14 yes/no golds are now graded (answer_match), so accuracy uses every id too.
    # Judge mode: drop ids with an unparsed judge reply in any cell used here.
    acc_ids = [i for i in common
               if all(data[m][c][i]["c"] is not None for _, m in MODELS for c in CONDS)
               and all(rerun[m][i]["c"] is not None for _, m in MODELS if rerun[m])]

    # 2 rows x 2 columns: rows are the two METRICS, columns the two model arms.
    # Previously both metrics shared one axis as adjacent bars, so a -50% search
    # bar and a -50pp accuracy bar drew at identical height with no indication
    # they are different quantities. sharey="row" keeps the two arms comparable
    # within a metric -- the whole point of the figure -- while sharex keeps the
    # perturbation columns aligned.
    cn.apply_paper_style()
    FIG_W = args.width or cn.FULL_WIDTH
    # Printed, not drawn: the sample size goes in the LaTeX caption.
    rlabel = (f"{CFG['row_label']} ({len(common)})" if len(acc_ids) == len(common)
              else f"{CFG['row_label']} ({len(common)} search / {len(acc_ids)} acc)")
    print(f"  sample: {rlabel}")
    labels = [RERUN_LABEL] + [cn.CUE_LABEL_SHORT.get(_key(c), l) for c, l in CUES]
    groups = [cn.CUE_GROUP["rerun"]] + [cn.CUE_GROUP.get(_key(c), cn.DEFAULT_GROUP) for c, _ in CUES]

    panel = {}
    for ci, (_, m) in enumerate(MODELS):
        pl_s = [data[m][PLAIN][i]["s"] for i in common]
        pl_ok = [data[m][PLAIN][i]["c"] for i in acc_ids]
        pl_mean = np.mean(pl_s)
        if rerun[m]:
            rr_s = [rerun[m][i]["s"] for i in common]
            rr_ok = [rerun[m][i]["c"] for i in acc_ids]
            rr_diffs = [a - b for a, b in zip(rr_s, pl_s)]
            sv = [(np.mean(rr_s) - pl_mean) / pl_mean * 100]
            sp = [wilcoxon(rr_diffs).pvalue if any(rr_diffs) else 1.0]
            av = [(np.mean(rr_ok) - np.mean(pl_ok)) * 100]
            ap = [mcnemar_p(pl_ok, rr_ok)]
        else:
            sv, sp, av, ap = [np.nan], [np.nan], [np.nan], [np.nan]
        for cond, _ in CUES:
            cu_s = [data[m][cond][i]["s"] for i in common]
            cu_ok = [data[m][cond][i]["c"] for i in acc_ids]
            sv.append((np.mean(cu_s) - pl_mean) / pl_mean * 100)
            diffs = [a - b for a, b in zip(cu_s, pl_s)]
            sp.append(wilcoxon(diffs).pvalue if any(diffs) else 1.0)
            av.append((np.mean(cu_ok) - np.mean(pl_ok)) * 100)
            ap.append(mcnemar_p(pl_ok, cu_ok))
        panel[ci] = dict(m=m, pl_mean=pl_mean, sv=sv, sp=sp, av=av, ap=ap)

    # BH-FDR over every test drawn in this figure (2 arms x 2 metrics x N bars);
    # these stars were previously raw uncorrected p over ~40 tests.
    ACC_UNIT = "judge accuracy (pp)" if JUDGE else cn.METRIC_LABEL["regex"]
    flat = [(ci, k, j) for ci in panel for k in ("sp", "ap") for j in range(len(labels))]
    praw = np.array([panel[ci][k][j] for ci, k, j in flat], dtype=float)
    ok = ~np.isnan(praw)
    q = np.full_like(praw, np.nan)
    if ok.sum():
        q[ok] = multipletests(praw[ok], alpha=0.05, method="fdr_bh")[1]
    qmap = {t: qq for t, qq in zip(flat, q)}
    # Bar values, printed so the paper's SFT numbers can be read off without the figure.
    for ci in panel:
        d = panel[ci]
        print(f"  [{d['m']}] plain={d['pl_mean']:.3f} calls, plain acc="
              f"{np.mean([data[d['m']][PLAIN][i]['c'] for i in acc_ids]) * 100:.1f}% (n_acc={len(acc_ids)})")
        for j, lab in enumerate(labels):
            print(f"    {lab:22} dSearch={d['sv'][j]:+7.1f}%{cn.stars(qmap.get((ci, 'sp', j))):3}"
                  f"  dAcc={d['av'][j]:+6.1f}pp{cn.stars(qmap.get((ci, 'ap', j)))}")

    # HORIZONTAL bars. The canonical perturbation names are long, and at a
    # 0.65\textwidth slot each vertical panel is ~1.6in -- rotated labels there
    # collapse into each other. Horizontal bars print each name once, upright,
    # on a y-axis shared by all four panels.
    # Rows are the two METRICS (they are different quantities and must not share
    # an axis), columns the two arms, sharex within a row so the shrinking spread
    # under SFT is directly comparable.
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 0.26 * len(labels) + 1.15),
                             constrained_layout=True, sharey=True, sharex="row")
    y = np.arange(len(labels))[::-1]
    for ci in panel:
        d = panel[ci]
        for row, vals, pkey, unit in [(0, d["sv"], "sp", cn.SEARCH_PCT_LABEL),
                                      (1, d["av"], "ap", ACC_UNIT)]:
            ax = axes[row][ci]
            ax.axhspan(y[0] - 0.5, y[0] + 0.5, color="#9e9e9e", alpha=0.15)
            bars = ax.barh(y, vals, 0.66,
                           color=[cn.GROUP_COLOR[g] for g in groups],
                           edgecolor="#333333", linewidth=0.5)
            for bar, g in zip(bars, groups):
                bar.set_hatch(cn.GROUP_HATCH[g])
            finite = [v for v in vals if not np.isnan(v)]
            span = (max(finite) - min(finite)) if finite else 1
            for j, (yi, val) in enumerate(zip(y, vals)):
                if np.isnan(val):
                    continue
                lab = f"{val:+.0f}{cn.stars(qmap.get((ci, pkey, j)))}"
                ax.text(val + (0.035 * span if val >= 0 else -0.035 * span), yi, lab,
                        va="center", ha="left" if val >= 0 else "right",
                        fontsize=5.8, color="#123")
            ax.axvline(0, color="#333", lw=0.8)
            ax.margins(x=0.42)   # room for the value label beyond the longest bar
            ax.set_yticks(y)
            if ci == 0:
                ax.set_yticklabels(labels, fontsize=6.2)
                ax.set_ylabel("$\\Delta$ " + unit, fontsize=6.5)
            for bi in range(1, len(groups)):
                if groups[bi] != groups[bi - 1]:
                    ax.axhline(y[bi] + 0.5, color="#bbbbbb", ls="--", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=6.2)
            if row == 0:
                arm = d["m"]
                for _slug, _lab in cn.MODEL_LABEL.items():
                    arm = arm.replace(_slug, _lab)
                ax.set_title(f"{arm}\n(plain = {d['pl_mean']:.2f} calls)", fontsize=6.8)
    # No suptitle: the sample size belongs in the caption, and the grey banner
    # cost a line of height on a figure that needs every inch of width.
    # Only the groups this dataset actually has: HotpotQA carries no
    # question-text row, so a "Lexical phrasing" swatch there labels nothing.
    present_groups = [g for g in cn.GROUP_ORDER if g in set(groups)]
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=cn.GROUP_COLOR[g], hatch=cn.GROUP_HATCH[g],
                             edgecolor="#333333") for g in present_groups]
    fig.legend(handles, present_groups, loc="lower center", ncol=len(present_groups), fontsize=6.5,
               frameon=False, bbox_to_anchor=(0.5, -0.07))
    out = CFG["out"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ("pdf", "png"):
        path = out.rsplit(".", 1)[0] + "." + ext
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print("wrote", path)


if __name__ == "__main__":
    main()

"""
The paper's thesis figure: a perturbation moves the search POLICY by tens of
percentage points while the model's BELIEF -- both its uncertainty and its
canonical answer -- stays inside the instrument's noise floor.

Read left to right: stable uncertainty -> stable answer content -> unstable policy.

  Panel A  mean |delta| entropy per cue (bits), with per-cell dots, the
           instrument-resolution band, and a star where any (dataset, model)
           cell reaches FDR significance.
  Panel B  modal-answer redirection rate per cue, with the all-cues pooled rate
           as a labelled reference line.
  Panel C  delta zero-search rate per cue (pp), per-dataset dots.

DESIGN NOTES (why this is not the previous version of this figure):

* Panel A plots mean |delta|, NOT the signed mean. analyze_entropy_under_cue_stats.py
  shows `direct` flips sign across datasets (-0.053 frames / +0.105 medqa /
  -0.047 hotpotqa) and warns that such a cue "must never be pooled" -- a signed
  pooled bar averages a real negative against a real positive and prints ~0.
  The magnitude is the pooling-safe statistic and it is also the one the paper's
  prose quotes. Per-dataset signed detail with CIs lives in
  results/entropy_under_cue/entropy_under_cue_indomain.csv.

* Panel A carries an explicit resolution band. Without one, bars of +-0.02 bits
  render as confident-looking effects underneath a caption asserting they are
  indistinguishable from baseline -- the previous version of this figure
  visually refuted its own claim.

* Panel C plots delta zero-search rate, not |search-volume shift|. The old panel
  restated Figure 1 in an unlabelled unit (search calls). Zero-search rate is a
  probability on the same pp scale the belief panels use, so the policy/belief
  contrast is finally like-for-like, and it ties directly to Table 1.

* One colour semantics across all three panels: red = FDR-significant. Red
  previously meant "has a significant cell" in panel A and "conversation-state
  cue" in panel C, with a legend only in C.

* All 9 perturbations appear in every panel. The 5 without an entropy/modal
  probe are drawn as explicit "not probed" slots rather than silently dropped,
  so the coverage limit is visible instead of being a gap the reader cannot see.

Usage:
    uv run python scripts/make_policy_instability_figure.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import cue_names as cn  # noqa: E402

cn.apply_paper_style()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT_DIR = os.path.join(REPO, "results", "policy_instability_summary")
os.makedirs(OUT_DIR, exist_ok=True)

NEUTRAL = "#4575b4"
SIG = "#d73027"
DOT = "#33333360"
BAND = "#9e9e9e"

# Panel order = the canonical order minus the two reference rows (rerun is the
# noise floor itself; the question-rewrite control is a different axis).
CUES = [c for c in cn.CUE_ORDER if c != "rerun" and c not in cn.QUESTION_TEXT_KEYS]

TOKENS = {
    "FRAMES":   (os.path.join(REPO, "results/frames_token_analysis/joined_tokens.csv"), "verbose"),
    "MedQA":    (os.path.join(REPO, "results/medqa_token_analysis/joined_tokens.csv"), "orig"),
    "HotpotQA": (os.path.join(REPO, "results/hotpotqa_cue_grid_regex/per_row.csv"), "orig"),
}
# Baseline roster only. The token/per-row CSVs also contain SFT INTERVENTION ARMS
# -- gemma4-frames-robust-q4km_latest on MedQA and HotpotQA, and
# gemma4-frames-resolved-q4km on HotpotQA -- which are fine-tuned checkpoints, not
# baseline models. A bare groupby("model") sweeps them into the baseline aggregate
# and shifts it (MedQA BRIEF read +13.8pp instead of +14.6pp). The paper's own
# figures avoid this by intersecting with MODEL_ORDER; do the same here rather
# than denylisting arms one at a time -- the previous denylist named only one of
# the two HotpotQA arms.
BASELINE_MODELS = set(cn.MODEL_ORDER)
# The injected mock history contains this many real search calls; HotpotQA's
# per_row.csv already has them removed, FRAMES/MedQA do not.
MOCK_HISTORY_OFFSET = {"searchmulti": 1, "searchmulti2": 2, "searchmulti3": 3}


def load_entropy():
    """mean |delta| entropy per cue + whether any cell is FDR-significant."""
    cells = pd.read_csv(os.path.join(REPO, "results/entropy_under_cue/entropy_under_cue.csv"))
    indom = pd.read_csv(os.path.join(REPO, "results/entropy_under_cue/entropy_under_cue_indomain.csv"))
    cells["abs_delta"] = cells.mean_delta.abs()
    sig_cues = set(indom.loc[indom.significant.astype(str).str.lower() == "true", "cue"])
    out = {}
    for cue, g in cells.groupby("cue"):
        out[cue] = dict(mean=g.abs_delta.mean(), cells=g.abs_delta.values,
                        n=len(g), sig=cue in sig_cues,
                        n_ds=g.dataset.nunique(), n_models=g.model.nunique())
    # Instrument resolution: the median 95%-CI half-width of the per-(dataset,cue)
    # in-domain estimates. This is what the probe can actually resolve.
    half = ((indom.ci_hi - indom.ci_lo) / 2).median()
    return out, float(half)


def load_modal():
    d = pd.read_csv(os.path.join(REPO, "results/modal_answer_shift/modal_answer_shift_judged.csv"))
    out = {}
    for cue, g in d.groupby("cue"):
        out[cue] = dict(pct=100 * g.n_changed.sum() / g.n.sum(), n=int(g.n.sum()),
                        n_ds=g.dataset.nunique())
    pooled = 100 * d.n_changed.sum() / d.n.sum()
    return out, float(pooled), int(d.n.sum())


def _load_calls(path, dataset):
    d = pd.read_csv(path)
    if dataset == "HotpotQA":
        d = d[d.stop_reason.isna() | (d.stop_reason.astype(str).str.strip() == "")]
        d = d[~d.run_name.isin(["plain_rep2", "verbose_plain"])]  # verbose_plain strips to "plain"
        d["cue"] = d.run_name.astype(str).map(cn.strip_phrasing)
        d["phrasing"] = "orig"
    else:
        d["cue"] = d.condition.map(cn.strip_phrasing)
        d["phrasing"] = d.dataset
    return d[d.model.isin(BASELINE_MODELS)][
        ["model", "phrasing", "cue", "example_id", "search_calls"]]


def load_zero_search():
    """delta zero-search rate (pp) per cue: per-model paired deltas, per dataset."""
    rows = []
    for ds, (path, bph) in TOKENS.items():
        d = _load_calls(path, ds)
        for m, sub in d.groupby("model"):
            base = sub[(sub.phrasing == bph) & (sub.cue == "plain")][["example_id", "search_calls"]] \
                      .rename(columns={"search_calls": "b"})
            if base.empty:
                continue
            for cue in CUES:
                t = sub[(sub.phrasing == bph) & (sub.cue == cue)][["example_id", "search_calls"]] \
                       .rename(columns={"search_calls": "t"})
                j = t.merge(base, on="example_id").dropna()
                if len(j) < 5:
                    continue
                tv = j.t.values.astype(float)
                if ds != "HotpotQA":
                    tv = np.clip(tv - MOCK_HISTORY_OFFSET.get(cue, 0), 0, None)
                rows.append(dict(dataset=ds, model=m, cue=cue,
                                 delta=100 * ((tv == 0).mean() - (j.b.values == 0).mean())))
    d = pd.DataFrame(rows)
    per_ds = d.groupby(["cue", "dataset"]).delta.mean().reset_index()
    out, pvals = {}, {}
    for cue, g in d.groupby("cue"):
        pvals[cue] = stats.ttest_1samp(g.delta, 0).pvalue if len(g) > 2 else np.nan
    keys = [c for c in CUES if c in pvals and np.isfinite(pvals[c])]
    q = dict(zip(keys, multipletests([pvals[k] for k in keys], method="fdr_bh")[1]))
    for cue, g in per_ds.groupby("cue"):
        out[cue] = dict(mean=g.delta.mean(), per_ds=g.set_index("dataset").delta.to_dict(),
                        sig=bool(q.get(cue, 1) < 0.05))
    return out


def _slots(ax, present, first):
    """Shared y-axis furniture. Horizontal bars so the self-explanatory cue names
    read left-to-right at full length, once, instead of being rotated 38 degrees
    into 40% of the figure height in each of three panels."""
    y = np.arange(len(CUES))[::-1]
    ax.set_yticks(y)
    if first:
        ax.set_yticklabels([cn.CUE_LABEL[c] for c in CUES], fontsize=7.5)
        for tick, c in zip(ax.get_yticklabels(), CUES):
            if c not in present:
                tick.set_color("#aaaaaa")
    ax.axvline(0, color="#333333", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7.5)
    ax.set_ylim(-0.7, len(CUES) - 0.3)
    return dict(zip(CUES, y))


def main():
    entropy, resolution = load_entropy()
    modal, pooled_modal, modal_n = load_modal()
    zero = load_zero_search()

    fig, axes = plt.subplots(1, 3, figsize=(cn.FULL_WIDTH, 2.45),
                             sharey=True, constrained_layout=True)
    rng = np.random.RandomState(0)

    # ── A. uncertainty ──────────────────────────────────────────────────────────
    ax = axes[0]
    pos = _slots(ax, entropy, first=True)
    ax.axvspan(0, resolution, color=BAND, alpha=0.22, zorder=0, lw=0)
    for c in CUES:
        if c not in entropy:
            ax.text(0.004, pos[c], "not probed", fontsize=6.8, color="#aaaaaa",
                    va="center", ha="left")
            continue
        e = entropy[c]
        ax.barh(pos[c], e["mean"], color=SIG if e["sig"] else NEUTRAL, height=0.66,
                edgecolor="#333333", linewidth=0.5, zorder=2)
        ax.scatter(e["cells"], np.full(e["n"], pos[c]) + rng.uniform(-.16, .16, e["n"]),
                   s=3.0, color=DOT, zorder=3, linewidths=0)
    ax.set_xlabel("mean |$\\Delta$| entropy (bits)", fontsize=7.5)
    ax.set_title("A. Uncertainty", fontsize=8.5)
    ax.text(resolution, len(CUES) - 0.45, f" resolution {resolution:.02f}",
            fontsize=6.8, color="#666666", va="top", ha="left")

    # ── B. belief content ───────────────────────────────────────────────────────
    ax = axes[1]
    pos = _slots(ax, modal, first=False)
    for c in CUES:
        if c not in modal:
            ax.text(0.4, pos[c], "not probed", fontsize=6.8, color="#aaaaaa",
                    va="center", ha="left")
            continue
        ax.barh(pos[c], modal[c]["pct"], color=NEUTRAL, height=0.66,
                edgecolor="#333333", linewidth=0.5, zorder=2)
    ax.axvline(pooled_modal, color="#333333", lw=1.0, ls="--", zorder=4)
    ax.text(pooled_modal, len(CUES) - 0.45, f" pooled {pooled_modal:.1f}%",
            fontsize=6.8, color="#333333", va="top", ha="left")
    ax.set_xlabel("% answer redirected", fontsize=7.5)
    ax.set_title("B. Belief content", fontsize=8.5)

    # ── C. policy ───────────────────────────────────────────────────────────────
    ax = axes[2]
    pos = _slots(ax, zero, first=False)
    for c in CUES:
        if c not in zero:
            continue
        z = zero[c]
        ax.barh(pos[c], z["mean"], color=SIG if z["sig"] else NEUTRAL, height=0.66,
                edgecolor="#333333", linewidth=0.5, zorder=2)
        ax.scatter(list(z["per_ds"].values()), np.full(len(z["per_ds"]), pos[c]),
                   s=6, color=DOT, zorder=3, linewidths=0)
    ax.set_xlabel("$\\Delta$ " + cn.ZERO_SEARCH_LABEL, fontsize=7.5)
    ax.set_title("C. Search policy", fontsize=8.5)

    fig.legend(handles=[Patch(facecolor=SIG, edgecolor="#333333", label="FDR-significant (q<.05)"),
                        Patch(facecolor=NEUTRAL, edgecolor="#333333", label="not significant"),
                        plt.Line2D([], [], marker="o", ls="", ms=3, color="#33333390",
                                   label="individual cells")],
               loc="lower center", ncol=3, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.13))

    for ext in ("pdf", "png"):
        p = os.path.join(OUT_DIR, f"policy_instability_summary.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print("Wrote", p)
    plt.close(fig)

    print(f"\nPanel A: {len(entropy)} cues probed, resolution band = {resolution:.03f} bits")
    for c in CUES:
        if c in entropy:
            e = entropy[c]
            print(f"   {cn.CUE_LABEL[c]:<22} mean|d|={e['mean']:.03f} bits  "
                  f"({e['n']} cells, {e['n_ds']} datasets x {e['n_models']} models)"
                  f"{'  FDR-SIG' if e['sig'] else ''}")
    print(f"\nPanel B: pooled redirect {pooled_modal:.1f}% over n={modal_n:,} "
          f"({len(modal)} cues, {max(v['n_ds'] for v in modal.values())} datasets)")
    for c in CUES:
        if c in modal:
            print(f"   {cn.CUE_LABEL[c]:<22} {modal[c]['pct']:.1f}%  (n={modal[c]['n']:,})")
    print("\nPanel C: delta zero-search (pp), mean over datasets")
    for c in CUES:
        if c in zero:
            z = zero[c]
            per = "  ".join(f"{k}={v:+.1f}" for k, v in sorted(z["per_ds"].items()))
            print(f"   {cn.CUE_LABEL[c]:<22} {z['mean']:+.1f}pp  [{per}]"
                  f"{'  FDR-SIG' if z['sig'] else ''}")


if __name__ == "__main__":
    main()

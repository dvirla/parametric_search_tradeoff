"""
The paper's thesis as one table: a perturbation moves the search POLICY by tens of
percentage points while the model's BELIEF -- its uncertainty and its canonical
answer -- stays inside the instrument's noise floor.

Covers only the four perturbations that carry a parametric probe. The earlier
three-panel figure had to draw the other five as empty "not probed" slots, which
spent most of its area saying nothing; restricted to the probed set there is no
distribution left to show, only eight numbers, and a table states them better.

Columns:
  mean |delta| entropy   pooled over 18 cells per perturbation (3 datasets x 6
                         models). The MAGNITUDE, not the signed mean:
                         analyze_entropy_under_cue_stats.py shows ANSWER-ONLY
                         reverses sign across datasets (-0.053 / +0.105 / -0.047)
                         and warns such a cue "must never be pooled" signed.
                         Compare against the instrument resolution printed in the
                         note -- the median 95% CI half-width of the per-(dataset,
                         perturbation) in-domain estimates.
  answer redirected      share of examples whose modal answer moves to a
                         non-equivalent response, pooled over all three datasets.
  delta zero-search      per dataset, percentage points, against each model's own
                         plain baseline. Same quantity and same roster as
                         Table~\\ref{tab:zero_search}, so the two must agree
                         cue-for-cue.

Baseline roster only: the token CSVs also carry SFT intervention arms
(gemma4-frames-robust-q4km_latest on MedQA and HotpotQA, gemma4-frames-resolved-q4km
on HotpotQA). A bare groupby("model") sweeps them into the baseline aggregate.

Usage:
    uv run python scripts/report_policy_vs_belief_table.py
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

OUT_DIR = os.path.join(REPO, "results", "policy_instability_summary")
os.makedirs(OUT_DIR, exist_ok=True)

BASELINE_MODELS = set(cn.MODEL_ORDER)
TOKENS = {
    "FRAMES":   (os.path.join(REPO, "results/frames_token_analysis/joined_tokens.csv"), "verbose"),
    "MedQA":    (os.path.join(REPO, "results/medqa_token_analysis/joined_tokens.csv"), "orig"),
    "HotpotQA": (os.path.join(REPO, "results/hotpotqa_cue_grid_regex/per_row.csv"), "orig"),
}
DATASETS = ["FRAMES", "MedQA", "HotpotQA"]
MOCK_HISTORY_OFFSET = {"searchmulti": 1, "searchmulti2": 2, "searchmulti3": 3}
# The eight framings in Table 1 (rerun and the question rewrite are its two reference rows).
ALL_CUES = [c for c in cn.CUE_ORDER if c != "rerun" and c not in cn.QUESTION_TEXT_KEYS]
# Table 1's BH-FDR family, within each dataset, is all ten of its rows: the eight
# framings plus the rerun noise floor and the question rewrite. These two keys
# enter the family only; they are never printed as perturbation rows here.
REF_KEYS = ("rerun", "rewrite")
RERUN_DIRS = {"FRAMES": ("frames", "results/frames_cues_rerun"),
              "MedQA": ("medqa", "results/medqa_grid_rerun")}
RERUN_MIN_N = 100  # same floor make_aggregate_cue_tradeoff_figure.py applies


def load_calls(path, dataset):
    d = pd.read_csv(path)
    if dataset == "HotpotQA":
        d = d[d.stop_reason.isna() | (d.stop_reason.astype(str).str.strip() == "")]
        run = d.run_name.astype(str)
        d["cue"] = run.map(cn.strip_phrasing)
        d["phrasing"] = "orig"
        # verbose_plain strips to "plain": file it as the rewrite phrasing so it never
        # masquerades as the baseline. plain_rep2 is HotpotQA's in-grid rerun.
        d.loc[run == "verbose_plain", "phrasing"] = "rewrite"
        d.loc[run == "plain_rep2", ["phrasing", "cue"]] = ["rerun", "plain"]
    else:
        d["cue"] = d.condition.map(cn.strip_phrasing)
        d["phrasing"] = d.dataset
    return d[d.model.isin(BASELINE_MODELS)][
        ["model", "phrasing", "cue", "example_id", "search_calls"]]


def load_rerun(ds):
    """FRAMES/MedQA rerun search calls from their separate _rerun trees, loaded the
    same way make_aggregate_cue_tradeoff_figure.py loads them for Table 1."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("regrade_regex", os.path.join(REPO, "scripts/regrade_regex.py"))
    rg = importlib.util.module_from_spec(spec); spec.loader.exec_module(rg)
    name, rel = RERUN_DIRS[ds]
    rows = [dict(model=slug, example_id=rg.grade_row(r)["example_id"],
                 search_calls=r.get("sampler_search_calls", 0))
            for path, slug, _ in rg.find_grid_files(os.path.join(REPO, rel), name)
            for r in rg.load_rows(path)]
    return pd.DataFrame(rows, columns=["model", "example_id", "search_calls"])


def zero_search():
    """Delta zero-search rate (pp) per (dataset, cue), with BH-FDR within dataset
    over Table 1's ten rows (eight framings + rerun + rewrite)."""
    rows = []
    for ds in DATASETS:
        path, bph = TOKENS[ds]
        d = load_calls(path, ds)
        if ds in RERUN_DIRS:
            rerun = load_rerun(ds)
        else:  # HotpotQA's plain_rep2 rerun lives in the same grid
            rerun = d[d.phrasing == "rerun"]
        # The rewrite is terse on FRAMES/MedQA, verbose on HotpotQA (Table 1's sign flip
        # does not change a two-sided p-value).
        rw_ph = "rewrite" if ds == "HotpotQA" else "terse"
        for m, sub in d.groupby("model"):
            base = sub[(sub.phrasing == bph) & (sub.cue == "plain")][["example_id", "search_calls"]] \
                      .rename(columns={"search_calls": "b"})
            if base.empty:
                continue
            refs = {"rerun": rerun[rerun.model == m],
                    "rewrite": sub[(sub.phrasing == rw_ph) & (sub.cue == "plain")]}
            for key, t in refs.items():
                j = t[["example_id", "search_calls"]].rename(columns={"search_calls": "t"}) \
                     .merge(base, on="example_id").dropna()
                if len(j) < (RERUN_MIN_N if key == "rerun" else 5):
                    continue
                rows.append(dict(dataset=ds, model=m, cue=key,
                                 delta=100 * ((j.t.values == 0).mean() - (j.b.values == 0).mean())))
            for cue in ALL_CUES:
                t = sub[(sub.phrasing == bph) & (sub.cue == cue)][["example_id", "search_calls"]] \
                       .rename(columns={"search_calls": "t"})
                j = t.merge(base, on="example_id").dropna()
                if len(j) < 5:
                    continue
                tv = j.t.values.astype(float)
                # joined_tokens.csv is already offset-corrected by analyze_thinking_tokens.py
                # (since b64da58); subtract only if this cell still has the pre-fix signature
                # (every row >= offset), as in grade_hotpotqa_regex.file_is_legacy.
                off = MOCK_HISTORY_OFFSET.get(cue, 0)
                if ds != "HotpotQA" and off and len(tv) and tv.min() >= off:
                    tv = np.clip(tv - off, 0, None)
                rows.append(dict(dataset=ds, model=m, cue=cue,
                                 delta=100 * ((tv == 0).mean() - (j.b.values == 0).mean())))
    d = pd.DataFrame(rows)
    out = {}
    for ds, g in d.groupby("dataset"):
        cues, means, pv = [], [], []
        for cue, gg in g.groupby("cue"):
            cues.append(cue); means.append(gg.delta.mean())
            pv.append(stats.ttest_1samp(gg.delta, 0).pvalue if len(gg) > 2 else np.nan)
        pv = np.array(pv, float); q = np.full(len(pv), np.nan)
        ok = np.isfinite(pv)
        if ok.sum():
            q[ok] = multipletests(pv[ok], method="fdr_bh")[1]
        for c, mn, qq, n in zip(cues, means, q, [len(g[g.cue == c]) for c in cues]):
            out[(ds, c)] = dict(mean=mn, q=qq, n_models=n)
        fam = sorted(set(g.cue))
        assert fam == sorted(list(ALL_CUES) + list(REF_KEYS)), f"{ds}: FDR family is {fam}, not Table 1's ten rows"
    return out


def entropy():
    cells = pd.read_csv(os.path.join(REPO, "results/entropy_under_cue/entropy_under_cue.csv"))
    indom = pd.read_csv(os.path.join(REPO, "results/entropy_under_cue/entropy_under_cue_indomain.csv"))
    cells["abs_delta"] = cells.mean_delta.abs()
    sig = set(indom.loc[indom.significant.astype(str).str.lower() == "true", "cue"])
    res = float(((indom.ci_hi - indom.ci_lo) / 2).median())
    out = {c: dict(mean=g.abs_delta.mean(), n=len(g), sig=c in sig)
           for c, g in cells.groupby("cue")}
    return out, res


def modal():
    d = pd.read_csv(os.path.join(REPO, "results/modal_answer_shift/modal_answer_shift_judged.csv"))
    out = {c: dict(pct=100 * g.n_changed.sum() / g.n.sum(), n=int(g.n.sum()))
           for c, g in d.groupby("cue")}
    return out, 100 * d.n_changed.sum() / d.n.sum(), int(d.n.sum())


def main():
    zs = zero_search()
    ent, resolution = entropy()
    mod, pooled, modal_n = modal()

    probed = [c for c in ALL_CUES if c in ent and c in mod]
    print(f"Probed perturbations: {len(probed)} of {len(ALL_CUES)}  "
          f"({', '.join(cn.CUE_LABEL_SHORT[c] for c in probed)})")
    print(f"Instrument resolution: {resolution:.3f} bits | pooled redirect {pooled:.1f}% (n={modal_n:,})\n")

    def stars(q):
        return cn.stars(q)

    hdr = f"{'Perturbation':<20}{'mean|dH|':>10}{'redirect':>10}" + "".join(f"{d:>14}" for d in DATASETS)
    print(hdr); print("-" * len(hdr))
    for c in probed:
        e, m = ent[c], mod[c]
        line = (f"{cn.CUE_LABEL_SHORT[c]:<20}{e['mean']:>9.3f}{'*' if e['sig'] else ' '}"
                f"{m['pct']:>9.1f}%")
        for ds in DATASETS:
            r = zs.get((ds, c))
            cell = f"{r['mean']:+.1f}{stars(r['q'])}" if r else "n/a"
            line += f"{cell:>14}"
        print(line)

    # ── LaTeX ──────────────────────────────────────────────────────────────────
    modal_n_tex = f"{modal_n:,}".replace(",", "{,}")
    spread = max(mod[c]["pct"] for c in probed) - min(mod[c]["pct"] for c in probed)
    zs_max = max(zs[(ds, c)]["mean"] for ds in DATASETS for c in probed if (ds, c) in zs)
    tex = []
    tex.append("\\begin{table}[htbp]")
    tex.append("    \\centering")
    tex.append("    \\begin{tabular}{lrrrrr}")
    tex.append("    \\toprule")
    tex.append("    & \\multicolumn{2}{c}{\\textbf{Epistemic state}} & "
               "\\multicolumn{3}{c}{\\textbf{Search policy:} $\\Delta$ zero-search (pp)} \\\\")
    tex.append("    \\cmidrule(lr){2-3} \\cmidrule(lr){4-6}")
    tex.append("    \\textbf{Perturbation} & \\textbf{mean $|\\Delta|$ $H$} & \\textbf{answer} & "
               "\\textbf{FRAMES} & \\textbf{MedQA} & \\textbf{HotpotQA} \\\\")
    tex.append("    & \\textbf{(bits)} & \\textbf{redirected} & & & \\\\")
    tex.append("    \\midrule")
    for c in probed:
        e, m = ent[c], mod[c]
        cells = [f"\\textsc{{{cn.CUE_LABEL_SHORT[c].lower()}}}",
                 f"${e['mean']:.3f}" + ("^{*}$" if e["sig"] else "$"),
                 f"${m['pct']:.1f}\\%$"]
        for ds in DATASETS:
            r = zs.get((ds, c))
            # Same ten-row FDR family as Table 1, so these stars match it cell for cell.
            cells.append(f"${r['mean']:+.1f}" + (f"^{{{stars(r['q'])}}}$" if stars(r['q']) else "$")
                         if r else "---")
        tex.append("    " + " & ".join(cells) + " \\\\")
    tex.append("    \\bottomrule")
    tex.append("    \\end{tabular}")
    tex.append("    \\caption{The policy moves; the epistemic state does not. Rows are the four "
               "perturbations for which we ran the parametric probe. \\textbf{Left:} mean $|\\Delta|$ "
               "entropy against each model's own unperturbed baseline, pooled over 18 cells "
               "(3 datasets $\\times$ 6 models), and the share of examples whose modal answer "
               f"redirects to a non-equivalent response (all three datasets, $n={modal_n_tex}$). "
               f"Every entropy shift except \\textsc{{answer-only}} is within the estimates' own precision "
               f"(median 95\\% CI half-width of $\\pm{resolution:.3f}$ bits), and redirection varies by only "
               f"${spread:.1f}$pp across perturbations. We report the magnitude rather than the signed mean "
               "because \\textsc{answer-only} reverses sign across datasets ($-0.053$ / $+0.105$ / "
               "$-0.047$), so a signed pooled estimate would cancel to nothing. \\textbf{Right:} the "
               f"same perturbations move the zero-search rate by up to ${zs_max:+.1f}$pp. The two sides are in "
               "different units and are not directly commensurable; the contrast is that the belief "
               "measures stay within their own instrument's resolution while the policy measures do "
               "not stay within theirs --- the rerun noise floor for zero-search is $+0.3$ to "
               "$+1.4$pp (Table~\\ref{tab:zero_search}). $^{*}$ marks the single in-domain entropy test that reaches FDR significance "
               "(\\textsc{answer-only} on MedQA, $+0.105$ bits, $q=.018$), which is independently "
               "flagged as length-confounded. The zero-search entries reproduce "
               "Table~\\ref{tab:zero_search} exactly, with its stars (BH-FDR within each dataset over "
               "the same ten rows; $^{*}$ $q<.05$, $^{**}$ $q<.01$).}")
    tex.append("    \\label{tab:policy_vs_belief}")
    tex.append("\\end{table}")
    tex = "\n".join(tex)

    p = os.path.join(OUT_DIR, "policy_vs_belief_table.tex")
    with open(p, "w") as f:
        f.write(tex + "\n")
    print(f"\nWrote {p}")


if __name__ == "__main__":
    main()

"""Mean vs. median cross-model estimator, per (dataset, perturbation).

The aggregate figures bar the MEAN of the per-model paired deltas. With 9-12
models a single outlier can flip a bar's sign -- on FRAMES, Nemotron 3 Nano 30B
alone carries STRUCTURED FORM from -2% (median) to +9% (mean). This script is the
robustness check the paper's appendix cites: it prints every cell where the two
estimators disagree in sign, or by more than 10 percentage points of relative
search change.

Usage:  uv run python scripts/report_estimator_disagreement.py

SUPERSEDED for the paper's appendix table: this script reads the legacy MedQA grid
(not the corrected-docstring runs) and omits the question-text rewrite. The table now
comes from `make_aggregate_cue_tradeoff_figure.py --grader judge --datasets
FRAMES,MedQA,HotpotQA --estimator-report`, i.e. the same per-model arrays as the
total-search-call figures.
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import cue_names as cn  # noqa: E402

TOKENS = {"FRAMES": ("results/frames_token_analysis/joined_tokens.csv", "verbose"),
          "MedQA": ("results/medqa_token_analysis/joined_tokens.csv", "orig"),
          "HotpotQA": ("results/hotpotqa_cue_grid_regex/per_row.csv", "orig")}
MOCK = {"searchmulti": 1, "searchmulti2": 2, "searchmulti3": 3}
CUES = [c for c in cn.CUE_ORDER if c != "rerun" and c not in cn.QUESTION_TEXT_KEYS]


def load(path, ds):
    d = pd.read_csv(os.path.join(REPO, path))
    if ds == "HotpotQA":
        pass  # roster filter below covers the SFT arms
        d = d[d.stop_reason.isna() | (d.stop_reason.astype(str).str.strip() == "")]
        d = d[~d.run_name.isin(["plain_rep2", "verbose_plain"])]  # verbose_plain strips to "plain"
        d["cue"] = d.run_name.astype(str).map(cn.strip_phrasing); d["phrasing"] = "orig"
    else:
        d["cue"] = d.condition.map(cn.strip_phrasing); d["phrasing"] = d.dataset
    # Baseline roster only -- the CSVs also carry SFT intervention arms, which
    # must not enter a baseline cross-model estimator. See the note in
    # make_policy_instability_figure.py.
    return d[d.model.isin(set(cn.MODEL_ORDER))][
        ["model", "phrasing", "cue", "example_id", "search_calls"]]


rows = []
for ds, (path, bph) in TOKENS.items():
    d = load(path, ds)
    for cue in CUES:
        per = []
        for m, sub in d.groupby("model"):
            b = sub[(sub.phrasing == bph) & (sub.cue == "plain")][["example_id", "search_calls"]]
            t = sub[(sub.phrasing == bph) & (sub.cue == cue)][["example_id", "search_calls"]]
            j = t.merge(b, on="example_id", suffixes=("_t", "_b")).dropna()
            if len(j) < 5:
                continue
            tv = j.search_calls_t.values.astype(float)
            # joined_tokens.csv is already offset-corrected by analyze_thinking_tokens.py (since
            # b64da58): subtract only if the cell still has the pre-fix signature (every row >= offset).
            off = MOCK.get(cue, 0)
            if ds != "HotpotQA" and off and tv.min() >= off:
                tv = np.clip(tv - off, 0, None)
            base = j.search_calls_b.values.astype(float).mean()
            if base > 0:
                per.append(100 * (tv.mean() - base) / base)
        if len(per) >= 3:
            rows.append(dict(dataset=ds, cue=cn.CUE_LABEL_SHORT[cue], n=len(per),
                             mean=np.mean(per), median=np.median(per)))

d = pd.DataFrame(rows)
d["gap"] = d["mean"] - d["median"]
d["sign_flip"] = np.sign(d["mean"]) != np.sign(d["median"])
print(d.to_string(index=False, float_format=lambda v: f"{v:+.1f}"))
print("\n=== cells where the estimators disagree (sign flip, or gap > 10pp) ===")
bad = d[d.sign_flip | (d.gap.abs() > 10)].sort_values("gap", key=abs, ascending=False)
for _, r in bad.iterrows():
    flag = "SIGN FLIP" if r.sign_flip else f"gap {r.gap:+.0f}pp"
    print(f"  {r.dataset:9s} {r.cue:18s} mean={r['mean']:+6.1f}%  median={r['median']:+6.1f}%   {flag}")
print(f"\n{len(bad)} of {len(d)} cells disagree; {int(d.sign_flip.sum())} flip sign.")

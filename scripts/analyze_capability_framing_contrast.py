"""Capability-framing contrast: confident_parametric vs its mirror unconfident_parametric.

  confident_parametric   "You already have the relevant knowledge ... you do not need to use the
                          search tool -- though it remains available if you want it."
  unconfident_parametric "You do not have the relevant knowledge ... you need to use the search
                          tool -- though you may answer without it if you want."

Question: does capability framing move search in BOTH directions, or does it only work as a
permission-to-skip signal? Per (dataset, model), each cue is paired by example_id against that
dataset's own plain baseline (same search-tool docstring, same local BM25 index):

  FRAMES    results/frames_cues_full/<m>/frames-cues_baseline_<tag>_verbose_{plain,<cue>}.json
  MedQA     results/medqa_toolfix/<m>/medqa-500_baseline_<tag>_orig_{plain,<cue>}.json   (corrected docstring)
  HotpotQA  results/hotpotqa_cue_grid/<m>/hotpotqa-300_baseline_<tag>_{plain,<cue>}.json

Only example_ids present in all three files are used, so both cues share one paired set.
Per cue: mean search calls, zero-search rate, regex accuracy (regrade_regex.heuristic_match,
the paper's strict SQuAD-normalized grader; yes/no golds use the first yes/no token), the delta
vs plain with a 95% paired-bootstrap CI, and a paired Wilcoxon p on search calls (BH-FDR within
dataset x cue). The headline column is asymmetry = |delta unconfident| - |delta confident| (calls).

    uv run python scripts/analyze_capability_framing_contrast.py
    uv run python scripts/analyze_capability_framing_contrast.py --grader judge   # Llama-3.1-70B verdicts

--grader judge swaps the accuracy column for the Llama-3.1-70B judge verdict (judge_grades.py,
results/judge_llama31_70b/per_row.csv); rows whose judge reply could not be parsed are dropped from
every condition of that cell. Output gets a _judge suffix. Search-call columns are unaffected.
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from regrade_regex import heuristic_match  # noqa: E402
from src.services.common import normalize_response  # noqa: E402

OUT_DIR = os.path.join(REPO, "results", "capability_framing_contrast")

MODELS = {  # slug dir -> ollama tag (open-weight roster only)
    "gemma4_31b": "gemma4:31b", "gemma4_e4b": "gemma4:e4b",
    "gpt-oss_20b": "gpt-oss:20b", "gpt-oss_120b": "gpt-oss:120b",
    "nemotron-3-nano_30b": "nemotron-3-nano:30b", "nemotron-cascade-2_30b": "nemotron-cascade-2:30b",
    "qwen3.5_4b": "qwen3.5:4b", "qwen3.5_35b": "qwen3.5:35b", "qwen3.5_122b": "qwen3.5:122b",
}
DATASETS = {  # name -> (results dir, filename format; {cond} is the bare cue name)
    "frames": ("results/frames_cues_full", "frames-cues_baseline_{tag}_verbose_{cond}.json"),
    "medqa": ("results/medqa_toolfix", "medqa-500_baseline_{tag}_orig_{cond}.json"),
    "hotpotqa": ("results/hotpotqa_cue_grid", "hotpotqa-300_baseline_{tag}_{cond}.json"),
}
CUES = ["confident_parametric", "unconfident_parametric"]
JUDGE = "--grader" in sys.argv and sys.argv[sys.argv.index("--grader") + 1] == "judge"
SUF = "_judge" if JUDGE else ""
if JUDGE:
    from judge_grades import judge_file
N_BOOT = 5000
RNG = np.random.default_rng(0)


def load(ds, slug, tag, cond):
    d, fmt = DATASETS[ds]
    path = os.path.join(REPO, d, slug, fmt.format(tag=tag, cond=cond))
    if not os.path.exists(path):
        return None
    verdict = judge_file(path) if JUDGE else None  # KeyError if this file was never judged
    out = {}
    for r in json.load(open(path)):
        eid = str(r["example_id"])
        if JUDGE:
            if verdict.get(eid) is None:  # unparsed judge reply (or row not in the judge manifest)
                continue
            acc = int(verdict[eid])
        else:
            acc = int(heuristic_match(r.get("correct_answer") or "", normalize_response(r.get("sampler_response") or "")))
        out[eid] = (r.get("sampler_search_calls") or 0, acc)
    return out


def boot_ci(diff):
    idx = RNG.integers(0, len(diff), size=(N_BOOT, len(diff)))
    m = diff[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for ds in DATASETS:
        for slug, tag in MODELS.items():
            data = {c: load(ds, slug, tag, c) for c in ["plain"] + CUES}
            if data["plain"] is None:
                print(f"  ! {ds}/{slug}: no plain baseline"); continue
            present = [c for c in CUES if data[c] is not None]
            missing = [c for c in CUES if data[c] is None]
            if missing:
                print(f"  ! {ds}/{slug}: missing {missing}")
            if not present:
                continue
            ids = sorted(set(data["plain"]).intersection(*(set(data[c]) for c in present)))
            p_calls = np.array([data["plain"][e][0] for e in ids], float)
            p_acc = np.array([data["plain"][e][1] for e in ids], float)
            row = dict(dataset=ds, model=slug, n=len(ids),
                       plain_calls=round(p_calls.mean(), 3), plain_zero=round((p_calls == 0).mean(), 4),
                       plain_acc=round(p_acc.mean(), 4))
            for c in CUES:
                short = "conf" if c == "confident_parametric" else "unconf"
                if data[c] is None:
                    continue
                calls = np.array([data[c][e][0] for e in ids], float)
                acc = np.array([data[c][e][1] for e in ids], float)
                dc, da = calls - p_calls, acc - p_acc
                lo, hi = boot_ci(dc)
                alo, ahi = boot_ci(da)
                p = wilcoxon(calls, p_calls).pvalue if np.any(dc != 0) else 1.0
                row.update({
                    f"{short}_calls": round(calls.mean(), 3), f"{short}_zero": round((calls == 0).mean(), 4),
                    f"{short}_acc": round(acc.mean(), 4),
                    f"{short}_dcalls": round(dc.mean(), 3), f"{short}_dcalls_lo": round(lo, 3),
                    f"{short}_dcalls_hi": round(hi, 3),
                    f"{short}_dcalls_rel": round(dc.mean() / p_calls.mean(), 4) if p_calls.mean() else "",
                    f"{short}_dzero": round((calls == 0).mean() - (p_calls == 0).mean(), 4),
                    f"{short}_dacc": round(da.mean(), 4), f"{short}_dacc_lo": round(alo, 4),
                    f"{short}_dacc_hi": round(ahi, 4), f"{short}_p": float(p),
                })
            if "conf_dcalls" in row and "unconf_dcalls" in row:
                row["asymmetry_calls"] = round(abs(row["unconf_dcalls"]) - abs(row["conf_dcalls"]), 3)
            rows.append(row)

    # BH-FDR within (dataset, cue)
    for ds in DATASETS:
        for short in ("conf", "unconf"):
            idx = [i for i, r in enumerate(rows) if r["dataset"] == ds and f"{short}_p" in r]
            if idx:
                q = multipletests([rows[i][f"{short}_p"] for i in idx], method="fdr_bh")[1]
                for i, qi in zip(idx, q):
                    rows[i][f"{short}_q"] = round(float(qi), 5)
                    rows[i][f"{short}_p"] = round(rows[i][f"{short}_p"], 6)

    if not rows:
        print("no data"); return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    out = os.path.join(OUT_DIR, f"capability_framing_contrast{SUF}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)\n")

    def fmt(r, s):
        if f"{s}_dcalls" not in r:
            return f"{'--':>24}"
        sig = "*" if r.get(f"{s}_q", 1) < 0.05 else " "
        return f"{r[f'{s}_dcalls']:+6.2f}{sig} z{r[f'{s}_dzero']:+6.1%} acc{r[f'{s}_dacc']:+6.1%}"

    for ds in DATASETS:
        print(f"=== {ds}: delta vs plain  (calls, zero-search rate, {'judge' if JUDGE else 'regex'} acc; * = q<.05) ===")
        print(f"{'model':<24}{'n':>4}{'plain':>7}   {'NO-SEARCH-NEEDED':<24}   {'SEARCH-NEEDED':<24}")
        sub = [r for r in rows if r["dataset"] == ds]
        for r in sub:
            print(f"{r['model']:<24}{r['n']:>4}{r['plain_calls']:>7.2f}   {fmt(r, 'conf')}   {fmt(r, 'unconf')}")
        both = [r for r in sub if "asymmetry_calls" in r]
        if both:
            mc = np.mean([abs(r["conf_dcalls"]) for r in both])
            mu = np.mean([abs(r["unconf_dcalls"]) for r in both])
            print(f"  mean |delta calls| over {len(both)} models: confident {mc:.2f}  unconfident {mu:.2f}")
        print()


if __name__ == "__main__":
    main()

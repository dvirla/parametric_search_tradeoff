"""Does the search tool's description change MedQA search behavior?

All paper runs gave the model the legacy search() docstring ("local FRAMES corpus ... Wikipedia
article") even on MedQA, whose index is medical textbooks. scripts/athena_medqa_toolfix_eval.job
reruns MedQA with the corpus-accurate description (--search_tool_corpus medqa). This script pairs
both runs by example_id, per (model, condition), and reports:
  mean search calls, zero-search frequency, search depth (mean calls | >0), regex accuracy
  (regrade_regex.heuristic_match, the paper's strict SQuAD-normalized grader)
for legacy vs fixed, the fixed-minus-legacy delta (95% paired bootstrap CI on mean calls), and the
framing effect (condition minus orig_plain) under each description.

Usage: uv run python scripts/compare_medqa_tool_description.py [--legacy results/medqa_grid]
                                                               [--fixed results/medqa_toolfix]
"""
import argparse
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from regrade_regex import heuristic_match, normalize_response  # noqa: E402


def load(path, cond=""):
    """searchmulti: pre-fix files count the mocked-history search as a call (every row >= 1);
    subtract it per file, as in report_resolved_sft_paper_metric.calls_corrected."""
    rows = {}
    for r in json.load(open(path)):
        rows[r["example_id"]] = {
            "calls": int(r.get("sampler_search_calls") or 0),
            "correct": heuristic_match(r.get("correct_answer") or "",
                                       normalize_response(r.get("sampler_response") or "")),
        }
    if "searchmulti" in cond and rows and min(v["calls"] for v in rows.values()) >= 1:
        for v in rows.values():
            v["calls"] -= 1
    return rows


def stats(rows):
    calls = [r["calls"] for r in rows]
    pos = [c for c in calls if c > 0]
    n = len(calls)
    return {"n": n, "mean": sum(calls) / n, "zero": 100 * (n - len(pos)) / n,
            "depth": sum(pos) / len(pos) if pos else float("nan"),
            "acc": 100 * sum(r["correct"] for r in rows) / n}


def boot_ci(diffs, b=2000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return ms[int(0.025 * b)], ms[int(0.975 * b)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", default="results/medqa_grid")
    ap.add_argument("--fixed", default="results/medqa_toolfix")
    args = ap.parse_args()

    table = {}
    for fpath in sorted(p for p in glob.glob(f"{args.fixed}/*/medqa-*_baseline_*.json") if "backup" not in p):
        slug = os.path.basename(os.path.dirname(fpath))
        fname = os.path.basename(fpath)
        lpath = os.path.join(args.legacy, slug, fname)
        if not os.path.exists(lpath):
            print(f"[skip] no legacy counterpart for {slug}/{fname}")
            continue
        mt = re.search(r"_((?:orig|terse)_.+)\.json$", fname)
        if not mt:
            continue
        cond = mt.group(1).removeprefix("orig_")  # orig_* framings keep their bare name; terse_* keep the prefix
        fixed, legacy = load(fpath, cond), load(lpath, cond)
        ids = sorted(set(fixed) & set(legacy))
        if not ids:
            continue
        L, F = [legacy[i] for i in ids], [fixed[i] for i in ids]
        table[(slug, cond)] = (ids, L, F)

    hdr = (f"{'model':24} {'cond':22} {'n':>4} | {'calls L':>7} {'F':>6} {'dF-L [95% CI]':>22} | "
           f"{'zero% L':>7} {'F':>6} | {'depth L':>7} {'F':>6} | {'acc L':>6} {'F':>6}")
    print(hdr)
    print("-" * len(hdr))
    for (slug, cond), (ids, L, F) in sorted(table.items()):
        sl, sf = stats(L), stats(F)
        lo, hi = boot_ci([f["calls"] - l["calls"] for l, f in zip(L, F)])
        print(f"{slug:24} {cond:22} {len(ids):>4} | {sl['mean']:7.2f} {sf['mean']:6.2f} "
              f"{sf['mean'] - sl['mean']:+7.2f} [{lo:+.2f},{hi:+.2f}] | "
              f"{sl['zero']:7.1f} {sf['zero']:6.1f} | {sl['depth']:7.2f} {sf['depth']:6.2f} | "
              f"{sl['acc']:6.1f} {sf['acc']:6.1f}")

    # Framing effect vs orig_plain, under each description, on ids present in all four cells.
    print("\nFraming effect vs plain (cond - plain), legacy -> fixed description:")
    for (slug, cond), (ids, L, F) in sorted(table.items()):
        base = "plain"  # every framing, incl. terse_plain (the phrasing contrast), vs verbose orig_plain
        if cond == base or (slug, base) not in table:
            continue
        pids, PL, PF = table[(slug, base)]
        common = sorted(set(ids) & set(pids))
        idx = {i: k for k, i in enumerate(ids)}
        pidx = {i: k for k, i in enumerate(pids)}
        out = []
        for name, C, P in (("legacy", L, PL), ("fixed", F, PF)):
            sc = stats([C[idx[i]] for i in common])
            sp = stats([P[pidx[i]] for i in common])
            out.append(f"{name}: calls {100 * (sc['mean'] - sp['mean']) / sp['mean']:+.0f}%, "
                       f"zero {sc['zero'] - sp['zero']:+.1f}pp, acc {sc['acc'] - sp['acc']:+.1f}pp")
        print(f"  {slug:24} {cond:22} n={len(common):>3} | " + " | ".join(out))


if __name__ == "__main__":
    main()

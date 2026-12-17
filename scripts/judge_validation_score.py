#!/usr/bin/env python3
"""Score the blind MedQA validation of the Llama-judge directive effects (brief / detailed / structured).

Inputs (results/judge_validation/):
  items_<f>.jsonl   blind pairs shown to the labellers (plain vs framed, random order, no key, no judge label)
  key_<f>.json      hidden: stratum (w2r / r2w / same, by the JUDGE's plain->framed verdicts), order, keyed letter
  labels_<f>.jsonl  blind labels: the option letter (A-D, or N) each response's final answer maps to
  population.json   full 11-model counts of judge w2r / r2w / both_right / both_wrong pairs

A blind label is correct iff letter == keyed letter (N = incorrect). For each stratum we compare the
judge's verdicts with the blind ones, then reweight strata by their population size to estimate the
framing's accuracy effect under the blind labels (paired bootstrap within strata for a 95% CI).

    uv run python scripts/judge_validation_score.py [blind|amb_judge|amb_blind]
  blind      raw blind labels
  amb_judge  blind labels corrected by adjudication.json; ambiguous cases resolved the judge's way
  amb_blind  same, ambiguous cases resolved the blind label's way
"""
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/judge_validation")
FRAMINGS = ("brief", "detailed", "structured")


MODE = "blind"
ADJ = {}


def main():
    global MODE, ADJ
    import sys
    MODE = sys.argv[1] if len(sys.argv) > 1 else "blind"   # blind | amb_judge | amb_blind
    if MODE != "blind":
        a = json.load(open(os.path.join(D, "adjudication.json")))
        ADJ = {x: v for v in ("blind", "judge", "amb") for x in a[v]}
    print(f"##### labels: {MODE}")
    pop = json.load(open(os.path.join(D, "population.json")))
    rng = np.random.default_rng(0)
    for f in FRAMINGS:
        lp = os.path.join(D, f"labels_{f}.jsonl")
        if not os.path.exists(lp):
            print(f"{f}: no labels yet"); continue
        key = {k["item"]: k for k in json.load(open(os.path.join(D, f"key_{f}.json")))}
        lab = {l["item"]: l for l in (json.loads(x) for x in open(lp) if x.strip())}
        rows = []
        for it, k in key.items():
            if it not in lab:
                continue
            l = lab[it]
            rp, rf = ("r1", "r2") if k["resp1_is"] == "plain" else ("r2", "r1")
            lp_, lf_ = l[rp], l[rf]
            bp, bf = int(lp_ == k["key"]), int(lf_ == k["key"])
            if MODE != "blind":  # apply the adjudication of judge-vs-blind disagreements
                def fix(b, j, r):
                    v = ADJ.get(f"{it} {r}")
                    if b == j or v is None:
                        return b
                    return j if v == "judge" or (v == "amb" and MODE == "amb_judge") else b
                bp, bf = fix(bp, k["judge_plain"], rp), fix(bf, k["judge_framed"], rf)
            rows.append(dict(item=it, stratum=k["stratum"], key=k["key"],
                             jp=k["judge_plain"], jf=k["judge_framed"], bp=bp, bf=bf, lp=lp_, lf=lf_))
        P = pop[f]
        N = P["w2r"] + P["r2w"] + P["both_right"] + P["both_wrong"]
        sizes = {"w2r": P["w2r"], "r2w": P["r2w"], "same": P["both_right"] + P["both_wrong"]}
        judge_eff = 100 * (P["w2r"] - P["r2w"]) / N
        print(f"\n=== {f}: {len(rows)}/{len(key)} labelled; judge effect {judge_eff:+.1f}pp "
              f"(w2r {P['w2r']}, r2w {P['r2w']}, N {N})")
        agree = np.mean([r["bp"] == r["jp"] for r in rows] + [r["bf"] == r["jf"] for r in rows])
        print(f"  per-response agreement judge vs blind: {100 * agree:.1f}% (n={2 * len(rows)})")
        by = {s: [r for r in rows if r["stratum"] == s] for s in sizes}
        for s, rs in by.items():
            if not rs:
                continue
            d = [r["bf"] - r["bp"] for r in rs]
            conf = sum((x > 0) if s == "w2r" else (x < 0) if s == "r2w" else (x == 0) for x in d)
            print(f"  {s:5} n={len(rs):2}: blind framed-minus-plain mean {np.mean(d):+.2f}; "
                  f"{'confirms judge' if s != 'same' else 'also unchanged'} {conf}/{len(rs)}, "
                  f"blind +1: {d.count(1)}, 0: {d.count(0)}, -1: {d.count(-1)}")

        def est(sample):
            return 100 * sum(sizes[s] * np.mean([r["bf"] - r["bp"] for r in sample[s]])
                             for s in sizes if sample[s]) / N
        point = est(by)
        boots = [est({s: [rs[i] for i in rng.integers(0, len(rs), len(rs))] if rs else [] for s, rs in by.items()})
                 for _ in range(5000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"  ESTIMATED effect under blind labels: {point:+.1f}pp  (95% CI {lo:+.1f} to {hi:+.1f})"
              f"   vs judge {judge_eff:+.1f}pp")


if __name__ == "__main__":
    main()

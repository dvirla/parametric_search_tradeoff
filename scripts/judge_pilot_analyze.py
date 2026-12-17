#!/usr/bin/env python3
"""Analyze the open-LLM-judge pilot: agreement of the judge with regex (all datasets) and with the
paper's Gemini judge (MedQA, and the FRAMES rows that carry a Gemini label), Cohen's kappa, label
mix, and a hand-labelling sheet of judge-vs-reference disagreements.

The sample is stratified (balanced regex / Gemini cells), so raw accuracies are NOT population
accuracies; agreement is reported per stratum and as kappa.

    uv run python scripts/judge_pilot_analyze.py [--judge results/judge_pilot/judge_llama3.1_70b.jsonl]
"""
import argparse
import csv
import json
import os
import random
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def kappa(a, b):
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default=os.path.join(REPO, "results/judge_pilot/judge_llama3.1_70b.jsonl"))
    ap.add_argument("--sample", default=os.path.join(REPO, "results/judge_pilot/sample.jsonl"))
    ap.add_argument("--n_hand", type=int, default=200)
    a = ap.parse_args()
    S = {r["uid"]: r for r in map(json.loads, open(a.sample))}
    J = {r["uid"]: r for r in map(json.loads, open(a.judge))}
    rows = [dict(S[u], label=J[u]["label"], raw=J[u]["raw"]) for u in S if u in J]
    print(f"graded {len(rows)}/{len(S)}; unparsed {sum(r['label'] is None for r in rows)}")
    for ds in ("frames", "hotpotqa", "medqa"):
        R = [r for r in rows if r["dataset"] == ds and r["label"]]
        print(f"\n=== {ds} (n={len(R)}) label mix: {dict(Counter(r['label'] for r in R))}")
        jc = [r["label"] == "CORRECT" for r in R]
        print(f"  vs regex : agree {100*sum(x == r['regex'] for x, r in zip(jc, R))/len(R):.1f}%  "
              f"kappa {kappa(jc, [r['regex'] for r in R]):.2f}")
        for lab in (True, False):
            sub = [r for r in R if r["regex"] == lab]
            if sub:
                print(f"    regex={lab!s:5}: judge CORRECT {100*sum(r['label']=='CORRECT' for r in sub)/len(sub):5.1f}%  "
                      f"NOT_ATTEMPTED {100*sum(r['label']=='NOT_ATTEMPTED' for r in sub)/len(sub):4.1f}%  (n={len(sub)})")
        G = [r for r in R if r["gemini"] is not None]
        if G:
            jg = [r["label"] == "CORRECT" for r in G]
            print(f"  vs Gemini: agree {100*sum(x == r['gemini'] for x, r in zip(jg, G))/len(G):.1f}%  "
                  f"kappa {kappa(jg, [r['gemini'] for r in G]):.2f}  (n={len(G)})")
            for gl in (True, False):
                for rl in (True, False):
                    sub = [r for r in G if r["gemini"] == gl and r["regex"] == rl]
                    if sub:
                        print(f"    gemini={gl!s:5} regex={rl!s:5}: judge CORRECT "
                              f"{100*sum(r['label']=='CORRECT' for r in sub)/len(sub):5.1f}%  (n={len(sub)})")
    # hand-labelling sheet: judge disagrees with Gemini (where present) else with regex
    dis = [r for r in rows if r["label"] and
           ((r["label"] == "CORRECT") != (r["gemini"] if r["gemini"] is not None else r["regex"]))]
    rng = random.Random(0)
    pick = rng.sample(dis, min(a.n_hand, len(dis)))
    out = os.path.join(os.path.dirname(a.judge), "hand_label_sheet.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid", "dataset", "model", "cond", "question", "gold", "response_tail",
                    "regex", "gemini", "judge", "HUMAN (correct/incorrect/not_attempted)"])
        for r in sorted(pick, key=lambda r: (r["dataset"], r["uid"])):
            w.writerow([r["uid"], r["dataset"], r["model"], r["cond"], r["question"][:1500], r["gold"],
                        r["response"][-1500:], r["regex"], r["gemini"], r["label"], ""])
    print(f"\n{len(dis)} disagreements; wrote {len(pick)} to {out}")


if __name__ == "__main__":
    main()

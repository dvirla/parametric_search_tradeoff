#!/usr/bin/env python3
"""Side-by-side comparison of the semantic-entropy clustering judge: gpt-oss:120b (paper) vs a re-run
(llama3.1:70b, scripts/semantic_judge_run.py --mode schema) over the manifest from
scripts/semantic_judge_build_manifest.py.

Two subcommands:

  mirror     Builds three symlink mirrors of the repo under --mirror-root, differing ONLY in the
             5-run cluster files (`*_llm_clusters_5run.json`) of the paper's 90 combos:
               paper           untouched (reproduction check)
               gptoss_matched  gpt-oss clusters, minus the examples the new judge failed on
               llama           the new judge's clusters, same examples as gptoss_matched
             The paper's own analysis scripts then run unchanged inside each mirror (REPO is derived
             from the script path, so outputs land in the mirror). Output dirs of those scripts are
             real directories in the mirror, never symlinks, so nothing in the real repo is written.

  agreement  Partition agreement per (dataset, model, cond): identical-partition rate, mean ARI,
             entropy Pearson/Spearman, mean entropy under each judge, failure rate. Also a
             gold-anchored check on `plain` using the Llama correctness judge's verdict for each of the
             5 no-search samples: of answer PAIRS with known correctness, how often does each
             clusterer put two correct answers together (same-correct recall), and keep a correct
             and an incorrect answer apart (correct/incorrect separation)?

    uv run python scripts/semantic_judge_compare.py agreement
    uv run python scripts/semantic_judge_compare.py mirror --mirror-root /tmp/semjudge_mirrors
"""
import argparse
import collections
import itertools
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import adjusted_rand_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("REPO_ROOT", REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from semantic_judge_build_manifest import combo_paths  # noqa: E402
import cluster_cues_llm_judge as cc  # noqa: E402
import judge_grades as jg  # noqa: E402

D = os.path.join(REPO, "results/semantic_judge_llama31_70b")
SHARDS = ["0", "1", "2a1", "2a2", "2b1", "2b2"]
# Output dirs of the analysis scripts that are run inside the mirrors (must be real dirs there).
OUTPUT_DIRS = ["entropy_vs_correctness", "param_vs_search_llm_5run", "entropy_under_cue",
               "policy_instability_summary"]
PARAM_DIRS = ["frames_parametric", "medqa_parametric", "hotpotqa_parametric"]


def entropy(cids):
    n = len(cids)
    return -sum(c / n * math.log2(c / n) for c in collections.Counter(cids).values())


def canon(cids):
    m = {}
    return tuple(m.setdefault(x, len(m)) for x in cids)


def load():
    man = {}
    for k in "012":
        for line in open(os.path.join(D, f"manifest_{k}.jsonl")):
            r = json.loads(line)
            man[r["uid"]] = r
    new = {}
    for s in SHARDS:
        for line in open(os.path.join(D, f"clusters_{s}.jsonl")):
            r = json.loads(line)
            new[r["uid"]] = r
    missing = set(man) - set(new)
    if missing:
        raise SystemExit(f"{len(missing)} manifest prompts have no result")
    return man, new


def combos(man):
    out = collections.defaultdict(list)
    for u, r in man.items():
        out[(r["dataset"], r["model"], r["cond"])].append(u)
    return out


# ---------------------------------------------------------------- mirror
def build_mirror(root, variant, man, new):
    dst = os.path.join(root, variant)
    if os.path.exists(dst):
        raise SystemExit(f"{dst} exists; remove it first")
    os.makedirs(dst)
    for e in os.listdir(REPO):
        if e != "results":
            os.symlink(os.path.join(REPO, e), os.path.join(dst, e))
    res = os.path.join(dst, "results")
    os.makedirs(res)
    for e in os.listdir(os.path.join(REPO, "results")):
        if e in OUTPUT_DIRS or e in PARAM_DIRS:
            continue
        os.symlink(os.path.join(REPO, "results", e), os.path.join(res, e))
    for e in OUTPUT_DIRS:
        os.makedirs(os.path.join(res, e))
    for pd_ in PARAM_DIRS:
        os.makedirs(os.path.join(res, pd_))
        for model in os.listdir(os.path.join(REPO, "results", pd_)):
            src_m = os.path.join(REPO, "results", pd_, model)
            if not os.path.isdir(src_m):
                os.symlink(src_m, os.path.join(res, pd_, model))
                continue
            os.makedirs(os.path.join(res, pd_, model))
            for f in os.listdir(src_m):
                os.symlink(os.path.join(src_m, f), os.path.join(res, pd_, model, f))
    if variant == "paper":
        return 0
    n_dropped = 0
    for (ds, model, cond), uids in combos(man).items():
        model_dir, stem = combo_paths(ds, model, cc.SLUG_TO_TAG[model], cond)
        rel = os.path.relpath(os.path.join(model_dir, f"{stem}_llm_clusters_5run.json"), REPO)
        recs = json.load(open(os.path.join(REPO, rel)))
        fail = {str(man[u]["example_id"]) for u in uids if new[u]["cluster_ids"] is None}
        byid = {str(man[u]["example_id"]): new[u]["cluster_ids"] for u in uids}
        out = []
        for r in recs:
            eid = str(r["example_id"])
            if eid in fail:
                n_dropped += 1
                continue
            r = dict(r)
            if variant == "llama":
                if eid not in byid:
                    raise SystemExit(f"{rel}: example {eid} not in the manifest")
                r["cluster_ids"] = byid[eid]
                r["semantic_entropy"] = entropy(byid[eid])
            out.append(r)
        path = os.path.join(dst, rel)
        os.remove(path)  # the symlink to the original
        json.dump(out, open(path, "w"))
    return n_dropped


# ---------------------------------------------------------------- agreement
def answer_correctness(man):
    """{(ds, model, eid): [True/False/None x 5]} for the plain no-search samples, Llama judge."""
    out = {}
    keys = {(r["dataset"], r["model"]) for r in man.values() if r["cond"] == "plain"}
    for ds, model in keys:
        tag = cc.SLUG_TO_TAG[model]
        runs = []
        for n in range(1, 6):
            try:
                runs.append(jg.no_search_plain_judge(ds, model, tag, n))
            except KeyError:
                runs.append({})
        for eid in set().union(*runs):
            out[(ds, model, eid)] = [run.get(eid) for run in runs]
    return out


def agreement(man, new):
    corr = answer_correctness(man)
    rows, pair_rows = [], []
    for (ds, model, cond), uids in sorted(combos(man).items()):
        a, b, ha, hb, fails = [], [], [], [], 0
        for u in uids:
            r, cn_ = man[u], new[u]["cluster_ids"]
            if cn_ is None:
                fails += 1
                continue
            if r["ref_cluster_ids"] is None:
                continue
            a.append(r["ref_cluster_ids"])
            b.append(cn_)
            ha.append(entropy(r["ref_cluster_ids"]))
            hb.append(entropy(cn_))
            if cond == "plain":
                c = corr.get((ds, model, str(r["example_id"])))
                if c and len(c) == r["n"]:
                    for i, j in itertools.combinations(range(r["n"]), 2):
                        if c[i] is None or c[j] is None:
                            continue
                        kind = "both_correct" if c[i] and c[j] else "mixed" if c[i] != c[j] else "both_wrong"
                        pair_rows.append(dict(dataset=ds, model=model, kind=kind,
                                              gptoss_same=r["ref_cluster_ids"][i] == r["ref_cluster_ids"][j],
                                              llama_same=cn_[i] == cn_[j]))
        ha, hb = np.array(ha), np.array(hb)
        rows.append(dict(
            dataset=ds, model=model, cond=cond, n=len(uids), n_compared=len(a), llama_fail=fails,
            identical=np.mean([canon(x) == canon(y) for x, y in zip(a, b)]),
            ari=np.mean([1.0 if canon(x) == canon(y) else adjusted_rand_score(x, y) for x, y in zip(a, b)]),
            h_gptoss=ha.mean(), h_llama=hb.mean(), h_pearson=stats.pearsonr(ha, hb)[0],
            h_spearman=stats.spearmanr(ha, hb)[0], h0_gptoss=(ha == 0).mean(), h0_llama=(hb == 0).mean(),
            llama_coarser=(hb < ha).mean(), llama_finer=(hb > ha).mean()))
    return pd.DataFrame(rows), pd.DataFrame(pair_rows)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mirror")
    m.add_argument("--mirror-root", required=True)
    sub.add_parser("agreement")
    a = ap.parse_args()
    man, new = load()
    if a.cmd == "mirror":
        for v in ["paper", "gptoss_matched", "llama"]:
            print(v, "dropped", build_mirror(a.mirror_root, v, man, new))
        return
    df, pairs = agreement(man, new)
    out = os.path.join(D, "comparison")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "agreement_by_combo.csv"), index=False)
    pairs.to_csv(os.path.join(out, "gold_pairs_plain.csv"), index=False)
    w = lambda g: pd.Series({  # noqa: E731
        "prompts": g.n.sum(), "llama_fail_%": 100 * g.llama_fail.sum() / g.n.sum(),
        "identical_%": 100 * np.average(g.identical, weights=g.n_compared),
        "ARI": np.average(g.ari, weights=g.n_compared),
        "H_gptoss": np.average(g.h_gptoss, weights=g.n_compared),
        "H_llama": np.average(g.h_llama, weights=g.n_compared),
        "H_pearson_median": g.h_pearson.median(),
        "H0_gptoss_%": 100 * np.average(g.h0_gptoss, weights=g.n_compared),
        "H0_llama_%": 100 * np.average(g.h0_llama, weights=g.n_compared),
        "llama_coarser_%": 100 * np.average(g.llama_coarser, weights=g.n_compared),
        "llama_finer_%": 100 * np.average(g.llama_finer, weights=g.n_compared)})
    pd.set_option("display.width", 200)
    for by in ["dataset", "cond", "model"]:
        t = df.groupby(by).apply(w, include_groups=False).round(3)
        t.to_csv(os.path.join(out, f"agreement_by_{by}.csv"))
        print(f"\n== by {by}\n{t.to_string()}")
    print(f"\n== overall\n{w(df).round(3).to_string()}")
    g = pairs.groupby(["dataset", "kind"])[["gptoss_same", "llama_same"]].mean().mul(100).round(1)
    g["pairs"] = pairs.groupby(["dataset", "kind"]).size()
    g.to_csv(os.path.join(out, "gold_pairs_summary.csv"))
    print("\n== gold-anchored pairs on plain (% of pairs put in the SAME cluster; want high for "
          "both_correct, low for mixed)\n" + g.to_string())


if __name__ == "__main__":
    main()

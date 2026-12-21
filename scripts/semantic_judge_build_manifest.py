#!/usr/bin/env python3
"""Manifest for re-running the semantic-entropy CLUSTERING judge with a different model
(default comparison: llama3.1:70b vs the paper's gpt-oss:120b).

Scope = the paper's uncertainty grid: 6 base models x 3 datasets x (plain + 4 cues:
confident_parametric, direct, elaborate, multiturn), 5-run files only -> 90 combos. SFT
checkpoints and `searchmulti` are left out on purpose (not in the paper's grid).

Each prompt is rebuilt EXACTLY as scripts/cluster_cues_llm_judge.py:cluster_all builds it (same
loader, same answer order, same 3000-char truncation, same _CLUSTER_PROMPT), and its sha1 is
checked against the gpt-oss:120b .gradecache.jsonl of that combo. A match proves the new judge
sees byte-identical prompts; the gpt-oss cluster_ids are carried along for the comparison.

One JSONL row per (combo, example):
  uid ("<dataset>|<model>|<cond>|<example_id>"), dataset, model, cond, example_id, n,
  prompt, key (sha1 of prompt), ref_cluster_ids (gpt-oss:120b, from the paper's cluster file),
  ref_key_match (prompt sha1 found in the gpt-oss gradecache)

    REPO_ROOT=$PWD uv run python scripts/semantic_judge_build_manifest.py --shards 3
    # -> results/semantic_judge_llama31_70b/manifest_<k>.jsonl
"""
import argparse
import json
import os
import sys

REPO = os.environ.get("REPO_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["REPO_ROOT"] = REPO
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import cluster_cues_llm_judge as cc  # noqa: E402
import cluster_plain_llm_judge as cp  # noqa: E402

BASE_MODELS = ["gemma4_31b", "gpt-oss_120b", "gpt-oss_20b", "nemotron-3-nano_30b",
               "nemotron-cascade-2_30b", "qwen3.5_122b"]
CONDS = ["plain", "confident_parametric", "direct", "elaborate", "multiturn"]
N_RUNS = 5
MAX_CHARS = 3000  # cc.build_clusterer's default


def combo_paths(ds, slug, tag, cond):
    cfg = cc.DATASETS[ds]
    model_dir = os.path.join(REPO, cfg["result_dir"], slug)
    # frames/medqa plain uses the un-infixed layout (cluster_plain_llm_judge.py); hotpotqa plain and
    # every cue use "<prefix>_<tag>_<cond>_run_<i>" (cluster_cues_llm_judge.py).
    stem = f"{cfg['file_prefix']}_{tag}" if (cond == "plain" and ds != "hotpotqa") else f"{cfg['file_prefix']}_{tag}_{cond}"
    return model_dir, stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results/semantic_judge_llama31_70b"))
    a = ap.parse_args()
    rows, bad = [], []
    for ds in cc.DATASETS:
        for slug in BASE_MODELS:
            tag = cc.SLUG_TO_TAG[slug]
            for cond in CONDS:
                model_dir, stem = combo_paths(ds, slug, tag, cond)
                ref_path = os.path.join(model_dir, f"{stem}_llm_clusters_5run.json")
                cache_path = os.path.join(model_dir, f"{stem}_llm_clusters_5run.gradecache.jsonl")
                if not os.path.exists(ref_path):
                    bad.append(f"missing reference {os.path.relpath(ref_path, REPO)}")
                    continue
                if cond == "plain" and ds != "hotpotqa":
                    by_id, ids = cp.load_runs(model_dir, cc.DATASETS[ds]["file_prefix"], tag, N_RUNS)
                else:
                    by_id, ids = cc.load_runs(model_dir, cc.DATASETS[ds]["file_prefix"], tag, cond, N_RUNS)
                ref = {str(r["example_id"]): r["cluster_ids"] for r in json.load(open(ref_path))}
                cached = set()
                if os.path.exists(cache_path):
                    for line in open(cache_path):
                        try:
                            cached.add(json.loads(line)["k"])
                        except Exception:  # noqa: BLE001
                            pass
                n_match = 0
                for eid in ids:
                    answers = [by_id[eid]["responses"][i] for i in range(N_RUNS)]
                    lines = "\n".join(f"{i+1}. {x[:MAX_CHARS]}" for i, x in enumerate(answers))
                    prompt = cc._CLUSTER_PROMPT.format(question=by_id[eid]["problem"], n=N_RUNS, answers=lines)
                    key = cc._prompt_key(prompt)
                    match = key in cached
                    n_match += match
                    rows.append(dict(uid=f"{ds}|{slug}|{cond}|{eid}", dataset=ds, model=slug, cond=cond,
                                     example_id=eid, n=N_RUNS, prompt=prompt, key=key,
                                     ref_cluster_ids=ref.get(str(eid)), ref_key_match=match))
                miss_ref = sum(1 for e in ids if str(e) not in ref)
                print(f"{ds:9}{slug:24}{cond:22} n={len(ids):4}  prompt==gpt-oss cache: {n_match}/{len(ids)}"
                      f"{'' if not miss_ref else f'  !! {miss_ref} not in reference file'}")
                if n_match < len(ids):
                    bad.append(f"{ds}/{slug}/{cond}: {len(ids) - n_match} prompts not in the gpt-oss cache")
    assert len({r["uid"] for r in rows}) == len(rows), "duplicate uids"
    os.makedirs(a.out_dir, exist_ok=True)
    for k in range(a.shards):
        with open(os.path.join(a.out_dir, f"manifest_{k}.jsonl"), "w") as fh:
            for r in rows[k::a.shards]:
                fh.write(json.dumps(r) + "\n")
    print(f"\ntotal {len(rows)} prompts, {sum(r['ref_key_match'] for r in rows)} matched the gpt-oss cache "
          f"-> {a.shards} shards in {a.out_dir}")
    for b in bad:
        print("  !", b)


if __name__ == "__main__":
    main()

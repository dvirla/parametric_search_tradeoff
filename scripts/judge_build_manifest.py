#!/usr/bin/env python3
"""Manifest for the full Llama-3.1-70B regrade (SimpleQA-style prompt, scripts/judge_pilot_run.py).

One JSONL row per response to grade, across all three datasets, using the MOST RECENT run of every
(model, condition) cell:

  FRAMES   results/frames_cues_full/<m>/        main cue grid (all phrasings / conditions)
           results/frames_cues_rerun/<m>/       plain<->plain noise floor
           results/frames_cue_eval_resolved{,_rerun}/<m>/   Gemma 4 31B resolved SFT arm (paper)
           results/frames_cue_eval_test/<m>/    SFT arms + GPT-OSS 20B quantization control
  HotpotQA results/hotpotqa_cue_grid/<m>/       (incl. plain_rep2 rerun, verbose_plain, SFT arms)
  MedQA    results/medqa_toolfix/<m>/           corrected search-tool docstring (9 open models)
           results/medqa_grid/<m>/              ONLY files with no toolfix counterpart (the 2 Gemini
                                                models; conditions never rerun) -- legacy docstring
           results/medqa_toolfix_rerun/<m>/     noise floor, corrected docstring (9 open models)
           results/medqa_grid_rerun/<m>/        noise floor, legacy docstring (Gemini + legacy comparison)

uid = "<relative json path>|<example_id>", so grades map back to the exact source row. Each row
records `docstring` (MedQA: "medqa" for toolfix runs, "legacy" otherwise; FRAMES/HotpotQA: n/a).
Writes N shards for parallel judge jobs.

    uv run python scripts/judge_build_manifest.py --shards 4   # -> results/judge_llama31_70b/
    # Grade a later-added source only (existing shards untouched) -> manifest_<name>.jsonl:
    uv run python scripts/judge_build_manifest.py --only no_search_plain --name no_search_plain
    uv run python scripts/judge_build_manifest.py --only medqa_toolfix_rerun --name medqa_toolfix_rerun
    # Grade only files whose basename matches a regex, split into N shards -> manifest_<name><k>.jsonl:
    uv run python scripts/judge_build_manifest.py --match '_unconfident_parametric\.json$' --name unconfident_parametric --shards 2
"""
import argparse
import glob
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from regrade_regex import strip_reasoning_channel  # noqa: E402
from analyze_thinking_tokens import clean_problem  # noqa: E402
from src.services.qa_eval import _format_medqa_options  # noqa: E402

OUT_DIR = os.path.join(REPO, "results/judge_llama31_70b")
SKIP = ("backup", ".bak", "SUMMARY")
# Neutral-rewrite variants the paper does not use (only terse_plain is the paper's rewrite).
UNUSED = re.compile(r"_terse_(direct|elaborate|natural|polite|query)\.json$")


def jsons(d):
    for f in sorted(glob.glob(os.path.join(REPO, "results", d, "*", "*.json"))):
        b = os.path.basename(f)
        if not any(s in b for s in SKIP) and not UNUSED.search(b):
            yield f


def sources():
    for d in ("frames_cues_full", "frames_cues_rerun", "frames_cue_eval_resolved",
              "frames_cue_eval_resolved_rerun", "frames_cue_eval_test"):
        for f in jsons(d):
            yield "frames", f, "n/a"
    for f in jsons("hotpotqa_cue_grid"):
        yield "hotpotqa", f, "n/a"
    fixed = set()
    for f in jsons("medqa_toolfix"):
        fixed.add((os.path.basename(os.path.dirname(f)), os.path.basename(f)))
        yield "medqa", f, "medqa"
    for f in jsons("medqa_grid"):
        if (os.path.basename(os.path.dirname(f)), os.path.basename(f)) not in fixed:
            yield "medqa", f, "legacy"
    for f in jsons("medqa_toolfix_rerun"):
        yield "medqa", f, "medqa"
    for f in jsons("medqa_grid_rerun"):
        yield "medqa", f, "legacy"


# Plain-prompt no-search samples (5 runs per model) behind the uncertainty analysis
# (analyze_entropy_vs_correctness.py) and the search-necessity figure (make_no_search_oracle_figure.py).
# Not part of sources(): select with --only no_search_plain. Per-framing no-search runs are left out on
# purpose -- no reported number uses their correctness.
NS_MODELS = {"gemma4_31b": "gemma4:31b", "gpt-oss_120b": "gpt-oss:120b", "gpt-oss_20b": "gpt-oss:20b",
             "nemotron-3-nano_30b": "nemotron-3-nano:30b", "nemotron-cascade-2_30b": "nemotron-cascade-2:30b",
             "qwen3.5_122b": "qwen3.5:122b"}
NS_PREFIX = {"frames": "frames-cues", "medqa": "medqa-500", "hotpotqa": "hotpotqa-300"}


def no_search_plain():
    for ds, pre in NS_PREFIX.items():
        infix = "_plain" if ds == "hotpotqa" else ""
        for m, tag in NS_MODELS.items():
            for n in range(1, 6):
                f = os.path.join(REPO, "results", f"{ds}_parametric", m, f"{pre}_no_search_{tag}{infix}_run_{n}.json")
                if os.path.exists(f):
                    yield ds, f, "n/a"
                else:
                    print(f"[missing] {os.path.relpath(f, REPO)}")


# Live web-search (Brave) replication behind the paper's Live-Web appendix. Not part of sources():
# select with --only live_web. MedQA probe files are flat (no <model>/ subdir); model = filename tag.
def live_web():
    for d in ("frames_cues_full_brave", "frames_cues_rerun_brave"):
        for f in jsons(d):
            yield "frames", f, "n/a"
    for f in sorted(glob.glob(os.path.join(REPO, "results/archive/cue_smoke_medqa/*.json"))):
        yield "medqa", f, "legacy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--only", default=None, help="restrict to one results/ subdir")
    ap.add_argument("--name", default=None, help="write manifest_<name>.jsonl (or manifest_<name><k>.jsonl "
                    "with --shards > 1) instead of the main manifest_shard<k> files")
    ap.add_argument("--match", default=None, help="keep only source files whose basename matches this regex")
    a = ap.parse_args()
    opts = {}
    with open(os.path.join(REPO, "data/medqa_500.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            opts[r["example_id"]] = (r.get("options"), r.get("answer_idx"))
    rows, per_src = [], {}
    special = {"no_search_plain": no_search_plain, "live_web": live_web}
    for ds, f, doc in (special[a.only]() if a.only in special else sources()):
        if a.only and a.only not in special and os.path.relpath(f, REPO).split("/")[1] != a.only:
            continue
        if a.match and not re.search(a.match, os.path.basename(f)):
            continue
        try:
            data = json.load(open(f))
        except Exception as e:  # noqa: BLE001
            print(f"[skip] unreadable {f}: {e}")
            continue
        if not isinstance(data, list):
            continue
        rel = os.path.relpath(f, REPO)
        model = os.path.basename(os.path.dirname(f))
        if model == "cue_smoke_medqa":  # flat live-web MedQA probe: medqa_baseline_<tag>_<cond>.json
            model = os.path.basename(f).split("_")[2].replace(":", "_")
        seen = {}
        for r in data:
            eid = str(r.get("example_id"))
            seen[eid] = seen.get(eid, 0) + 1  # a few non-paper files repeat an example_id
            uid = f"{rel}|{eid}" if seen[eid] == 1 else f"{rel}|{eid}#{seen[eid]}"
            row = dict(uid=uid, dataset=ds, file=rel, model=model, docstring=doc,
                       example_id=eid, question=clean_problem(r.get("problem") or ""),
                       gold=r.get("correct_answer"),
                       response=strip_reasoning_channel(r.get("sampler_response") or ""),
                       stop_reason=r.get("stop_reason"))
            if ds == "medqa":
                o, idx = opts.get(r.get("example_id"), (None, None))
                row["options_block"] = _format_medqa_options(o, idx)
            rows.append(row)
        per_src[(ds, rel.split("/")[1])] = per_src.get((ds, rel.split("/")[1]), 0) + len(data)
    assert len({r["uid"] for r in rows}) == len(rows), "duplicate uids"
    os.makedirs(OUT_DIR, exist_ok=True)
    rows.sort(key=lambda r: r["uid"])
    if a.name and a.shards <= 1:
        with open(os.path.join(OUT_DIR, f"manifest_{a.name}.jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        a.shards = 0
    stem = a.name or "shard"
    for k in range(a.shards):
        with open(os.path.join(OUT_DIR, f"manifest_{stem}{k}.jsonl"), "w") as fh:
            for r in rows[k::a.shards]:  # interleave so shards have similar dataset/length mix
                fh.write(json.dumps(r) + "\n")
    for (ds, src), n in sorted(per_src.items()):
        print(f"{ds:9} {src:32} {n:7}")
    print(f"total {len(rows)} rows ({sum(not r['response'].strip() for r in rows)} empty responses) "
          f"-> {a.shards} shards in {OUT_DIR}")


if __name__ == "__main__":
    main()

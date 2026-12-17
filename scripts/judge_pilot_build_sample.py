#!/usr/bin/env python3
"""Build the fixed row sample for the open-LLM-judge pilot (Llama 3.1 70B, SimpleQA-style prompt).

Draws ~1,000 already-collected responses from the paper's three cue grids (base 11-model roster
only, the 9 framings + plain, no SFT arms, no backups) and freezes them, with every existing
label, into one JSONL so the judge run is a pure function of this file:

  FRAMES   300 rows  results/frames_cues_full/<m>/*_verbose_<cond>.json   (stratified by regex label)
  HotpotQA 300 rows  results/hotpotqa_cue_grid/<m>/hotpotqa-300_baseline_<m>_<cond>.json  (by regex)
  MedQA    400 rows  results/medqa_grid/<m>/medqa-500_*_orig_<cond>.json, ONLY rows the Gemini judge
                     graded, stratified 100 per (gemini, regex) cell so the regex-vs-judge
                     disagreements -- the cases the pilot exists to adjudicate -- are well covered.

Each row: dataset, model, cond, example_id, question (prompt scaffolding stripped), gold,
response (gemma channel leakage stripped), options_block (MedQA only), regex, gemini (MedQA only).

    uv run python scripts/judge_pilot_build_sample.py   # -> results/judge_pilot/sample.jsonl
"""
import glob
import json
import os
import random
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "src"))
import cue_names as cn  # noqa: E402
from regrade_regex import grade_row, strip_reasoning_channel  # noqa: E402
from analyze_thinking_tokens import clean_problem  # noqa: E402
from src.services.qa_eval import _format_medqa_options  # noqa: E402

OUT = os.path.join(REPO, "results/judge_pilot/sample.jsonl")
CONDS = ["plain", "natural", "elaborate", "polite", "direct", "query",
         "confident_parametric", "multiturn", "searchmulti"]
ROSTER = set(cn.MODEL_ORDER)
SEED = 0


def files(dataset):
    for m in sorted(ROSTER):
        for c in CONDS:
            if dataset == "frames":
                pat = f"results/frames_cues_full/{m}/frames-cues_baseline_*_verbose_{c}.json"
            elif dataset == "hotpotqa":
                pat = f"results/hotpotqa_cue_grid/{m}/hotpotqa-300_baseline_*_{c}.json"
            else:
                pat = f"results/medqa_grid/{m}/medqa-500_baseline_*_orig_{c}.json"
            fs = [f for f in glob.glob(os.path.join(REPO, pat)) if "backup" not in f]
            if len(fs) == 1:
                yield m, c, fs[0]


def medqa_options():
    out = {}
    with open(os.path.join(REPO, "data/medqa_500.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            out[r["example_id"]] = (r.get("options"), r.get("answer_idx"))
    return out


def rows(dataset, opts):
    for m, c, f in files(dataset):
        for r in json.load(open(f)):
            if str(r.get("stop_reason") or "None") not in ("None", ""):
                continue  # truncated / errored rows are not gradeable answers
            resp = strip_reasoning_channel(r.get("sampler_response") or "")
            if not resp.strip():
                continue
            g = grade_row(r)
            row = dict(dataset=dataset, model=m, cond=c, example_id=str(r["example_id"]),
                       question=clean_problem(r.get("problem") or ""), gold=r.get("correct_answer"),
                       # NOT g["llm_correct"]: grade_row coerces an ungraded None to False.
                       response=resp, regex=bool(g["regex_strict"]),
                       gemini=r.get("sampler_correct") if isinstance(r.get("sampler_correct"), bool) else None)
            if dataset == "medqa":
                o, idx = opts.get(r["example_id"], (None, None))
                row["options_block"] = _format_medqa_options(o, idx)
            yield row


def main():
    rng = random.Random(SEED)
    opts = medqa_options()
    sample = []
    for ds, n in (("frames", 300), ("hotpotqa", 300)):
        pool = list(rows(ds, opts))
        for lab in (True, False):
            cell = [r for r in pool if r["regex"] == lab]
            sample += rng.sample(cell, min(n // 2, len(cell)))
        print(f"{ds}: pool {len(pool)}")
    pool = [r for r in rows("medqa", opts) if r["gemini"] is not None and r["options_block"]]
    print(f"medqa: judge-graded pool {len(pool)}")
    for gl in (True, False):
        for rl in (True, False):
            cell = [r for r in pool if bool(r["gemini"]) == gl and r["regex"] == rl]
            sample += rng.sample(cell, min(100, len(cell)))
            print(f"  gemini={gl} regex={rl}: {len(cell)} available")
    for i, r in enumerate(sample):
        r["uid"] = i
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        for r in sample:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(sample)} rows -> {OUT}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Join the Llama-3.1-70B judge grades (results/judge_llama31_70b/grades_*.jsonl) back onto
their source rows, next to the existing labels -- nothing in the source result files is modified.

Writes results/judge_llama31_70b/per_row.csv with one row per graded response:
  dataset, source (results subdir), model, file, cond, example_id, docstring, stop_reason,
  search_calls (raw sampler_search_calls), judge (CORRECT / INCORRECT / NOT_ATTEMPTED / ''),
  judge_correct (1/0, '' if unparsed), regex (paper's strict SQuAD-normalized match, 1/0),
  gemini (existing sampler_correct LLM-judge label, 1/0, '' if never graded)

    uv run python scripts/judge_merge.py
"""
import csv
import glob
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from regrade_regex import grade_row  # noqa: E402

D = os.path.join(REPO, "results/judge_llama31_70b")


def cond_of(path):
    b = os.path.basename(path)[:-5]
    m = re.search(r"_((?:orig|verbose|terse)_.+|epi_strong_.+)$", b)
    if m:
        return m.group(1)
    return b.rsplit("_", 1)[-1] if "_baseline_" not in b else b.split("_baseline_", 1)[1].split("_", 1)[-1]


def main():
    grades = {}
    for f in glob.glob(os.path.join(D, "grades_*.jsonl")):
        for line in open(f):
            g = json.loads(line)
            grades[g["uid"]] = g["label"]
    manifest = {}
    for f in glob.glob(os.path.join(D, "manifest_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            manifest[r["uid"]] = (r["file"], r["dataset"], r["docstring"], r["model"])
    files = sorted({v[0] for v in manifest.values()})
    out = os.path.join(D, "per_row.csv")
    n = missing = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "source", "model", "file", "cond", "example_id", "docstring", "stop_reason",
                    "search_calls", "judge", "judge_correct", "regex", "gemini"])
        for rel in files:
            data = json.load(open(os.path.join(REPO, rel)))
            seen = {}
            for r in data:
                eid = str(r.get("example_id"))
                seen[eid] = seen.get(eid, 0) + 1
                uid = f"{rel}|{eid}" if seen[eid] == 1 else f"{rel}|{eid}#{seen[eid]}"
                if uid not in manifest:
                    continue
                _, ds, doc, model = manifest[uid]
                lab = grades.get(uid)
                if uid not in grades:
                    missing += 1
                sc = r.get("sampler_correct")
                w.writerow([ds, rel.split("/")[1], model, rel, cond_of(rel), eid, doc, r.get("stop_reason"),
                            r.get("sampler_search_calls"), lab or "",
                            "" if lab is None else int(lab == "CORRECT"),
                            int(bool(grade_row(r)["regex_strict"])),
                            "" if not isinstance(sc, bool) else int(sc)])
                n += 1
    print(f"wrote {n} rows ({missing} without a grade) -> {out}")


if __name__ == "__main__":
    main()

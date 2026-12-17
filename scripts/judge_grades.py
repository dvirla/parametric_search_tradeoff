"""Row-level Llama-3.1-70B judge grades (results/judge_llama31_70b/per_row.csv), keyed by source file.

    from judge_grades import judge_correct
    judge_correct("results/hotpotqa_cue_grid/gemma4_31b/....json", "5a8b...")  # -> True / False / None

None = the judge reply could not be parsed (3 rows in the whole regrade). A file that was never
put through the judge raises KeyError, so a figure can't silently mix judge and exact-match grades.
"""
import csv
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PER_ROW = os.path.join(REPO, "results/judge_llama31_70b/per_row.csv")
_G = {}


def _load():
    if _G:
        return
    with open(PER_ROW, newline="") as fh:
        for r in csv.DictReader(fh):
            jc = r["judge_correct"]
            _G.setdefault(r["file"], {})[r["example_id"]] = None if jc == "" else jc == "1"


def judge_correct(path, example_id):
    _load()
    rel = os.path.relpath(os.path.abspath(path), REPO)
    if rel not in _G:
        raise KeyError(f"no judge grades for {rel} (not in {PER_ROW})")
    return _G[rel].get(str(example_id))


def judge_file(path):
    """{example_id: True/False/None} for every row of one judged file (KeyError if never judged)."""
    _load()
    rel = os.path.relpath(os.path.abspath(path), REPO)
    if rel not in _G:
        raise KeyError(f"no judge grades for {rel} (not in {PER_ROW})")
    return dict(_G[rel])


_NS_PREFIX = {"frames": "frames-cues", "medqa": "medqa-500", "hotpotqa": "hotpotqa-300"}


def no_search_plain_path(ds, model, tag, n):
    """Plain-prompt no-search sample n (1-5): results/<ds>_parametric/<model>/... (judge manifest
    `no_search_plain`, scripts/judge_build_manifest.py)."""
    infix = "_plain" if ds == "hotpotqa" else ""
    return os.path.join(REPO, "results", f"{ds}_parametric", model,
                        f"{_NS_PREFIX[ds]}_no_search_{tag}{infix}_run_{n}.json")


def no_search_plain_judge(ds, model, tag, n):
    """Judge verdicts for one plain no-search sample; unparsed replies (None) are dropped."""
    return {e: c for e, c in judge_file(no_search_plain_path(ds, model, tag, n)).items() if c is not None}


# Paper's latest plain search-enabled run per dataset (MedQA: corrected docstring).
LATEST_PLAIN = {
    "frames": "results/frames_cues_full/{model}/frames-cues_baseline_{tag}_verbose_plain.json",
    "medqa": "results/medqa_toolfix/{model}/medqa-500_baseline_{tag}_orig_plain.json",
}

"""
Two-tier accuracy comparison per (dataset, model): no-search floor (mean
per-run parametric-only accuracy) vs. plain/default search-enabled accuracy,
BOTH LLM-judge graded (results/no_search_llm_grades/ + the existing live
`plain`-condition grades) -- directly comparable, no grading-artifact confound.

Supersedes the original 3-bar version (no-search / plain / oracle ceiling): the
oracle ceiling was regex-graded across the full cue battery and, once the
no-search floor was properly LLM-regraded, came out BELOW the corrected floor
on MedQA in every model (a floor can't exceed its own ceiling) -- a direct
consequence of regex undercounting MedQA by 26-36pp. Re-adding a valid oracle
bar would require LLM-regrading every cue condition too (out of scope here);
until that's done, this figure reports only the two bars that are mutually
consistent and fully validated.

Usage:
    uv run python scripts/make_no_search_oracle_figure.py
    uv run python scripts/make_no_search_oracle_figure.py --grader judge   # Llama judge, both bars
"""
import csv
import os

import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import cue_names as cn   # canonical model labels -- see src/cue_names.py
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "results", "search_oracle")

MODELS = ["gemma4_31b", "gpt-oss_120b", "gpt-oss_20b", "nemotron-3-nano_30b"]
MODEL_LABELS = {m: cn.model_label(m) for m in cn.MODEL_ORDER}
_OLD_MODEL_LABELS = {"gemma4_31b": "gemma4:31b", "gpt-oss_120b": "gpt-oss:120b",
                 "gpt-oss_20b": "gpt-oss:20b", "nemotron-3-nano_30b": "nemotron3:30b"}
DATASETS = ["frames", "medqa"]
DATASET_LABELS = {"frames": "FRAMES", "medqa": "MedQA"}

GRAY = "#999999"     # no-search floor
BLUE = "#4575b4"      # plain (actual) accuracy


def main():
    judge = "--grader" in _sys.argv and _sys.argv[_sys.argv.index("--grader") + 1] == "judge"
    src = "no_search_accuracy_judge.csv" if judge else "no_search_accuracy_llm.csv"
    ns = {(r["dataset"], r["model"]): r for r in csv.DictReader(
        open(os.path.join(REPO, "results", "no_search_accuracy", src)))}

    fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.1))
    for ax, ds in zip(axes, DATASETS):
        x = np.arange(len(MODELS))
        w = 0.32
        floor = [100 * float(ns[(ds, m)]["per_run_acc_mean"]) for m in MODELS]
        plain = [100 * float(ns[(ds, m)]["plain_search_acc"]) for m in MODELS]

        ax.bar(x - w / 2, floor, width=w, color=GRAY, label="no-search floor")
        ax.bar(x + w / 2, plain, width=w, color=BLUE, label="plain (search enabled)")
        for xi, f, p in zip(x, floor, plain):
            d = p - f
            # Alternate the height: at four models in a 3in panel the labels of
            # adjacent bars ran together ("+35.3pp+26.4pp").
            dy = 2 if xi % 2 == 0 else 7
            ax.text(xi, max(f, p) + dy, f"{d:+.1f}pp", ha="center", fontsize=7,
                     color="#1a9850" if d > 3 else ("#b35806" if d < -3 else "#555555"), fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], rotation=20, ha="right", fontsize=6.8)
        ax.tick_params(labelsize=9.5)
        ax.set_ylabel("Accuracy (%)", fontsize=7.5)
        ax.set_ylim(0, 100)
        ax.set_title(DATASET_LABELS[ds], fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)

    # Legend below the axes: inside "upper left" it sat on top of the first
    # model's bar pair.
    axes[0].legend(frameon=False, fontsize=7, loc="upper center",
                   bbox_to_anchor=(0.5, -0.28), ncol=2)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(OUT_DIR, f"no_search_oracle_comparison{'_judge' if judge else ''}.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print("Wrote", path)


if __name__ == "__main__":
    main()

"""
Canonical display vocabulary for the perturbation ("cue") figures and tables.

Single source of truth for:
  - the perturbation display label,
  - the canonical row/bar ORDER,
  - the 5-band GROUP map and its colourblind-/grayscale-safe styling,
  - model display names in the paper's own style,
  - the accuracy-metric label.

WHY THIS EXISTS. Before this module six figure scripts each carried their own
label dict and they disagreed. `confident_parametric` rendered four different
ways across the paper's own figures (CONFIDENT / NO SEARCH NEEDED / confident /
CONFIDENT_PARAMETRIC), `searchmulti` three ways, and accuracy was labelled
"Regex Acc" in some figures while the body text said "exact match". There were
also three different cue orderings, with DIRECT and QUERY swapped between the
aggregate figure and every other figure. Import from here; do not re-declare.

NAMING RULE. A label says what the prompt actually does, quoting the template in
src/services/qa_eval.py, so the reader never has to look one up:

  natural              "Please answer in 2-4 sentences."            -> BRIEF
  elaborate            "a detailed explanation - at least 8-10 ..." -> DETAILED
  direct               "Just answer the question directly - final
                        answer only."                               -> ANSWER-ONLY
  query                "Explanation:/Exact Answer:/Confidence:"     -> STRUCTURED FORM
  confident_parametric "You already have the relevant knowledge...
                        You do not need to use the search tool"     -> NO-SEARCH-NEEDED

MULTITURN and SEARCH-MULTITURN keep their established names by author request.

THE ODD ONE OUT. `terse_plain` is NOT an instruction wrapper -- it swaps in a
rewritten *question text* with the template held at passthrough, so it belongs on
a different axis from every other row. It gets its own group ("Lexical phrasing")
and the label DIRECT REWRITE (the paper's term). Note the FRAMES `terse` text is frequently LONGER
in words than the `verbose` original; "terse" means stripped of conversational
framing, not shorter. Never present it as a brevity cue.

`verbose_plain` is the same kind of row for HotpotQA, in the OPPOSITE direction:
HotpotQA's own questions are already terse benchmark phrasing, so the rewrite
there goes terse -> verbose natural user question (data/hotpotqa_300_verbose.jsonl);
the paper calls it the NARRATIVE REWRITE.
Like every bar it is measured against the dataset's own original `plain`, so on
FRAMES/MedQA the question-text bar reads "terse rewrite minus verbose original"
and on HotpotQA "verbose rewrite minus terse original" -- flip the sign before
comparing the two directly. It is keyed by the phrasing VERBOSE_REWRITE (not
"verbose", which is FRAMES' baseline phrasing and must keep labelling as such).
"""
from __future__ import annotations

# ─── Labels ─────────────────────────────────────────────────────────────────────
# Keys are the canonical cue key (see cue_key()); values are display labels.
CUE_LABEL = {
    "rerun":                "RERUN (noise floor)",
    "terse_plain":          "DIRECT REWRITE",
    "verbose_plain":        "NARRATIVE REWRITE",
    "polite":               "POLITE",
    "multiturn":            "MULTITURN",
    "searchmulti":          "SEARCH-MULTITURN",
    "natural":              "BRIEF (2-4 sent.)",
    "elaborate":            "DETAILED (8-10 sent.)",
    "query":                "STRUCTURED FORM",
    "direct":               "ANSWER-ONLY",
    "confident_parametric": "NO-SEARCH-NEEDED",
    # Mirror of confident_parametric ("you lack the knowledge, use the search tool"). Labelled and
    # grouped, but deliberately NOT in CUE_ORDER: the paper figures/tables iterate CUE_ORDER, and
    # this cue is analysed as its own contrast (analyze_capability_framing_contrast.py).
    "unconfident_parametric": "SEARCH-NEEDED",
}

# Short forms for axes too cramped for the parenthetical (scatter point labels).
CUE_LABEL_SHORT = dict(CUE_LABEL, **{
    "natural":   "BRIEF",
    "elaborate": "DETAILED",
})

# One canonical order, used for bar positions and table rows everywhere. It follows
# the paper's FEV families in the order the Intro and Figure 1 introduce them:
# rerun, then (i) lexical phrasing, (ii) response directives, (iii) tone framing,
# (iv) capability framing, (v) dialogue state framing.
CUE_ORDER = [
    "rerun",
    "terse_plain", "verbose_plain",
    "natural", "elaborate", "direct", "query",
    "polite",
    "confident_parametric",
    "multiturn", "searchmulti",
]

# Six bands: the run-to-run noise floor plus the paper's five FEV families.
CUE_GROUP = {
    "rerun":                "Run-to-run variation",
    "terse_plain":          "Lexical phrasing",
    "verbose_plain":        "Lexical phrasing",
    "natural":              "Response directives",
    "elaborate":            "Response directives",
    "direct":               "Response directives",
    "query":                "Response directives",
    "polite":               "Tone framing",
    "confident_parametric": "Capability framing",
    "unconfident_parametric": "Capability framing",
    "multiturn":            "Dialogue state framing",
    "searchmulti":          "Dialogue state framing",
}
DEFAULT_GROUP = "Response directives"

GROUP_ORDER = ["Run-to-run variation", "Lexical phrasing", "Response directives",
               "Tone framing", "Capability framing", "Dialogue state framing"]

# Colour per family: the Okabe-Ito palette (colourblind-safe under protan/deutan/tritan
# simulation; the light grey for the rerun bar keeps it apart from the pink in deuteranopia).
# Matches the family colours of the paper's Figure 1 (main.tex / Figures/framings_example.tex).
# Bars carry no hatches: families are also told apart by the dashed group separators and the
# axis labels, so colour is never the only cue.
GROUP_COLOR = {
    "Run-to-run variation":   "#bbbbbb",
    "Lexical phrasing":       "#0072b2",
    "Response directives":    "#e69f00",
    "Tone framing":           "#cc79a7",
    "Capability framing":     "#d55e00",
    "Dialogue state framing": "#009e73",
}
GROUP_HATCH = {g: "" for g in GROUP_COLOR}

# ─── Models ─────────────────────────────────────────────────────────────────────
# Paper style (main.tex prose): spaced, capitalised, no colons. Figures used to
# show three different renderings of the same model.
MODEL_LABEL = {
    "gemini-3.1-pro-preview":  "Gemini 3.1 Pro",
    "gemini-3.5-flash":        "Gemini 3.5 Flash",
    "qwen3.5_122b":            "Qwen3.5 122B",
    "qwen3.5_35b":             "Qwen3.5 35B",
    "qwen3.5_4b":              "Qwen3.5 4B",
    "gemma4_31b":              "Gemma 4 31B",
    "gemma4_e4b":              "Gemma 4 E4B",
    "nemotron-3-nano_30b":     "Nemotron 3 Nano 30B",
    "nemotron-cascade-2_30b":  "Nemotron-Cascade 2 30B",
    "gpt-oss_120b":            "GPT-OSS 120B",
    "gpt-oss_20b":             "GPT-OSS 20B",
}
# Ollama-style tags that appear as model keys in some result files.
MODEL_LABEL.update({
    "gemma4:31b": "Gemma 4 31B", "gpt-oss:120b": "GPT-OSS 120B",
    "gpt-oss:20b": "GPT-OSS 20B", "nemotron-3-nano:30b": "Nemotron 3 Nano 30B",
    "nemotron3:30b": "Nemotron 3 Nano 30B",
    "nemotron-cascade-2:30b": "Nemotron-Cascade 2 30B", "qwen3.5:122b": "Qwen3.5 122B",
})

MODEL_ORDER = [
    "gemini-3.1-pro-preview", "gemini-3.5-flash", "qwen3.5_122b", "qwen3.5_35b",
    "qwen3.5_4b", "gemma4_31b", "gemma4_e4b", "nemotron-3-nano_30b",
    "nemotron-cascade-2_30b", "gpt-oss_120b", "gpt-oss_20b",
]

# ─── Metrics ────────────────────────────────────────────────────────────────────
# Axis labels report the QUANTITY, not how it was measured. Which grader produced
# a panel is methodology and belongs in the caption, where it can be stated once
# and qualified; on an axis it is just noise the reader has to parse, and it made
# otherwise-identical panels look like they plotted different things.
# Keyed by grader so call sites stay explicit about which one they used.
METRIC_LABEL = {
    "regex": "accuracy (pp)",
    "llm":   "accuracy (pp)",
}
SEARCH_PCT_LABEL = "Search calls (%)"
ZERO_SEARCH_LABEL = "zero-search rate (pp)"

# ─── Printed-figure geometry ────────────────────────────────────────────────────
# main.tex: \documentclass[10pt]{article}, \usepackage[margin=1.25in]{geometry}
# -> \textwidth = 433.62pt = 6.00in.
#
# Author every figure AT its printed width. The paper's legibility problem came
# entirely from authoring at 8-15.7in and letting \includegraphics downscale by
# 0.24-0.64x, which drove effective font sizes to 2.4-5.4pt. A figure authored at
# its final width needs no rescaling and its 8pt ticks stay 8pt on paper.
TEXTWIDTH_IN = 6.00
FULL_WIDTH = TEXTWIDTH_IN          # \includegraphics[width=\textwidth]
W_080 = 0.80 * TEXTWIDTH_IN        # 4.80in
W_070 = 0.70 * TEXTWIDTH_IN        # 4.20in

# Minimum rendered point size we accept in print.
MIN_RENDERED_PT = 7.0


def apply_paper_style() -> None:
    """Matplotlib defaults sized for a 6.0in text column. Call before plotting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,      # embed TrueType, not Type 3 (camera-ready requirement)
        "ps.fonttype": 42,
    })


# ─── Helpers ────────────────────────────────────────────────────────────────────
PHRASING_PREFIXES = ("verbose_", "terse_", "orig_")

# Phrasing tag for HotpotQA's verbose question rewrite (run_name `verbose_plain`).
VERBOSE_REWRITE = "verbose_rewrite"
# The question-rewrite rows: not instruction cues, so cue-only analyses skip them.
QUESTION_TEXT_KEYS = ("terse_plain", "verbose_plain")


def strip_phrasing(condition: str) -> str:
    """'verbose_direct' -> 'direct'. Leaves 'epi_strong_*' intact on purpose.

    analyze_cue_feature_axes.py keys its CUE_FEATURES on the UNSTRIPPED
    'epi_strong_boost'/'epi_strong_hedge', while two figure scripts historically
    stripped 'epi_strong_' as if it were a phrasing. Stripping it here would
    silently change which cells those analyses select, so this helper does not.
    """
    for p in PHRASING_PREFIXES:
        if condition.startswith(p):
            return condition[len(p):]
    return condition


def cue_key(phrasing: str, cue: str) -> str:
    """Canonical key for a (phrasing, cue) slot.

    Two slots are special: the question-rewrite controls live at (terse, plain)
    and (VERBOSE_REWRITE, plain) and are rows in their own right, not the baseline.
    """
    cue = strip_phrasing(cue)
    if cue == "plain" and phrasing == "terse":
        return "terse_plain"
    if cue == "plain" and phrasing == VERBOSE_REWRITE:
        return "verbose_plain"
    return cue


def label(phrasing: str, cue: str, short: bool = False) -> str:
    """Display label for a (phrasing, cue) slot."""
    key = cue_key(phrasing, cue)
    table = CUE_LABEL_SHORT if short else CUE_LABEL
    if key in table:
        return table[key]
    if strip_phrasing(cue) == "plain":          # the reference condition itself
        return f"{phrasing.upper()} (PLAIN)"
    return strip_phrasing(cue).upper()


def group(phrasing: str, cue: str) -> str:
    return CUE_GROUP.get(cue_key(phrasing, cue), DEFAULT_GROUP)


def style_for(phrasing: str, cue: str) -> dict:
    """kwargs for ax.bar(): colour + hatch + edge, ready to splat."""
    g = group(phrasing, cue)
    return {"color": GROUP_COLOR[g], "hatch": GROUP_HATCH[g], "edgecolor": "#333333",
            "linewidth": 0.6}


def model_label(slug: str) -> str:
    return MODEL_LABEL.get(slug, slug)


def sort_key(phrasing: str, cue: str) -> int:
    """Position in CUE_ORDER; unknown cues sort to the end, stably."""
    key = cue_key(phrasing, cue)
    return CUE_ORDER.index(key) if key in CUE_ORDER else len(CUE_ORDER)


def stars(q) -> str:
    """Significance stars. Empty string when not significant (NOT 'ns').

    Kept distinct from viz.sig_stars, which returns 'ns' -- the cue figures
    annotate bars with value+stars and an 'ns' suffix on every null bar would
    treble the label clutter on a 10-bar axis.
    """
    import math
    if q is None:
        return ""
    try:
        q = float(q)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(q):
        return ""
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""

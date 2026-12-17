---
name: project_hotpotqa_verbose_plain
description: HotpotQA terse-vs-verbose phrasing axis — verbose paraphrase set built + audited 2026-09-28, verbose_plain launched for 11 models; originals = terse plain
metadata:
  type: project
---

Branch `hotpotqa-verbose-paraphrase` (off master, uncommitted as of 2026-09-28).

**Design (user decisions):** verbose = FRAMES-original style (first-person, conversational, with
motivation), NOT register-neutral padding. No length target — only no-leak + unchanged
information need matter. Only ONE new condition, `verbose_plain` (plain passthrough template over
the verbose dataset); the original hotpotqa-300 questions ARE the terse `plain` arm. No other cues.

**Data:** `data/hotpotqa_300_verbose.jsonl` (gitignored — scp to remotes by hand), built by
`scripts/paraphrase_hotpotqa_verbose.py` with gemini-3-flash-preview as rewriter AND judge
(matches the MedQA terse rewriter). Audit = `HotpotqaVerboseAudit` (equivalent, no bridge leak,
no answer leak, no added facts incl. implied presuppositions, natural-verbose register); judge sees
HotpotQA gold supporting facts. 300/300 pass (218 first try). Median 15 -> 69 words. User reviewed
manually and approved. Registered as dataset `hotpotqa-300-verbose`; driver
`run_hotpotqa_cue_experiment.sh` got a COND_DATASET map (`verbose_plain` -> that dataset).

**Launch 2026-09-28:** Athena jobs 164520-164523 (nemotron-3-nano:30b, nemotron-cascade-2:30b,
qwen3.5:122b, gpt-oss:120b; 120B+ on `rtx6k-shared,h200-shared`). Gemini (gemini-3.1-pro-preview,
gemini-3.5-flash) run LOCALLY — they had NO HotpotQA results at all, so they run `plain` AND
`verbose_plain`. srv3 was unreachable (sshd hangs at banner), so at the user's request its 5 models (qwen3.5:35b,
gpt-oss:20b, qwen3.5:4b, gemma4:31b, gemma4:e4b) went to Athena too (jobs 164559-164563). Results ->
results/hotpotqa_cue_grid/<slug>/ ON ATHENA (Gemini ones local).

**Pitfall — the job file's default partition list omits rtx6k-shared.** The ~30B jobs sat at
(Priority) while n318's rtx6k GPUs were free; `scontrol update JobId=.. Partition=rtx6k-shared,...`
on the pending jobs started them immediately. QoS 4d_1g = max 8 jobs/user.

**Why/how to apply:** terse `plain` for 120B/122B ran on srv3 (ollama 0.22.0) while verbose runs
on Athena (0.18.2 container) — a runtime confound the user accepted by allowing Athena for them.
The same confound now applies to ALL 7 models whose terse plain ran on srv3 (only the nemotrons are runtime-matched); state it when reporting the contrast. See [[project_hotpotqa_cue_grid_launch]].

**COMPLETE 2026-09-29:** all 11 models 300/300 verbose_plain (+ Gemini plain), synced to local
results/hotpotqa_cue_grid/. gemini-3.5-flash died at 291 when the local machine slept; the user
wants runs on REMOTES, not the local machine — finished on Athena as a GPU-free job
(`--qos=4h_0g --gres=none --mem=16G`; the job file's 32G default violates that QoS). Raw mean
search terse->verbose is small/mixed (e.g. nemotron-nano 1.50->2.12, gpt-oss:20b 2.13->2.63,
gemma4:31b 2.14->1.85); no significance test run yet.

**Analysis wired in 2026-09-29.** User: ollama-version differences are negligible (drop that
caveat). grade_hotpotqa_regex.py now globs `hotpotqa-300-verbose_*` too; cue_names has
`verbose_plain` = VERBOSE REWRITE (Question text group, phrasing tag `cn.VERBOSE_REWRITE`, NOT
"verbose" which is FRAMES' baseline). Aggregate HotpotQA panel: VERBOSE REWRITE +6% search,
+1.1pp EM, n=11, not significant; all other bars byte-identical to before.
**Pitfalls fixed:** (1) scripts that do `strip_phrasing(run_name)` turn verbose_plain into
`plain` and double the baseline — filter it out with plain_rep2; (2) `glob("*_plain.json")` in a
HotpotQA model dir now also matches `..._verbose_plain.json` and fs[0] may pick it.

**Gemini full cue grid launched 2026-09-29** (user request): both Gemini models x the 8 other
cues + plain_rep2 on original hotpotqa-300, Athena jobs 164650-164667 (4h_0g, gres=none, 16G,
4 workers; QoS caps 10 running). Results on Athena under results/hotpotqa_cue_grid/gemini*/ —
sync back, rerun grade_hotpotqa_regex.py + both figure scripts, and drop the "Gemini only in
VERBOSE REWRITE bar / 9-model cue bars" wording in make_aggregate_cue_tradeoff_figure.py.

**Gemini grid DONE + folded in 2026-09-29.** All 18 jobs 300/300; HotpotQA panel is now the full
11-model roster. **Pitfall:** grade_hotpotqa_regex.py's file_is_legacy() heuristic (min>=1 =>
pre-fix) misfires on models that ALWAYS search — both Geminis have 0/300 zero-search rows even on
plain, so it double-subtracted the searchmulti history call. Fixed with KNOWN_POST_FIX_MODELS;
any future always-searching model run post-fix must be added there.

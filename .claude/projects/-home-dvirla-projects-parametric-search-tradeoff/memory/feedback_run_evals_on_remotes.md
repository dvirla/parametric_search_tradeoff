---
name: feedback_run_evals_on_remotes
description: Run experiment/eval jobs on srv3 or Athena, never on the local machine — even API-only (Gemini) runs that need no GPU
metadata:
  type: feedback
---

Launch eval runs on the remotes (srv3 / Athena), not the local laptop — including API-only models
like Gemini that need no compute.

**Why:** 2026-09-28 I ran the Gemini HotpotQA verbose_plain runs locally while srv3 was down; the
local machine slept overnight and killed gemini-3.5-flash at 291/300. When I started resuming it
locally the user interrupted: "no, run it on remote".

**How to apply:** if srv3 is unreachable, use Athena. For API-only models submit a GPU-free job:
`sbatch --qos=4h_0g --gres=none --mem=16G ...` (the cue job file's default 32G violates 4h_0g).
Local machine is for code edits, dry runs, and analysis only. Related: [[feedback_no_cloud_smoke_tests]],
[[project_hotpotqa_verbose_plain]].

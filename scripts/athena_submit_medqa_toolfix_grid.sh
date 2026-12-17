#!/usr/bin/env bash
# Submit the full MedQA corrected-tool-description grid (scripts/athena_medqa_toolfix_eval.job).
# Per model: the 10 MedQA framings (9 orig_* + terse_plain, the phrasing contrast vs orig_plain; the
# other terse_* framings and the searchmulti2/3 round-count
# ablations are not part of it), minus any missing from results/medqa_grid for that model and the
# cells already done in results/medqa_toolfix, split into chunks of CHUNK conditions (one GPU job
# each; chunks write different files in the same dir). Only models whose CURRENT ollama weights match
# the paper's runs by digest (gemma4:31b / gemma4:e4b were repackaged upstream with an MTP draft model
# and are excluded). HOLD_MODELS are submitted held (scontrol release after their pull finishes).
#   DRYRUN=1 bash scripts/athena_submit_medqa_toolfix_grid.sh
set -euo pipefail
cd "$(dirname "$0")/.."
CHUNK="${CHUNK:-5}"
HOLD_MODELS="${HOLD_MODELS:-nemotron-3-nano:30b}"
ALL="orig_plain orig_confident_parametric orig_direct orig_elaborate orig_natural orig_polite orig_query orig_multiturn orig_searchmulti terse_plain"
declare -A SKIP=(  # conditions missing from the legacy grid for that model, or already rerun
  [gpt-oss:20b]="orig_plain orig_confident_parametric"
  [gpt-oss:120b]="orig_plain orig_confident_parametric"
  [qwen3.5:35b]="orig_plain orig_confident_parametric"
  [nemotron-cascade-2:30b]="orig_plain orig_confident_parametric"
  [qwen3.5:122b]=""
  [qwen3.5:4b]=""
  [nemotron-3-nano:30b]=""
)
for model in gpt-oss:20b gpt-oss:120b qwen3.5:35b nemotron-cascade-2:30b qwen3.5:122b qwen3.5:4b nemotron-3-nano:30b; do
  conds=()
  for c in $ALL; do [[ " ${SKIP[$model]} " == *" $c "* ]] || conds+=("$c"); done
  part=()
  # 81 GB / 65 GB: need H200 or RTX 6000 (a100-public also has 40 GB A100s: gpt-oss:120b landed there, offloaded 20/37 layers, timed out for 46 h)
  [[ "$model" == "qwen3.5:122b" || "$model" == "gpt-oss:120b" ]] && part=(--partition=h200-shared,rtx6k-shared)
  hold=(); [[ " $HOLD_MODELS " == *" $model "* ]] && hold=(--hold)
  for ((i=0; i<${#conds[@]}; i+=CHUNK)); do
    chunk="${conds[*]:i:CHUNK}"
    cmd=(sbatch --parsable "${part[@]}" "${hold[@]}" --job-name="mq_${model%%:*}" --export=ALL,MODEL="$model",CONDITIONS="$chunk" scripts/athena_medqa_toolfix_eval.job)
    if [[ "${DRYRUN:-0}" == 1 ]]; then echo "${cmd[*]}"; else echo "$model | $chunk | job $("${cmd[@]}")"; fi
  done
done

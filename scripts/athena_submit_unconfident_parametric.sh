#!/usr/bin/env bash
# Submit the unconfident_parametric cue ("you do not have the relevant knowledge ... you need to use
# the search tool") on Athena: one job per (model, dataset), into the SAME dirs as each dataset's
# plain/confident_parametric baseline so analyze_capability_framing_contrast.py pairs them.
#   FRAMES   athena_frames_confident_parametric_eval.job  CONDITION=verbose_unconfident_parametric -> results/frames_cues_full
#   MedQA    athena_medqa_toolfix_eval.job                CONDITIONS=orig_unconfident_parametric  -> results/medqa_toolfix (corrected docstring)
#   HotpotQA athena_hotpotqa_cue_eval.job                 CONDITIONS=unconfident_parametric        -> results/hotpotqa_cue_grid (hotpotqa-300)
# All three drivers use the LOCAL BM25 index. BRAVE_API_KEY is exported EMPTY so an accidental
# Brave route raises instead of spending credits (load_dotenv() does not override an existing var).
# gemma4:31b / gemma4:e4b are NOT here: their original builds only survive on nlp-srv3.
#   DRYRUN=1 bash scripts/athena_submit_unconfident_parametric.sh
#   MODELS="qwen3.5:4b" DATASETS="frames" bash scripts/athena_submit_unconfident_parametric.sh
set -euo pipefail
cd "$(dirname "$0")/.."
read -r -a MODELS_ARR <<< "${MODELS:-gpt-oss:20b gpt-oss:120b nemotron-3-nano:30b nemotron-cascade-2:30b qwen3.5:4b qwen3.5:35b qwen3.5:122b}"
read -r -a DATASETS_ARR <<< "${DATASETS:-frames medqa hotpotqa}"
DRYRUN="${DRYRUN:-0}"

# Same per-model settings as athena_submit_hotpotqa_cue_grid.sh.
partition_for() { case "$1" in qwen3.5:122b|gpt-oss:120b) echo "rtx6k-shared,h200-shared" ;; *) echo "" ;; esac; }
workers_for()   { case "$1" in qwen3.5:122b) echo 1 ;; gpt-oss:120b) echo 2 ;; qwen3.5:4b) echo 6 ;; *) echo 4 ;; esac; }

for model in "${MODELS_ARR[@]}"; do
  part="$(partition_for "$model")"; w="$(workers_for "$model")"; short="$(echo "${model}" | tr ':.' '__')"
  for ds in "${DATASETS_ARR[@]}"; do
    # 4d_1g (8 concurrent/user) with a 48h wall: this cue is expected to RAISE search volume, so the
    # confident_parametric footprint (12h_4g / 6h, sized for a search-suppressing cue) is too tight.
    # --nodes=1: Athena now rejects jobs without a fixed node count ("proportional resources").
    args=(--parsable --nodes=1 --qos=4d_1g --time=48:00:00 --job-name="unc_${ds}_${short}")
    [[ -n "$part" ]] && args+=(--partition="$part")
    case "$ds" in
      frames)   job=scripts/athena_frames_confident_parametric_eval.job
                exp="ALL,BRAVE_API_KEY=,MODEL=${model},CONDITION=verbose_unconfident_parametric,BACKEND=local,NUM_WORKERS=${w},OLLAMA_PARALLEL=${w}" ;;
      medqa)    job=scripts/athena_medqa_toolfix_eval.job
                exp="ALL,BRAVE_API_KEY=,MODEL=${model},CONDITIONS=orig_unconfident_parametric,RESULTS_ROOT=results/medqa_toolfix" ;;
      hotpotqa) job=scripts/athena_hotpotqa_cue_eval.job
                exp="ALL,BRAVE_API_KEY=,MODEL=${model},DATASET=hotpotqa-300,CONDITIONS=unconfident_parametric,NUM_WORKERS=${w},RESULTS_ROOT=results/hotpotqa_cue_grid" ;;
      *) echo "unknown dataset $ds"; exit 1 ;;
    esac
    cmd=(sbatch "${args[@]}" --export="$exp" "$job")
    if [[ "$DRYRUN" == "1" ]]; then echo "${cmd[*]}"; else echo "$model | $ds | job $("${cmd[@]}")"; fi
  done
done

#!/bin/bash
# nlp-srv3 driver: unconfident_parametric cue for the gemma4 models, whose ORIGINAL builds
# (gemma4:31b model layer 280af6832eca) only survive in srv3's ollama store. The other 7 open models
# run on Athena (scripts/athena_submit_unconfident_parametric.sh). For ONE model, on GPU $GPU with a
# private ollama daemon (srv3 default 0.22.0, the build the srv3 gemma4 baselines used), runs all
# three datasets in sequence through the existing grid drivers, into each baseline's dir:
#   FRAMES   verbose_unconfident_parametric -> results/frames_cues_full   (501, legacy docstring)
#   MedQA    orig_unconfident_parametric    -> results/medqa_toolfix      (--search_tool_corpus medqa)
#   HotpotQA unconfident_parametric         -> results/hotpotqa_cue_grid  (hotpotqa-300)
# LOCAL BM25 index only. BRAVE_API_KEY is exported EMPTY so an accidental Brave route raises.
# All drivers --resume, so re-running after a crash continues where it stopped.
#   GPU=0 PORT=11620 nohup bash scripts/srv3_unconfident_parametric.sh gemma4:e4b > /tmp/unconf_gemma4_e4b.log 2>&1 &
#   DATASETS="medqa" GPU=1 PORT=11621 bash scripts/srv3_unconfident_parametric.sh gemma4:31b
cd /data/home/dvirla/parametric_search_tradeoff
export PATH=$HOME/.local/bin:$PATH
export BRAVE_API_KEY=
MODEL="${1:?usage: srv3_unconfident_parametric.sh <model>}"
GPU="${GPU:?set GPU}"; PORT="${PORT:-11620}"
read -r -a DATASETS_ARR <<< "${DATASETS:-frames medqa hotpotqa}"
# gemma4 advertises a 262k context; ollama 0.22.0 would allocate it per slot and crash at load.
export OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-32768}"
case "$MODEL" in gemma4:e4b) W="${NUM_WORKERS:-6}" ;; *) W="${NUM_WORKERS:-4}" ;; esac

export CUDA_VISIBLE_DEVICES=$GPU
slug="${MODEL//:/_}"
OLLAMA_HOST=127.0.0.1:$PORT OLLAMA_NUM_PARALLEL=$W nohup ollama serve > /tmp/oll_unconf_${slug}.log 2>&1 &
ollama_pid=$!
trap 'kill $ollama_pid 2>/dev/null' EXIT
for i in $(seq 1 60); do curl -s 127.0.0.1:$PORT/api/version >/dev/null 2>&1 && break; sleep 2; done
export OLLAMA_HOST=127.0.0.1:$PORT OLLAMA_BASE_URL=http://127.0.0.1:$PORT/v1
echo "[$slug] gpu=$GPU port=$PORT workers=$W ctx=$OLLAMA_CONTEXT_LENGTH $(ollama --version 2>&1 | tail -1) started $(date -Is)"
ollama show "$MODEL" >/dev/null 2>&1 || { echo "[$slug] model not present locally -- refusing to pull (upstream tag is repackaged)"; exit 1; }

for ds in "${DATASETS_ARR[@]}"; do
  echo "=== [$slug] $ds START $(date -Is) ==="
  case "$ds" in
    frames)   CONDITIONS=verbose_unconfident_parametric SCALE=full SEARCH_BACKEND=local \
              INDEX_DIR=data/frames_index LOCAL_BACKEND=bm25 RESULTS_ROOT=results/frames_cues_full \
              NO_GRADER=1 NUM_WORKERS=$W PARALLEL=0 bash scripts/run_frames_grid_experiment.sh "$MODEL" ;;
    medqa)    CONDITIONS=orig_unconfident_parametric SEARCH_TOOL_CORPUS=medqa SEED_DIR=/nonexistent \
              INDEX_DIR=data/medqa_index LOCAL_BACKEND=bm25 RESULTS_ROOT=results/medqa_toolfix \
              NO_GRADER=1 NUM_WORKERS=$W PARALLEL=0 bash scripts/run_medqa_grid_experiment.sh "$MODEL" ;;
    hotpotqa) DATASET=hotpotqa-300 CONDITIONS=unconfident_parametric \
              INDEX_DIR=data/hotpotqa_index LOCAL_BACKEND=bm25 RESULTS_ROOT=results/hotpotqa_cue_grid \
              NO_GRADER=1 NUM_WORKERS=$W PARALLEL=0 bash scripts/run_hotpotqa_cue_experiment.sh "$MODEL" ;;
  esac
  echo "=== [$slug] $ds DONE $(date -Is) ==="
done
echo "=== SRV3_UNCONF_${slug}_ALL_DONE $(date -Is) ==="

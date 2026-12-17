#!/bin/bash
# nlp-srv3 driver: MedQA corrected search-tool description (--search_tool_corpus medqa) for the
# gemma4 models, whose ORIGINAL builds (gemma4:31b = 280af6832eca) only survive in srv3's ollama
# store (the registry tags were repackaged upstream with an MTP draft model). Athena runs the other
# 7 models (scripts/athena_submit_medqa_toolfix_grid.sh). Same 10 framings: 9 orig_* + terse_plain.
# Each model gets a private ollama daemon/port on GPU $GPU (default 3), default ollama on PATH
# (~/.local/bin, 0.22.0 -- the build the original srv3 gemma4 MedQA runs used). Regex only.
# OLLAMA_CONTEXT_LENGTH: ollama 0.22.0 defaults gemma4:31b to its full 262k context per slot (x6
# slots), which crashes at load (GGML_ASSERT ggml_nbytes(src0) <= INT_MAX). The paper's gemma4:31b
# runs (Athena, ollama 0.32.5) used n_ctx_seq=32768 -- so run 31b with OLLAMA_CONTEXT_LENGTH=32768.
#   OLLAMA_CONTEXT_LENGTH=32768 GPU=1 bash scripts/srv3_medqa_toolfix.sh gemma4:31b
#   CONDS="orig_direct orig_elaborate" GPU=1 PORT=11592 TAG=b bash scripts/srv3_medqa_toolfix.sh qwen3.5:122b  # subset; TAG keeps logs apart
#   CONDS=orig_plain RESULTS_ROOT=results/medqa_toolfix_rerun TAG=rr GPU=0 PORT=11601 bash scripts/srv3_medqa_toolfix.sh gemma4:e4b  # noise floor
#   bash scripts/srv3_medqa_toolfix.sh [model ...]     # default: gemma4:31b gemma4:e4b
# OLLAMA_VER: use /data/home/dvirla/opt/ollama/$OLLAMA_VER/bin/ollama instead of the default 0.22.0
#   (0.18.2 = the Athena container build the 7 non-gemma models ran with).
cd /data/home/dvirla/parametric_search_tradeoff
export PATH=$HOME/.local/bin:$PATH
[[ -n "${OLLAMA_VER:-}" ]] && export PATH=/data/home/dvirla/opt/ollama/$OLLAMA_VER/bin:$PATH
GPU="${GPU:-3}"
CONDS="${CONDS:-orig_plain orig_confident_parametric orig_direct orig_elaborate orig_natural orig_polite orig_query orig_multiturn orig_searchmulti terse_plain}"
if [[ $# -gt 0 ]]; then MODELS=("$@"); else MODELS=(gemma4:31b gemma4:e4b); fi

run_one(){
  model="$1"; port="$2"; slug="${model//:/_}${TAG:+_$TAG}"
  export CUDA_VISIBLE_DEVICES=$GPU
  OLLAMA_HOST=127.0.0.1:$port OLLAMA_NUM_PARALLEL=6 nohup ollama serve > /tmp/oll_toolfix_${slug}.log 2>&1 &
  ollama_pid=$!
  for i in $(seq 1 60); do curl -s 127.0.0.1:$port/api/version >/dev/null 2>&1 && break; sleep 2; done
  export OLLAMA_BASE_URL=http://127.0.0.1:$port/v1
  echo "[$slug] gpu=$GPU port=$port ollama_pid=$ollama_pid $(ollama --version 2>&1 | tail -1) ctx=${OLLAMA_CONTEXT_LENGTH:-auto} started $(date -Is)"
  CONDITIONS="$CONDS" SEARCH_TOOL_CORPUS=medqa SEED_DIR=/nonexistent \
  INDEX_DIR=data/medqa_index LOCAL_BACKEND=bm25 RESULTS_ROOT="${RESULTS_ROOT:-results/medqa_toolfix}" \
  NO_GRADER=1 NUM_WORKERS=6 PARALLEL=0 \
    bash scripts/run_medqa_grid_experiment.sh "$model"
  kill $ollama_pid 2>/dev/null
  echo "=== SRV3_MEDQA_TOOLFIX_${slug}_DONE $(date -Is) ==="
}

port="${PORT:-11590}"
for model in "${MODELS[@]}"; do
  slug="${model//:/_}${TAG:+_$TAG}"
  run_one "$model" "$port" > "/tmp/medqa_toolfix_${slug}.log" 2>&1 &
  port=$((port+1))
done
wait
echo "ALL_SRV3_MEDQA_TOOLFIX_DONE $(date -Is)"

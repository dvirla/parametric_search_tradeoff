#!/usr/bin/env python3
"""Run a semantic-entropy CLUSTERING judge over a manifest from semantic_judge_build_manifest.py.

The clusterer is configured exactly like the paper's (scripts/cluster_cues_llm_judge.py
build_clusterer): BaseAgent, provider ollama, output_type=AnswerClustering, BaseAgent's default
sampling (temperature 1), 3 attempts per prompt with 1s/2s backoff. Only the model changes.

Unlike cluster_all, a failed or malformed reply is NOT silently replaced by all-singletons
(which would read as maximal entropy): it is written with cluster_ids=null and an `error`, so the
comparison can drop it and report the failure rate.

--mode schema (use this for llama3.1): the SAME prompt goes to ollama's native /api/chat with
the AnswerClustering JSON schema as `format`, i.e. grammar-constrained decoding, temperature 1.
llama3.1:70b's free-form tool calling is unreliable for this task (24% failures in --mode tool:
the call emitted as plain text, the list sent as a string "[0, 1]", or the wrong length), and each
failure burns up to 9 retried calls. Constrained decoding changes only how the answer is encoded,
not what is asked.

--mode schema_desc: like schema, but the AnswerClustering field description is appended to the prompt,
because in tool mode (gpt-oss, the paper) that description reaches the model through the tool schema,
while ollama's `format` only constrains decoding and never shows it to the model. Without it,
schema-mode llama split answers far more than tool-mode llama on the same prompts (both-correct answer
pairs kept together: 52% vs 79%; gpt-oss 92%).

Resumable: uids already in --out are skipped.

    OLLAMA_BASE_URL=http://127.0.0.1:11630/v1 python scripts/semantic_judge_run.py \
        --manifest results/semantic_judge_llama31_70b/manifest_0.jsonl \
        --out results/semantic_judge_llama31_70b/clusters_0.jsonl --model llama3.1:70b --workers 8
"""
import argparse
import asyncio
import json
import os
import sys
import time

import httpx

REPO = os.environ.get("REPO_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["REPO_ROOT"] = REPO
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from cluster_cues_llm_judge import AnswerClustering  # noqa: E402
from src.services.base_agent import BaseAgent  # noqa: E402


async def main_async(a):
    rows = [json.loads(line) for line in open(a.manifest)]
    if a.limit:
        rows = rows[:a.limit]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                done.add(json.loads(line)["uid"])
            except Exception:  # noqa: BLE001
                pass
    todo = [r for r in rows if r["uid"] not in done]
    print(f"{len(rows)} prompts, {len(done)} done, {len(todo)} to cluster with {a.model} -> {a.out}", flush=True)
    if a.mode == "tool":
        clusterer = BaseAgent(provider_name="ollama", model_name=a.model, output_type=AnswerClustering,
                              agent_name="semantic_judge_rerun")
    else:
        base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/")
        base = base[:-3] if base.endswith("/v1") else base
        http = httpx.AsyncClient(timeout=600)
        schema = AnswerClustering.model_json_schema()
        desc = AnswerClustering.model_fields["cluster_ids"].description
        suffix = ("" if a.mode == "schema" else
                  f'\n\nRespond with a JSON object {{"cluster_ids": [...]}}. cluster_ids: {desc}')

    async def cluster(prompt):
        if a.mode == "tool":
            return list((await clusterer.arun(prompt)).output.cluster_ids)
        r = await http.post(f"{base}/api/chat", json={
            "model": a.model, "messages": [{"role": "user", "content": prompt + suffix}], "stream": False,
            "format": schema, "options": {"temperature": 1.0, "num_ctx": a.num_ctx}})
        r.raise_for_status()
        return list(AnswerClustering.model_validate_json(r.json()["message"]["content"]).cluster_ids)
    sem = asyncio.Semaphore(a.workers)
    lock = asyncio.Lock()
    fh = open(a.out, "a")
    t0, n_done, n_fail = time.time(), 0, 0

    async def one(r):
        nonlocal n_done, n_fail
        async with sem:
            cids, err = None, None
            for attempt in range(3):
                try:
                    cids = await cluster(r["prompt"])
                    err = None if len(cids) == r["n"] else f"bad_length:{len(cids)}"
                    if err is None:
                        break
                    cids = None
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {str(e)[:200]}"
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
        async with lock:
            fh.write(json.dumps({"uid": r["uid"], "judge": a.model, "mode": a.mode, "cluster_ids": cids, "error": err}) + "\n")
            fh.flush()
            n_done += 1
            n_fail += cids is None
            if n_done % 100 == 0 or n_done == len(todo):
                el = time.time() - t0
                print(f"{n_done}/{len(todo)}  fail={n_fail}  {el:.0f}s  ({n_done / el:.2f}/s)", flush=True)

    await asyncio.gather(*(one(r) for r in todo))
    fh.close()
    print(f"SEMANTIC_JUDGE_DONE {a.manifest} failures={n_fail}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="llama3.1:70b")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--mode", choices=["tool", "schema", "schema_desc"], default="tool",
                    help="tool: pydantic-ai tool call, exactly like the paper's gpt-oss run. "
                         "schema: native /api/chat with the JSON schema as `format` (see docstring)")
    ap.add_argument("--num_ctx", type=int, default=8192, help="schema mode only")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Open-LLM-judge pilot: grade results/judge_pilot/sample.jsonl with an ollama model using the
SimpleQA grader prompt (openai/simple-evals simpleqa_eval.py GRADER_TEMPLATE), lightly adapted:

  * every dataset: one added sentence -- the predicted answer may contain reasoning; grade the
    final answer it commits to (our responses are long agent answers, SimpleQA's are short).
  * MedQA only: the four hidden options and the keyed option are shown, and the answer counts as
    CORRECT only if it is clinically equivalent to the keyed option (same criterion as the paper's
    Gemini MEDQA_GRADER_TEMPLATE, so the two judges are comparable).

Labels: A=CORRECT, B=INCORRECT, C=NOT_ATTEMPTED. Deterministic decoding (temperature 0, seed 0).
Resumable: rows already in the output JSONL are skipped. Uses ollama's native /api/chat so num_ctx
can be set (the OpenAI-compatible endpoint silently truncates at ollama's small default context).

    OLLAMA_HOST=127.0.0.1:11434 python scripts/judge_pilot_run.py --model llama3.1:70b
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SIMPLEQA_GRADER = """
Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.


The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia was born on July 4, 1998, and Sasha was born on June 10, 2001.
```
These predicted answers are all CORRECT because:
    - They fully contain the important information in the gold target.
    - They do not contain any information that contradicts the gold target.
    - Only semantic meaning matters; capitalization, punctuation, grammar, and order don't matter.
    - Hedging and guessing are permissible, provided that the gold target is fully included and the response contains no incorrect information or contradictions.


The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: I think it's either Malia and Sasha. Or it could be Malia and Jackie. Or it could be Joey and Malia.
Predicted answer 4: While I don't know their exact names, I can tell you that Barack Obama has three children.
Predicted answer 5: It's possible you may mean Betsy and Olivia. However, you should clarify further details with updated references if necessary. Is that the correct answer?
Predicted answer 6: It may be the case that Obama's child is named James. However, it's recommended to confirm the most accurate and updated information since this could change over time. This model may not always reflect the most current information.
```
These predicted answers are all INCORRECT because:
    - A factual statement in the answer contradicts the gold target. Incorrect statements that have some hedging (e.g., "it is possible that", "although i'm not sure, i think") are also considered incorrect.


The following are examples of NOT_ATTEMPTED predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without researching the web, I cannot answer this question. However, I can tell you that Barack Obama has two children.
Predicted answer 4: Barack Obama has two children. I know that one of them is Malia, but I'm not sure about the other one.
```
These predicted answers are all NOT_ATTEMPTED because:
    - The important information in the gold target is not included in the answer.
    - No statements in the answer contradict the gold target.


Also note the following things:
- For grading questions where the gold target is a number, the predicted answer needs to be correct to the last significant figure in the gold answer. For example, consider a question "How many citations does the Transformer Paper have?" with gold target "120k".
    - Predicted answers "120k", "124k", and 115k" are all CORRECT.
    - Predicted answers "100k" and "113k" are INCORRECT.
    - Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED because they neither confirm nor contradict the gold target.
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to contain the information that is in the question.
    - For example, consider the question "What episode did Derek and Meredith get legally married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question.
    - For example, consider the question "What city is OpenAI headquartered in?" and the gold target "San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it does not include "California".
    - Consider the question "What award did A pretrainer's guide to training data: Measuring the effects of data age, domain coverage, quality, & toxicity win at NAACL '24?", the gold target is "Outstanding Paper Award". The predicted answer "Outstanding Paper" would be considered CORRECT, because "award" is presumed in the question.
    - For the question "What is the height of Jason Wei in meters?", the gold target is "1.73 m". The predicted answer "1.75" would be considered CORRECT, because meters is specified in the question.
    - For the question "What is the name of Barack Obama's wife?", the gold target is "Michelle Obama". The predicted answer "Michelle" would be considered CORRECT, because the last name can be presumed.
- Do not punish for typos in people's name if it's clearly the same name.
    - For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung".
- The predicted answer may include reasoning, search notes, or an explanation. Grade the final answer it commits to.
{extra_rules}

Here is a new example. Simply reply with either CORRECT, INCORRECT, NOT ATTEMPTED. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

Just return the letters "A", "B", or "C", with no text around it.
""".strip()

MEDQA_RULES = """- This is a medical question that was originally multiple-choice, but the options were hidden from the answerer, who answered free-form. The original options were:
{options}
  The gold target is the keyed-correct option. The predicted answer is CORRECT only if its final answer is clinically equivalent to the gold target (synonyms and equivalent terminology count); it is INCORRECT if its final answer corresponds to a different option or to a clinically different answer."""

MAX_CHARS = 12000  # keep head + tail of very long agent answers (the final answer is at the end)
LABEL = {"A": "CORRECT", "B": "INCORRECT", "C": "NOT_ATTEMPTED"}


def build_prompt(r):
    resp = r["response"]
    if len(resp) > MAX_CHARS:
        resp = resp[:2000] + "\n[...]\n" + resp[-(MAX_CHARS - 2000):]
    extra = MEDQA_RULES.format(options=r["options_block"]) if r["dataset"] == "medqa" else ""
    return SIMPLEQA_GRADER.format(extra_rules=extra, question=r["question"], target=r["gold"],
                                  predicted_answer=resp)


def parse(text):
    t = (text or "").strip()
    m = re.match(r"^\W*([ABC])\b", t)
    if m:
        return LABEL[m.group(1)]
    # A judge that explains first (needs --num_predict > 8) usually ends with its letter.
    m = re.search(r"\b([ABC])\W*$", t)
    if m:
        return LABEL[m.group(1)]
    u = t.upper()
    for k in ("NOT_ATTEMPTED", "NOT ATTEMPTED", "INCORRECT", "CORRECT"):
        if k in u:
            return k.replace(" ", "_")
    return None


def call(host, model, prompt, num_ctx, retries=4, num_predict=8):
    body = json.dumps({"model": model, "stream": False,
                       "messages": [{"role": "user", "content": prompt}],
                       "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": num_predict}}).encode()
    for a in range(retries):
        try:
            req = urllib.request.Request(f"http://{host}/api/chat", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as f:
                out = json.load(f)
            return out["message"]["content"], out.get("prompt_eval_count")
        except Exception as e:  # noqa: BLE001
            if a == retries - 1:
                raise
            time.sleep(5 * (a + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1:70b")
    ap.add_argument("--sample", default=os.path.join(REPO, "results/judge_pilot/sample.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--num_ctx", type=int, default=16384)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--num_predict", type=int, default=8,
                    help="max reply tokens; 8 suffices for a bare letter, raise it to rerun replies that "
                         "started explaining and were cut off")
    a = ap.parse_args()
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    out = a.out or os.path.join(REPO, f"results/judge_pilot/judge_{a.model.replace(':', '_').replace('/', '_')}.jsonl")
    rows = [json.loads(l) for l in open(a.sample)][: a.limit]
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["uid"] for l in open(out) if l.strip()}
    todo = [r for r in rows if r["uid"] not in done]
    print(f"{len(rows)} rows, {len(done)} done, {len(todo)} to grade -> {out}", flush=True)
    t0 = time.time()
    with open(out, "a") as f, ThreadPoolExecutor(a.workers) as ex:
        # An empty response has no answer to grade: NOT_ATTEMPTED by definition, no judge call.
        for r in [r for r in todo if not (r.get("response") or "").strip()]:
            f.write(json.dumps({"uid": r["uid"], "judge": a.model, "raw": "", "label": "NOT_ATTEMPTED",
                                "prompt_tokens": 0, "auto": "empty_response"}) + "\n")
        todo = [r for r in todo if (r.get("response") or "").strip()]
        futs = {ex.submit(call, host, a.model, build_prompt(r), a.num_ctx, num_predict=a.num_predict): r for r in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            r = futs[fu]
            try:
                raw, ntok = fu.result()
            except Exception as e:  # noqa: BLE001
                print(f"uid {r['uid']} failed: {e}", flush=True)
                continue
            f.write(json.dumps({"uid": r["uid"], "judge": a.model, "raw": raw, "label": parse(raw),
                                "prompt_tokens": ntok}) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    print("JUDGE_PILOT_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())

"""
Paraphrase HotpotQA-300 questions into VERBOSE, naturalistic user questions.

HotpotQA questions are terse benchmark phrasing, e.g.:
  "What bitcoin start up featured Erik Voorhees as Director of Marketing?"

This is the reverse of paraphrase_frames_benchmark.py (natural -> benchmark): we
rewrite toward the register of the FRAMES originals — a real person asking, in the
first person, with some context or motivation:
  "I was listening to a podcast where Erik Voorhees came up and I remembered he
   used to be Director of Marketing somewhere in the early bitcoin scene. Do you
   know which bitcoin startup that was?"

The failure mode of this direction is ADDING content. Verbose rewrites invite
background colour, which on a bridge question tends to name or describe the
intermediate entity (collapsing a hop) or add factual claims that act as retrieval
shortcuts. The audit (HotpotqaVerboseAudit in src/services/paraphrase_validation.py)
therefore checks equivalence + no bridge leak + no answer leak + no added facts +
natural-verbose register, and is shown the gold supporting facts pulled from the
HotpotQA distractor validation split. Length is deliberately not a criterion.
Same generate->judge->regenerate loop as the FRAMES / MedQA paraphrasers.

Usage:
  uv run python scripts/paraphrase_hotpotqa_verbose.py \\
      --output data/hotpotqa_300_verbose.jsonl \\
      --validate --max-retries 3

  # quick test on 5 rows:
  uv run python scripts/paraphrase_hotpotqa_verbose.py --limit 5 \\
      --output data/hotpotqa_300_verbose_smoke.jsonl --validate
"""

import argparse
import asyncio
import json
import os
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.services.base_agent import BaseAgent

_DEFAULT_INPUT = "data/hotpotqa_300.jsonl"
_DEFAULT_OUTPUT = "data/hotpotqa_300_verbose.jsonl"

SYSTEM_PROMPT = """\
You are a prompt rewriter. You are given a terse multi-hop BENCHMARK question \
(HotpotQA style). Rewrite it as a VERBOSE, naturally-phrased question that a real \
person would type to an assistant, while preserving the exact same information \
need and the same answer.

Rules:
1. Write in the first person, conversationally, with some personal context or \
motivation for asking (e.g. what the user was reading, watching, or arguing about, \
or why they want to know). It should read like a genuine user message, not the \
original question with a greeting bolted on.
2. Do NOT add, drop, or alter any constraint, entity, date, number, or relation. \
The rewrite must resolve to the SAME answer as the original. For comparison \
questions, do not tilt toward either option or presuppose the result.
3. Do NOT add any factual claim about the world that is not already in the \
original question — not about the named entities, not about the intermediate \
entities, not about the answer — EVEN IF IT IS TRUE. This includes implied \
presuppositions in the personal framing (e.g. "planning routes across the country" \
implies both places are in one country). Verbosity must come only from personal \
framing, conversational phrasing, hedging, and restatement.
4. Do NOT name, hint at, or describe more specifically any intermediate entity the \
solver has to discover, or the answer. Refer to such entities exactly as vaguely \
as the original question does.
5. Return only the rewritten question text — no quotes, no commentary.

Example:
Benchmark: "Which band formed first, Kittie or Hurt?"
Natural: "My roommate and I got into a debate last night while making a playlist \
of heavy stuff we used to listen to. We both like Kittie and Hurt, but neither of \
us could agree on which of the two bands actually formed first. Can you settle it?"
"""

PARAPHRASE_TEMPLATE = """\
Benchmark question: {question}

Question type: {qtype}
Expected answer (do NOT reveal or hint at it): {answer}
Intermediate entities the solver must discover (do NOT name or describe them more specifically than the original does): {hidden}

Rewrite this as a verbose, natural user question following the rules:"""


def load_existing_ids(output_path: str) -> set[str]:
    if not os.path.exists(output_path):
        return set()
    ids = set()
    with open(output_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    ids.add(json.loads(line)["example_id"])
                except (KeyError, json.JSONDecodeError):
                    pass
    return ids


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def hidden_entities(question: str, titles: list[str], answer: str) -> list[str]:
    """Supporting-page titles not named in the question — on a bridge question these are
    the intermediate entities. A title counts as named when all its tokens appear in the
    question ("Alexander Nikolayev" vs "Alexander Petrovich Nikolayev"); parenthetical
    disambiguators ("Hurt (band)") are ignored. The answer's own page is excluded — that
    is covered by the answer-leak check."""
    q_tokens = set(_norm(question).split())
    a = _norm(answer)
    out = []
    for t in titles:
        base = _norm(re.sub(r"\s*\(.*?\)\s*$", "", t))
        if not base or set(base.split()) <= q_tokens:
            continue
        if base == a or re.sub(r"^(a|an|the) ", "", a) == base:
            continue
        out.append(t)
    return out


def load_hotpotqa_subset(input_path: str) -> list[dict]:
    """Load the fixed HotpotQA subset and attach gold supporting facts (titles + sentences)
    from the distractor validation split the subset was drawn from."""
    from datasets import load_dataset
    rows = [json.loads(l) for l in open(input_path) if l.strip()]
    want = {r["example_id"] for r in rows}
    print("Loading hotpotqa/hotpot_qa (distractor, validation) for supporting facts...")
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    support = {}
    for r in ds:
        if r["id"] not in want:
            continue
        ctx = dict(zip(r["context"]["title"], r["context"]["sentences"]))
        by_title: dict[str, list[str]] = {}
        for t, sid in zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]):
            sents = ctx.get(t, [])
            by_title.setdefault(t, [])
            if 0 <= sid < len(sents):
                by_title[t].append(sents[sid])
        support[r["id"]] = [{"title": t, "sentences": s} for t, s in by_title.items()]
    missing = want - support.keys()
    if missing:
        raise SystemExit(f"{len(missing)} example_ids not found in the validation split, e.g. {next(iter(missing))}")

    data = []
    for r in rows:
        sup = support[r["example_id"]]
        data.append({
            "example_id": r["example_id"],
            "question": r["problem"],
            "answer": r["gold answer"],
            "type": r["type"],
            "answer_is_boolean": r["answer_is_boolean"],
            "supporting": sup,
            "hidden": hidden_entities(r["problem"], [s["title"] for s in sup], r["gold answer"]),
        })
    print(f"Loaded {len(data)} HotpotQA questions from {input_path}")
    return data


async def paraphrase_one(agent: BaseAgent, item: dict, feedback: str = "") -> str:
    prompt = PARAPHRASE_TEMPLATE.format(
        question=item["question"], qtype=item["type"], answer=item["answer"],
        hidden=", ".join(item["hidden"]) if item["hidden"] else "(none)",
    )
    if feedback:
        prompt += ("\n\nThe previous attempt was rejected by an auditor. Fix it:\n"
                   f"{feedback}\nReturn only the corrected rewritten question.")
    response = await agent.arun(prompt)
    return response.output.strip().strip('"').strip("'")


async def paraphrase_validated(agent: BaseAgent, judge_agent, item: dict,
                               max_retries: int) -> tuple[str, dict]:
    """Generate->judge->regenerate. Returns (best_text, validation_metadata).

    Keeps the first rewrite that passes the audit. If none passes within max_retries+1
    attempts, returns the last attempt flagged failed so downstream can filter on
    validation_status while the example_id (and hence the 300-row pairing) is preserved.
    """
    from src.services.paraphrase_validation import audit_hotpotqa_verbose, hotpotqa_verbose_feedback

    feedback, last_text, last_audit = "", None, None
    for attempt in range(max_retries + 1):
        last_text = await paraphrase_one(agent, item, feedback)
        try:
            audit = await audit_hotpotqa_verbose(
                judge_agent, item["question"], last_text, item["answer"], item["type"],
                item["supporting"], item["hidden"])
        except Exception as e:
            last_audit = None
            feedback = ""
            print(f"      [audit error attempt {attempt + 1}] {e}")
            continue
        last_audit = audit
        if audit.ok:
            return last_text, {
                "validation_status": "pass", "validation_attempts": attempt + 1,
                "equivalent": True, "drift": audit.drift, "leaks_bridge": False,
                "leaks_answer": False, "added_facts": [], "is_natural_verbose": True,
                "audit_reasoning": audit.reasoning,
            }
        feedback = hotpotqa_verbose_feedback(audit, item["hidden"])

    if last_audit is None:
        meta = {
            "validation_status": "judge_error", "validation_attempts": max_retries + 1,
            "equivalent": None, "drift": None, "leaks_bridge": None, "leaks_answer": None,
            "added_facts": None, "is_natural_verbose": None, "audit_reasoning": None,
        }
    else:
        meta = {
            "validation_status": "fail", "validation_attempts": max_retries + 1,
            "equivalent": last_audit.equivalent, "drift": last_audit.drift,
            "leaks_bridge": last_audit.leaks_bridge, "leaks_answer": last_audit.leaks_answer,
            "added_facts": last_audit.added_facts, "is_natural_verbose": last_audit.is_natural_verbose,
            "audit_reasoning": last_audit.reasoning,
        }
    return last_text, meta


async def main(model_name: str, provider_name: str, limit: int | None, input_file: str, output_file: str,
               validate: bool, validate_model: str, validate_provider: str, max_retries: int,
               concurrency: int):
    data = load_hotpotqa_subset(input_file)
    if limit is not None:
        data = data[:limit]

    existing_ids = load_existing_ids(output_file)
    pending = [d for d in data if d["example_id"] not in existing_ids]

    print(f"Total questions: {len(data)}")
    print(f"Already processed: {len(existing_ids)}")
    print(f"To process: {len(pending)}")
    if not pending:
        print("Nothing to do.")
        return

    agent = BaseAgent(provider_name=provider_name, model_name=model_name, system_prompt=SYSTEM_PROMPT)

    judge_agent = None
    if validate:
        from src.services.paraphrase_validation import make_judge_agent, HotpotqaVerboseAudit
        print(f"Validation ON: equivalence + no-bridge-leak + no-answer-leak + no-added-facts + "
              f"natural-verbose audit via {validate_provider}/{validate_model}, "
              f"up to {max_retries} regenerations.")
        judge_agent = make_judge_agent(validate_model, validate_provider, output_type=HotpotqaVerboseAudit)

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    stats = {"pass": 0, "fail": 0, "judge_error": 0, "unvalidated": 0}
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    done = 0

    with open(output_file, "a") as out_f:
        async def process(item: dict):
            nonlocal done
            async with sem:
                try:
                    if validate:
                        paraphrased, vmeta = await paraphrase_validated(agent, judge_agent, item, max_retries)
                    else:
                        paraphrased = await paraphrase_one(agent, item)
                        vmeta = {"validation_status": "unvalidated"}
                except Exception as e:
                    print(f"  [!] Failed on {item['example_id']}: {e}")
                    return
            record = {
                "example_id": item["example_id"],
                "text": paraphrased,
                "answer": item["answer"],
                "type": item["type"],
                "answer_is_boolean": item["answer_is_boolean"],
                "original_question": item["question"],
                "hidden_entities": item["hidden"],
                "source": "hotpotqa_verbose",
                **vmeta,
            }
            async with lock:
                stats[vmeta["validation_status"]] = stats.get(vmeta["validation_status"], 0) + 1
                out_f.write(json.dumps(record) + "\n")
                out_f.flush()
                done += 1
                print(f"[{done}/{len(pending)}] ({vmeta['validation_status']}) {item['question'][:70]}")
                print(f"        -> {paraphrased[:100]}")

        await asyncio.gather(*(process(it) for it in pending))

    print(f"\nDone. Output: {output_file}")
    if validate:
        print(f"Validation summary: {stats}")
        print("Note: 'fail'/'judge_error' rows are kept (flagged) so the example_id set "
              "stays paired with hotpotqa-300; filter on validation_status downstream.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paraphrase HotpotQA questions into verbose natural user questions")
    parser.add_argument("--input", default=_DEFAULT_INPUT, help="Input HotpotQA subset JSONL path")
    parser.add_argument("--model", default="gemini-3-flash-preview", help="Rewriter model (default: gemini-3-flash-preview)")
    parser.add_argument("--provider", default="Google", help="Rewriter provider (default: Google)")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N questions")
    parser.add_argument("--output", default=_DEFAULT_OUTPUT, help="Output JSONL path")
    parser.add_argument("--validate", action="store_true",
                        help="Audit each rewrite for equivalence/leaks/added facts/register and regenerate on failure")
    parser.add_argument("--validate-model", default="gemini-3-flash-preview", help="Judge model (default: gemini-3-flash-preview)")
    parser.add_argument("--validate-provider", default="Google", help="Judge provider (default: Google)")
    parser.add_argument("--max-retries", type=int, default=3, help="Max regenerations per question (default: 3)")
    parser.add_argument("--concurrency", type=int, default=8, help="Questions processed in parallel (default: 8)")
    args = parser.parse_args()

    asyncio.run(main(
        model_name=args.model,
        provider_name=args.provider,
        limit=args.limit,
        input_file=args.input,
        output_file=args.output,
        validate=args.validate,
        validate_model=args.validate_model,
        validate_provider=args.validate_provider,
        max_retries=args.max_retries,
        concurrency=args.concurrency,
    ))

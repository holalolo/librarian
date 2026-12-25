"""
generation_eval.py  -  measure answer quality, separately from retrieval.

Four things the brief asks for:

  Faithfulness      is every claim in the answer supported by a cited chunk?
  Correctness       does the answer match the expected answer?
  Citation accuracy does the cited chunk really say what was attributed?
  "I don't know"    does it refuse on questions the corpus cannot answer?

The first three are judged by an LLM reading the question, the expected
answer, the generated answer and the full text of the chunks that were
actually cited. The fourth needs no judge at all: it is a boolean check
against the unanswerable questions.

A NOTE ON TRUSTING THE JUDGE
Project 1 measured this judge pattern against human labels and found 75%
agreement with a clear leniency skew - it upgraded borderline cases. The
same bias applies here, so these scores are an upper bound. Spot-check
twenty rows by hand and report the disagreement in the postmortem rather
than presenting the judge's numbers as ground truth.

API BUDGET
Each answerable question costs two calls (one to answer, one to judge).
100 questions is about 200 calls, against a free-tier limit of 500 a day.
The script is resumable: it skips questions already present in the output
file, so an interrupted run costs nothing to continue.

HOW TO RUN (from Project_2)
    $env:GEMINI_API_KEY="your-key"
    python eval/generation_eval.py
    python eval/generation_eval.py --limit 20      # a cheap first pass
"""

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "retrieval"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "index"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "generation"))

from retrieval_eval import load_questions

RESULTS_DIR = "results"
JUDGE_MODEL = "gemini-flash-lite-latest"
SECONDS_BETWEEN_QUESTIONS = 1.0
MAX_RETRIES = 2
RETRY_WAIT_SECONDS = 20

# Pricing for gemini-flash-lite, dollars per million tokens.
# Update these if the model or tier changes; the cost model in the report
# is only as good as these two numbers.
PRICE_IN_PER_M = 0.30
PRICE_OUT_PER_M = 2.50

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "correct": {
            "type": "boolean",
            "description": "Does the generated answer convey the same substance as the expected answer? Different wording is fine.",
        },
        "faithful": {
            "type": "boolean",
            "description": "Is every claim in the generated answer supported by the cited sources? False if any claim goes beyond them.",
        },
        "citation_accurate": {
            "type": "boolean",
            "description": "Do the cited sources actually contain what was attributed to them? False if a citation points at a source that does not support the claim beside it.",
        },
        "reason": {"type": "string", "description": "One sentence explaining the judgement."},
    },
    "required": ["correct", "faithful", "citation_accurate", "reason"],
}

JUDGE_PROMPT = """You are grading an answer produced by a documentation question-answering system.

Question:
{question}

Expected answer (written by a human who read the source passage):
{expected}

Generated answer:
{generated}

The sources the generated answer cited, in full:
{sources}

Judge three things independently:
1. correct - does the generated answer convey the same substance as the expected answer? Different wording, more detail or fewer words are all fine. Judge the substance.
2. faithful - is every claim in the generated answer supported by the cited sources above? If it states anything the sources do not support, this is false.
3. citation_accurate - does each cited source actually say what the answer attributes to it? If a citation is attached to a claim that source does not support, this is false.

An answer can be correct but unfaithful, if it happens to be right for reasons the sources do not show. Judge each separately.
"""


def judge_answer(client, question, expected, generated, cited_chunks):
    sources = "\n\n".join(
        f"[{c['chunk_id']}] {c['doc_title']} > {c['section']}\n{c['text']}"
        for c in cited_chunks
    ) or "(the answer cited no sources)"

    prompt = JUDGE_PROMPT.format(
        question=question, expected=expected,
        generated=generated, sources=sources,
    )

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=JUDGE_MODEL,
                contents=prompt,
                config={
                    "temperature": 0,
                    "response_mime_type": "application/json",
                    "response_schema": JUDGE_SCHEMA,
                },
            )
            parsed = json.loads(response.text)
            usage = getattr(response, "usage_metadata", None)
            return {
                "correct": bool(parsed.get("correct")),
                "faithful": bool(parsed.get("faithful")),
                "citation_accurate": bool(parsed.get("citation_accurate")),
                "reason": parsed.get("reason", ""),
                "judge_in": getattr(usage, "prompt_token_count", 0) or 0 if usage else 0,
                "judge_out": getattr(usage, "candidates_token_count", 0) or 0 if usage else 0,
                "error": "",
            }
        except Exception as e:
            message = str(e)
            if ("429" in message or "503" in message) and attempt < MAX_RETRIES:
                time.sleep(RETRY_WAIT_SECONDS)
                continue
            return {"correct": False, "faithful": False, "citation_accurate": False,
                    "reason": "", "judge_in": 0, "judge_out": 0, "error": message}


def load_done(path):
    if not os.path.exists(path):
        return {}
    done = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done[row["qid"]] = row
    return done


FIELDS = [
    "qid", "answerable", "question", "expected_answer", "generated_answer",
    "answered", "refusal_reason", "citations", "gold_chunk_id",
    "gold_retrieved", "correct", "faithful", "citation_accurate",
    "judge_reason", "invalid_citations",
    "gen_in_tokens", "gen_out_tokens", "judge_in_tokens", "judge_out_tokens",
    "retrieval_ms", "total_ms", "error",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=800)
    parser.add_argument("--mode", default="hybrid_rerank")
    parser.add_argument("--limit", type=int, default=0,
                        help="Only evaluate the first N questions (0 = all)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from google import genai
    from answer import build_default

    questions = load_questions(answerable_only=False)
    if not questions:
        print("No questions in data/questions_*.jsonl")
        print("Write some first:  python eval/make_questions.py --name elaa")
        return
    if args.limit:
        questions = questions[:args.limit]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = args.out or os.path.join(
        RESULTS_DIR, f"generation_eval_{args.mode}_{args.size}.csv")
    done = load_done(out_path)

    print(f"{len(questions)} questions, {len(done)} already evaluated.")
    todo = [q for q in questions if q["qid"] not in done]
    print(f"{len(todo)} to go. Roughly {len(todo) * 2} API calls.\n")

    answerer = build_default(size=args.size)
    if answerer is None:
        return
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    by_id = {c["chunk_id"]: c for c in answerer.searcher.chunks}

    write_header = not os.path.exists(out_path)
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()

        for i, q in enumerate(todo, 1):
            answerable = q.get("answerable", True)
            res = answerer.answer(q["question"], mode=args.mode)

            row = {
                "qid": q["qid"],
                "answerable": answerable,
                "question": q["question"],
                "expected_answer": q.get("answer", ""),
                "generated_answer": res["answer"],
                "answered": res["answered"],
                "refusal_reason": res["refusal_reason"],
                "citations": "|".join(res["citations"]),
                "gold_chunk_id": q.get("source_chunk_id") or "",
                "gold_retrieved": (q.get("source_chunk_id") in res["retrieved"]
                                   if answerable and q.get("source_chunk_id") else ""),
                "invalid_citations": "|".join(res.get("invalid_citations", [])),
                "gen_in_tokens": res["prompt_tokens"],
                "gen_out_tokens": res["response_tokens"],
                "judge_in_tokens": 0, "judge_out_tokens": 0,
                "retrieval_ms": res["retrieval_ms"],
                "total_ms": res["total_ms"],
                "error": res["error"],
                "correct": "", "faithful": "", "citation_accurate": "",
                "judge_reason": "",
            }

            if not answerable:
                # No judge needed: the whole test is whether it refused.
                row["correct"] = (not res["answered"])
                row["judge_reason"] = "unanswerable: correct iff it refused"
            elif res["error"]:
                pass
            elif not res["answered"]:
                # It refused a question that does have an answer. That is a
                # miss, not a judging problem, so no API call is spent on it.
                row["correct"] = False
                row["faithful"] = True
                row["citation_accurate"] = True
                row["judge_reason"] = "refused an answerable question"
            else:
                cited = [by_id[c] for c in res["citations"] if c in by_id]
                verdict = judge_answer(client, q["question"], q.get("answer", ""),
                                       res["answer"], cited)
                row.update({
                    "correct": verdict["correct"],
                    "faithful": verdict["faithful"],
                    "citation_accurate": verdict["citation_accurate"],
                    "judge_reason": verdict["reason"],
                    "judge_in_tokens": verdict["judge_in"],
                    "judge_out_tokens": verdict["judge_out"],
                })
                if verdict["error"]:
                    row["error"] = verdict["error"]

            writer.writerow(row)
            f.flush()
            flag = "ok" if not row["error"] else "ERROR"
            print(f"[{i}/{len(todo)}] {q['qid']}  answered={res['answered']}  "
                  f"correct={row['correct']}  {flag}")
            time.sleep(SECONDS_BETWEEN_QUESTIONS)

    summarise(out_path)


def summarise(path):
    rows = list(csv.DictReader(open(path, "r", encoding="utf-8")))
    if not rows:
        return

    def istrue(v):
        return str(v).strip().lower() == "true"

    ans = [r for r in rows if istrue(r["answerable"])]
    unans = [r for r in rows if not istrue(r["answerable"])]
    graded = [r for r in ans if r["correct"] != "" and not r["error"]]
    # Faithfulness and citation accuracy are only meaningful for answers
    # that actually made a claim. A refusal asserts nothing, so it is
    # vacuously faithful - counting it would mean a system that refuses
    # everything scores 100% faithful, rewarding the worst behaviour.
    judged = [r for r in graded if r["faithful"] != "" and istrue(r["answered"])]

    print("\n" + "=" * 56)
    print("GENERATION RESULTS")
    print("=" * 56)
    if graded:
        print(f"Answerable questions:   {len(graded)}")
        print(f"  Correctness           {sum(istrue(r['correct']) for r in graded)/len(graded)*100:5.1f}%"
              f"   (of {len(graded)})")
        if judged:
            print(f"  Faithfulness          {sum(istrue(r['faithful']) for r in judged)/len(judged)*100:5.1f}%"
                  f"   (of {len(judged)} answers that made a claim)")
            print(f"  Citation accuracy     {sum(istrue(r['citation_accurate']) for r in judged)/len(judged)*100:5.1f}%"
                  f"   (of {len(judged)})")
        refused = sum(1 for r in ans if not istrue(r["answered"]))
        print(f"  Wrongly refused       {refused} ({refused/len(ans)*100:.1f}%)")
        gold = [r for r in ans if r["gold_retrieved"] != ""]
        if gold:
            print(f"  Gold chunk retrieved  {sum(istrue(r['gold_retrieved']) for r in gold)/len(gold)*100:5.1f}%")
        bad_cites = sum(1 for r in ans if r["invalid_citations"])
        print(f"  Fabricated citations  {bad_cites}")

    if unans:
        refused_ok = sum(1 for r in unans if not istrue(r["answered"]))
        print(f"\nUnanswerable questions: {len(unans)}")
        print(f"  Correctly refused     {refused_ok/len(unans)*100:5.1f}%")

    # Cost, from measured tokens rather than estimates.
    tin = sum(int(r["gen_in_tokens"] or 0) + int(r["judge_in_tokens"] or 0) for r in rows)
    tout = sum(int(r["gen_out_tokens"] or 0) + int(r["judge_out_tokens"] or 0) for r in rows)
    gen_in = sum(int(r["gen_in_tokens"] or 0) for r in rows)
    gen_out = sum(int(r["gen_out_tokens"] or 0) for r in rows)
    n = len(rows)
    cost_per_q = (gen_in / 1e6 * PRICE_IN_PER_M + gen_out / 1e6 * PRICE_OUT_PER_M) / n

    lat = sorted(float(r["total_ms"] or 0) for r in rows)
    p50 = lat[len(lat)//2] if lat else 0
    p95 = lat[min(int(len(lat)*0.95), len(lat)-1)] if lat else 0

    print(f"\nLatency      p50 {p50:.0f}ms   p95 {p95:.0f}ms")
    print(f"Tokens       {tin:,} in / {tout:,} out  (answering and judging)")
    print(f"Cost/request ${cost_per_q:.6f}  (answering only, measured tokens)")
    print(f"  per 1,000 requests   ${cost_per_q*1000:.2f}")
    print(f"  at 100x (100,000)    ${cost_per_q*100000:.2f}")
    print(f"\nPer-question rows: {path}")


if __name__ == "__main__":
    main()

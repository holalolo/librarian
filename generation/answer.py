"""
answer.py  -  Project 2, the generation step.

Takes a question, retrieves chunks, and writes an answer grounded only in
those chunks, with a citation on every claim. Returns "I don't know" when
the retrieved material does not support an answer.

THE THREE RULES THIS ENFORCES
  1. Answer from the supplied chunks only, never from what the model
     happens to know about FastAPI. A model that answers correctly from
     memory while citing the wrong chunk is a bug, not a success - the
     brief is explicit that a good answer from the wrong passage is a bug.
  2. Every claim carries a citation of the form [c01170], which is a real
     chunk id, so citation accuracy can be checked mechanically rather
     than by eye.
  3. If the chunks do not answer the question, say so.

TWO SEPARATE "I DON'T KNOW" PATHS
  - Retrieval gate: if the best reranked chunk scores below
    RELEVANCE_THRESHOLD, no model call happens at all. This is cheap,
    fast, and catches questions about things outside the corpus.
  - Model refusal: the prompt instructs the model to refuse when the
    chunks are off-topic even though they scored well enough.
Both are recorded, so the eval can tell them apart.

TOKEN ACCOUNTING
Every call records the real prompt and response token counts reported by
the API, rather than estimating from text length. Project 1's postmortem
listed estimated-instead-of-measured tokens as a weakness; this fixes it,
and it makes the Week 8 before/after cost comparison exact.

HOW TO RUN (from Project_2)
    $env:GEMINI_API_KEY="your-key"
    python generation/answer.py "how do I use response_model"
    python generation/answer.py "what is the capital of France" --mode hybrid_rerank
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "retrieval"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "index"))

MODEL_NAME = "gemini-flash-lite-latest"

# Cross-encoder scores are logits, not probabilities: strongly relevant
# pairs score above about 5, clearly irrelevant ones below about -5.
# Chosen by looking at scores on the dev questions, and recorded here
# because the brief wants a deliberate threshold rather than an accident.
RELEVANCE_THRESHOLD = -2.0

TOP_K = 5           # chunks retrieved
N_CONTEXT = 4       # chunks actually sent to the model

MAX_RETRIES = 2
RETRY_WAIT_SECONDS = 20

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answered": {
            "type": "boolean",
            "description": "True if the sources answer the question. False if they do not.",
        },
        "answer": {
            "type": "string",
            "description": (
                "The answer, written for a developer, with a citation like "
                "[c01170] after every claim. Empty string if answered is false."
            ),
        },
        "citations": {
            "type": "array",
            "items": {"type": "string"},
            "description": "The chunk ids cited in the answer, e.g. ['c01170'].",
        },
    },
    "required": ["answered", "answer", "citations"],
}

PROMPT_TEMPLATE = """You answer questions about the FastAPI web framework, using ONLY the numbered sources below.

Rules:
- Use only what the sources say. Do not use anything else you know about FastAPI.
- After every claim, cite the source it came from in square brackets, like [{example_id}].
- If the sources do not answer the question, set answered to false and leave answer empty. Do not guess.
- Do not cite a source you did not use.
- Be concise: two to five sentences.

Sources:
{sources}

Question: {question}
"""


def format_sources(chunks):
    parts = []
    for c in chunks:
        parts.append(
            f"[{c['chunk_id']}] {c['doc_title']} > {c['section']}\n{c['text']}"
        )
    return "\n\n".join(parts)


class Answerer:
    def __init__(self, searcher, client, model_name=MODEL_NAME):
        self.searcher = searcher
        self.client = client
        self.model_name = model_name

    def answer(self, question, k=TOP_K, n_context=N_CONTEXT,
               mode="hybrid_rerank", group=None):
        result = {
            "question": question,
            "answer": "",
            "answered": False,
            "citations": [],
            "retrieved": [],
            "refusal_reason": "",
            "prompt_tokens": 0,
            "response_tokens": 0,
            "error": "",
        }

        t0 = time.perf_counter()
        chunks, timings = self.searcher.search(question, k=k, mode=mode, group=group)
        result["retrieved"] = [c["chunk_id"] for c in chunks]
        result["retrieval_ms"] = timings["total_ms"]

        if not chunks:
            result["refusal_reason"] = "no chunks retrieved"
            result["answer"] = "I don't know."
            result["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return result

        # Retrieval gate. Only meaningful when a cross-encoder produced the
        # scores; fused RRF scores are tiny by construction and not
        # comparable to this threshold.
        top_score = chunks[0]["score"]
        if mode == "hybrid_rerank" and top_score < RELEVANCE_THRESHOLD:
            result["refusal_reason"] = (
                f"top rerank score {top_score:.2f} below threshold "
                f"{RELEVANCE_THRESHOLD}"
            )
            result["answer"] = "I don't know."
            result["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return result

        context = chunks[:n_context]
        prompt = PROMPT_TEMPLATE.format(
            sources=format_sources(context),
            question=question,
            example_id=context[0]["chunk_id"],
        )

        for attempt in range(MAX_RETRIES + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config={
                        "temperature": 0,
                        "response_mime_type": "application/json",
                        "response_schema": ANSWER_SCHEMA,
                    },
                )
                parsed = json.loads(response.text)

                usage = getattr(response, "usage_metadata", None)
                if usage is not None:
                    result["prompt_tokens"] = getattr(usage, "prompt_token_count", 0) or 0
                    result["response_tokens"] = (
                        getattr(usage, "candidates_token_count", 0) or 0
                    )

                result["answered"] = bool(parsed.get("answered"))
                result["citations"] = list(parsed.get("citations") or [])
                if result["answered"]:
                    result["answer"] = parsed.get("answer", "").strip()
                else:
                    result["answer"] = "I don't know."
                    result["refusal_reason"] = "model judged sources insufficient"

                # A citation naming a chunk that was never sent is a
                # fabricated reference, so drop it and record that it
                # happened. The generation eval counts these.
                sent = {c["chunk_id"] for c in context}
                bad = [c for c in result["citations"] if c not in sent]
                if bad:
                    result["invalid_citations"] = bad
                    result["citations"] = [c for c in result["citations"] if c in sent]
                break

            except Exception as e:
                message = str(e)
                retryable = "429" in message or "503" in message
                if retryable and attempt < MAX_RETRIES:
                    time.sleep(RETRY_WAIT_SECONDS)
                    continue
                result["error"] = message
                break

        result["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return result


def build_default(size=800):
    """Convenience constructor used by the CLI, the eval and the app."""
    from google import genai
    from search import Searcher

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY is not set.")
        print('Run:  $env:GEMINI_API_KEY="your-key-here"')
        return None

    searcher = Searcher(size=size, load_reranker=True)
    client = genai.Client(api_key=api_key)
    return Answerer(searcher, client)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--mode", default="hybrid_rerank")
    parser.add_argument("--size", type=int, default=800)
    parser.add_argument("--group", default=None)
    args = parser.parse_args()

    print("Loading index and models ...")
    answerer = build_default(size=args.size)
    if answerer is None:
        return

    result = answerer.answer(args.question, mode=args.mode, group=args.group)

    print(f"\nQ: {result['question']}\n")
    if result["error"]:
        print(f"ERROR: {result['error']}")
        return

    print(result["answer"])
    print()
    if result["citations"]:
        by_id = {c["chunk_id"]: c for c in answerer.searcher.chunks}
        print("Sources:")
        for cid in result["citations"]:
            chunk = by_id.get(cid)
            if chunk:
                print(f"  [{cid}] {chunk['doc_title']} > {chunk['section']}")
                print(f"          {chunk['url']}")
    if result["refusal_reason"]:
        print(f"(refused: {result['refusal_reason']})")
    if result.get("invalid_citations"):
        print(f"(dropped invalid citations: {result['invalid_citations']})")

    print(f"\nretrieval {result['retrieval_ms']}ms  "
          f"total {result['total_ms']}ms  "
          f"tokens in/out {result['prompt_tokens']}/{result['response_tokens']}")


if __name__ == "__main__":
    main()

"""
draft_questions.py  -  draft candidate questions, then verify them by hand.

Writing 100+ question-answer pairs from scratch is slow. This splits the
work into a step a machine does well and a step it must not do alone:

    --draft    a model reads each chunk and proposes a question and answer
    --verify   you read each proposal beside its chunk and accept, edit
               or reject it

ONLY VERIFIED PAIRS BECOME EVAL DATA. The draft file is never read by the
evaluation scripts. A pair only reaches data/questions_<name>.jsonl when
a person has looked at it and accepted it, and every accepted row records
who accepted it.

This matters beyond honesty. The eval set is the yardstick for every
number in the project: recall@k, correctness, faithfulness, the Week 8
before/after. An unverified pair with a wrong answer or a mislabelled
source chunk silently corrupts all of them, and you would never find out
which number was wrong.

HOW TO RUN (from Project_2)
    $env:GEMINI_API_KEY="your-key"
    python eval/draft_questions.py --draft --n 60
    python eval/draft_questions.py --verify --name elaa

Drafting costs one API call per chunk and is resumable.

WHILE VERIFYING
    a or Enter   accept as written
    e            edit the question, the answer, or both
    r            reject (the chunk is a poor source, or the pair is wrong)
    q            save and quit
"""

import argparse
import json
import os
import random
import sys
import time

CHUNKS_PATH = "data/processed/chunks_{size}.jsonl"
DRAFT_PATH = "data/draft_questions.jsonl"
OUT_PATH = "data/questions_{name}.jsonl"

MODEL_NAME = "gemini-flash-lite-latest"
SECONDS_BETWEEN_CALLS = 1.0
MAX_RETRIES = 2
RETRY_WAIT_SECONDS = 20
RANDOM_SEED = 23

DRAFT_SCHEMA = {
    "type": "object",
    "properties": {
        "suitable": {
            "type": "boolean",
            "description": "False if this passage states no checkable fact - a page of links, an illustration caption, a section intro with no content.",
        },
        "question": {
            "type": "string",
            "description": "A question a developer would realistically ask, answerable from this passage alone. Empty if suitable is false.",
        },
        "answer": {
            "type": "string",
            "description": "The answer, one or two sentences, taken only from this passage. Empty if suitable is false.",
        },
    },
    "required": ["suitable", "question", "answer"],
}

DRAFT_PROMPT = """Here is a passage from the FastAPI documentation.

Section: {doc_title} > {section}

Passage:
{text}

Write one question a developer would realistically ask that this passage answers, and the answer, taken only from this passage.

Rules:
- The question must be answerable from this passage alone, without any other context.
- Do not write questions about the passage itself, such as "what does this section describe". Ask about FastAPI.
- Do not refer to "the passage", "the text" or "above" in either field.
- The answer must be one or two sentences and must not add anything the passage does not state.
- If the passage states no checkable fact, set suitable to false.
"""


def load_chunks(size):
    path = CHUNKS_PATH.format(size=size)
    if not os.path.exists(path):
        print(f"ERROR: {path} not found.")
        print(f"Run first:  python index/load_and_chunk.py --size {size}")
        return None
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def draft(args):
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY is not set.")
        return
    client = genai.Client(api_key=api_key)

    chunks = load_chunks(args.size)
    if chunks is None:
        return

    existing = load_jsonl(DRAFT_PATH)
    done = {r["source_chunk_id"] for r in existing}

    # Spread the sample across section groups so the eval set is not all
    # tutorial pages. Retrieval that only ever sees one kind of question
    # is not being tested.
    by_group = {}
    for c in chunks:
        if c["chunk_id"] in done or c["n_chars"] < 250:
            continue
        by_group.setdefault(c["section_group"], []).append(c)

    random.seed(RANDOM_SEED)
    for group in by_group:
        random.shuffle(by_group[group])

    sample, groups = [], sorted(by_group, key=lambda g: -len(by_group[g]))
    i = 0
    while len(sample) < args.n and any(by_group[g] for g in groups):
        group = groups[i % len(groups)]
        if by_group[group]:
            sample.append(by_group[group].pop())
        i += 1

    print(f"{len(existing)} draft(s) already written.")
    print(f"Drafting {len(sample)} more, one API call each.\n")

    written = 0
    with open(DRAFT_PATH, "a", encoding="utf-8") as out:
        for idx, chunk in enumerate(sample, 1):
            prompt = DRAFT_PROMPT.format(
                doc_title=chunk["doc_title"],
                section=chunk["section"],
                text=chunk["text"][:3000],
            )
            parsed, error = None, ""
            for attempt in range(MAX_RETRIES + 1):
                try:
                    response = client.models.generate_content(
                        model=MODEL_NAME,
                        contents=prompt,
                        config={
                            "temperature": 0.4,
                            "response_mime_type": "application/json",
                            "response_schema": DRAFT_SCHEMA,
                        },
                    )
                    parsed = json.loads(response.text)
                    break
                except Exception as e:
                    message = str(e)
                    if ("429" in message or "503" in message) and attempt < MAX_RETRIES:
                        time.sleep(RETRY_WAIT_SECONDS)
                        continue
                    error = message
                    break

            if parsed is None:
                print(f"[{idx}/{len(sample)}] {chunk['chunk_id']} ERROR: {error[:60]}")
                if "429" in error:
                    print("Rate limited. Stopping; run again later to continue.")
                    break
                continue

            if not parsed.get("suitable") or not parsed.get("question"):
                print(f"[{idx}/{len(sample)}] {chunk['chunk_id']} skipped (no checkable fact)")
                continue

            out.write(json.dumps({
                "source_chunk_id": chunk["chunk_id"],
                "source_url": chunk["url"],
                "section_group": chunk["section_group"],
                "doc_title": chunk["doc_title"],
                "section": chunk["section"],
                "question": parsed["question"].strip(),
                "answer": parsed["answer"].strip(),
                "verified": False,
            }, ensure_ascii=False) + "\n")
            out.flush()
            written += 1
            print(f"[{idx}/{len(sample)}] {chunk['chunk_id']} -> {parsed['question'][:66]}")
            time.sleep(SECONDS_BETWEEN_CALLS)

    print(f"\n{written} draft(s) written to {DRAFT_PATH}")
    print("Now verify them:  python eval/draft_questions.py --verify --name <you>")


def verify(args):
    chunks = load_chunks(args.size)
    if chunks is None:
        return
    by_id = {c["chunk_id"]: c for c in chunks}

    drafts = load_jsonl(DRAFT_PATH)
    if not drafts:
        print(f"No drafts in {DRAFT_PATH}. Run with --draft first.")
        return

    if args.agreement:
        # Agreement pass: every reviewer judges the SAME drafts, each
        # without seeing the others' verdicts, and the verdicts go to a
        # separate file per reviewer. Comparing those files gives a real
        # inter-rater agreement number - evidence that two people formed
        # two independent judgements, which one person cannot produce
        # alone no matter how many names they type.
        out_path = f"data/agreement_{args.name}.jsonl"
        accepted = load_jsonl(out_path)
        reviewed = {r["source_chunk_id"] for r in accepted}
        todo = [d for d in drafts[:args.limit or 15]
                if d["source_chunk_id"] not in reviewed]
        print(f"\nAGREEMENT PASS - the same {args.limit or 15} drafts everyone reviews.")
        print("Judge them yourself. Do not look at anyone else's verdicts.")
    else:
        out_path = OUT_PATH.format(name=args.name)
        accepted = load_jsonl(out_path)
        seen_path = DRAFT_PATH.replace(".jsonl", f"_reviewed_{args.name}.json")
        reviewed = (set(json.load(open(seen_path, encoding="utf-8")))
                    if os.path.exists(seen_path) else set())
        pool = drafts[args.start:]
        if args.limit:
            pool = pool[:args.limit]
        todo = [d for d in pool if d["source_chunk_id"] not in reviewed]

    print(f"\n{len(accepted)} entr(ies) already recorded by {args.name}.")
    print(f"{len(todo)} draft(s) left to review.")
    print("a/Enter accept   e edit   r reject   q quit\n")

    count = len(accepted)
    for i, d in enumerate(todo, 1):
        chunk = by_id.get(d["source_chunk_id"])
        print("=" * 72)
        print(f"[{i}/{len(todo)}]  {d['doc_title']} > {d['section']}  [{d['section_group']}]")
        print(d["source_url"])
        print("-" * 72)
        if chunk:
            text = chunk["text"]
            print(text[:1200] + (f"\n... ({len(text)-1200} more chars)" if len(text) > 1200 else ""))
        print("-" * 72)
        print(f"Q: {d['question']}")
        print(f"A: {d['answer']}")
        print("=" * 72)

        choice = input("\n[a]ccept / [e]dit / [r]eject / [q]uit: ").strip().lower()
        if choice == "q":
            break

        if args.agreement:
            # Record the verdict either way: a rejection is a judgement,
            # and agreement is measured over all of them, not just accepts.
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "source_chunk_id": d["source_chunk_id"],
                    "question": d["question"],
                    "verdict": {"a": "accept", "": "accept",
                                "e": "edit", "r": "reject"}.get(choice, "accept"),
                    "reviewer": args.name,
                }, ensure_ascii=False) + "\n")
            print(f"recorded: {choice or 'a'}\n")
            continue

        reviewed.add(d["source_chunk_id"])
        with open(seen_path, "w", encoding="utf-8") as f:
            json.dump(sorted(reviewed), f)

        if choice == "r":
            print("rejected\n")
            continue

        question, answer = d["question"], d["answer"]
        if choice == "e":
            new_q = input(f"Question [{question}]\n> ").strip()
            if new_q:
                question = new_q
            new_a = input(f"Answer [{answer}]\n> ").strip()
            if new_a:
                answer = new_a

        count += 1
        row = {
            "qid": f"{args.name}_{count:03d}",
            "question": question,
            "answer": answer,
            "source_chunk_id": d["source_chunk_id"],
            "source_url": d["source_url"],
            "section_group": d["section_group"],
            "answerable": True,
            "author": args.name,
            "origin": "drafted_then_verified",
            "edited": choice == "e",
        }
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"accepted as {row['qid']}  (total {count})\n")

    print(f"\n{count} verified question(s) in {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--name", default="", help="Who is verifying")
    parser.add_argument("--n", type=int, default=60, help="How many to draft")
    parser.add_argument("--size", type=int, default=800)
    parser.add_argument("--start", type=int, default=0,
                        help="Skip this many drafts, so reviewers take different slices")
    parser.add_argument("--limit", type=int, default=0,
                        help="Review at most this many drafts (0 = all)")
    parser.add_argument("--agreement", action="store_true",
                        help="Agreement pass: everyone judges the same drafts independently")
    args = parser.parse_args()

    if args.draft:
        draft(args)
    elif args.verify:
        if not args.name:
            print("--verify needs --name, e.g. --name elaa")
            return
        args.name = args.name.lower().strip()
        verify(args)
    else:
        print("Use --draft or --verify. See the top of this file.")


if __name__ == "__main__":
    main()
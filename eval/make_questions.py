"""
make_questions.py  -  build the evaluation set for Project 2.

The brief requires 100+ question-answer pairs, each with the source
passage that supports the answer. That source is what makes recall@k
computable: without it there is nothing to check whether retrieval found
the right chunk.

This tool shows you one chunk at a time and asks you to write a question
it genuinely answers, plus the answer. It records the chunk id for you.

HOW TO RUN (from Project_2)
    python eval/make_questions.py --name elaa
    python eval/make_questions.py --name amir

Each person writes to their own file, data/questions_<name>.jsonl, and
retrieval_eval.load_questions globs them together, so nobody has to merge
anything by hand and nobody's work can be silently overwritten.

UNANSWERABLE QUESTIONS
The service has to say "I don't know" when the documents do not cover
something, and the brief grades that. You cannot measure it without
questions that have no answer in the corpus. Run:

    python eval/make_questions.py --name elaa --unanswerable

and write plausible FastAPI questions the docs genuinely do not answer.
Aim for 10 to 15 of these between you.

COMMANDS WHILE RUNNING
    s   skip this chunk (too thin, or a list of links)
    q   save and quit

Progress is written after every entry, so quitting loses nothing.
"""

import argparse
import json
import os
import random
import sys

CHUNKS_PATH = "data/processed/chunks_{size}.jsonl"
OUT_PATH = "data/questions_{name}.jsonl"
RANDOM_SEED = 17


def load_chunks(size):
    path = CHUNKS_PATH.format(size=size)
    if not os.path.exists(path):
        print(f"ERROR: {path} not found.")
        print(f"Run first:  python index/load_and_chunk.py --size {size}")
        return None
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def load_existing(path):
    """Return the rows already written, so a session can resume."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ask(prompt):
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return "q"


def run_answerable(args, out_path, existing):
    chunks = load_chunks(args.size)
    if chunks is None:
        return

    used = {r["source_chunk_id"] for r in existing if r.get("source_chunk_id")}
    skipped_path = out_path.replace(".jsonl", "_skipped.json")
    skipped = set()
    if os.path.exists(skipped_path):
        with open(skipped_path, "r", encoding="utf-8") as f:
            skipped = set(json.load(f))

    # Each person gets a different shuffle, seeded from their name, so two
    # people working from the same corpus do not start at the same chunk and
    # write near-identical questions about it.
    pool = [c for c in chunks
            if c["chunk_id"] not in used
            and c["chunk_id"] not in skipped
            and c["n_chars"] >= 200]
    random.seed(RANDOM_SEED + sum(ord(ch) for ch in args.name))
    random.shuffle(pool)

    print(f"\n{len(existing)} question(s) already written by {args.name}.")
    print(f"{len(pool)} chunks available.")
    print("Write a question this chunk genuinely answers. 's' to skip, 'q' to quit.\n")

    count = len(existing)
    for chunk in pool:
        print("=" * 72)
        print(f"{chunk['doc_title']}  >  {chunk['section']}   [{chunk['section_group']}]")
        print(f"{chunk['url']}")
        print("-" * 72)
        print(chunk["text"][:1400])
        if len(chunk["text"]) > 1400:
            print(f"... ({len(chunk['text']) - 1400} more characters)")
        print("=" * 72)

        question = ask("\nQuestion (s=skip, q=quit): ")
        if question.lower() == "q":
            break
        if question.lower() == "s" or not question:
            skipped.add(chunk["chunk_id"])
            with open(skipped_path, "w", encoding="utf-8") as f:
                json.dump(sorted(skipped), f)
            print("skipped\n")
            continue

        answer = ask("Answer:          ")
        if answer.lower() == "q":
            break
        if not answer:
            print("No answer given, skipping this chunk.\n")
            skipped.add(chunk["chunk_id"])
            continue

        count += 1
        row = {
            "qid": f"{args.name}_{count:03d}",
            "question": question,
            "answer": answer,
            "source_chunk_id": chunk["chunk_id"],
            "source_url": chunk["url"],
            "section_group": chunk["section_group"],
            "answerable": True,
            "author": args.name,
        }
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"saved {row['qid']}  (total {count})\n")

    print(f"\nDone. {count} question(s) in {out_path}")


def run_unanswerable(args, out_path, existing):
    print("\nUNANSWERABLE QUESTIONS")
    print("Write plausible FastAPI questions the documentation does NOT answer,")
    print("so we can measure whether the service correctly says 'I don't know'.")
    print("Good examples: questions about other frameworks, about versions or")
    print("features that do not exist, or about things outside the docs entirely.")
    print("Type 'q' to finish.\n")

    count = len(existing)
    while True:
        question = ask("Unanswerable question (q=quit): ")
        if question.lower() == "q" or not question:
            break
        why = ask("Why is it unanswerable? ")
        if why.lower() == "q":
            break

        count += 1
        row = {
            "qid": f"{args.name}_u{count:03d}",
            "question": question,
            "answer": "I don't know",
            "source_chunk_id": None,
            "source_url": None,
            "section_group": None,
            "answerable": False,
            "note": why,
            "author": args.name,
        }
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"saved {row['qid']}  (total {count})\n")

    print(f"\nDone. {count} entries in {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True,
                        help="Who is writing: elaa or amir")
    parser.add_argument("--size", type=int, default=800)
    parser.add_argument("--unanswerable", action="store_true",
                        help="Write questions the docs cannot answer")
    args = parser.parse_args()

    args.name = args.name.lower().strip()
    out_path = OUT_PATH.format(name=args.name)
    os.makedirs("data", exist_ok=True)
    existing = load_existing(out_path)

    if args.unanswerable:
        run_unanswerable(args, out_path, existing)
    else:
        run_answerable(args, out_path, existing)


if __name__ == "__main__":
    main()
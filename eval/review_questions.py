"""
review_questions.py  -  a second pass over the verified evaluation set.

The first pass accepted every draft it was shown. That is weak evidence of
careful review, so this re-reads each question beside the passage it was
written from and asks for a verdict again, this time with the passage in
full and no drafting momentum behind it.

It is NOT here to manufacture rejections. If a question survives scrutiny,
keep it. Finding nothing wrong is a valid outcome and should be reported as
one.

WHAT TO REJECT
  - the passage does not actually answer the question
  - the answer states something the passage does not
  - the question is about the passage rather than about FastAPI
    ("what does this section describe")
  - another question already tests the same fact from the same passage

WHAT TO EDIT RATHER THAN REJECT
  - the answer is right but sloppy, or includes a detail the passage lacks
  - the question is right but vague

HOW TO RUN (from Project_2)
    python eval/review_questions.py --name elaa
    python eval/review_questions.py --name elaa --from elaa_046
    python eval/review_questions.py --name amir --from amir_035
    python eval/review_questions.py --clusters          # report only

--from skips ahead to a qid, so a second pass can start at the questions
added most recently rather than re-reading the whole set.

Removals are written when you quit or finish. A .bak copy is kept.
"""

import argparse
import glob
import json
import os
import shutil

CHUNKS_PATH = "data/processed/chunks_800.jsonl"
QUESTIONS_GLOB = "data/questions_*.jsonl"


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_all_questions():
    out = {}
    for path in sorted(glob.glob(QUESTIONS_GLOB)):
        if path.endswith("_skipped.json"):
            continue
        out[path] = load_jsonl(path)
    return out


def report_clusters(by_file):
    """Questions written from the same passage, which may be redundant."""
    by_chunk = {}
    for path, rows in by_file.items():
        for r in rows:
            cid = r.get("source_chunk_id")
            if r.get("answerable", True) and cid:
                by_chunk.setdefault(cid, []).append(r)

    clusters = {c: rs for c, rs in by_chunk.items() if len(rs) > 1}
    if not clusters:
        print("No two questions share a source passage.")
        return

    print(f"{len(clusters)} passage(s) have more than one question written "
          f"from them.\n")
    print("Sharing a passage is not automatically wrong - two different")
    print("phrasings of a question is a reasonable retrieval test. It is wrong")
    print("when both questions ask the same thing.\n")
    for cid, rows in sorted(clusters.items()):
        print(f"  {cid}")
        for r in rows:
            print(f"     {r['qid']:<12} {r['question']}")
        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="",
                        help="Whose file to review: elaa or amir")
    parser.add_argument("--from", dest="start_qid", default="",
                        help="Skip to this qid and review from there")
    parser.add_argument("--clusters", action="store_true",
                        help="Only report questions sharing a passage")
    args = parser.parse_args()

    by_file = load_all_questions()
    if not by_file:
        print("No question files found.")
        return

    if args.clusters or not args.name:
        report_clusters(by_file)
        if not args.name:
            print("Pass --name elaa or --name amir to review interactively.")
        return

    path = f"data/questions_{args.name.lower().strip()}.jsonl"
    if path.replace("/", os.sep) not in [p.replace("/", os.sep) for p in by_file]:
        print(f"{path} not found.")
        return

    if not os.path.exists(CHUNKS_PATH):
        print(f"{CHUNKS_PATH} not found.")
        return
    chunks = {c["chunk_id"]: c for c in load_jsonl(CHUNKS_PATH)}

    rows = load_jsonl(path)
    start = 0
    if args.start_qid:
        ids = [r["qid"] for r in rows]
        if args.start_qid not in ids:
            print(f"{args.start_qid} not in {path}")
            return
        start = ids.index(args.start_qid)

    todo = [r for r in rows[start:] if r.get("answerable", True)]
    print(f"\n{len(rows)} question(s) in {path}.")
    print(f"Reviewing {len(todo)}, starting at {todo[0]['qid'] if todo else '-'}.")
    print("k/Enter keep   e edit   r remove   q save and quit\n")

    removed, edited = set(), 0

    for i, r in enumerate(todo, 1):
        chunk = chunks.get(r["source_chunk_id"])
        print("=" * 74)
        print(f"[{i}/{len(todo)}]  {r['qid']}   chunk {r['source_chunk_id']}")
        if chunk:
            print(f"{chunk['doc_title']} > {chunk['section']}")
            print(r.get("source_url", ""))
            print("-" * 74)
            text = chunk["text"]
            print(text[:1400])
            if len(text) > 1400:
                print(f"... ({len(text) - 1400} more characters)")
        else:
            print("!! source chunk not found in the index - this question is broken")
        print("-" * 74)
        print(f"Q: {r['question']}")
        print(f"A: {r['answer']}")
        print("=" * 74)

        choice = input("\n[k]eep / [e]dit / [r]emove / [q]uit: ").strip().lower()
        if choice == "q":
            break
        if choice == "r":
            removed.add(r["qid"])
            print("removed\n")
            continue
        if choice == "e":
            new_q = input(f"Question [{r['question']}]\n> ").strip()
            if new_q:
                r["question"] = new_q
            new_a = input(f"Answer [{r['answer']}]\n> ").strip()
            if new_a:
                r["answer"] = new_a
            r["edited_in_review"] = True
            edited += 1
            print("edited\n")
            continue
        print("kept\n")

    kept = [r for r in rows if r["qid"] not in removed]
    shutil.copyfile(path, path + ".bak")
    with open(path, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{len(removed)} removed, {edited} edited, {len(kept)} remain in {path}")
    if removed:
        print("Removed:", ", ".join(sorted(removed)))
    print(f"Backup of the previous file: {path}.bak")
    print("\nIf you removed or edited anything, rerun ablation.py and")
    print("generation_eval.py so the measurements match the question set.")


if __name__ == "__main__":
    main()

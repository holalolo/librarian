"""
remap_questions.py  -  keep the eval set valid after re-chunking.

Every question records the chunk it was written from, and that chunk id is
what recall@k is measured against. Rebuilding the chunks renumbers
everything, so without remapping, all 70 questions would point at the
wrong passages and every measurement would silently become nonsense.

HOW IT MATCHES
For each question, it takes the OLD chunk's text and finds the NEW chunk
that best overlaps it, restricted to chunks from the same source file.
Same file plus near-identical wording is a strong signal: the content did
not change, only the markup around it and the numbering.

The score is the fraction of the OLD chunk's distinct words that still
appear in the candidate. That is an overlap coefficient, not Jaccard:
dividing by the union would penalise a new chunk for being shorter, and
being shorter is exactly what the markup fix did to the chunks we most
need to match.

Matches below MIN_SCORE are reported rather than guessed at. A question
whose passage genuinely vanished (for example, a chunk that was pure HTML
and is now correctly dropped) should be removed from the eval set, not
silently pointed somewhere plausible.

HOW TO RUN (from Project_2), BEFORE rebuilding:
    copy data\\processed\\chunks_800.jsonl data\\processed\\chunks_800_OLD.jsonl
    python index/load_and_chunk.py --size 800
    python index/build_index.py --size 800
    python eval/remap_questions.py

It rewrites data/questions_*.jsonl in place and keeps .bak copies.
"""

import argparse
import glob
import json
import os
import re
import shutil

OLD_CHUNKS = "data/processed/chunks_800_OLD.jsonl"
NEW_CHUNKS = "data/processed/chunks_{size}.jsonl"
QUESTIONS_GLOB = "data/questions_*.jsonl"
MIN_SCORE = 0.30

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def words(text):
    return set(TOKEN_RE.findall(text.lower()))


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def best_match(old_chunk, new_by_source):
    """The new chunk from the same file whose wording overlaps most."""
    candidates = new_by_source.get(old_chunk["source_path"], [])
    if not candidates:
        return None, 0.0

    old_words = words(old_chunk["text"])
    if not old_words:
        return None, 0.0

    best, best_score = None, 0.0
    for cand in candidates:
        cand_words = words(cand["text"])
        if not cand_words:
            continue
        overlap = len(old_words & cand_words)
        # Asymmetric on purpose: the new chunk may be shorter than the old
        # one because markup was stripped out of it. What matters is how
        # much of the OLD passage still appears in the candidate.
        score = overlap / len(old_words)
        if score > best_score:
            best, best_score = cand, score
    return best, best_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=800)
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would change without writing")
    args = parser.parse_args()

    if not os.path.exists(OLD_CHUNKS):
        print(f"ERROR: {OLD_CHUNKS} not found.")
        print("Before rebuilding, keep a copy of the old chunks:")
        print(r"  copy data\processed\chunks_800.jsonl data\processed\chunks_800_OLD.jsonl")
        return

    new_path = NEW_CHUNKS.format(size=args.size)
    if not os.path.exists(new_path):
        print(f"ERROR: {new_path} not found. Rebuild the chunks first.")
        return

    old_chunks = {c["chunk_id"]: c for c in load_jsonl(OLD_CHUNKS)}
    new_chunks = load_jsonl(new_path)
    new_by_source = {}
    for c in new_chunks:
        new_by_source.setdefault(c["source_path"], []).append(c)

    print(f"Old chunks: {len(old_chunks)}   New chunks: {len(new_chunks)}\n")

    total = remapped = unchanged = failed = skipped = 0
    problems = []

    for path in sorted(glob.glob(QUESTIONS_GLOB)):
        if path.endswith("_skipped.json"):
            continue
        rows = load_jsonl(path)
        changed_rows = []

        for row in rows:
            total += 1
            old_id = row.get("source_chunk_id")

            if not row.get("answerable", True) or not old_id:
                skipped += 1          # unanswerable questions have no source
                changed_rows.append(row)
                continue

            old_chunk = old_chunks.get(old_id)
            if old_chunk is None:
                failed += 1
                problems.append((row["qid"], old_id, "old chunk not found", 0.0))
                changed_rows.append(row)
                continue

            match, score = best_match(old_chunk, new_by_source)
            if match is None or score < MIN_SCORE:
                failed += 1
                problems.append((row["qid"], old_id,
                                 "no good match - passage may have been dropped",
                                 score))
                changed_rows.append(row)
                continue

            if match["chunk_id"] == old_id:
                unchanged += 1
            else:
                remapped += 1
            row["source_chunk_id"] = match["chunk_id"]
            row["source_url"] = match["url"]
            row["remap_score"] = round(score, 3)
            changed_rows.append(row)

        if not args.dry_run:
            shutil.copyfile(path, path + ".bak")
            with open(path, "w", encoding="utf-8") as f:
                for row in changed_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{os.path.basename(path)}: {len(rows)} rows")

    print(f"\n{'DRY RUN - nothing written' if args.dry_run else 'Rewritten (.bak kept)'}")
    print(f"  total questions     {total}")
    print(f"  remapped to new id  {remapped}")
    print(f"  id unchanged        {unchanged}")
    print(f"  no source (unanswerable) {skipped}")
    print(f"  FAILED              {failed}")

    if problems:
        print("\nThese need a decision - their passage may no longer exist:")
        for qid, old_id, reason, score in problems:
            print(f"  {qid:<14} was {old_id}  score {score:.2f}  {reason}")
        print("\nIf a passage was pure markup that the chunker now correctly")
        print("drops, remove that question from the eval set and say so in")
        print("the postmortem. Do not point it at a different passage.")
    else:
        print("\nEvery answerable question was remapped. The eval set is valid")
        print("against the new index - rerun ablation.py and generation_eval.py.")


if __name__ == "__main__":
    main()
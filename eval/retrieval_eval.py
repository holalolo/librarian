"""
retrieval_eval.py  -  measure retrieval quality, separately from generation.

The brief is explicit: "Retrieval and generation are measured separately.
A good answer from the wrong passage is a bug." This script measures only
whether search finds the right passage.

THE METRIC
recall@k - for each question, the chunk the question was written from is
the known-correct passage. Recall@k is the fraction of questions whose
source chunk appears in the top k results.

Read recall@1 first. The service retrieves five chunks and sends the best
four to the generator (TOP_K and N_CONTEXT in generation/answer.py), so a
chunk sitting at rank 5 usually never reaches the model at all. Recall@5
is the outer bound of what retrieval could possibly supply; recall@1 is
what the reranker is actually being paid to improve.

Unanswerable questions are excluded here: they have no source passage, so
there is nothing for retrieval to find. They are measured in the
generation eval instead, by whether the service says "I don't know".

HOW TO RUN (from Project_2)
    python eval/retrieval_eval.py                      # hybrid_rerank
    python eval/retrieval_eval.py --mode bm25
    python eval/retrieval_eval.py --size 400

OUTPUT
    results/retrieval_eval_<mode>_<size>.csv  - one row per question
    plus recall@1/3/5/10 and latency printed to the terminal.
"""

import argparse
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "retrieval"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "index"))

QUESTIONS_GLOB = "data/questions_*.jsonl"
RESULTS_DIR = "results"
DEFAULT_KS = (1, 3, 5, 10)


def load_questions(answerable_only=True):
    """
    Load and merge every team member's question file.

    Globbing the files is the merge step: each person writes
    data/questions_<name>.jsonl and this reads them all, so nobody has to
    hand-combine anything and nobody's work can be silently overwritten.
    """
    rows = []
    for path in sorted(glob.glob(QUESTIONS_GLOB)):
        if path.endswith("_skipped.json"):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if answerable_only and not row.get("answerable", True):
                    continue
                rows.append(row)
    return rows


def evaluate(searcher, questions, mode, ks=DEFAULT_KS, group_filter=False):
    """
    Run every question through the searcher and score recall@k.

    Returns a dict of metrics and a list of per-question rows.
    """
    max_k = max(ks)
    hits = {k: 0 for k in ks}
    ranks = []
    latencies = []
    rows = []

    for q in questions:
        gold = q["source_chunk_id"]
        group = q.get("section_group") if group_filter else None
        results, timings = searcher.search(
            q["question"], k=max_k, mode=mode, group=group
        )
        found_ids = [r["chunk_id"] for r in results]

        rank = found_ids.index(gold) + 1 if gold in found_ids else None
        if rank is not None:
            ranks.append(rank)
        for k in ks:
            if rank is not None and rank <= k:
                hits[k] += 1

        latencies.append(timings["total_ms"])
        rows.append({
            "qid": q["qid"],
            "question": q["question"],
            "gold_chunk_id": gold,
            "found_rank": rank if rank is not None else "",
            "top1_chunk_id": found_ids[0] if found_ids else "",
            "latency_ms": timings["total_ms"],
            "author": q.get("author", ""),
        })

    n = len(questions)
    latencies_sorted = sorted(latencies)

    def pct(p):
        if not latencies_sorted:
            return 0.0
        idx = min(int(len(latencies_sorted) * p), len(latencies_sorted) - 1)
        return latencies_sorted[idx]

    metrics = {
        "mode": mode,
        "n_questions": n,
        "recall": {k: (hits[k] / n if n else 0.0) for k in ks},
        # Mean reciprocal rank rewards putting the right chunk first rather
        # than merely somewhere in the top k, so two modes with equal
        # recall@5 can still be told apart.
        "mrr": (sum(1.0 / r for r in ranks) / n) if n else 0.0,
        "latency_p50_ms": pct(0.50),
        "latency_p95_ms": pct(0.95),
        "latency_mean_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
    }
    return metrics, rows


def print_metrics(metrics):
    r = metrics["recall"]
    print(f"\nMode: {metrics['mode']}   questions: {metrics['n_questions']}")
    for k in sorted(r):
        print(f"  recall@{k:<3} {r[k]*100:5.1f}%")
    print(f"  MRR        {metrics['mrr']:.3f}")
    print(f"  latency    p50 {metrics['latency_p50_ms']}ms   "
          f"p95 {metrics['latency_p95_ms']}ms   "
          f"mean {metrics['latency_mean_ms']}ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="hybrid_rerank",
                        choices=("bm25", "vector", "hybrid", "hybrid_rerank"))
    parser.add_argument("--size", type=int, default=800)
    parser.add_argument("--group-filter", action="store_true",
                        help="Filter by the question's own section_group")
    args = parser.parse_args()

    from search import Searcher

    questions = load_questions(answerable_only=True)
    if not questions:
        print("No questions found in data/questions_*.jsonl")
        print("Write some first:  python eval/make_questions.py --name elaa")
        return
    print(f"Loaded {len(questions)} answerable questions.")

    searcher = Searcher(size=args.size,
                        load_reranker=(args.mode == "hybrid_rerank"))
    metrics, rows = evaluate(searcher, questions, args.mode,
                             group_filter=args.group_filter)
    print_metrics(metrics)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR,
                       f"retrieval_eval_{args.mode}_{args.size}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    misses = [r for r in rows if r["found_rank"] == ""]
    print(f"\n{len(misses)} question(s) where the source chunk was not in the top 10.")
    for r in misses[:5]:
        print(f"  {r['qid']}: {r['question'][:70]}")
    if len(misses) > 5:
        print(f"  ... and {len(misses) - 5} more (see the CSV)")
    print(f"\nPer-question results: {out}")


if __name__ == "__main__":
    main()
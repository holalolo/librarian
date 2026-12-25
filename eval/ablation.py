"""
ablation.py  -  the ablation table the brief requires.

Runs the same questions through all four retrieval configurations and
prints what each stage adds:

    keyword only      BM25
    vector only       dense embeddings
    hybrid            both, fused with Reciprocal Rank Fusion
    hybrid + reranker hybrid, reordered by a cross-encoder

The point is to show what hybrid search and the reranker each contributed,
rather than asserting that they help. If a stage adds nothing on your
questions, that is a finding worth reporting, not a failure to hide.

Latency is reported beside recall because they trade against each other:
the reranker usually buys accuracy at a large cost in milliseconds, and
Week 8 is about deciding whether that trade is worth keeping.

HOW TO RUN (from Project_2)
    python eval/ablation.py
    python eval/ablation.py --size 400        # compare chunk sizes
    python eval/ablation.py --chunk-sweep     # all sizes, hybrid_rerank only

OUTPUT
    results/ablation_<size>.csv
    a markdown table printed ready to paste into the report
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "retrieval"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "index"))

from retrieval_eval import load_questions, evaluate, DEFAULT_KS

RESULTS_DIR = "results"
MODES = ("bm25", "vector", "hybrid", "hybrid_rerank")
LABELS = {
    "bm25": "Keyword only (BM25)",
    "vector": "Vector only",
    "hybrid": "Hybrid (RRF)",
    "hybrid_rerank": "Hybrid + reranker",
}


def run_for_size(size, questions, modes=MODES):
    from search import Searcher

    # Load the reranker once if any mode needs it, rather than per mode.
    searcher = Searcher(size=size,
                        load_reranker=any(m == "hybrid_rerank" for m in modes))
    all_metrics = []
    for mode in modes:
        print(f"  running {mode} ...", flush=True)
        metrics, _rows = evaluate(searcher, questions, mode)
        all_metrics.append(metrics)
    return all_metrics


def markdown_table(all_metrics, ks=DEFAULT_KS):
    header = ("| Configuration | " +
              " | ".join(f"Recall@{k}" for k in ks) +
              " | MRR | p50 ms | p95 ms |")
    sep = "| --- | " + " | ".join("---" for _ in ks) + " | --- | --- | --- |"
    lines = [header, sep]
    for m in all_metrics:
        cells = " | ".join(f"{m['recall'][k]*100:.1f}%" for k in ks)
        lines.append(
            f"| {LABELS.get(m['mode'], m['mode'])} | {cells} | "
            f"{m['mrr']:.3f} | {m['latency_p50_ms']:.0f} | {m['latency_p95_ms']:.0f} |"
        )
    return "\n".join(lines)


def deltas(all_metrics, ks=(1, 5)):
    """
    What each stage added, in recall percentage points.

    Reported at rank 1 as well as rank 5 on purpose. At recall@5 the
    reranker contributes +0.0 points and looks worthless, because by then
    fusion has already put the right chunk somewhere in the top five. Its
    actual job is deciding which of those five goes first, and only
    recall@1 shows that. Only four chunks ever reach the generator, so
    rank 1 is the number that matters here.
    """
    by_mode = {m["mode"]: m for m in all_metrics}
    out = []
    for k in ks:
        if "bm25" in by_mode and "hybrid" in by_mode:
            d = (by_mode["hybrid"]["recall"][k] - by_mode["bm25"]["recall"][k]) * 100
            out.append(f"Hybrid over keyword only:  {d:+.1f} points recall@{k}")
        if "vector" in by_mode and "hybrid" in by_mode:
            d = (by_mode["hybrid"]["recall"][k] - by_mode["vector"]["recall"][k]) * 100
            out.append(f"Hybrid over vector only:   {d:+.1f} points recall@{k}")
        if "hybrid" in by_mode and "hybrid_rerank" in by_mode:
            d = (by_mode["hybrid_rerank"]["recall"][k] - by_mode["hybrid"]["recall"][k]) * 100
            ms = by_mode["hybrid_rerank"]["latency_p95_ms"] - by_mode["hybrid"]["latency_p95_ms"]
            out.append(f"Reranker over hybrid:      {d:+.1f} points recall@{k}, "
                       f"{ms:+.0f}ms at p95")
        if k != ks[-1]:
            out.append("")
    return out


def write_csv(all_metrics, path, ks=DEFAULT_KS):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = (["mode", "n_questions"] + [f"recall_at_{k}" for k in ks] +
              ["mrr", "latency_p50_ms", "latency_p95_ms", "latency_mean_ms"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for m in all_metrics:
            row = {"mode": m["mode"], "n_questions": m["n_questions"],
                   "mrr": round(m["mrr"], 4),
                   "latency_p50_ms": m["latency_p50_ms"],
                   "latency_p95_ms": m["latency_p95_ms"],
                   "latency_mean_ms": m["latency_mean_ms"]}
            for k in ks:
                row[f"recall_at_{k}"] = round(m["recall"][k], 4)
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=800)
    parser.add_argument("--chunk-sweep", action="store_true",
                        help="Compare chunk sizes 400/800/1600 instead of modes")
    args = parser.parse_args()

    questions = load_questions(answerable_only=True)
    if not questions:
        print("No questions found in data/questions_*.jsonl")
        print("Write some first:  python eval/make_questions.py --name elaa")
        return
    print(f"Loaded {len(questions)} answerable questions.\n")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.chunk_sweep:
        print("Chunk size sweep (hybrid + reranker)\n")
        rows = []
        for size in (400, 800, 1600):
            path = f"data/processed/chunks_{size}.jsonl"
            if not os.path.exists(path):
                print(f"  skipping size {size}: {path} not built")
                continue
            print(f"Chunk size {size}:")
            metrics = run_for_size(size, questions, modes=("hybrid_rerank",))[0]
            metrics["mode"] = f"chunk_{size}"
            rows.append(metrics)
        if rows:
            print("\n" + markdown_table(rows))
            write_csv(rows, os.path.join(RESULTS_DIR, "ablation_chunk_sizes.csv"))
            print(f"\nSaved to {RESULTS_DIR}/ablation_chunk_sizes.csv")
        return

    print(f"Retrieval ablation at chunk size {args.size}\n")
    all_metrics = run_for_size(args.size, questions)

    print("\n" + markdown_table(all_metrics))
    print("\nWhat each stage added:")
    for line in deltas(all_metrics):
        print(f"  {line}")

    out = os.path.join(RESULTS_DIR, f"ablation_{args.size}.csv")
    write_csv(all_metrics, out)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
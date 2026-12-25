"""
optimise.py  -  the Week 8 optimisation measurement.

The brief asks for a 50% cut in cost per request or p95 latency, losing at
most 2 points of accuracy, measured before and after on the same test set.

WHAT DOMINATES THE COST
The ablation (results/ablation_800.csv) showed where the time goes:

    Keyword only          p95      7 ms
    Vector only           p95     15 ms
    Hybrid (RRF)          p95     49 ms
    Hybrid + reranker     p95    787 ms

Search and fusion are nearly free; the cross-encoder is everything. It
scores the query against every candidate in the pool, one forward pass
each, so latency is close to linear in pool size. Shrinking the pool
should shrink rerank latency in proportion - and the question this
script answers is how much recall that costs.

Those figures are at the shipped pool of 10. The sweep below starts from
50, the pool this project used before Week 8, where retrieval p95 was
3,185 ms.

WHY THIS SWEEP IS FREE
Retrieval and reranking run locally, so this makes no API calls and uses
no quota. You can run it as often as you like. Only the final
confirmation run (generation_eval.py with the chosen pool) costs money.

HOW TO RUN (from Project_2)
    python eval/optimise.py
    python eval/optimise.py --pools 50,30,20,15,10,5

OUTPUT
    results/optimisation_sweep.csv
    a before/after table ready for optimisation.md
"""

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "retrieval"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "index"))

from retrieval_eval import load_questions

RESULTS_DIR = "results"
DEFAULT_POOLS = (50, 30, 20, 15, 10, 5)
KS = (1, 3, 5)


def evaluate_pool(searcher, questions, pool, ks=KS):
    """Recall@k and latency for one pool size, reranking enabled."""
    hits = {k: 0 for k in ks}
    latencies = []

    for q in questions:
        results, timings = searcher.search(
            q["question"], k=max(ks), mode="hybrid_rerank", pool=pool
        )
        found = [r["chunk_id"] for r in results]
        gold = q["source_chunk_id"]
        for k in ks:
            if gold in found[:k]:
                hits[k] += 1
        latencies.append(timings["total_ms"])

    n = len(questions)
    latencies.sort()
    return {
        "pool": pool,
        "n": n,
        "recall": {k: hits[k] / n if n else 0.0 for k in ks},
        "p50_ms": latencies[len(latencies) // 2] if latencies else 0,
        "p95_ms": latencies[min(int(len(latencies) * 0.95), len(latencies) - 1)] if latencies else 0,
        "mean_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools", default=",".join(str(p) for p in DEFAULT_POOLS),
                        help="Comma-separated pool sizes to test")
    parser.add_argument("--size", type=int, default=800)
    args = parser.parse_args()

    pools = [int(p) for p in args.pools.split(",") if p.strip()]

    from search import Searcher

    questions = load_questions(answerable_only=True)
    if not questions:
        print("No questions found in data/questions_*.jsonl")
        return
    print(f"Loaded {len(questions)} answerable questions.")
    print(f"Sweeping rerank pool sizes: {pools}")
    print("No API calls - retrieval and reranking are local.\n")

    searcher = Searcher(size=args.size, load_reranker=True)

    rows = []
    for pool in pools:
        print(f"  pool={pool} ...", end=" ", flush=True)
        start = time.time()
        row = evaluate_pool(searcher, questions, pool)
        rows.append(row)
        print(f"recall@5 {row['recall'][5]*100:.1f}%  "
              f"p95 {row['p95_ms']:.0f}ms  ({time.time()-start:.0f}s)")

    baseline = rows[0]

    print("\n" + "=" * 78)
    print("POOL SIZE SWEEP")
    print("=" * 78)
    header = ("| Rerank pool | " + " | ".join(f"Recall@{k}" for k in KS) +
              " | p50 ms | p95 ms | p95 change | Recall@5 change |")
    print(header)
    print("| --- | " + " | ".join("---" for _ in KS) + " | --- | --- | --- | --- |")
    for row in rows:
        lat_change = ((row["p95_ms"] - baseline["p95_ms"]) / baseline["p95_ms"] * 100
                      if baseline["p95_ms"] else 0)
        rec_change = (row["recall"][5] - baseline["recall"][5]) * 100
        cells = " | ".join(f"{row['recall'][k]*100:.1f}%" for k in KS)
        print(f"| {row['pool']} | {cells} | {row['p50_ms']:.0f} | {row['p95_ms']:.0f} | "
              f"{lat_change:+.1f}% | {rec_change:+.1f} pts |")

    # The brief's rule: at least 50% off, at most 2 points of accuracy lost.
    print("\nConfigurations meeting the brief (p95 cut >= 50%, recall@5 loss <= 2 points):")
    winners = []
    for row in rows[1:]:
        lat_cut = (baseline["p95_ms"] - row["p95_ms"]) / baseline["p95_ms"] * 100
        rec_loss = (baseline["recall"][5] - row["recall"][5]) * 100
        if lat_cut >= 50 and rec_loss <= 2.0:
            winners.append((row, lat_cut, rec_loss))
            # rec_loss is a LOSS, so a positive value means recall fell.
            # Printing it with {:+} labelled a drop as a gain.
            direction = "lost" if rec_loss > 0 else "gained"
            print(f"  pool={row['pool']:<3} p95 {lat_cut:.1f}% faster, "
                  f"recall@5 {direction} {abs(rec_loss):.1f} points")
    if not winners:
        print("  none - report the closest trade-off and say why you chose it")
    else:
        best = max(winners, key=lambda w: w[1])
        direction = "lost" if best[2] > 0 else "gained"
        print(f"\nRecommended: pool={best[0]['pool']} "
              f"({best[1]:.1f}% faster retrieval, "
              f"recall@5 {direction} {abs(best[2]):.1f} points)")
        print("\nTo adopt it, set FUSION_POOL in retrieval/search.py, then rerun")
        print("generation_eval.py to confirm correctness did not drop more than")
        print("2 points. That confirmation run is the only part that costs API calls.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "optimisation_sweep.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        fields = (["pool", "n"] + [f"recall_at_{k}" for k in KS] +
                  ["p50_ms", "p95_ms", "mean_ms"])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out_row = {"pool": row["pool"], "n": row["n"], "p50_ms": row["p50_ms"],
                       "p95_ms": row["p95_ms"], "mean_ms": row["mean_ms"]}
            for k in KS:
                out_row[f"recall_at_{k}"] = round(row["recall"][k], 4)
            writer.writerow(out_row)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()

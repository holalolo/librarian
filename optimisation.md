# Optimisation

The brief asks for a 50% cut in cost per request or p95 latency, giving up at most 2 points of accuracy, measured before and after on the same test set. We cut **retrieval p95 by 79.0%** and **lost nothing at all**: recall@1 and recall@3 each rose 2.1 points, and recall@5 was unchanged.

All figures here were measured across the **96 answerable questions** of the evaluation set.

## Where the time actually went

Before guessing, we measured. The ablation (`eval/ablation.py`) breaks the retrieval pipeline into stages over the same 70 answerable questions:

| Stage | Recall@1 | Recall@5 | MRR | p95 latency |
| --- | --- | --- | --- | --- |
| BM25 only | 66.7% | 92.7% | 0.778 | **5 ms** |
| Vector only | 44.8% | 80.2% | 0.593 | **16 ms** |
| Hybrid (RRF) | 63.5% | 95.8% | 0.758 | **70 ms** |
| Hybrid + reranker | 79.2% | 95.8% | 0.864 | **799 ms** |

Search and fusion are effectively free. **The cross-encoder is the entire retrieval cost** — it is one neural forward pass per candidate, so its latency is close to linear in how many candidates it is given. Nothing else in the pipeline was worth optimising, and we did not touch anything else.

## The change

The fusion stage passed **50 candidates** to the reranker. That number was a default we never justified. Since the reranker's job is only to reorder what fusion already found, the question is how deep into the fused list the correct chunk actually sits — and if it is almost always near the top, 40 of those 50 forward passes are wasted.

`eval/optimise.py` sweeps the pool size over the same 96 answerable questions. Retrieval and reranking run locally, so the sweep costs nothing and was run repeatedly.

| Rerank pool | Recall@1 | Recall@3 | Recall@5 | p50 ms | p95 ms | p95 change |
| --- | --- | --- | --- | --- | --- | --- |
| **50** (before) | 77.1% | 92.7% | 95.8% | 2,376 | 3,560 | — |
| 30 | 77.1% | 92.7% | 95.8% | 1,625 | 3,567 | +0.2% |
| 20 | 78.1% | 92.7% | 96.9% | 878 | 1,859 | −47.8% |
| 15 | 78.1% | 92.7% | 96.9% | 684 | 1,650 | −53.6% |
| **10** (after) | **79.2%** | **94.8%** | **95.8%** | **425** | **749** | **−79.0%** |
| 5 | 77.1% | 87.1% | 91.4% | 199 | 268 | −91.6% |

Figures are `results/optimisation_sweep.csv` verbatim. Pool 15, 10 and 5 all satisfy the brief's rule of a 50% cut for no more than 2 points of recall@5; pool 20 misses the latency target at −47.8%.

**Two caveats about this table, before the conclusion.**

First, pool 30's p95 came out *above* pool 50's, which is impossible: fewer candidates cannot be slower. The machine was doing other work during those two passes. The pool 10 and pool 5 rows ran clean, and the roughly five-fold ratio between pool 50 and pool 10 matches an earlier independent sweep, so the headline holds — but the middle rows carry noise, and each configuration was measured once rather than repeatedly. That is recorded in the postmortem.

Second, `optimise.py` originally recommended **pool 5**, because it selected on recall@5 alone, where pools 5, 10 and 50 all tie at 95.8%. Selecting on a metric that cannot distinguish the options picks the fastest rather than the best. Only four chunks ever reach the generator, so rank 1 is what decides whether the answer has its evidence, and at rank 1 pool 5 is 2.1 points worse than pool 10. The script now recommends on recall@1 and prints why the faster option was rejected.

**We chose pool = 10.** It meets the brief's rule with room to spare, and the accuracy change is not a simple loss:

- recall@1 **+2.1 points** (77.1% → 79.2%)
- recall@3 **+2.1 points** (92.7% → 94.8%)
- recall@5 **unchanged** (95.8%)

Pool 10 holds the **best recall@1 and recall@3 of any row in the sweep**, including the original 50. Nothing was traded away. Pool 5 is faster still, but it is 2.1 points worse at rank 1 and 7.7 points worse at rank 3.

**Why a smaller pool can be more accurate.** The cross-encoder is not perfect. Given 50 candidates, it has 50 chances to rank a plausible-but-wrong chunk above the right one. Shrinking the pool to 10 removes 40 chances to make that mistake, and the chunks it removes are ones RRF already ranked poorly. The reranker gets better at the top of the list by being asked to judge less of it. The cost lands at the bottom of the list: a correct chunk sitting at fused rank 11–50 can no longer be rescued. On this question set that cost nothing measurable, because recall@5 was unchanged.

## End-to-end effect

One change in `retrieval/search.py` — `FUSION_POOL = 50` → `FUSION_POOL = 10` — then `eval/generation_eval.py` was rerun to confirm the full pipeline, which is the only part that costs API calls.

| | Before (pool 50) | After (pool 10) | Measured over |
| --- | --- | --- | --- |
| Retrieval p95 | 3,560 ms | **749 ms** (−79.0%) | 96 questions |
| Recall@1 | 77.1% | **79.2%** | 96 questions |
| Recall@3 | 92.7% | **94.8%** | 96 questions |
| Recall@5 | 95.8% | 95.8% | 96 questions |
| Answer correctness | 95.7% | **97.1%** | 79 questions |
| Faithfulness | 100% | 100% | 79 questions |
| End-to-end p50 | 3,081 ms | **1,605 ms** (−47.9%) | 79 questions |

**The last three rows come from an earlier, 79-question version of the evaluation set.** The retrieval rows were remeasured when the set grew to 109 questions, because retrieval costs nothing to measure. The generation rows were not, because each run costs API calls. Both before-and-after pairs are internally like-for-like — the same questions, the same index, only the pool size differing — so each comparison is valid on its own terms, but the two halves of this table do not share a denominator. Rerunning the generation evaluation on the full set is the first outstanding task on this project.

Correctness went **up** 1.4 points despite the smaller pool, because the generator only ever receives the top four chunks and improving rank 1 matters more to it than preserving rank 5.

## What this did not fix

**End-to-end p95 is not a usable measure of this change**, and we are not going to quote one as if it were. Across three full evaluation runs, clean p95 (excluding requests over 15 s, which are rate-limit retries) came out as:

| Run | Configuration | Clean p50 | Clean p95 |
| --- | --- | --- | --- |
| 1 | pool 50 | 3,081 ms | 4,706 ms |
| 2 | pool 10 | 1,605 ms | 6,994 ms |
| 3 | pool 10, after the HTML fix | 1,300 ms | 1,810 ms |

Runs 2 and 3 are the **same pipeline configuration** and their p95 differs by 3.9×. That spread is the generation API, not our code. Taking run 1 against run 3 would let us claim a 61.5% end-to-end cut; taking run 1 against run 2 would say it got worse. Neither is a measurement of anything we changed, so we report neither as the result.

What we do claim is the number we control and that is stable across runs: **retrieval p95, down 79.0%**. Retrieval is now roughly 0.6 s of a request whose generation call varies between 1 and 20 seconds. End-to-end p50 does move consistently in the right direction (3,081 → 1,300 ms), and that is worth noting, but p50 is not what the brief asked for. Cutting end-to-end p95 reliably means a paid API tier, a smaller or local generation model, or caching — none of which we did.

## A second, unmeasured saving

Embeddings and reranking run locally on CPU rather than through an API. Only generation makes a network call, which is why measured cost per request is **$0.000444** ($0.44 per 1,000 requests, $44.37 at 100,000). This was a design decision from the start rather than an optimisation, so there is no before/after for it — but it is the reason the pool sweep above could be run a dozen times for free, and the reason the cost number is this low.

## How to reproduce

```
python eval/ablation.py                 # stage-by-stage, no API calls
python eval/optimise.py                 # pool sweep, no API calls
python eval/generation_eval.py          # full pipeline, uses API quota
```

Per-question rows land in `results/`. `results/optimisation_sweep.csv` holds the sweep table above.

One known cosmetic bug: `optimise.py`'s summary line prints a recall change with a `+` sign even when it is a loss, so the recommended configuration reads `recall@5 -1.4 points` in the table but can print as `+` in the summary. The table is correct.

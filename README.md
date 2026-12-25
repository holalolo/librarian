# The Librarian

A question-answering service over the **FastAPI documentation** — 1,389 indexed chunks holding 101,787 words, drawn from 148 markdown files. (The docs tree is larger, about 169,000 words; `release-notes.md` and a few generated pages are excluded on purpose — see `design.md`.) It retrieves the passages that answer your question, generates an answer grounded in them, cites every claim with a clickable link to the official docs, and says "I don't know" when the corpus does not contain the answer.

Built for CS496 AI Engineering, Project 2.

**Live service:** https://librarian-9vauzyc33htenm8p7j2bww.streamlit.app/

---

## Setup

```
pip install -r requirements.txt
```

Then set your Gemini API key:

```powershell
$env:GEMINI_API_KEY="your-key-here"
```

The index is committed to the repository (4 MB), so there is nothing to build before the first run.

## Run

```
streamlit run app.py
```

Opens at `http://localhost:8501`.

---

## Results

The evaluation set holds **109 questions — 96 answerable and 13 unanswerable** — written by two reviewers working from the corpus independently. Per-question rows are in `results/`.

**The two sections below rest on different subsets, and that is a gap rather than a detail.** Retrieval costs nothing to measure, so it was rerun when the question set grew to 109. Generation costs API calls and has not been rerun since, so those figures come from the earlier 79-question version of the set. Closing that gap is the first outstanding task.

### Retrieval — all 96 answerable questions

| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR | p95 |
| --- | --- | --- | --- | --- | --- |
| BM25 only | 66.7% | 85.4% | 92.7% | 0.778 | 5 ms |
| Vector only | 44.8% | 69.8% | 80.2% | 0.593 | 16 ms |
| Hybrid (RRF) | 63.5% | 83.3% | 95.8% | 0.758 | 70 ms |
| **Hybrid + reranker** | **79.2%** | **94.8%** | **95.8%** | **0.864** | **799 ms** |

Three things in that table are worth reading twice:

- **Keyword search beats dense retrieval decisively**, 66.7% against 44.8% at recall@1. We expected the opposite. On API documentation the question usually contains the exact identifier the docs use, which is what BM25 is built for.
- **Fusion alone makes rank 1 worse**, 63.5% against BM25's 66.7%, because merging by rank lets a weak dense result dilute a strong keyword result at the top.
- **The reranker is what makes fusion worthwhile**: +0.0 points at recall@5 and **+15.6 points at recall@1**. Recall@1 is the figure that matters, because only the top four chunks reach the generator. An ablation summary that reports recall@5 alone makes this component look worthless.

### Generation — earlier 79-question set, not yet rerun

| | |
| --- | --- |
| Correctness | 95.7% (67/70 answerable) |
| Faithfulness | 98.6% (68/69 answers making a claim) |
| Citation accuracy | 98.6% |
| Fabricated citations | **0** |
| Gold chunk retrieved | 94.3% |
| Wrongly refused | 1 (1.4%) |
| Unanswerable questions refused | 100% (9/9) |

Faithfulness is judged by an LLM of the same family as the generator, and we measured that judge to be lenient in Project 1. **98.6% is an upper bound**, not a verified figure — see `postmortem.md`.

### Cost and latency

| | |
| --- | --- |
| Cost per request | **$0.000444** (measured tokens) |
| Per 1,000 requests | $0.44 |
| At 100,000 requests | $44.37 |
| Latency p50 | 1,347 ms |
| Retrieval p95 | 749 ms |

Embeddings and reranking run locally on CPU; only generation makes a network call, which is where the low cost comes from. Full request p95 is dominated by free-tier API variance, not by the pipeline — `optimisation.md` has the honest version.

### Optimisation

Cut the cross-encoder's candidate pool from 50 to 10 after measuring that it accounted for essentially all retrieval latency. Measured across all 96 answerable questions:

| | Before (pool 50) | After (pool 10) |
| --- | --- | --- |
| Retrieval p95 | 3,560 ms | **749 ms (−79.0%)** |
| Recall@1 | 77.1% | **79.2% (+2.1 pts)** |
| Recall@3 | 92.7% | **94.8% (+2.1 pts)** |
| Recall@5 | 95.8% | 95.8% (unchanged) |

Beats the brief's target — a 50% cut for at most 2 points of accuracy — and **lost nothing at all**: pool 10 holds the best recall@1 and recall@3 of any configuration in the sweep, including the original 50.

**Why a smaller pool can be more accurate.** The cross-encoder is not perfect. Given fifty candidates it has fifty chances to rank a plausible but wrong chunk above the right one. Ten removes forty of those chances, and the chunks removed are ones fusion had already ranked poorly. Reasoning in `optimisation.md`.

---

## How it works

**Offline** — `index/load_and_chunk.py` splits the docs on markdown headings into 1,389 chunks, keeping each chunk's title, section, source path and public URL. `index/build_index.py` embeds them with `all-MiniLM-L6-v2` and builds a BM25 index over the same text.

**Online** — BM25 and vector search each return candidates, Reciprocal Rank Fusion merges them, a cross-encoder reranks the top 10, and the best 4 go to `gemini-flash-lite-latest` with instructions to answer only from those passages and cite each claim. If the best reranked chunk scores below −2.0, the service refuses **without calling the model at all** — zero tokens spent.

`design.md` covers why each choice was made, including why a NumPy array rather than a vector database, and the five failure cases we know about.

---

## Repository

```
app.py                      Streamlit service
check_setup.py              Verifies dependencies and index integrity

index/load_and_chunk.py     Section-aware chunking
index/build_index.py        Embeddings + BM25

retrieval/search.py         BM25, vector, hybrid, hybrid+rerank
generation/answer.py        Prompt, citations, both refusal paths

eval/draft_questions.py     Drafts candidate questions from chunks
eval/make_questions.py      Human accept/edit/reject verification
eval/retrieval_eval.py      Recall@k, MRR
eval/ablation.py            Stage-by-stage comparison
eval/generation_eval.py     Correctness, faithfulness, citations, cost
eval/optimise.py            Rerank pool sweep
eval/remap_questions.py     Keeps the eval set valid after re-chunking

data/fastapi/               Cloned documentation
data/processed/             Chunks at 400 / 800 / 1600
data/questions_*.jsonl      The evaluation set
results/                    Per-question evaluation output
```

Run `python check_setup.py` to confirm a clean install works.

---

## Documents

- **`design.md`** — corpus choice, chunking, index, retrieval, generation, known failure cases
- **`optimisation.md`** — the 79% retrieval latency cut, before and after
- **`postmortem.md`** — what went wrong, and how much to trust the numbers above

---

## Contributions

### Elaa Baccouchi

| # | Task |
| --- | --- |
| 1 | Measured the corpus to confirm retrieval was needed |
| 2 | Cloned and filtered the FastAPI documentation |
| 20 | Verified every unanswerable question against the index |
| 22 | Built the ablation across four configurations |
| 23 | Built the generation evaluation (correctness, faithfulness, citations, cost) |
| 27 | Measured the latency breakdown per stage |
| 28 | Swept rerank pool sizes and cut p95 by 79% |
| 31 | Wrote `design.md`, `optimisation.md`, `postmortem.md` and this README |
| 32 | Produced the 6-page report and the 2-page report |

### Amir Fourati

| # | Task |
| --- | --- |
| 15 | Built the question drafting tool |
| 16 | Built the human verification loop |
| 19 | Removed duplicates and fixed an ambiguous question pair |
| 21 | Built the retrieval evaluation (recall@k, MRR) |
| 26 | Built the question remapping tool and rebuilt the index safely |
| 29 | Built the Streamlit service with user feedback |
| 30 | Built the environment setup check |

### Both of us

| # | Task |
| --- | --- |
| 3 | Built the section-aware chunker |
| 4 | Produced chunks at three sizes and chose 800 |
| 5 | Reconstructed a public citation URL for every chunk |
| 6 | Built the embedding index |
| 7 | Built the BM25 index with identifier splitting |
| 8 | Implemented BM25, vector, hybrid and hybrid+rerank retrieval |
| 9 | Implemented Reciprocal Rank Fusion |
| 10 | Added cross-encoder reranking |
| 11 | Built the generation layer with chunk-id citations |
| 12 | Implemented the relevance gate (zero-token refusal) |
| 13 | Implemented model refusal |
| 14 | Added measured token accounting for the cost model |
| 17 | Wrote and verified 109 questions across two reviewers (Elaa 62, Amir 47) |
| 18 | Ran the inter-rater agreement pass |
| 24 | Found and diagnosed the "what is FastAPI" retrieval failure |
| 25 | Added HTML stripping to the chunker |
| 33 | Reviewed all 18 source files and corrected 15 |
---

## Known limitations

1. **Query rewriting is not implemented**, though the brief's pipeline includes it. Short, generic queries are still the weakest case.
2. **The evaluation set was generated from the corpus**, so every question is phrased in the vocabulary of a passage that exists and answers it. This measures retrieval over passages we know are there — not what real users will ask. A bug that broke the query "what is FastAPI" was invisible to every question in the set.
3. **Faithfulness and correctness are LLM-judged** by a model of the same family as the generator, with no human spot-check. Treat them as upper bounds.
4. **Only one chunk size was evaluated.** 400 and 1600 were built and compared by inspection, not by recall, because the questions are bound to 800's chunk ids.
5. **Feedback storage is ephemeral.** Streamlit Community Cloud resets the filesystem on restart.
6. **Generation has not been re-measured on the full 109-question set.** The figures above come from the earlier 79-question version. The retrieval numbers are current; the generation numbers are not.

`postmortem.md` has the full list with root causes.

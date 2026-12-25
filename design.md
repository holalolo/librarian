# Design

How The Librarian is built, why each choice was made, and what we know is broken.

## The corpus

**FastAPI's documentation** — the `docs/en/docs` tree, cloned from the project's GitHub repository: 148 markdown files holding about 169,000 words in total.

**What we actually index is smaller, and the difference is deliberate.** The chunker excludes `release-notes.md`, `fastapi-people.md`, `external-links.md` and a few other generated or link-only pages, and drops any section with under 80 characters of prose. `release-notes.md` alone is **58,185 words** — thousands of near-identical changelog entries that would swamp the index without ever answering a question.

| | Words |
| --- | --- |
| All markdown in `docs/en/docs` | ~168,800 |
| Excluded by the chunker (94% of it the changelog) | −61,200 |
| Files kept | 107,594 |
| **Text actually in the index** | **101,787** |

So the indexed corpus is **1,389 chunks holding 101,787 words**, averaging 73 words each — roughly 200 printed pages.

FastAPI's docs satisfy the brief's five tests: they are real and current, they have real users (students in our cohort who write Python), they are MIT-licensed and public, they are large enough to need search, and every answer is checkable against a public URL.

## Chunking

Chunk size and overlap are decisions we built out rather than defaulted, as the brief requires. We produced three configurations and kept the middle one.

| Chunk size | Chunks produced | Mean characters |
| --- | --- | --- |
| 400 | 2,536 | 329 |
| **800** | **1,389** | **483** |
| 1600 | 1,143 | 585 |

To be precise about what this comparison was: we compared chunk *statistics*, not retrieval quality. 800 was chosen because 400 fragmented explanations across chunks while 1600 bundled unrelated sections together — judged by reading samples from each. We did **not** run the retrieval evaluation at 400 and 1600, because the evaluation questions are tied to specific chunk ids and re-chunking invalidates them. This is a real gap and it is recorded in the postmortem.

Chunks are cut on **markdown headings first**, not at fixed character counts. Only when a single section exceeds the target does it split further, and then on paragraph boundaries. Three rules follow from the content:

- **Code fences are never split.** An opening ``` keeps its block attached even if the chunk goes over target — the largest chunk is 3,557 characters for this reason. A truncated code sample is worse than a long chunk.
- **Headings inside code blocks are ignored.** A `# comment` in a Python sample is not a section.
- **A piece is only emitted once it reaches a minimum length.** Without this, a short lead-in line followed by a long list ("In summary, to apply partial updates you would:") was cut loose as its own 47-character chunk, matching nothing useful.

Each chunk keeps its document title, section, top-level folder (`tutorial`, `advanced`, `deployment`, `how-to`, `reference`), source path, and a **public citation URL** reconstructed from the file path and heading anchor — for example `https://fastapi.tiangolo.com/tutorial/query-params/#defaults`. That URL is what the answer cites, so a citation can be clicked and verified rather than taken on trust.

**HTML stripping** was added after a failure we found late (see Known failure cases). These docs embed raw HTML in markdown: logos, badge images, `<style>` blocks, centred taglines. Left in, that markup dominated a chunk's embedding. Stripping it — while keeping the words inside the tags, and leaving fenced code untouched — removed 31 chunks that were pure markup and cut 218 junk terms from the BM25 vocabulary (4,611 → 4,393), most of them badge-URL fragments like `svg`, `shields` and `2334D058`.

## The index

Two indexes over the same chunks, both built locally.

**Dense:** every chunk embedded with `all-MiniLM-L6-v2` (384 dimensions), stored as a NumPy array — 1,389 × 384 float32, **2.0 MB**. Each chunk is prefixed with its document and section title before embedding, because a section about query parameters often says "them" throughout and never repeats its own topic; without the title the chunk is unfindable by its subject.

**Sparse:** BM25 over the same chunks. The tokenizer splits identifiers into their parts while keeping the whole, so `HTTPException` yields `httpexception`, `http` and `exception`, and `response_model` yields `response_model`, `response` and `model`. On a corpus of API documentation this matters: a user asking "how do I raise an http exception" would otherwise match nothing, because the docs only ever write `HTTPException`. Each sub-token is emitted once per identifier — an earlier version double-counted underscored names and inflated their term frequency.

### Why a NumPy file and not a vector database

The brief asks us to justify this. At 1,389 chunks, an exact cosine search over a NumPy array takes a few milliseconds — **faster than the network round trip** to a hosted vector database would be, with no service to provision, no connection string, and no account. The whole index is 4 MB and can be committed to the repository, so the service runs from a clean clone with one command, which the project rules require.

The trade-off is explicit: this does not scale. At a hundred times this corpus, scanning every row becomes too slow and an approximate index in a real vector database is the right answer. We chose simplicity because our corpus is small, not because flat files are always correct.

**Embeddings and reranking run locally on CPU**, which is a deliberate cost decision as much as an architectural one. Embedding 1,389 chunks takes 34 seconds and costs nothing. Only answer generation touches an API, which is what keeps cost per request at $0.000444 and made it possible to run the retrieval ablation dozens of times without spending anything.

## Retrieval

Four configurations exist, because the brief requires an ablation; the service uses the last one.

1. **BM25** — keyword search
2. **Vector** — dense embedding search
3. **Hybrid** — both, fused with Reciprocal Rank Fusion
4. **Hybrid + reranker** — fused candidates reordered by a cross-encoder

**Why Reciprocal Rank Fusion.** BM25 scores and cosine similarities are on incomparable scales and cannot simply be added. RRF ignores the scores and uses only each retriever's rank, giving every document the sum of `1 / (60 + rank)`. A document ranked first by one retriever and absent from the other still scores well, which is the behaviour we want: keyword search finds exact identifiers, embeddings find paraphrases, and either alone misses a different third of the questions. RRF needs no tuning and no score normalisation, which matters when there is no budget to tune on a held-out set.

**Why a cross-encoder reranker.** BM25 and the embedding model score the query and the chunk separately. A cross-encoder reads both together and judges whether the chunk actually answers the question. It is far more accurate and far slower, so it only ever runs on the small pool that fusion already selected.

**Metadata filtering** is supported on `section_group`, so a query can be restricted to `tutorial` or `deployment`.

## Generation

The top chunks go to `gemini-flash-lite-latest` with instructions to answer from those sources only and cite each claim as `[c01170]` — a real chunk id, so citation accuracy can be checked mechanically rather than by eye. Any citation naming a chunk that was not sent is dropped and logged as invalid. Across every question evaluated, **zero fabricated citations** were produced.

**Two independent "I don't know" paths:**

- **Retrieval gate** — if the best reranked chunk scores below −2.0, no model call happens at all. This is free and fast, and catches questions outside the corpus entirely. Asked "what is the capital of France", the service refuses in 488 ms having spent **zero tokens**.
- **Model refusal** — the prompt instructs the model to refuse when the chunks score well enough but are off-topic.

Both are recorded separately, so the evaluation can distinguish them. The −2.0 threshold is a cross-encoder logit chosen by inspecting scores on the development questions: clearly relevant pairs score above about 5, clearly irrelevant ones below about −5.

## Known failure cases

**1. Over-refusal on sparse evidence.** `elaa_036` asks how to configure authentication for OpenTelemetry. The gold chunk exists, retrieval passed the relevance gate, and the model still judged the sources insufficient and refused. One question in seventy on the set it was measured against. The generator is tuned conservatively, and this is the cost of that choice: between a system that occasionally declines something answerable and one that occasionally invents an answer, we prefer the first.

**2. HTML embedded in markdown broke the front page.** The query "what is FastAPI" — the most obvious question anyone asks — returned nothing definitional and the system refused. Diagnosis: `index.md` opens with a `<style>` block, a logo and four badge images, which produced one chunk of 1,113 characters of pure markup and diluted the neighbouring chunk holding FastAPI's own definition to roughly one third signal. Compounding it, BM25 weights terms by rarity, and "fastapi" appears in nearly every chunk of the FastAPI documentation, so it carries almost no retrieval signal. Fixed by stripping HTML during chunking; the query now answers correctly and cites the definition.

**3. Short generic queries remain weak.** The underlying problem in (2) is not fully solved: a two-word query whose only content word is the corpus's own subject has very little to rank on. The brief's pipeline lists query rewriting ("rewrite the question if needed — short, vague, or multi-part") as a stage, and we did not implement it. That is the correct fix and it is not in this version.

**4. Tail latency is outside our control.** End-to-end p95 is dominated by third-party API variance, not by our pipeline. Several requests in each evaluation run took over 20 seconds because of rate-limit retries on a free-tier key. Two runs of the identical configuration produced clean p95 figures of 6,994 ms and 1,810 ms, a 3.9x spread caused entirely by the API rather than by anything in the pipeline.

**5. Feedback storage is ephemeral.** The deployed app appends votes to `data/feedback.jsonl`. On Streamlit Community Cloud the filesystem resets when the app restarts, so feedback must be downloaded rather than assumed persistent. A production version would write to a database.

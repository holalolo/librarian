"""
search.py  -  Project 2, the online retrieval step.

Given a question, finds the chunks most likely to answer it. Supports the
four configurations the brief's ablation table requires:

    bm25            keyword search only
    vector          dense embedding search only
    hybrid          both, fused with Reciprocal Rank Fusion
    hybrid_rerank   hybrid, then reordered by a cross-encoder

WHY RECIPROCAL RANK FUSION
BM25 scores and cosine similarities are on different, incomparable scales,
so they cannot simply be added. RRF ignores the scores and uses only the
rank each retriever assigned, giving every document
    sum over retrievers of  1 / (K + rank)
with K = 60. A document ranked first by one retriever and missing from the
other still scores well, which is the behaviour we want: keyword search
finds exact identifiers like `response_model`, embeddings find paraphrases
like "how do I control what my endpoint returns", and either alone misses
half the questions. RRF needs no tuning and no score normalisation, which
matters when you cannot afford to tune on a held-out set.

WHY A CROSS-ENCODER FOR RERANKING
BM25 and the embedding model score the query and the chunk separately.
A cross-encoder reads both together and can judge whether the chunk
actually answers the question, which is far more accurate but far slower -
so it only ever runs on the handful of candidates fusion already found.

HOW TO RUN (from Project_2) - interactive check
    python retrieval/search.py "how do I use response_model"
    python retrieval/search.py "how do I use response_model" --mode bm25
    python retrieval/search.py "what is a path parameter" --group tutorial
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "index"))

PROCESSED_DIR = "data/processed"
EMBED_MODEL = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RRF_K = 60          # standard constant from the RRF paper
FUSION_POOL = 10    # how many candidates fusion considers before reranking

MODES = ("bm25", "vector", "hybrid", "hybrid_rerank")


def _tokenize(text):
    """Imported from build_index so the query is tokenised exactly like the
    corpus was. A mismatch here silently destroys keyword recall."""
    from build_index import tokenize
    return tokenize(text)


class Searcher:
    """
    Holds the indexes and the models. Build it once and reuse it: loading
    the models takes seconds, searching takes milliseconds.
    """

    def __init__(self, size=800, load_reranker=True):
        import numpy as np
        from rank_bm25 import BM25Okapi

        self.size = size
        self.chunks = self._load_chunks(size)
        self.embeddings = np.load(os.path.join(PROCESSED_DIR, f"embeddings_{size}.npy"))

        with open(os.path.join(PROCESSED_DIR, f"bm25_tokens_{size}.json"),
                  "r", encoding="utf-8") as f:
            tokens = json.load(f)
        self.bm25 = BM25Okapi(tokens)

        if len(self.chunks) != len(self.embeddings):
            raise ValueError(
                f"{len(self.chunks)} chunks but {len(self.embeddings)} vectors. "
                f"Rebuild with: python index/build_index.py --size {size}"
            )

        from sentence_transformers import SentenceTransformer
        self.embedder = SentenceTransformer(EMBED_MODEL)

        self.reranker = None
        if load_reranker:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(RERANK_MODEL)

    @staticmethod
    def _load_chunks(size):
        path = os.path.join(PROCESSED_DIR, f"chunks_{size}.jsonl")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Run: python index/load_and_chunk.py --size {size}"
            )
        chunks = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    chunks.append(json.loads(line))
        return chunks

    def _allowed(self, group):
        """Indices of chunks passing the metadata filter, or None for all."""
        if not group:
            return None
        return {i for i, c in enumerate(self.chunks)
                if c["section_group"] == group}

    def _bm25_ranking(self, query, allowed, limit):
        scores = self.bm25.get_scores(_tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        if allowed is not None:
            order = [i for i in order if i in allowed]
        return [(i, float(scores[i])) for i in order[:limit] if scores[i] > 0]

    def _vector_ranking(self, query, allowed, limit):
        import numpy as np
        # Vectors were stored L2-normalised, so a dot product is the cosine.
        q = self.embedder.encode([query], normalize_embeddings=True,
                                 convert_to_numpy=True)[0]
        scores = self.embeddings @ q
        order = np.argsort(-scores)
        result = []
        for i in order:
            i = int(i)
            if allowed is not None and i not in allowed:
                continue
            result.append((i, float(scores[i])))
            if len(result) >= limit:
                break
        return result

    @staticmethod
    def _rrf(rankings):
        """Fuse several ranked lists. rankings is a list of [(idx, score)]."""
        fused = {}
        for ranking in rankings:
            for rank, (idx, _score) in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        return sorted(fused.items(), key=lambda kv: -kv[1])

    def search(self, query, k=5, mode="hybrid_rerank", group=None, pool=None):
        """
        Return (results, timings).

        results is a list of dicts: the chunk plus 'score' and 'rank'.
        timings reports milliseconds per stage, which the brief requires
        for the latency column of the ablation table.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

        # How many candidates fusion gathers and the reranker then scores.
        # This is the main cost/accuracy dial: the cross-encoder runs once
        # per candidate, so halving the pool roughly halves rerank latency.
        pool = pool or FUSION_POOL

        timings = {}
        allowed = self._allowed(group)
        t0 = time.perf_counter()

        if mode == "bm25":
            ranked = self._bm25_ranking(query, allowed, k)
        elif mode == "vector":
            ranked = self._vector_ranking(query, allowed, k)
        else:
            bm = self._bm25_ranking(query, allowed, pool)
            vec = self._vector_ranking(query, allowed, pool)
            ranked = self._rrf([bm, vec])
            if mode == "hybrid":
                ranked = ranked[:k]

        timings["search_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        if mode == "hybrid_rerank":
            if self.reranker is None:
                raise RuntimeError("Searcher was built with load_reranker=False")
            t1 = time.perf_counter()
            candidates = ranked[:pool]
            pairs = [(query, self.chunks[i]["text"]) for i, _ in candidates]
            if pairs:
                scores = self.reranker.predict(pairs)
                order = sorted(range(len(pairs)), key=lambda j: -scores[j])
                ranked = [(candidates[j][0], float(scores[j])) for j in order[:k]]
            else:
                ranked = []
            timings["rerank_ms"] = round((time.perf_counter() - t1) * 1000, 1)

        timings["total_ms"] = round(
            timings["search_ms"] + timings.get("rerank_ms", 0.0), 1)

        results = []
        for rank, (idx, score) in enumerate(ranked[:k]):
            chunk = dict(self.chunks[idx])
            chunk["score"] = round(score, 4)
            chunk["rank"] = rank + 1
            results.append(chunk)
        return results, timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="The question to search for")
    parser.add_argument("--mode", default="hybrid_rerank", choices=MODES)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--size", type=int, default=800)
    parser.add_argument("--group", default=None,
                        help="Metadata filter, e.g. tutorial, advanced, deployment")
    args = parser.parse_args()

    print(f"Loading index (chunk size {args.size}) ...")
    searcher = Searcher(size=args.size,
                        load_reranker=(args.mode == "hybrid_rerank"))
    results, timings = searcher.search(args.query, k=args.k,
                                       mode=args.mode, group=args.group)

    print(f"\nQuery: {args.query}")
    print(f"Mode:  {args.mode}   timings: {timings}\n")
    for r in results:
        print(f"[{r['rank']}] score {r['score']:<9} {r['chunk_id']}  ({r['section_group']})")
        print(f"    {r['doc_title']} > {r['section']}")
        print(f"    {r['url']}")
        snippet = r["text"][:180].replace("\n", " ")
        print(f"    {snippet}...\n")


if __name__ == "__main__":
    main()

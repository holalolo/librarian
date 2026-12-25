"""
build_index.py  -  Project 2, step 2 of the offline index pipeline.

Takes the chunks produced by load_and_chunk.py and builds the two indexes
the retriever needs:

  1. A dense vector index - every chunk embedded with a local
     sentence-transformers model, stored as a NumPy array.
  2. A sparse keyword index - BM25 over the same chunks, stored as the
     tokenised corpus so it can be rebuilt instantly at query time.

WHY LOCAL EMBEDDINGS
Embedding runs once per chunk, and the eval runs many times over four
ablation configurations. Sending that through an API would exhaust a free
tier immediately and cost money at scale. all-MiniLM-L6-v2 runs on CPU,
costs nothing, and embeds the 1,389 chunks in about 34 seconds. Only
answer generation needs an API.

WHY A NUMPY FILE AND NOT A VECTOR DATABASE
At this corpus size (1,389 chunks x 384 dimensions, 2.0 MB) an exact
cosine search over a NumPy array takes a few milliseconds - faster than a
network round trip to a hosted vector database, with no service to deploy
and nothing to configure for someone running this from a clean clone.
A vector database earns its keep at a hundred times this scale, where an
approximate index beats scanning every row. That is the trade-off, and it
belongs in design.md rather than being hidden.

HOW TO RUN (from Project_2)
    python index/build_index.py --size 800

OUTPUT (in data/processed/)
    embeddings_800.npy       float32 array, one row per chunk, L2-normalised
    bm25_tokens_800.json     tokenised chunks for BM25
    index_meta_800.json      model name, dimensions, chunk count
"""

import argparse
import json
import os
import re
import time

PROCESSED_DIR = "data/processed"
EMBED_MODEL = "all-MiniLM-L6-v2"
BATCH_SIZE = 64

# Keep alphanumerics and the characters that carry meaning in code
# identifiers, so "query_params", "response_model" and "HTTPException"
# survive tokenisation as single searchable terms instead of being
# shattered into fragments. This matters a lot on a corpus of API docs.
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text):
    """
    Lowercase word tokens for BM25.

    Identifiers are also split into their parts, while the whole is kept:
    HTTPException yields "httpexception", "http", "exception", and
    response_model yields "response_model", "response", "model". Someone
    asking "how do I raise an http exception" then matches documentation
    that only ever writes HTTPException.

    Each sub-token is emitted at most once per identifier. Without that,
    response_model would emit "response" and "model" twice - once from
    the CamelCase split and once from the underscore split - inflating
    BM25 term frequency for underscored names. Single characters are
    dropped, since splitting OAuth2PasswordBearer otherwise yields a bare
    "o" that matches noise.
    """
    tokens = []
    for raw in TOKEN_RE.findall(text):
        lowered = raw.lower()
        tokens.append(lowered)

        parts = set()
        for p in re.findall(r"[A-Z]+(?![a-z])|[A-Z][a-z]+|[a-z]+|[0-9]+", raw):
            parts.add(p.lower())
        parts.update(p for p in lowered.split("_") if p)
        parts.discard(lowered)

        tokens.extend(sorted(p for p in parts if len(p) > 1))
    return tokens


def load_chunks(size):
    path = os.path.join(PROCESSED_DIR, f"chunks_{size}.jsonl")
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


def build_embeddings(chunks):
    import numpy as np
    from sentence_transformers import SentenceTransformer

    print(f"Loading {EMBED_MODEL} ...")
    model = SentenceTransformer(EMBED_MODEL)

    # Prefix each chunk with its document and section title. The title often
    # carries words the body never repeats - a section called "Query
    # Parameters" may discuss "them" throughout - so without this the chunk
    # is unfindable by its own topic.
    texts = [
        f"{c['doc_title']} - {c['section']}\n\n{c['text']}"
        for c in chunks
    ]

    print(f"Embedding {len(texts)} chunks ...")
    start = time.time()
    vectors = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # lets cosine similarity be a dot product
    )
    elapsed = time.time() - start
    print(f"Embedded in {elapsed:.1f}s ({len(texts)/elapsed:.0f} chunks/sec)")

    # sentence-transformers 6 renamed this method; support both so the
    # script runs on either version.
    get_dim = getattr(model, "get_embedding_dimension", None)
    if get_dim is None:
        get_dim = model.get_sentence_embedding_dimension
    return vectors.astype("float32"), get_dim()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=800,
                        help="Which chunk file to index (default 800)")
    args = parser.parse_args()

    import numpy as np

    chunks = load_chunks(args.size)
    if chunks is None:
        return
    print(f"Loaded {len(chunks)} chunks from chunks_{args.size}.jsonl\n")

    vectors, dim = build_embeddings(chunks)

    print("\nTokenising for BM25 ...")
    tokenised = [tokenize(f"{c['doc_title']} {c['section']} {c['text']}")
                 for c in chunks]
    vocab = len(set(t for doc in tokenised for t in doc))
    print(f"Vocabulary: {vocab:,} unique terms")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    emb_path = os.path.join(PROCESSED_DIR, f"embeddings_{args.size}.npy")
    tok_path = os.path.join(PROCESSED_DIR, f"bm25_tokens_{args.size}.json")
    meta_path = os.path.join(PROCESSED_DIR, f"index_meta_{args.size}.json")

    np.save(emb_path, vectors)
    with open(tok_path, "w", encoding="utf-8") as f:
        json.dump(tokenised, f)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "embed_model": EMBED_MODEL,
            "dimensions": dim,
            "n_chunks": len(chunks),
            "chunk_size": args.size,
            "vocab_size": vocab,
        }, f, indent=2)

    mb = vectors.nbytes / (1024 * 1024)
    print(f"\nVectors:  {vectors.shape} float32, {mb:.1f} MB  -> {emb_path}")
    print(f"BM25:     {len(tokenised)} docs             -> {tok_path}")
    print(f"Metadata:                                   -> {meta_path}")
    print("\nIndex built. Next: retrieval/search.py")


if __name__ == "__main__":
    main()
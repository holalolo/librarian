"""
check_setup.py

Runs every environment check Project 2 needs, in one pass, so you know
tonight whether anything is broken instead of discovering it on Friday.

HOW TO RUN (from your Project_2 folder):
    python check_setup.py

It checks:
  1. Your Python version (3.14 may not have PyTorch wheels yet)
  2. The packages: numpy, sentence-transformers, rank_bm25
  3. That the embedding model downloads, loads and produces 384 dims
  4. That the cross-encoder reranker downloads, loads and scores a pair
  5. That google-genai is present and GEMINI_API_KEY is set

The first run downloads about 200 MB of model weights, so give it a few
minutes on a slow connection. Later runs are instant.

Nothing here prints your API key. It only reports whether one is set.
"""

import importlib
import sys

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"

results = []


def record(name, status, detail=""):
    results.append((name, status, detail))
    print(f"[{status}] {name}")
    if detail:
        print(f"       {detail}")


def check_python():
    major, minor = sys.version_info[:2]
    version = f"{major}.{minor}.{sys.version_info[2]}"
    if (major, minor) >= (3, 13):
        record(
            "Python version", WARN,
            f"You are on {version}. PyTorch often lags new Python releases. "
            "If the model checks below fail, install Python 3.12 and use that."
        )
    elif (major, minor) >= (3, 9):
        record("Python version", PASS, version)
    else:
        record("Python version", FAIL, f"{version} is too old. Use 3.10 to 3.12.")


def check_package(module_name, pip_name=None):
    pip_name = pip_name or module_name
    try:
        mod = importlib.import_module(module_name)
        version = getattr(mod, "__version__", "version unknown")
        record(f"package {pip_name}", PASS, str(version))
        return True
    except Exception as e:
        record(f"package {pip_name}", FAIL,
               f"{type(e).__name__}: {e}  ->  pip install {pip_name}")
        return False


def check_embedding_model():
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        record("embedding model", FAIL, f"cannot import sentence_transformers: {e}")
        return

    try:
        print("       downloading / loading all-MiniLM-L6-v2 ...")
        model = SentenceTransformer("all-MiniLM-L6-v2")
        vectors = model.encode(["How do I add CORS middleware?",
                                "What does response_model do?"])
        shape = tuple(vectors.shape)
        if shape == (2, 384):
            record("embedding model", PASS, f"all-MiniLM-L6-v2, output shape {shape}")
        else:
            record("embedding model", WARN,
                   f"loaded but output shape is {shape}, expected (2, 384)")
    except Exception as e:
        record("embedding model", FAIL, f"{type(e).__name__}: {e}")


def check_reranker():
    try:
        from sentence_transformers import CrossEncoder
    except Exception as e:
        record("reranker", FAIL, f"cannot import CrossEncoder: {e}")
        return

    try:
        print("       downloading / loading cross-encoder reranker ...")
        reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        query = "How do I add CORS middleware?"
        relevant = ("Use CORSMiddleware: import it, list the allowed origins, "
                    "and pass it to app.add_middleware().")
        irrelevant = "FastAPI was first released in 2018."
        scores = reranker.predict([(query, relevant), (query, irrelevant)])
        # A working reranker must score the relevant passage higher.
        if scores[0] > scores[1]:
            record("reranker", PASS,
                   f"ms-marco-MiniLM-L-6-v2 ranked relevant above irrelevant "
                   f"({scores[0]:.2f} vs {scores[1]:.2f})")
        else:
            record("reranker", WARN,
                   f"loaded but ranked irrelevant higher ({scores[0]:.2f} vs "
                   f"{scores[1]:.2f}) - check the model name")
    except Exception as e:
        record("reranker", FAIL, f"{type(e).__name__}: {e}")


def check_bm25():
    try:
        from rank_bm25 import BM25Okapi
        # At least three documents, and the query terms must be absent from
        # most of them. BM25 weights a term by log((N - n + 0.5)/(n + 0.5)),
        # so a term appearing in every document scores zero and every
        # document ties. A two-document test corpus fails for that reason
        # alone, which looks like a broken install and is not one.
        corpus = [
            "add cors middleware to allow cross origin requests".split(),
            "declare a path parameter with a type annotation".split(),
            "return a custom status code from a path operation".split(),
            "use response model to filter the output data".split(),
            "run the server with uvicorn in development".split(),
            "write a dependency and inject it with Depends".split(),
        ]
        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores("cors middleware".split())
        if scores[0] == max(scores) and scores[0] > 0:
            record("BM25 keyword search", PASS,
                   f"rank_bm25 ranked the matching document first "
                   f"(score {scores[0]:.2f})")
        else:
            record("BM25 keyword search", WARN,
                   f"unexpected ranking: {[round(float(s), 2) for s in scores]}")
    except Exception as e:
        record("BM25 keyword search", FAIL, f"{type(e).__name__}: {e}")


def check_gemini():
    try:
        importlib.import_module("google.genai")
        record("package google-genai", PASS, "importable")
    except Exception as e:
        record("package google-genai", FAIL,
               f"{e}  ->  pip install google-genai")
        return

    import os
    if os.environ.get("GEMINI_API_KEY"):
        record("GEMINI_API_KEY", PASS, "is set in this shell (value not shown)")
    else:
        record("GEMINI_API_KEY", WARN,
               'not set in this shell. Run: $env:GEMINI_API_KEY="your-key"')


def main():
    print("=" * 60)
    print("Project 2 setup check")
    print("=" * 60 + "\n")

    check_python()
    print()
    for module_name, pip_name in [
        ("numpy", "numpy"),
        ("sentence_transformers", "sentence-transformers"),
        ("rank_bm25", "rank-bm25"),
    ]:
        check_package(module_name, pip_name)
    print()
    check_embedding_model()
    print()
    check_reranker()
    print()
    check_bm25()
    print()
    check_gemini()

    print("\n" + "=" * 60)
    failures = [r for r in results if r[1] == FAIL]
    warnings = [r for r in results if r[1] == WARN]
    print(f"{len(results) - len(failures) - len(warnings)} passed, "
          f"{len(warnings)} warnings, {len(failures)} failed")
    print("=" * 60)

    if failures:
        print("\nFix these before writing any pipeline code:")
        for name, _status, detail in failures:
            print(f"  - {name}: {detail}")
    elif warnings:
        print("\nUsable. Review the warnings above.")
    else:
        print("\nEverything works. You can start building the index.")


if __name__ == "__main__":
    main()

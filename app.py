"""
app.py  -  the deployed service.

A web page where anyone can ask a question about the FastAPI
documentation and get an answer with citations, or an honest "I don't
know" when the docs do not cover it.

The brief requires a deployed service with a URL and a way to ask
questions, plus feedback from real users. The thumbs up/down control at
the bottom of each answer is that feedback channel: every vote is
appended to data/feedback.jsonl with the question, the answer and the
chunks that were cited, so a bad answer can be traced back to the
retrieval that caused it.

RUN LOCALLY
    $env:GEMINI_API_KEY="your-key"
    streamlit run app.py

DEPLOY (Streamlit Community Cloud)
    1. Push the repo to GitHub (data/processed must be committed - it is
       about 4 MB, which is why the NumPy index beats a hosted database
       here: there is no service to provision).
    2. share.streamlit.io -> New app -> pick the repo -> main file app.py
    3. Advanced settings -> Secrets, paste:
           GEMINI_API_KEY = "your-key"
       The key lives in Streamlit's secret store, never in the repo.

A NOTE ON THE FEEDBACK FILE
Streamlit Community Cloud gives each app an ephemeral filesystem: the
feedback file survives while the app is running but is lost when the app
restarts or redeploys. For a class project collecting feedback over a few
days that is acceptable, but download the file before the demo rather
than assuming it will still be there. A production version would write to
a database instead, and that limitation belongs in design.md.
"""

import json
import os
import sys
from datetime import datetime, timezone

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "retrieval"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "index"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "generation"))

FEEDBACK_PATH = "data/feedback.jsonl"
CHUNK_SIZE = 800

st.set_page_config(page_title="The Librarian - FastAPI docs Q&A",
                   page_icon=None, layout="centered")


def get_api_key():
    """Streamlit secrets when deployed, environment variable when local."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY")


@st.cache_resource(show_spinner="Loading the index and models...")
def load_answerer():
    """
    Built once per server process, not once per question.

    Loading the embedding model and the cross-encoder takes several
    seconds; without caching, every question would pay that cost and the
    service would feel broken.
    """
    from google import genai
    from search import Searcher
    from answer import Answerer

    api_key = get_api_key()
    if not api_key:
        return None, "GEMINI_API_KEY is not set."

    try:
        searcher = Searcher(size=CHUNK_SIZE, load_reranker=True)
    except FileNotFoundError as e:
        return None, str(e)

    client = genai.Client(api_key=api_key)
    return Answerer(searcher, client), ""


def record_feedback(vote, result):
    os.makedirs("data", exist_ok=True)
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "vote": vote,
        "question": result["question"],
        "answer": result["answer"],
        "answered": result["answered"],
        "citations": result["citations"],
        "retrieved": result["retrieved"],
        "total_ms": result["total_ms"],
    }
    with open(FEEDBACK_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


st.title("The Librarian")
st.caption(
    "Ask a question about the FastAPI documentation. Answers come only from "
    "the docs, with a link to the section each claim came from. If the docs "
    "do not cover your question, it says so instead of guessing."
)

answerer, error = load_answerer()

if error:
    st.error(error)
    st.stop()

with st.form("ask"):
    question = st.text_input(
        "Your question",
        placeholder="How do I add CORS middleware?",
    )
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    with st.spinner("Searching the documentation..."):
        result = answerer.answer(question.strip())
    st.session_state["last_result"] = result

result = st.session_state.get("last_result")

if result:
    st.divider()

    if result["error"]:
        st.error(f"Something went wrong: {result['error']}")
    elif not result["answered"]:
        st.warning(result["answer"])
        st.caption(
            "Nothing in the FastAPI documentation answered this. "
            f"({result['refusal_reason']})"
        )
    else:
        st.markdown(result["answer"])

        if result["citations"]:
            st.subheader("Sources")
            by_id = {c["chunk_id"]: c for c in answerer.searcher.chunks}
            for cid in result["citations"]:
                chunk = by_id.get(cid)
                if not chunk:
                    continue
                with st.expander(f"{chunk['doc_title']} - {chunk['section']}"):
                    st.markdown(f"[Open in the FastAPI docs]({chunk['url']})")
                    st.text(chunk["text"][:1500])

    # Feedback. The brief asks for feedback from real users, and a vote
    # stored with the citations is what makes a complaint traceable to the
    # retrieval that caused it.
    st.divider()
    st.caption("Was this answer useful?")
    col_yes, col_no, _ = st.columns([1, 1, 4])
    if col_yes.button("Yes"):
        record_feedback("up", result)
        st.success("Thank you.")
    if col_no.button("No"):
        record_feedback("down", result)
        st.success("Thank you - this helps us find bad answers.")

    st.caption(
        f"Retrieval {result['retrieval_ms']:.0f} ms  |  "
        f"total {result['total_ms']:.0f} ms  |  "
        f"tokens in/out {result['prompt_tokens']}/{result['response_tokens']}"
    )

with st.sidebar:
    st.header("About")
    st.markdown(
        """
This service answers from the **FastAPI documentation** only.

**How it works**
1. Your question is searched two ways at once: keyword (BM25) and meaning
   (sentence embeddings).
2. Results are fused, then reordered by a cross-encoder that reads the
   question and passage together.
3. The top passages go to the model, which must answer from them and cite
   each claim.
4. If nothing scores above the relevance threshold, it answers
   "I don't know" without calling the model at all.

**Corpus:** 1,389 chunks from 148 documentation files.

Built for CS496 AI Engineering, Mediterranean Institute of Technology.
"""
    )
    st.caption("Elaa Baccouchi, Amir Fourati")

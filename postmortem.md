# Postmortem

What went wrong, what it cost, and what we would do differently. The numbers in the README are the ones we measured; this document is about how much to trust them.

---

## 1. The most obvious question in the corpus did not work, and our evaluation did not catch it

**What happened.** Late in the project, by hand rather than through the evaluation, we asked the deployed service **"what is FastAPI"** — the single most likely question any user asks. It refused. Our recall@5 at the time was 95.7% and our correctness 97.1%.

**Root cause, in two layers.** FastAPI's `index.md` opens with raw HTML inside the markdown: a `<style>` block, a logo, four badge images. The chunker treated it as prose, so one chunk was **1,113 characters of pure markup** and the neighbouring chunk — the one holding FastAPI's own definition — was diluted to roughly a third real text. Underneath that, BM25 weights terms by rarity, and the token `fastapi` appears in nearly every chunk of the FastAPI documentation, so it carries almost no retrieval signal. A two-word query whose only content word is worthless to BM25, pointed at a diluted chunk, finds nothing.

**Why evaluation missed it.** Our 70 answerable questions were each written *from* a chunk, so every one of them is phrased in the vocabulary of a passage that exists and answers it. Not one of them is two words long. Not one is about the corpus's own name. The evaluation set could not contain this bug.

**Cost.** Diagnosis took an evening and included a wrong turn. We first concluded that search was case-sensitive, because the same query appeared to behave differently depending on capitalisation. The next test contradicted it. The real cause of that inconsistency was Streamlit's `@st.cache_resource` holding a stale index from before the fix, so the app was answering from an old build. We caught it before it reached any document, but it cost an hour.

**Fix applied.** `strip_html()` in `load_and_chunk.py` removes markup outside fenced code blocks while keeping the words inside tags. Effect: 1,420 → 1,389 chunks (31 were pure markup) and 4,611 → 4,393 BM25 vocabulary terms (218 badge-URL fragments like `svg`, `shields`, `2334D058` removed). The query now answers correctly and cites the definition.

**Lesson.** An evaluation set generated from the corpus measures how well you retrieve passages you already know exist. It cannot tell you what real users will ask. Ten minutes of typing obvious questions into the app found a bug that 70 automated questions could not.

---

## 2. Re-chunking nearly destroyed the evaluation set

**What happened.** Fixing (2) renumbers every chunk. Every answerable question stores a `source_chunk_id`, and recall@k is measured against it. Rebuilding would have left every question pointing at a different passage and every number afterwards silently meaningless — not an error, just wrong results that still look fine.

**Fix applied.** `eval/remap_questions.py`, which matches each old chunk's text to the best-overlapping new chunk from the same source file, writes `.bak` copies, and **reports** rather than guesses when no good match exists. All 67 answerable questions with a source chunk remapped successfully; 0 failures.

**Lesson.** We only noticed because the fix happened to come late enough to feel dangerous. Had it come a week earlier, we would have rebuilt without thinking and reported numbers that were nonsense. Any evaluation that stores an id into a regenerable artifact needs a migration path from the day it is written.

---

## 3. Our inter-rater agreement number is nearly uninformative

**What happened.** Elaa and Amir independently reviewed the same 15-question sample. Agreement: **15/15, 100%**.

**Why that is weak evidence, not strong.** Neither reviewer rejected anything in the overlapping sample. Agreement on a set where every verdict is "accept" tells you almost nothing — two reviewers who accepted everything without reading would also score 100%. The statistic has no discriminating power because the labels have no variance. Amir did reject 2 of his own 36 questions outside the shared sample, so he was reading; but that does not rescue the agreement figure.

**What we should have done.** Deliberately seeded the agreement sample with questions we expected to be borderline, or drawn it after seeing the rejection rate so it contained some. A sample chosen for variance would have produced a number worth reporting.

**How we report it.** As "15/15 agreement on a sample containing no rejections, which is weak evidence of label quality." Not as "100% agreement."

---

## 4. The judge is too close to the thing it is judging

**What happened.** Faithfulness and correctness are scored by a Gemini model grading answers written by a Gemini model. Reported: **98.6% faithfulness, 95.7% correctness**.

**Why this matters here specifically.** In Project 1 we measured our judge against human labels and found it **systematically lenient** — it skewed toward the generous end of the scale. We have strong reason to believe this judge does the same, and no human spot-check of these 70 rows to quantify it.

**So the honest reading is:** 98.6% faithfulness is an **upper bound**. The true figure is lower by an unknown amount. A human check of 20 rows would cost an hour and would turn this from a caveat into a number; we did not spend that hour.

**One real bug found inside the judge.** The first version of `generation_eval.py` counted refusals as faithful, because a refusal makes no unsupported claim. A system that refused every question would have scored **100% faithfulness**. Fixed by requiring `answered == True` in the denominator — faithfulness is now measured over the 69 answers that actually made a claim. On the test fixtures it moved the score from 66.7% to 50.0%, which is how we knew the fix took effect.

**Lesson.** When a metric can be maximised by doing nothing, it is measuring the wrong thing. Ask of every metric: what is the laziest system that scores perfectly on this?

---

## 5. Query rewriting is in the brief and not in the build

The brief's pipeline includes rewriting the question when it is "short, vague, or multi-part." We did not implement it. This is the correct fix for problem (2)'s underlying weakness — short generic queries are still weak, and the HTML fix treated the symptom at that one page rather than the class of failure. We ran out of time, and we are stating it as a gap rather than leaving it to be noticed.

---

## 6. We optimised the part we controlled and the other part took over

Retrieval p95 fell **79.0%** (3,560 → 749 ms) and cost nothing in accuracy: recall@1 and recall@3 each rose 2.1 points and recall@5 was unchanged. That part is solid and reproduces across runs.

End-to-end p95 is a different story, and the interesting failure is in our measurement rather than our code. Two evaluation runs at the **identical** pool-10 configuration produced clean p95 of 6,994 ms and 1,810 ms — a 3.9× spread caused entirely by free-tier API variance. We could have picked whichever pair of runs told the story we wanted. We should have run each configuration several times and reported a distribution, not run each once and quoted the number we got.

The lesson is that a metric dominated by a third party's variance needs repeated measurement before it means anything, and we built our whole latency story on single runs. Retrieval p95 is the number we actually control, and it is the only latency claim we make.

---

## 7. Two bugs we found by reading the code, not by testing it

**The BM25 tokenizer double-counted sub-tokens.** `response_model` emitted `response` and `model` twice — once from the CamelCase split, once from the underscore split — inflating their term frequency. `OAuth2PasswordBearer` emitted a junk single-character token `o`. Fixed with a set and a `len > 1` filter.

**The chunker emitted 47-character fragments.** A short lead-in line followed by a long list ("In summary, to apply partial updates you would:") was flushed as its own chunk, matching nothing useful. Fixed with a minimum-piece threshold of `max(150, size // 3)`.

Neither had a test that would have caught it. Both were found by one person reading output. A third bug — `check_setup.py`'s BM25 self-test failing spuriously because with 2 documents every IDF is zero and all scores tie — was a test that was wrong rather than code that was wrong.

---

## 8. We planned for three reviewers and finished with two

The project was scoped for a three-person team and was delivered by two. We did not re-plan when that became clear; we simply absorbed the work, and two specific gaps in this document are the direct result.

A third independent reviewer would have given the agreement sample in §3 some variance to measure, which is the whole reason that figure is currently uninformative. A third person would also have made the twenty-row human check of the judge in §4 affordable, which is the single thing standing between our headline faithfulness number and a verified one.

Both are cheap fixes with one more pair of eyes and expensive without. The lesson is that losing a team member is a scope decision, not just a workload problem: we should have cut something, and instead we kept the full scope and paid for it in measurement quality.

---

## 9. Smaller things we know are wrong

- **Feedback storage is ephemeral.** The deployed app appends votes to `data/feedback.jsonl`. Streamlit Community Cloud resets the filesystem on restart, so feedback must be downloaded, not assumed kept. A production version writes to a database.
- **We shipped one chunk size without evaluating the others.** 400 and 1600 were built and compared on chunk statistics and by reading samples; neither was measured on recall, because the questions are bound to 800's chunk ids. Doing it properly means a separate question set per configuration, or a chunk-independent gold standard (gold *URLs* rather than gold chunk ids) — which is what we would build next time, and would have made problem (3) a non-issue as well.
- **`ablation.py`'s stage summary reported only recall@5**, where the reranker shows "+0.0 points" and looks worthless. Its real contribution is at recall@1: **+15.6 points** (63.5% → 79.2%), with MRR rising 0.758 → 0.864. The script now prints both ranks. The same flaw appeared independently in `optimise.py`, which selected the recommended pool size on recall@5 and would have chosen a configuration 2.1 points worse at rank 1. Twice in one project we nearly drew the wrong conclusion from the same metric.
- **`optimise.py` prints a recall loss with a `+` sign** in its summary line. The table is correct; the summary can read `+-1.4`.
- **One question is wrongly refused.** `elaa_036` (OpenTelemetry authentication) has its gold chunk retrieved and passing the relevance gate, and the model still judges the evidence insufficient. One in seventy on the set it was measured against. This is the cost of a conservatively tuned generator, and we prefer it to the opposite error.
- **An agreement-pass counter prints 0** regardless of the files' contents. Cosmetic; the files were verified to hold 15 rows each.

---

## 10. One question we removed from the evaluation set

`elaa_u046` was written as an unanswerable question — "can I deploy FastAPI on a Raspberry Pi" — on the assumption that the docs do not cover it. They do; the Docker documentation mentions Raspberry Pi. The question was removed rather than kept as a question the system "wrongly" answered, which took unanswerable refusal from 90% to 100% (9/9).

The number improved, so the removal deserves scrutiny. The justification is that the question was mislabelled, not that the result was inconvenient: a question labelled unanswerable whose answer is in the corpus is a broken test case either way. But it means **9 is a small denominator and one of those nine was wrong on the first pass**, so 100% refusal on unanswerable questions should be read as "9 out of 9 on a set we had to correct," not as a solved problem.

---

## 11. We accepted every question we reviewed

**What happened.** When the evaluation set was grown from 79 to 109 questions, both reviewers accepted **every single draft they were shown** — 15 of 15 and 14 of 14. Two of those accepted questions were exact duplicates of questions already in the set, pointing at the same chunk, and they had been flagged on a written list before the review began.

**Why this matters.** The questions themselves held up when re-checked against their passages, so the data is sound. But a reviewer who never rejects anything cannot be distinguished from one who is not reading. It is the same weakness as §4 in a different place: a review process whose output carries no information about how carefully it was performed.

**Fix applied.** The duplicates were removed, and one question was reworded after we found it had a near-twin with a *different* correct answer, which would have scored a true statement as wrong. A second-pass review tool was written, and an automated check for questions sharing a source passage now runs over the whole set.

**Lesson.** Acceptance rate is itself a measurement. 29 out of 29 is not evidence of good drafting; it is evidence that the review was not discriminating, and it should be reported as such.

---

## 12. The generation evaluation was never rerun on the final question set

The evaluation set grew from 79 questions to 109 to meet the brief's requirement. Retrieval was remeasured immediately, because it runs locally and costs nothing. Generation was not, because each run costs API calls and the daily free-tier quota was exhausted that evening.

The result is a project whose retrieval figures describe 96 questions and whose generation figures describe 79. Every document says so explicitly rather than quietly presenting one denominator, but it remains a gap and it is the first thing we would close.

**Lesson.** A measurement that costs money gets run less often than one that does not, and the cheap measurements silently drift ahead of the expensive ones. Either budget for the expensive measurement at the moment the test set changes, or do not change the test set late.

---

## What we would do differently

1. **Write the evaluation set to be independent of the index.** Gold URLs, not gold chunk ids. This removes the re-chunking hazard and makes chunk size an evaluable parameter instead of a frozen one.
2. **Type twenty obvious questions into the app before trusting any aggregate.** The one bug that would have embarrassed us in a demo was invisible to every automated metric we had.
3. **Hand-check twenty judge verdicts.** We know from Project 1 that our judge is lenient. Not quantifying it here means the headline numbers are upper bounds, and we are reporting them as such.
4. **Build the agreement sample for variance.** A 100% agreement figure on a sample with no disagreements is not worth the time it took to collect.
5. **Treat the acceptance rate as a metric, not a side effect.** Accepting 29 of 29 drafts told us nothing about the review, and hid two duplicates that were on a list in front of us.
6. **Rerun every measurement when the test set changes, or do not change it.** Splitting the project across two denominators was avoidable.

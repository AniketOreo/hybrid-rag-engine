# Hybrid RAG Engine & Evaluation Harness

A FastAPI microservice that answers questions from your own documents with grounded, cited answers. It uses:

- hybrid search: Gemini embeddings plus BM25 sparse vectors, fused with Reciprocal Rank Fusion in Qdrant;
- a local FlashRank reranker (top 25 → top 5);
- a semantic cache;
- an evaluation harness that reports Recall@K, MRR, Faithfulness (LLM-as-a-Judge), and p95 latency.

It's built without LangChain, LangGraph, or LlamaIndex.

> **Status:** work in progress. Done: Phase 0 (setup), Phase 1 (dataset), Phase 2 (chunking and ingestion), Phase 3 (BM25 sparse vectors), Phase 4 (hybrid retrieval with RRF), Phase 5 (FlashRank reranking), Phase 6 (grounded answers with citations), Phase 7 (semantic cache), Phase 8 (API hardening), Phase 9 (evaluation), Phase 10 (test suite).

## Retrieval

`app/retrieval.py` has one function, `retrieve(question, mode, filters)`. The API, the evaluation harness and the demo all call it, so the reported metrics describe exactly what users get.

| mode | what happens |
|------|--------------|
| `dense` | Gemini embedding search, top 25 → first 5 |
| `hybrid` | dense + BM25 fused with Reciprocal Rank Fusion in Qdrant, top 25 → first 5 |
| `hybrid_rerank` | hybrid top 25 → FlashRank picks the best 5 (Phase 5) |

- **RRF:** the textbook formula `1/(60 + rank)` with ranks starting at 1. Qdrant counts positions from 0 and defaults to `k=2`, so the query passes `k=61`. A test checks that Qdrant's fused scores match a plain-Python reference (`app/rrf.py`).
- **Filters:** `{"category": "api"}` or `{"doc_id": ["errors", "retries"]}`. Only `category`, `source` and `doc_id` are allowed. The filter is applied to each prefetch, so filtered searches still fill all 25 candidate slots.
- **Debug:** `debug: true` also returns the dense and BM25 lists from before fusion, plus stage timings.

### Reranking (FlashRank)

`hybrid_rerank` takes the 25 hybrid candidates and lets a local cross-encoder (FlashRank, ONNX on CPU, no API key) choose the best 5. A cross-encoder reads the question and each passage together, which is slower than comparing separate embeddings, so it only re-orders the top candidates. The model loads once at startup. Endpoints are plain `def`, so FastAPI runs the CPU work in a worker thread.

Measurements on this machine (CPU), reranking 25 real candidates per question:

| Model | Batch of 25 | One pair at a time |
|-------|-------------|--------------------|
| `ms-marco-TinyBERT-L-2-v2` | 168 ms | 46 ms |
| `ms-marco-MiniLM-L-12-v2` (default) | 4,794 ms | 837 ms |

FlashRank pads each batch to its longest passage (433 tokens here, against a median of 174). Scoring one pair at a time removes the padding, which made reranking ~5.7x faster. It also stopped scores shifting (by up to 0.14) depending on which passages shared a batch. No passage is truncated at `max_length=512`.

**Honest finding:** on the frozen 15-question set (section level, first 5 results), reranking did not improve ranking quality. Hybrid put the correct section first on 11 of 15 questions; MiniLM reranking did on 8. Cutting 25 candidates to 5 sends about 77% fewer context tokens to the LLM (≈3,900 → ≈910), whichever stage picks the 5. Phase 9 reports the full evaluation.

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/search -ContentType "application/json" `
  -Body '{"question": "Which plan includes SSO?", "filters": {"category": "billing"}, "debug": true}'
```

## Answers with citations

`POST /query` retrieves the best 5 chunks, numbers them, and asks Gemini to answer using only those sources.

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/query -ContentType "application/json" `
  -Body '{"question": "How do I rotate an API key?"}'
```

- **Citations:** the answer carries markers like `[1]`. Each one is matched to the chunk that was sent and returned with its document, section and a snippet. Markers for sources that were never sent are removed. This shows where a claim is said to come from; whether the source really supports it is measured by the faithfulness score (Phase 9).
- **"I don't know":** if the sources don't hold the answer, the reply is a fixed sentence and `answerable` is `false`. If nothing is retrieved, Gemini isn't asked to write an answer.
- **Missing citations:** Gemini occasionally forgets them, so an uncited answer is requested once more. If it is still uncited, the response says so in `notes`.
- **No half answers:** a reply cut off by the token limit, or an empty one, is an error (HTTP 502).
- **Timings:** `latency_ms` reports every stage. `debug: true` adds the full retrieval trace.

## Evaluation results

15 questions, frozen in git (`eval-v1`) before any retrieval code existed, run through each mode with the semantic cache off. Full details, including every answer and verdict, are in `reports/latest.json`.

| | `dense` | `hybrid` | `hybrid_rerank` |
|---|---|---|---|
| Right document in the first 5 (Recall@5) | 1.00 | 1.00 | 0.93 |
| Right section in the first 5 (Recall@5) | 0.97 | 0.93 | 0.83 |
| Document MRR | 0.97 | 0.96 | 0.85 |
| Section MRR | 0.84 | 0.83 | 0.66 |
| Faithfulness (claims backed by the sources) | 1.00 (44/44) | 1.00 (45/45) | 1.00 (43/43) |
| Refused the 3 unanswerable questions | 3/3 | 3/3 | 3/3 |
| p95 search time (without Gemini) | 2 ms | 5 ms | 1,199 ms |
| Median time to a full answer | 4.0 s | 5.0 s | 4.1 s |
| Context sent to Gemini (estimated tokens) | 806 | 859 | 883 |

What this shows:

- **Every answer was faithful**, in all three modes. The judge is `gpt-oss-120b` on Groq, so a different company's model grades Gemini's answers.
- **The judge can spot mistakes.** `scripts/check_judge.py` changes one number in each answer that contains one; the judge flagged 10 of 10. Other kinds of mistake weren't tested.
- **Hybrid search ties with dense search, and the FlashRank reranker made ranking worse** on this small corpus, so `hybrid` is the default and reranking is optional.
- **Sending 5 chunks instead of all 25 candidates cuts the context by about 77%** (3,720 to 859 tokens in `hybrid`).

Limits: with 15 questions, one question is worth about 7 points and small differences are noise. Faithful doesn't mean complete: an answer can be fully backed by its sources and still miss the best section. Answer times are mostly Gemini's free tier, where single calls ranged from 1 to 66 seconds, so the modes' total times aren't a fair speed comparison. The p95 of the full answer time (11-31 s) is close to the slowest single call.

```powershell
python -m eval.run_eval                    # needs GEMINI_API_KEY and GROQ_API_KEY
python -m eval.run_eval --retrieval-only   # fast: no answers, no judge
```

Every reply is saved in `.eval_cache/`, so an interrupted run continues and a re-run makes no API calls.

## API

Start it with `uvicorn app.main:app` and open `http://localhost:8000/docs` for interactive docs.

| Endpoint | Purpose |
|----------|---------|
| `POST /query` | Ask a question, get a cited answer (`mode`, `filters`, `use_cache`, `debug`) |
| `POST /search` | Retrieval only |
| `POST /ingest` | Load or replace documents (needs `X-Admin-Key` when `ADMIN_KEY` is set) |
| `GET /health` | Index size, document version, model names |

| Status | Meaning |
|--------|---------|
| 400, 422 | The request is wrong; the message says why |
| 403 | Missing or wrong admin key |
| 409 | Another ingest is already running |
| 429 | Over 30 questions a minute from one IP (`RATE_LIMIT_PER_MINUTE`); see `Retry-After` |
| 502 | Gemini rejected the request or gave an unusable answer |
| 503 | Gemini or Qdrant is busy or unreachable; usually with `Retry-After` |
| 500 | Unexpected error: the caller sees only a request id, the details are in the log |

- **Logging:** every request writes one JSON line with its request id (also in the `X-Request-ID` header), status and stage timings. That line holds no keys, questions or document text.
- **Waiting:** a Gemini call times out after 30 s. Busy errors are retried up to 3 times, but a user's question never pauses more than 10 s between tries.
- **Concurrency:** embedded Qdrant (`memory` and `local`) isn't thread-safe. A stress test of 400 requests on 8 threads failed dozens of times with `IndexError` and SQLite errors, so its calls go through a lock; the same test now passes with no errors. A Qdrant server doesn't need the lock.
- **Limits:** the rate limiter counts in memory, so it covers one server process.

## Semantic cache

Writing the answer is the slowest step. The cache (`app/cache.py`) stores each question's embedding with its answer in Qdrant and reuses the answer when a new question means the same. It reuses the embedding already made for retrieval, so a lookup adds about 1 ms and no Gemini call. In a trial run, a repeat took about 0.4-0.7 s (nearly all of it embedding the question) instead of 2-5 s.

A wrong hit is worse than a miss, so a hit needs all three:

1. **Same key:** filters, mode, document version, models, prompt and retrieval settings. Every ingest changes the document version and empties the cache. Entries expire after 7 days.
2. **Similarity of at least 0.95.**
3. **Same specifics:** identifiers (`ERR_QUOTA_429`), numbers (`v2.3`) and contrast words (default/maximum, enable/disable, not) must match.

**Why similarity alone isn't enough:** "What is the *default* grace period for key rotation?" and "What is the *maximum* grace period...?" score 0.966 but have different answers. Measured on 48 hand-written question pairs at 0.95:

| | Paraphrases reused | Wrong answers reused |
|---|---|---|
| Similarity alone | 9 of 24 | 2 of 24 |
| Similarity + specifics | 9 of 24 | 0 of 24 |

Half the pairs were used to design the rules and half only to check them; each half had one wrong reuse without the specifics rule. This is a small set, so it shows the rule helps, not that wrong hits can't happen. The strict threshold also means many paraphrases are answered afresh. Re-run it with `python scripts/calibrate_cache.py`.

"I don't know" and uncited answers are never cached. Send `"use_cache": false` to bypass the cache (the Phase 9 evaluation will); `debug: true` bypasses it too.

## Ingestion

Documents are cut at their headings, never inside a code block. Each chunk keeps its heading path (`Rate Limits › ERR_QUOTA_429`), which is embedded together with the text so short sections keep their context. Chunks get a 768-dimension Gemini embedding and are stored in Qdrant with `doc_id`, `category` and `source` for filtering. 10 documents become 55 chunks.

- **Idempotent:** chunk IDs are `uuid5(doc_id:index)`, and a document's old chunks are deleted before its new ones are written, so re-ingesting never duplicates.
- **Cheap to re-run:** each chunk stores a hash of its text and embedding settings. Unchanged chunks reuse their stored vector, so re-ingesting an unchanged corpus makes no Gemini calls.
- **Rate-limit aware:** Gemini 429s are retried after the delay Gemini asks for.

```powershell
python -m app.ingest data/kb --qdrant-mode local     # CLI: saves the index to ./qdrant_data
uvicorn app.main:app --reload                         # API
Invoke-RestMethod -Method Post http://localhost:8000/ingest -ContentType "application/json" -Body '{"path": "data/kb"}'
```

### BM25 sparse vectors

Each chunk also gets a BM25 keyword vector next to its dense vector, because meaning search is weak at exact identifiers like `ERR_REGION_LOCKED`. The encoder (`app/sparse.py`, no extra model) works like this:

- The tokenizer keeps identifiers whole (`err_quota_429`, `retry-after`, `v2.3`) and also emits their parts (`quota`), so both kinds of query match. Stopwords are dropped and simple plurals are folded.
- Terms map to sparse indices with `zlib.crc32`, which is stable across processes (unlike Python's `hash()`).
- The ingest stores the term-frequency part of BM25 (`k1=1.2`, `b=0.75`), and Qdrant applies IDF at query time (`Modifier.IDF`), so word rarity stays current as documents are added.
- The average chunk length (`avgdl`) is kept in `index_meta`. If an ingest moves it by more than 10%, every chunk's BM25 vector is re-encoded. This is local work with no Gemini calls.

`POST /ingest` takes either `{"path": "data/kb"}` (a folder inside `INGEST_ROOT`) or `{"documents": [{"doc_id", "category", "title", "text"}]}`. Embedded Qdrant (`QDRANT_MODE=local`) locks its folder, so stop the API before running the CLI against the same folder.

## Dataset

The sample knowledge base in `data/kb/` documents **Orbitly**, a made-up cloud API platform. Because Orbitly is fictional, Gemini can't answer from its training data: every correct answer has to come from retrieval, so the faithfulness and recall scores mean something.

- **10 Markdown documents** in 6 categories, each with front matter (`doc_id`, `category`, `title`). They contain invented identifiers such as `ERR_QUOTA_429` and `max_inflight_requests`.
- **15 evaluation questions** in `data/eval/questions.jsonl`, each labelled with its gold document(s) and section(s):

  | Type | Count | What it tests |
  |------|-------|---------------|
  | keyword | 5 | exact identifiers (error codes, setting names) |
  | paraphrase | 5 | the same idea in different words |
  | multi-doc | 3 | answers that need two documents |
  | filtered | 2 | questions sent with a category filter |

- **3 unanswerable questions** in `data/eval/unanswerable.jsonl`, used to check that the engine says it doesn't know. They are kept out of the main metrics.

The questions were written and frozen before any retrieval code existed, and they are tagged `eval-v1` in git. Any change to them gets a new tag (`eval-v2`, ...).

```powershell
python scripts/validate_dataset.py   # checks the docs and questions agree
```

## Setup (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
Copy-Item .env.example .env    # then add your GEMINI_API_KEY
python scripts/smoke_test.py
```

Use Python 3.12. FlashRank depends on `onnxruntime`, which may not install on free-threaded builds (3.13t).

## Project layout

```
app/        service code
data/kb/    sample knowledge base (Markdown)
data/eval/  evaluation questions
eval/       evaluation harness
scripts/    helper scripts (smoke test, dataset validation, ...)
tests/      unit, integration, slow and live tests
reports/    evaluation output
```

## Tests

```powershell
pytest            # offline tests (default): no keys, no internet
pytest -m slow    # needs the FlashRank model
pytest -m live    # calls the real Gemini and Groq APIs
pytest --cov=app --cov=eval --cov-branch
```

- **Offline by default:** Gemini, the judge and the reranker are replaced by fakes, and a fixture blocks connections to other machines, so a forgotten fake fails instead of spending quota.
- **Coverage:** 96% of `app/` and `eval/` (lines and branches).
- **Do the tests catch bugs?** 28 key lines (filters, RRF constant, cache key, citations, admin key, locking...) were broken on purpose, one at a time. The tests failed all 28 times.

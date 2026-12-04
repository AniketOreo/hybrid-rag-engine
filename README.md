# Hybrid RAG Engine & Evaluation Harness

[![ci](https://github.com/AniketOreo/hybrid-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/AniketOreo/hybrid-rag-engine/actions/workflows/ci.yml)

A FastAPI service that answers questions from your own documents, with a citation for every claim, plus an evaluation harness that measures how well it does. Built from scratch in Python with Gemini and Qdrant, without LangChain, LangGraph or LlamaIndex.

**[Try the live demo](https://hybrid-rag-engine-htyt.onrender.com)** (the free server may need a minute to wake up)

![The demo website: an answer with its source, a 3D map of the documents, and the rankings that found it](docs/images/demo.png)

```mermaid
flowchart LR
    Q([Question]) --> E[Gemini embedding]
    E --> C{Semantic cache}
    C -- same question before --> A([Cited answer])
    C -- new question --> D[Meaning search]
    C -- new question --> B[BM25 keyword search]
    D --> F[Reciprocal Rank Fusion]
    B --> F
    F --> R[FlashRank reranker, optional]
    F --> T[Best 5 chunks]
    R --> T
    T --> G[Gemini writes the answer]
    G --> A
```

## Quickstart

You need Python 3.12 and a free [Gemini API key](https://aistudio.google.com/apikey).

```powershell
git clone https://github.com/AniketOreo/hybrid-rag-engine.git
cd hybrid-rag-engine
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env          # then put your key after GEMINI_API_KEY=
python -m app.ingest data/kb         # builds the index in ./qdrant_data
uvicorn app.main:app                 # website: http://localhost:8000, API: /docs
```

Or with Docker, which also runs a real Qdrant server:

```powershell
Copy-Item .env.example .env          # then put your key after GEMINI_API_KEY=
docker compose up --build
Invoke-RestMethod -Method Post http://localhost:8000/ingest -ContentType "application/json" -Body '{"path": "data/kb"}'
```

Ask a question:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/query -ContentType "application/json" `
  -Body '{"question": "How do I rotate an API key?"}'
```

```bash
curl -X POST http://localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question": "How do I rotate an API key?"}'
```

## Evaluation results

15 questions, frozen in git (`eval-v1`) before any retrieval code existed, run through each mode with the semantic cache off. Full details, including every answer and verdict, are in `reports/latest.json`.

| | `dense` | `hybrid` | `hybrid_rerank` |
|---|---|---|---|
| Right document in the first 5 (Recall@5) | 1.00 | 1.00 | 0.93 |
| Right section in the first 5 (Recall@5) | 0.97 | 0.93 | 0.83 |
| Document MRR | 0.97 | 0.96 | 0.85 |
| Section MRR | 0.84 | 0.83 | 0.66 |
| Faithfulness (claims backed by the sources) | 1.00 (44/44) | 1.00 (44/44) | 1.00 (43/43) |
| Refused the 3 unanswerable questions | 3/3 | 3/3 | 3/3 |
| p95 search time (without Gemini) | 2 ms | 8 ms | 1,409 ms |
| Median time to a full answer | 4.0 s | 5.0 s | 4.5 s |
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

## Put the demo online

`render.yaml` sets everything up on [Render](https://render.com)'s free plan:

1. In Render, choose **New > Blueprint** and pick this repository.
2. Paste your Gemini key when it asks for `GEMINI_API_KEY`.

From then on, every push to `main` that passes CI is deployed. The free server sleeps after 15 idle minutes and takes about a minute to wake up. Reranking is off there because it needs more processor than the plan has.

The public site is protected: loading documents needs the admin key, each visitor gets about 10 questions a minute, Gemini writes at most 300 answers a day, and the example questions have saved answers for when Gemini can't reply. After changing the documents, run `python scripts/build_index.py` and `python scripts/build_examples.py`.

## Design decisions

| Decision | Why |
|---|---|
| Split documents at headings | Each chunk is one topic and keeps its heading path, so short sections still make sense |
| Own BM25 encoder | Meaning search is weak at exact codes like `ERR_REGION_LOCKED`; no extra model needed |
| Rank fusion in Qdrant | No weights to tune. Qdrant's default constant differs from the paper, so a test pins it |
| Reranker off by default | Measured: it made ranking worse on this corpus and adds about 1 second |
| Strict cache: similarity 0.95 *and* matching codes, numbers and opposites | Similarity alone served wrong answers to 2 of 24 look-alike questions |
| A different company's model as judge | Gemini shouldn't grade its own answers |

How each part works, with the measurements behind these choices: [docs/how-it-works.md](docs/how-it-works.md).

## Tests

```powershell
pip install -r requirements-dev.txt
pytest            # offline: no keys, no internet
pytest -m slow    # real FlashRank model
pytest -m live    # real Gemini and Groq APIs
```

The tests cover 96% of the code. To check that they catch bugs, 28 key lines were broken on purpose, one at a time, and the tests failed every time. GitHub Actions runs them on every push, repeats the integration tests against a real Qdrant server, and starts the Docker setup.

## Limitations

- The evaluation is small: 10 documents and 15 questions, so small differences are noise.
- The judge was only checked against wrong numbers, not other kinds of mistake.
- One shared knowledge base and one admin key: no user accounts or separate customers.
- The rate limit counts in memory, so it covers one server process.
- On a Qdrant server, equally scored chunks can occasionally come back in a different order. The evaluation uses embedded Qdrant, where results repeat exactly.
- Gemini's free tier is sometimes slow or overloaded, and answers wait for it.

## Project layout

```
app/        the service, and the website in app/static
eval/       evaluation harness
data/       sample documents, exam questions, cache test pairs
index/      the sample documents, already chunked and embedded
demo/       saved answers to the example questions
scripts/    index and example builders, dataset and cache checks, smoke test
tests/      unit, integration, slow and live tests
reports/    latest evaluation results
docs/       how each part works
```

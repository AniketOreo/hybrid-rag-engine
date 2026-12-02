# Hybrid RAG Engine & Evaluation Harness

A FastAPI microservice that answers questions from your own documents with grounded, cited answers. It uses:

- hybrid search: Gemini embeddings plus BM25 sparse vectors, fused with Reciprocal Rank Fusion in Qdrant;
- a local FlashRank reranker (top 25 → top 5);
- a semantic cache;
- an evaluation harness that reports Recall@K, MRR, Faithfulness (LLM-as-a-Judge), and p95 latency.

It's built without LangChain, LangGraph, or LlamaIndex.

> **Status:** work in progress. Phase 0 (project setup) is done.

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
pytest            # offline tests (default)
pytest -m slow    # needs the FlashRank model
pytest -m live    # calls the real Gemini API
```

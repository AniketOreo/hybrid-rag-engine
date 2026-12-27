# Plugging the engine into your own system

The engine is an HTTP service. Your app, your LLM or your agent calls it; it never needs to know
what they are. Every script here uses only the Python standard library, so you can copy one into
any project.

| Pattern | Use it when | Endpoint | Example |
|---|---|---|---|
| **Complete answers** | you want a finished, cited answer (a help widget, a Slack bot) | `POST /query` | [ask.py](ask.py) |
| **Search only** | you already use an LLM and want it to write the answer | `POST /search` | [search_then_your_llm.py](search_then_your_llm.py) |
| **Agent tool** | an agent decides when to look things up | `POST /search` as a tool | [agent_tool.py](agent_tool.py) |
| **Keep it in sync** | your docs live in a repository or folder | `POST /ingest` | [sync_docs.py](sync_docs.py), [sync-docs.yml](sync-docs.yml) |

## 1. Run it with your documents

```powershell
copy .env.example .env          # then fill in GEMINI_API_KEY and ADMIN_KEY
docker compose up -d
$env:ADMIN_KEY = "the same key as in .env"
python examples/sync_docs.py path\to\your\docs
python examples/ask.py "a question your docs answer"
```

`sync_docs.py` reads every `.md`, `.markdown` and `.txt` file under the folder. Front matter
(`doc_id`, `title`, `category`) is optional: without it the doc_id comes from the file path, the
title from the first `# ` heading and the category from the folder name, so filters like
`{"category": "billing"}` work out of the box. Run it again whenever the docs change: sections
whose text didn't change are not embedded again, and the cache forgets old answers by itself.

## 2. Or try it without installing anything

On the [live demo](https://hybrid-rag-engine-htyt.onrender.com), press **Try it on your own
documents**, paste text or add up to 5 files, and ask questions. The documents go into a private
workspace that is deleted after an hour. To call it from these scripts too, pass the workspace id
the website made (it is in the `/workspaces` response):

```powershell
python examples/ask.py "Who can get a refund?" --url https://hybrid-rag-engine-htyt.onrender.com --workspace 0123456789abcdef
```

Or make one from code:

```python
post(url, "/workspaces", {"files": [{"name": "refunds.md", "text": open("refunds.md").read()}]})
```

## 3. Use your own LLM

`search_then_your_llm.py` and `agent_tool.py` call any OpenAI-compatible chat API. They default
to Groq's free tier; set `LLM_BASE_URL` and `LLM_MODEL` for OpenAI, Together, vLLM or a local
Ollama (`http://localhost:11434/v1`).

```powershell
$env:LLM_API_KEY = "your key"
python examples/search_then_your_llm.py "How do I rotate an API key?"
python examples/agent_tool.py "Can I keep data in the EU, and what if that region goes down?"
```

The agent version is the one to copy into LangChain, the OpenAI Agents SDK, Claude tool use or
your own loop: `SEARCH_DOCS_TOOL` is the tool definition, and the tool's body is one POST.

## 4. Measure it on your documents

The exam takes your own documents and questions, so you can check retrieval before you trust it:

```powershell
python -m eval.run_eval --kb path\to\docs --questions my_exam.jsonl --unanswerable my_traps.jsonl --retrieval-only
```

One question per line (`gold_doc_ids` are the doc_ids `sync_docs.py` printed or your front matter set):

```json
{"id": "q1", "question": "Who can get a refund?", "type": "keyword", "gold_doc_ids": ["billing-refunds"], "gold_sections": ["Who can get one"], "filters": null, "reference_answer": "Anyone within 30 days."}
```

and one trap per line in the unanswerable file: `{"id": "u1", "question": "...", "reason": "..."}`.
The documents need front matter for the exam, since it loads them the same way as `data/kb`.

## In production

- Set `ADMIN_KEY` so only your sync job can change the documents.
- Put the engine behind your own gateway if users call it directly, and keep `RATE_LIMIT_PER_MINUTE`
  and `DAILY_ANSWERS` as a second line of defence.
- `/search` costs one embedding call and no generation, so it is the cheap one to call often.
- Every response has an `X-Request-ID` header that matches one JSON log line on the server.

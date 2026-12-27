"""Pattern 2, search only: the engine finds the evidence, and a model you already use writes
the answer. Works with any OpenAI-compatible chat API: OpenAI, Groq, Together, Ollama, vLLM...

    set LLM_API_KEY=...                                    (PowerShell: $env:LLM_API_KEY="...")
    python examples/search_then_your_llm.py "How do I rotate an API key?"

LLM_BASE_URL defaults to Groq's free API and LLM_MODEL to openai/gpt-oss-120b; for a local
Ollama, use LLM_BASE_URL=http://localhost:11434/v1 and any model you have pulled.
"""
import argparse
import json
import os
import urllib.request

from ask import DEFAULT_URL, post

PROMPT = """Answer the question using ONLY the numbered sources below, and end each sentence
with the source number it came from, like [1]. If the sources don't contain the answer, say
"I don't know based on the provided documents."

{sources}

QUESTION: {question}"""


def search(question: str, url: str = DEFAULT_URL, workspace: str | None = None) -> list[dict]:
    body = {"question": question, **({"workspace": workspace} if workspace else {})}
    return post(url, "/search", body)["final"]          # the best 5 sections, best first


def format_sources(hits: list[dict]) -> str:
    return "\n\n".join(f"<source id=\"{n}\" section=\"{' › '.join(h['heading_path']) or h['title']}\">\n"
                       f"{h['text']}\n</source>" for n, h in enumerate(hits, start=1))


def chat(messages: list[dict], **extra) -> dict:
    """One call to an OpenAI-compatible /chat/completions endpoint; returns the message."""
    base = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
    body = {"model": os.environ.get("LLM_MODEL", "openai/gpt-oss-120b"), "temperature": 0,
            "messages": messages, **extra}
    request = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {os.environ.get('LLM_API_KEY', '')}",
                                              "User-Agent": "hybrid-rag-engine-example"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())["choices"][0]["message"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--workspace")
    args = parser.parse_args()

    hits = search(args.question, args.url, args.workspace)
    prompt = PROMPT.format(sources=format_sources(hits), question=args.question)
    print(chat([{"role": "user", "content": prompt}])["content"], "\n")
    for n, h in enumerate(hits, start=1):
        print(f"[{n}] {' › '.join(h['heading_path']) or h['title']}")


if __name__ == "__main__":
    main()

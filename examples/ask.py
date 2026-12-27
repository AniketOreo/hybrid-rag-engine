"""Pattern 1, complete answers: your app sends a question and shows the cited answer.

    python examples/ask.py "How do I rotate an API key?"
    python examples/ask.py "Who can get a refund?" --workspace 0123456789abcdef
    python examples/ask.py "..." --url https://hybrid-rag-engine-htyt.onrender.com

Only the Python standard library, so it can be copied into any project.
"""
import argparse
import json
import sys
import urllib.error
import urllib.request

DEFAULT_URL = "http://localhost:8000"
sys.stdout.reconfigure(encoding="utf-8")   # answers use characters an old Windows console lacks


def post(url: str, path: str, body: dict, headers: dict | None = None) -> dict:
    request = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return json.loads(response.read() or b"null")
    except urllib.error.HTTPError as e:      # the engine explains every error in "detail"
        detail = json.loads(e.read() or b"{}").get("detail", e.reason)
        raise SystemExit(f"{e.code}: {detail}") from None


def ask(question: str, url: str = DEFAULT_URL, workspace: str | None = None) -> dict:
    body = {"question": question, **({"workspace": workspace} if workspace else {})}
    return post(url, "/query", body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--workspace", help="a temporary workspace made on the website")
    args = parser.parse_args()

    r = ask(args.question, args.url, args.workspace)
    print(r["answer"], "\n")
    if not r["answerable"]:
        print("(The documents don't answer this, so the engine refused to guess.)")
    for c in r["citations"]:
        print(f"[{c['n']}] {c['section']}  ({c['source']})")
    print(f"\n{'from the cache' if r['cache_hit'] else 'written live'} in {r['latency_ms']['total']:.0f} ms")


if __name__ == "__main__":
    main()

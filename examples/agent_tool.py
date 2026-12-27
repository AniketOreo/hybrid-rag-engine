"""Pattern 3, a tool for an agent: the model decides when to look something up, calls the
engine's /search as a tool, and answers from what comes back.

    set LLM_API_KEY=...
    python examples/agent_tool.py "Can I keep my data in the EU, and what happens if that region goes down?"

Uses the same OpenAI-compatible settings as search_then_your_llm.py (LLM_BASE_URL, LLM_MODEL).
The tool definition below is the part to copy into your own agent framework.
"""
import argparse
import json

from ask import DEFAULT_URL
from search_then_your_llm import chat, format_sources, search

SEARCH_DOCS_TOOL = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": "Search the company's documentation. Returns the 5 most relevant sections, "
                       "each with its heading path and text. Use it for any question about the "
                       "product, and search again with other words if the first results miss.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look for"}},
            "required": ["query"],
        },
    },
}

SYSTEM = ("You answer questions about the company's product. Use the search_docs tool to find "
          "the facts and answer only from what it returns, citing the section names. If the "
          "documentation doesn't say, say you don't know.")


def run(question: str, url: str = DEFAULT_URL, workspace: str | None = None, max_steps: int = 4) -> str:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    for _ in range(max_steps):
        reply = chat(messages, tools=[SEARCH_DOCS_TOOL])
        calls = reply.get("tool_calls") or []
        messages.append({"role": "assistant", "content": reply.get("content") or "",
                         **({"tool_calls": calls} if calls else {})})
        if not calls:
            return reply.get("content") or ""
        for call in calls:                       # the model may search several times
            query = json.loads(call["function"]["arguments"])["query"]
            print(f"  searching the docs for: {query}")
            result = format_sources(search(query, url, workspace))
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    return "Stopped: the agent kept searching without answering."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--workspace")
    args = parser.parse_args()
    print("\n" + run(args.question, args.url, args.workspace))


if __name__ == "__main__":
    main()

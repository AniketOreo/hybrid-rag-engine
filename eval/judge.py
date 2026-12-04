"""LLM-as-a-Judge: is every claim in an answer backed by the sources it was given?"""
from __future__ import annotations

import httpx2
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.errors import GenerationError, NotConfigured, UpstreamBusy, UpstreamError

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class ClaimVerdict(BaseModel):
    claim: str
    evidence: str | None = None     # before `supported`, so the judge looks first, then decides
    supported: bool


class JudgeResult(BaseModel):
    claims: list[ClaimVerdict]


# Strict mode: every field is required and nothing else is allowed
SCHEMA = {
    "type": "object", "required": ["claims"], "additionalProperties": False,
    "properties": {"claims": {"type": "array", "items": {
        "type": "object", "required": ["claim", "evidence", "supported"],
        "additionalProperties": False,
        "properties": {"claim": {"type": "string"}, "evidence": {"type": ["string", "null"]},
                       "supported": {"type": "boolean"}}}}},
}

JUDGE_PROMPT = """You check an answer against its sources.
1. Split the ANSWER into short factual claims, each understandable on its own. Ignore citation markers like [1].
2. For each claim, quote the sentence in the SOURCES that supports it, or null if there is none.
3. Mark it supported only if the SOURCES directly state or clearly imply it. A wrong number, name,
   condition or setting makes a claim unsupported. Do not use outside knowledge.

SOURCES:
{context}

QUESTION: {question}

ANSWER:
{answer}"""


def build_judge_prompt(question: str, context: str, answer: str) -> str:
    return JUDGE_PROMPT.format(question=question, context=context, answer=answer)


def ask_judge(s: Settings, prompt: str) -> dict:
    """The judge runs on Groq, so a different company's model grades Gemini's answers."""
    if not s.groq_api_key:
        raise NotConfigured("GROQ_API_KEY is not set. Add it to .env to judge answers.")
    try:
        r = httpx2.post(GROQ_URL, headers={"Authorization": f"Bearer {s.groq_api_key}"},
                        timeout=s.gemini_timeout_s, json={
                            "model": s.judge_model, "temperature": 0,
                            "messages": [{"role": "user", "content": prompt}],
                            "response_format": {"type": "json_schema", "json_schema": {
                                "name": "verdict", "strict": True, "schema": SCHEMA}}})
    except httpx2.TransportError as e:
        raise UpstreamBusy("Groq is unreachable", retry_after=10) from e
    if r.status_code == 429 or r.status_code >= 500:
        raise UpstreamBusy("Groq is busy", retry_after=float(r.headers.get("retry-after", 20)))
    if r.status_code != 200:
        raise UpstreamError(f"Groq rejected the request ({r.status_code}): {r.text[:300]}")
    choice = r.json()["choices"][0]
    try:
        return JudgeResult.model_validate_json(choice["message"]["content"] or "").model_dump()
    except ValidationError as e:
        raise GenerationError(f"the judge gave no valid verdict ({choice['finish_reason']})") from e


def faithfulness(result: JudgeResult) -> float | None:
    if not result.claims:
        return None
    return sum(c.supported for c in result.claims) / len(result.claims)

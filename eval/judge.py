"""LLM-as-a-Judge: is every claim in an answer backed by the sources it was given?"""
from __future__ import annotations

from pydantic import BaseModel

from app.errors import GenerationError
from app.llm import GeminiClient


class ClaimVerdict(BaseModel):
    claim: str
    evidence: str | None = None     # before `supported`, so the judge looks first, then decides
    supported: bool


class JudgeResult(BaseModel):
    claims: list[ClaimVerdict]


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


def ask_judge(gemini: GeminiClient, prompt: str) -> dict:
    from google.genai import types

    config = types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                         response_schema=JudgeResult)
    resp = gemini.call(lambda: gemini.client.models.generate_content(
        model=gemini.s.judge_model, contents=prompt, config=config), gemini.s.query_max_wait_s)
    if not isinstance(resp.parsed, JudgeResult):
        raise GenerationError("the judge returned no valid verdict")
    return resp.parsed.model_dump()


def faithfulness(result: JudgeResult) -> float | None:
    if not result.claims:
        return None
    return sum(c.supported for c in result.claims) / len(result.claims)

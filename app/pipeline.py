"""answer(): question -> retrieve -> grounded generation -> cited response."""
from __future__ import annotations

import logging
from time import perf_counter

from app.citations import drop_invalid_markers, extract_citations
from app.prompts import DONT_KNOW, format_context, is_dont_know
from app.retrieval import retrieve
from app.schemas import Mode, QueryResponse
from app.services import Services

log = logging.getLogger(__name__)

# Always reported, 0 when a stage did not run, so latencies are comparable across modes
STAGES = ("embed", "cache_lookup", "retrieve", "rerank", "generate")


def answer(question: str, mode: Mode = "hybrid", filters: dict | None = None, *,
           services: Services, debug: bool = False) -> QueryResponse:
    started = perf_counter()
    result = retrieve(question, mode, filters, services=services, debug=debug)
    latency = {stage: result.timings.get(f"{stage}_ms", 0.0) for stage in STAGES}
    notes = list(result.notes)

    if result.final:
        t = perf_counter()
        text = services.llm.generate(question, format_context(result.final))
        latency["generate"] = round((perf_counter() - t) * 1000, 1)
    else:  # e.g. a filter that matches nothing: there is nothing to ground an answer in
        text = DONT_KNOW
        notes.append("no documents matched, so no answer was generated")

    answerable = not is_dont_know(text)
    citations = extract_citations(text, result.final) if answerable else []
    if answerable and not citations:
        log.warning("answer has no valid citations: %r", question)
        notes.append("the answer cites no source; treat it as unverified")

    latency["total"] = round((perf_counter() - started) * 1000, 1)
    return QueryResponse(answer=drop_invalid_markers(text, len(result.final)),
                         citations=citations, answerable=answerable, mode=mode,
                         latency_ms=latency, notes=notes, trace=result if debug else None)

"""answer(): question -> cache -> retrieve -> grounded generation -> cited response."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from app import cache
from app.citations import drop_invalid_markers, extract_citations
from app.conflicts import documents_in, verified
from app.errors import AppError
from app.prompts import DONT_KNOW, format_context, is_dont_know
from app.retrieval import elapsed_ms, retrieve
from app.schemas import Conflict, Hit, Mode, QueryResponse
from app.services import Services

log = logging.getLogger(__name__)

# Always reported, 0 when a stage did not run, so latencies are comparable across modes
STAGES = ("embed", "cache_lookup", "retrieve", "rerank", "generate")


def generate(question: str, context: str, services: Services) -> str:
    services.daily.take()
    return services.llm.generate(question, context)


def find_conflicts(question: str, context: str, hits: list[Hit],
                   services: Services) -> tuple[list[Conflict] | None, float]:
    """The conflicts and the time it took. None when the check failed: that must not lose the answer."""
    t = perf_counter()
    try:
        services.daily.take()
        return verified(services.llm.find_conflicts(question, context), hits), elapsed_ms(t)
    except AppError as e:
        log.warning("could not check for conflicts: %s", e)
        return None, elapsed_ms(t)


def write_answer(question: str, context: str, hits: list[Hit], services: Services) -> str:
    text = generate(question, context, services)
    if not is_dont_know(text) and not extract_citations(text, hits):
        log.info("answer had no citations; asking once more: %r", question)
        text = generate(question, context, services)
    return text


def answer(question: str, mode: Mode = "hybrid", filters: dict | None = None, *,
           services: Services, debug: bool = False, use_cache: bool = True,
           check_conflicts: bool = False) -> QueryResponse:
    """debug always runs the full pipeline, so its trace shows real work."""
    started = perf_counter()
    s, qdrant = services.settings, services.qdrant
    latency = dict.fromkeys(STAGES, 0.0)
    use_cache = use_cache and not debug
    vector = key = None

    if use_cache:
        t = perf_counter()
        vector = services.llm.embed([question], "RETRIEVAL_QUERY")[0]   # reused by retrieve()
        latency["embed"] = elapsed_ms(t)
        t = perf_counter()
        key = cache.cache_key(qdrant, s, mode, filters, check_conflicts)
        hit = cache.lookup(qdrant, s, key, question, vector)
        latency["cache_lookup"] = elapsed_ms(t)
        if hit:
            latency["total"] = elapsed_ms(started)
            return cache.from_payload(*hit, mode, latency)

    result = retrieve(question, mode, filters, services=services, debug=debug,
                      query_vector=vector)
    for stage in STAGES:
        latency[stage] = result.timings.get(f"{stage}_ms", latency[stage])
    notes, conflicts = list(result.notes), []

    if result.final:
        t = perf_counter()
        context = format_context(result.final)
        if check_conflicts and documents_in(result.final) > 1:
            # Both at once, so the user waits only for the slower one. The check doesn't need the
            # answer, and also runs for "I don't know": Gemini says that when sources contradict.
            with ThreadPoolExecutor(max_workers=1) as pool:
                check = pool.submit(find_conflicts, question, context, result.final, services)
                text = write_answer(question, context, result.final, services)
                latency["generate"] = elapsed_ms(t)
            conflicts, latency["conflicts"] = check.result()
            if conflicts is None:
                conflicts, use_cache = [], False    # try again next time instead of reusing this
                notes.append("the sources could not be checked for disagreements")
        else:
            text = write_answer(question, context, result.final, services)
            latency["generate"] = elapsed_ms(t)
    else:  # e.g. a filter that matches nothing: there is nothing to ground an answer in
        text = DONT_KNOW
        notes.append("no documents matched, so no answer was generated")

    answerable = not is_dont_know(text)
    citations = extract_citations(text, result.final) if answerable else []
    if answerable and not citations:
        log.warning("answer has no valid citations: %r", question)
        notes.append("the answer cites no source; treat it as unverified")

    latency["total"] = elapsed_ms(started)
    response = QueryResponse(answer=drop_invalid_markers(text, len(result.final)),
                             citations=citations, answerable=answerable, mode=mode,
                             latency_ms=latency, notes=notes, conflicts=conflicts,
                             trace=result if debug else None)
    if use_cache:
        try:
            cache.store(qdrant, s, key, question, vector, response)
        except Exception:   # the answer is ready; a cache problem must not lose it
            log.exception("could not store the answer in the cache")
    return response

"""Gemini and the judge, with every reply saved to disk: an interrupted run continues where it stopped, and a
re-run costs no API calls.

Each reply is stored with the time its successful call took. Waiting for free-tier limits is
not counted, so saved latencies describe the engine and not the quota.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Callable

from app.errors import UpstreamBusy
from app.llm import GeminiClient
from app.prompts import SYSTEM_PROMPT, build_prompt
from eval.judge import JudgeResult, ask_judge, build_judge_prompt

MAX_TRIES = 12
LONGEST_WAIT_S = 120


class QuotaUsedUp(Exception):
    """The daily free quota is gone. Finished work is saved; run again later."""


class CachedLLM:
    """Same interface as GeminiClient (embed, generate), plus judge()."""

    def __init__(self, gemini: GeminiClient, folder: Path,
                 sleep: Callable[[float], None] = time.sleep):
        self.gemini, self.folder, self.sleep = gemini, folder, sleep
        self.api_calls = 0
        folder.mkdir(parents=True, exist_ok=True)
        self.start_question()

    def start_question(self) -> None:
        self.ms: Counter = Counter()          # time per kind of call for the current question
        self.repeats: Counter = Counter()     # asking the same thing again must ask Gemini again

    def embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        s = self.gemini.s
        paths = [self._path("embed", s.embed_model, s.embed_dim, task_type, t) for t in texts]
        todo = [i for i, p in enumerate(paths) if not p.exists()]
        if todo:
            vectors, ms = self._patient(lambda: self.gemini.embed([texts[i] for i in todo], task_type))
            for i, v in zip(todo, vectors):
                self._save(paths[i], v, ms)
        return [self._load("embed", p) for p in paths]

    def generate(self, question: str, context: str) -> str:
        s = self.gemini.s
        key = (s.gen_model, s.max_output_tokens, SYSTEM_PROMPT, build_prompt(question, context))
        self.repeats[key] += 1
        return self._cached("generate", (*key, self.repeats[key]),
                            lambda: self.gemini.generate(question, context))

    def judge(self, question: str, context: str, answer: str) -> JudgeResult:
        prompt = build_judge_prompt(question, context, answer)
        return JudgeResult(**self._cached("judge", (self.gemini.s.judge_model, prompt),
                                          lambda: ask_judge(self.gemini.s, prompt)))

    def _cached(self, kind: str, key: tuple, call: Callable):
        path = self._path(kind, *key)
        if not path.exists():
            self._save(path, *self._patient(call))
        return self._load(kind, path)

    def _path(self, kind: str, *key) -> Path:
        digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:32]
        return self.folder / f"{kind}-{digest}.json"

    def _save(self, path: Path, value, ms: float) -> None:
        tmp = path.with_suffix(".tmp")        # never leave a half-written reply behind
        tmp.write_text(json.dumps({"ms": ms, "value": value}), encoding="utf-8")
        tmp.replace(path)

    def _load(self, kind: str, path: Path):
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.ms[kind] += saved["ms"]
        return saved["value"]

    def _patient(self, call: Callable) -> tuple:
        """(reply, milliseconds of the successful call)"""
        for attempt in range(1, MAX_TRIES + 1):
            started = time.perf_counter()
            self.api_calls += 1
            try:
                return call(), round((time.perf_counter() - started) * 1000, 1)
            except UpstreamBusy as e:
                if "PerDay" in str(e.__cause__) or e.retry_after > LONGEST_WAIT_S:
                    raise QuotaUsedUp("daily free quota used up; finished work is saved, "
                                      "run the same command again later") from e
                if attempt == MAX_TRIES:
                    raise
                print(f"  busy, waiting {e.retry_after:.0f} s", flush=True)
                self.sleep(e.retry_after + 1)
        raise AssertionError("unreachable")

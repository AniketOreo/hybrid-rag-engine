"""Phase 2: the Gemini embedding wrapper, with the Gemini SDK replaced by a stub."""
from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import errors

from app.errors import UpstreamBusy, UpstreamError
from app.llm import GeminiClient, normalize, server_retry_delay, with_retry


class StubModels:
    def __init__(self, fail_first=0, status=429):
        self.calls = []
        self.fail_first = fail_first
        self.status = status

    def embed_content(self, model, contents, config):
        self.calls.append((model, list(contents), config))
        if len(self.calls) <= self.fail_first:
            raise errors.APIError(self.status, {"error": {"message": "stub"}})
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0] + [0.0] * 766)
                                           for _ in contents])


def make_client(settings, models):
    return GeminiClient(settings, client=SimpleNamespace(models=models))


def test_normalize_gives_unit_length():
    assert np.isclose(np.linalg.norm(normalize([3.0, 4.0])), 1.0)
    assert normalize([0.0, 0.0]) == [0.0, 0.0]


def test_embed_batches_and_normalises(settings):
    models = StubModels()
    vectors = make_client(settings, models).embed([f"t{i}" for i in range(250)],
                                                   "RETRIEVAL_DOCUMENT")
    assert [len(c[1]) for c in models.calls] == [100, 100, 50]
    assert len(vectors) == 250
    assert np.isclose(np.linalg.norm(vectors[0]), 1.0)
    config = models.calls[0][2]
    assert config.task_type == "RETRIEVAL_DOCUMENT"
    assert config.output_dimensionality == 768


def test_embed_empty_list_makes_no_call(settings):
    models = StubModels()
    assert make_client(settings, models).embed([], "RETRIEVAL_QUERY") == []
    assert models.calls == []


def test_embed_retries_rate_limit(settings, monkeypatch):
    monkeypatch.setattr("app.llm.time.sleep", lambda s: None)
    models = StubModels(fail_first=2, status=429)
    assert len(make_client(settings, models).embed(["a"], "RETRIEVAL_QUERY")) == 1
    assert len(models.calls) == 3


def test_embed_gives_up_after_three_attempts(settings, monkeypatch):
    monkeypatch.setattr("app.llm.time.sleep", lambda s: None)
    models = StubModels(fail_first=5, status=503)
    with pytest.raises(UpstreamBusy):
        make_client(settings, models).embed(["a"], "RETRIEVAL_QUERY")
    assert len(models.calls) == 3


def test_client_errors_are_not_retried():
    calls = []

    def bad_request():
        calls.append(1)
        raise errors.APIError(400, {"error": {"message": "bad"}})

    with pytest.raises(errors.APIError):
        with_retry(bad_request, sleep=lambda s: None)
    assert len(calls) == 1


def quota_error(delay: str):
    return errors.APIError(429, {"error": {"message": f"Please retry in {delay}.", "details": [
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}]}})


def test_server_retry_delay_is_read_from_the_error():
    assert server_retry_delay(quota_error("12s")) == 12.0
    assert server_retry_delay(errors.APIError(503, {"error": {"message": "x"}})) is None


def test_retry_waits_as_long_as_gemini_asks():
    waits, calls = [], []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise quota_error("12s")
        return "ok"

    assert with_retry(flaky, sleep=waits.append) == "ok"
    assert 12.0 < waits[0] < 14.0


def test_retry_gives_up_when_asked_to_wait_too_long():
    waits = []

    def exhausted():
        raise quota_error("3600s")          # e.g. the daily quota is used up

    with pytest.raises(errors.APIError):
        with_retry(exhausted, sleep=waits.append)
    assert waits == []


def test_missing_api_key_gives_clear_error(settings):
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiClient(settings).embed(["a"], "RETRIEVAL_QUERY")


def _generating_client(settings, text, finish_reason):
    from types import SimpleNamespace as NS

    seen = {}

    def generate_content(**kwargs):
        seen.update(kwargs)
        return NS(text=text, candidates=[NS(finish_reason=finish_reason)])

    return GeminiClient(settings, client=NS(models=NS(generate_content=generate_content))), seen


def test_generate_sends_grounding_rules_sources_and_question(settings):
    from google.genai import types

    client, seen = _generating_client(settings, " Fact [1]. ", types.FinishReason.STOP)
    assert client.generate("Why?", "CONTEXT") == "Fact [1]."
    assert seen["model"] == settings.gen_model
    assert seen["contents"] == "SOURCES:\nCONTEXT\n\nQUESTION: Why?"
    assert seen["config"].temperature == 0 and "ONLY" in seen["config"].system_instruction


@pytest.mark.parametrize("text, reason", [("Half an ans", "MAX_TOKENS"), (None, "SAFETY")])
def test_generate_rejects_incomplete_answers(settings, text, reason):
    from google.genai import types

    from app.llm import GenerationError

    client, _ = _generating_client(settings, text, types.FinishReason[reason])
    with pytest.raises(GenerationError):
        client.generate("Why?", "CONTEXT")


@pytest.mark.parametrize("make_error, expected, retry_after", [
    (lambda: quota_error("3600s"), UpstreamBusy, 3600),
    (lambda: errors.ClientError(400, {"error": {"message": "API key sk-secret invalid"}}),
     UpstreamError, None),
])
def test_gemini_errors_become_safe_errors(settings, make_error, expected, retry_after):
    def generate_content(**kwargs):
        raise make_error()

    client = GeminiClient(settings, client=SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)))
    with pytest.raises(UpstreamError) as e:
        client.generate("Why?", "CONTEXT")
    assert type(e.value) is expected and e.value.retry_after == retry_after
    assert "secret" not in str(e.value)


def test_dropped_connection_counts_as_busy(settings, monkeypatch):
    """Uses the real SDK, whose network errors come from httpx2 and not httpx."""
    import socket
    import threading

    from google import genai
    from google.genai import types

    server = socket.create_server(("127.0.0.1", 0))
    connections = []

    def hang_up():
        while True:
            try:
                conn, _ = server.accept()
            except OSError:          # the test closed the server
                return
            connections.append(1)
            conn.recv(65536)
            conn.close()

    threading.Thread(target=hang_up, daemon=True).start()
    settings.gemini_attempts = 2
    monkeypatch.setattr("app.llm.time.sleep", lambda s: None)
    client = genai.Client(api_key="test", http_options=types.HttpOptions(
        base_url=f"http://127.0.0.1:{server.getsockname()[1]}", timeout=5000))
    try:
        with pytest.raises(UpstreamBusy):
            GeminiClient(settings, client=client).generate("Why?", "CONTEXT")
    finally:
        server.close()
    assert len(connections) >= 2     # it was retried


def test_conflict_check_sends_its_own_rules_and_reads_json(settings):
    from google.genai import types

    reply = ('[{"topic": "Attendance", "first": {"source": 1, "quote": "75%", "applies_to": "all", "value": "75%"},'
             ' "second": {"source": 2, "quote": "80%", "applies_to": "all", "value": "80%"},'
             ' "same_thing": true, "replaces": false}]')
    client, seen = _generating_client(settings, reply, types.FinishReason.STOP)
    (c,) = client.find_conflicts("How much?", "CONTEXT")
    assert (c.first.source, c.second.value) == (1, "80%")
    assert "NOT disagreements" in seen["config"].system_instruction
    assert seen["config"].response_mime_type == "application/json"


@pytest.mark.parametrize("text", [None, "", "[{\"topic\": \"Att"])
def test_conflict_check_rejects_an_unreadable_reply(settings, text):
    from google.genai import types

    from app.llm import GenerationError

    client, _ = _generating_client(settings, text, types.FinishReason.STOP)
    with pytest.raises(GenerationError):
        client.find_conflicts("How much?", "CONTEXT")

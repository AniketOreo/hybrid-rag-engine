"""The Groq judge, with the HTTP call replaced."""
import json

import httpx2
import pytest

from app.errors import GenerationError, NotConfigured, UpstreamBusy, UpstreamError
from eval.judge import ask_judge

GOOD = {"claims": [{"claim": "c", "evidence": None, "supported": False}]}


def reply(status=200, content="", headers=None):
    return httpx2.Response(status, headers=headers, json={
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}]})


@pytest.fixture
def groq(settings, monkeypatch):
    settings.groq_api_key = "test"
    sent = {}

    def respond_with(response):
        def post(url, **kwargs):
            sent.update(kwargs, url=url)
            if isinstance(response, Exception):
                raise response
            return response
        monkeypatch.setattr(httpx2, "post", post)
        return sent
    return respond_with


def test_verdict_is_parsed_and_the_schema_is_strict(groq, settings):
    sent = groq(reply(content=json.dumps(GOOD)))
    assert ask_judge(settings, "prompt") == GOOD
    assert sent["json"]["model"] == settings.judge_model
    assert sent["json"]["response_format"]["json_schema"]["strict"] is True


@pytest.mark.parametrize("response, error", [
    (reply(429, headers={"retry-after": "7"}), UpstreamBusy),
    (reply(503), UpstreamBusy),
    (httpx2.ConnectError("down"), UpstreamBusy),
    (reply(401), UpstreamError),
    (reply(content="not json"), GenerationError),
])
def test_failures(groq, settings, response, error):
    groq(response)
    with pytest.raises(error) as e:
        ask_judge(settings, "prompt")
    assert type(e.value) is error
    if getattr(response, "status_code", 0) == 429:
        assert e.value.retry_after == 7


def test_missing_key_is_explained(settings):
    with pytest.raises(NotConfigured, match="GROQ_API_KEY"):
        ask_judge(settings, "prompt")

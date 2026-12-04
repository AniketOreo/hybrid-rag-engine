import os
import socket

import pytest

from app.config import Settings
from app.services import Services
from app.store import make_client
from tests.fakes import FakeLLM


@pytest.fixture(autouse=True)
def offline(request, monkeypatch):
    """Default tests may only reach this machine, and ignore API keys set in the environment.
    A forgotten fake then fails loudly, and never spends quota."""
    if request.node.get_closest_marker("live") or request.node.get_closest_marker("slow"):
        return
    real_connect = socket.socket.connect

    def local_only(sock, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"offline test tried to reach {address}")
        return real_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)
    fields = {name.upper() for name in Settings.model_fields}
    for name in [n for n in os.environ if n.upper() in fields]:
        monkeypatch.delenv(name)


@pytest.fixture
def settings():
    # _env_file=None: never read the real .env (and its API key) in offline tests
    return Settings(_env_file=None, gemini_api_key="", qdrant_mode="memory")


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def qdrant(settings):
    client = make_client(settings)
    yield client
    client.close()


@pytest.fixture
def services(settings, qdrant, fake_llm):
    return Services(settings=settings, qdrant=qdrant, llm=fake_llm)

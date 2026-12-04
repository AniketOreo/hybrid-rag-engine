import pytest

from app.config import Settings
from app.services import Services
from app.store import make_client
from tests.fakes import FakeLLM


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

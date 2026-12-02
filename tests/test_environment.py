"""Phase 0: the environment has the right Python and every core library imports."""
import importlib
import sys

import pytest


def test_python_version():
    assert sys.version_info[:2] == (3, 12), "use Python 3.12 (py -3.12 -m venv .venv)"


@pytest.mark.parametrize("module", [
    "fastapi", "uvicorn", "pydantic", "pydantic_settings", "dotenv",
    "qdrant_client", "google.genai", "flashrank", "numpy", "httpx",
])
def test_core_libraries_import(module):
    importlib.import_module(module)

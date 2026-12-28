import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from sample_books import make_all  # noqa: E402


@pytest.fixture(autouse=True)
def separate_home(tmp_path, monkeypatch):
    """Never touch the real library, a real Ollama or a real Claude account."""
    monkeypatch.setenv("RULES_RAG_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")


@pytest.fixture(scope="session")
def pdfs(tmp_path_factory):
    return make_all(tmp_path_factory.mktemp("pdfs"))

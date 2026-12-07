import pytest


@pytest.fixture(autouse=True)
def offline_defaults(monkeypatch):
    """Tests never call a real LLM or download embedding models."""
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("EMBEDDINGS", "tfidf")

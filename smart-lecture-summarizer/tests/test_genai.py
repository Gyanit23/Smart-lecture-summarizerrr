import json

import pytest

from app import create_app
from app.services import genai, llm, rag
from app.services.llm import LLMError

TEXT = (
    "An operating system is the software that manages computer hardware and provides services. "
    "A process is a program that is currently being executed by the processor. "
    "The scheduler decides which process in the ready queue gets the processor next. "
    "Round robin gives each process a fixed time slice called a quantum. "
    "Round robin is fair because every process gets the processor regularly. "
    "Priority scheduling runs the process with the highest priority first. "
    "Aging increases the priority of waiting processes to prevent starvation. "
    "A context switch happens whenever the processor moves from one process to another."
)

QUESTIONS_JSON = json.dumps(
    [
        {"type": "mcq", "question": "What is a quantum?", "options": ["A) A file", "B) A time slice", "C) A disk", "D) A bug"], "answer": "B"},
        {"type": "short", "question": "What does aging prevent?", "answer": "Starvation"},
    ]
)


def fake_generate(system, user, max_tokens=900, temperature=0.2):
    if "exam questions" in system:
        return "```json\n" + QUESTIONS_JSON + "\n```"
    if "numbered excerpts" in system:
        return "Round robin gives each process a fixed time slice called a quantum [1]."
    return "A concise abstractive summary of the lecture."


@pytest.fixture()
def client(tmp_path):
    app = create_app(
        {
            "TESTING": True,
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path / 't.db'}",
            "UPLOAD_FOLDER": str(tmp_path / "up"),
        }
    )
    return app.test_client()


# ------------------------------------------------------------------ llm layer
def test_llm_providers_parse_responses(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    cases = {
        "ollama": {"message": {"content": " hi "}},
        "gemini": {"candidates": [{"content": {"parts": [{"text": "hi"}]}}]},
        "claude": {"content": [{"type": "text", "text": "hi"}]},
    }
    for provider, payload in cases.items():
        monkeypatch.setenv("LLM_PROVIDER", provider)
        monkeypatch.setattr(llm, "_post_json", lambda url, body, headers=None, p=payload: p)
        assert llm.is_enabled()
        assert llm.generate("sys", "user") == "hi"


def test_llm_errors(monkeypatch):
    assert not llm.is_enabled()
    with pytest.raises(LLMError):
        llm.generate("s", "u")
    monkeypatch.setenv("LLM_PROVIDER", "claude")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        llm.generate("s", "u")


# --------------------------------------------------------------- genai module
def test_llm_questions_parsed(monkeypatch):
    monkeypatch.setattr(llm, "generate", fake_generate)
    qs = genai.llm_questions(TEXT, 2)
    assert [q["qtype"] for q in qs] == ["mcq", "short"]
    assert "B) A time slice" in qs[0]["question"] and qs[0]["answer"] == "B) A time slice"


def test_llm_questions_bad_json(monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda *a, **k: "sorry, no json")
    with pytest.raises(LLMError):
        genai.llm_questions(TEXT, 2)


# ------------------------------------------------------------------------ RAG
def test_chunking_and_retrieval():
    chunks = rag.chunk_transcript(TEXT, max_words=25)
    assert len(chunks) > 1
    hits, backend = rag.retrieve("What is aging?", chunks, 2)
    assert backend == "tfidf" and "Aging" in chunks[hits[0][0]]


def test_support_score():
    ctx = "Round robin gives each process a fixed time slice called a quantum."
    assert rag.support_score("Round robin gives each process a time slice called a quantum.", ctx) == 1.0
    assert rag.support_score("Python was invented by Guido van Rossum in Amsterdam.", ctx) == 0.0


def test_answer_question_offline_and_not_found():
    res = rag.answer_question(TEXT, "What is round robin?")
    assert res["method"] == "extractive" and "quantum" in res["answer"] and res["sources"]
    nf = rag.answer_question(TEXT, "Who painted the Mona Lisa?")
    assert nf["method"] == "none" and nf["answer"] == rag.NOT_FOUND


# ----------------------------------------------------------------------- API
def test_chat_endpoint_offline(client):
    lid = client.post("/api/lectures", json={"text": TEXT}).get_json()["id"]
    r = client.post(f"/api/lectures/{lid}/chat", json={"question": "What is priority scheduling?"})
    body = r.get_json()
    assert r.status_code == 201 and body["sources"] and body["method"] == "extractive"
    assert len(client.get(f"/api/lectures/{lid}/chat").get_json()) == 1
    assert client.post(f"/api/lectures/{lid}/chat", json={"question": "x"}).status_code == 400
    client.delete(f"/api/lectures/{lid}/chat")
    assert client.get(f"/api/lectures/{lid}/chat").get_json() == []


def test_llm_mode_requires_provider(client):
    assert client.post("/api/lectures", json={"text": TEXT, "mode": "llm"}).status_code == 400
    assert client.post("/api/lectures", json={"text": TEXT, "mode": "weird"}).status_code == 400


def test_llm_mode_end_to_end(client, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setattr(llm, "generate", fake_generate)
    r = client.post("/api/lectures", json={"text": TEXT, "mode": "llm", "num_questions": 2})
    body = r.get_json()
    assert r.status_code == 201 and body["method"] == "llm" and body["warnings"] == []
    assert body["summary"] == "A concise abstractive summary of the lecture."
    assert {q["qtype"] for q in body["questions"]} == {"mcq", "short"}

    chat = client.post(f"/api/lectures/{body['id']}/chat", json={"question": "What is round robin?"}).get_json()
    assert chat["method"] == "llm" and chat["grounded"] is True

    regen = client.post(f"/api/lectures/{body['id']}/regenerate", json={"mode": "extractive"}).get_json()
    assert regen["method"] == "extractive"
    assert client.get("/api/llm/status").get_json()["enabled"] is True


def test_llm_failure_falls_back(client, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    def boom(*a, **k):
        raise LLMError("server down")

    monkeypatch.setattr(llm, "generate", boom)
    body = client.post("/api/lectures", json={"text": TEXT, "mode": "llm"}).get_json()
    assert body["method"] == "extractive" and len(body["warnings"]) == 2 and body["summary"]

from types import SimpleNamespace

from fastapi.testclient import TestClient

from app import pipeline, rag
from app.main import app


def test_pipeline(monkeypatch):
    docs = [SimpleNamespace(page_content="Director approval is required.")]
    monkeypatch.setattr(pipeline, "retrieve_documents", lambda store, question: docs)
    monkeypatch.setattr(pipeline, "generate_answer", lambda question, passages: passages[0].page_content)
    assert pipeline.ask_question(object(), "Who approves?") == "Director approval is required."


def test_no_documents():
    assert "No relevant" in rag.generate_answer("Question?", [])


def test_api():
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}

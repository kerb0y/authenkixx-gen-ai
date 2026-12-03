"""Generative-AI path tests against a LOCAL fake OpenAI-compatible server.

No real API key is used anywhere here, and api.openai.com is never
contacted. GENAI_API_KEY is set to the literal dummy string
"test-key-dummy" (not a real credential) only so the code path that
requires a key is exercised; GENAI_BASE_URL is pointed at a tiny
http.server running on 127.0.0.1 inside the test process.

Covered:
  1. call_generative() against the fake server: Authorization Bearer
     header is sent, payload carries the configured model and the
     prompt as a user message, and the returned content is used.
  2. POST /chat with the fake server up: generative_ai == "used"
     and the answer is the fake model's content, not the RAG doc.
  3. Fake server returning HTTP 500: /chat falls back to the RAG
     answer with generative_ai == "failed_fell_back_to_rag".
  4. Connection refused / timeout: GenerativeServiceError, and /chat
     falls back to RAG the same way.
  5. Malformed fake response (no choices): GenerativeServiceError.
  6. No key at all: NotConfiguredError, generative_configured()
     is False, and /chat answers from RAG with
     generative_ai == "disabled_no_api_key".

Run: python -m pytest tests/test_generative_mock.py -v
"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from fastapi.testclient import TestClient

from app import generative
from app.main import app

FAKE_KEY = "test-key-dummy"  # dummy string only, not a real credential
FAKE_MODEL = "test-model-dummy"
IN_SCOPE_QUESTION = "Berapa stok Nike Air Force 1?"


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    """Records the request, then answers per class-level config."""

    captured = None  # dict with headers/body/path of the last request
    status = 200
    payload = {"choices": [{"message": {"content": "JAWABAN GENERATIF PALSU (mock, data dummy)."}}]}
    delay_seconds = 0.0

    def log_message(self, *args):  # keep test output quiet
        pass

    def do_POST(self):
        import time

        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        type(self).captured = {
            "path": self.path,
            "headers": dict(self.headers),
            "body": json.loads(body.decode("utf-8")) if body else None,
        }
        data = json.dumps(type(self).payload).encode("utf-8")
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def fake_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def _reset_fake():
    FakeOpenAIHandler.captured = None
    FakeOpenAIHandler.status = 200
    FakeOpenAIHandler.payload = {
        "choices": [{"message": {"content": "JAWABAN GENERATIF PALSU (mock, data dummy)."}}]
    }
    FakeOpenAIHandler.delay_seconds = 0.0
    yield


def _fake_url(fake_server):
    return f"http://127.0.0.1:{fake_server.server_address[1]}/v1/chat/completions"


def _set_fake_env(monkeypatch, fake_server):
    monkeypatch.setenv("GENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("GENAI_MODEL", FAKE_MODEL)
    monkeypatch.setenv("GENAI_BASE_URL", _fake_url(fake_server))


def test_call_generative_sends_bearer_and_payload(fake_server, monkeypatch):
    _set_fake_env(monkeypatch, fake_server)
    answer = generative.call_generative("tes prompt dummy")
    assert answer == "JAWABAN GENERATIF PALSU (mock, data dummy)."
    captured = FakeOpenAIHandler.captured
    assert captured is not None
    assert captured["headers"]["Authorization"] == f"Bearer {FAKE_KEY}"
    assert captured["headers"]["Content-Type"] == "application/json"
    assert captured["body"]["model"] == FAKE_MODEL
    assert captured["body"]["messages"] == [
        {"role": "user", "content": "tes prompt dummy"}
    ]


def test_chat_uses_generative_answer_when_server_ok(fake_server, monkeypatch):
    _set_fake_env(monkeypatch, fake_server)
    client = TestClient(app)
    r = client.post("/chat", json={"message": IN_SCOPE_QUESTION})
    assert r.status_code == 200
    body = r.json()
    assert body["generative_ai"] == "used"
    assert body["answer"] == "JAWABAN GENERATIF PALSU (mock, data dummy)."
    assert body["route"] == "rag"


def test_chat_falls_back_to_rag_on_server_500(fake_server, monkeypatch):
    _set_fake_env(monkeypatch, fake_server)
    FakeOpenAIHandler.status = 500
    FakeOpenAIHandler.payload = {"error": {"message": "fake server error"}}
    client = TestClient(app)
    r = client.post("/chat", json={"message": IN_SCOPE_QUESTION})
    assert r.status_code == 200
    body = r.json()
    assert body["generative_ai"] == "failed_fell_back_to_rag"
    assert body["route"] == "rag"
    # The fallback answer is the RAG document, not the (failed) mock.
    assert "Nike Air Force 1" in body["answer"]
    assert body["answer"] == body["retrieved_docs"][0]


def test_chat_falls_back_to_rag_on_connection_refused(monkeypatch):
    # Point at a port where nothing listens: urllib raises URLError.
    monkeypatch.setenv("GENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("GENAI_MODEL", FAKE_MODEL)
    monkeypatch.setenv("GENAI_BASE_URL", "http://127.0.0.1:1/v1/chat/completions")
    client = TestClient(app)
    r = client.post("/chat", json={"message": IN_SCOPE_QUESTION})
    assert r.status_code == 200
    body = r.json()
    assert body["generative_ai"] == "failed_fell_back_to_rag"
    assert "Nike Air Force 1" in body["answer"]


def test_call_generative_raises_on_timeout(monkeypatch):
    # call_generative uses a 20s timeout; simulate the timeout directly
    # instead of waiting for a real one.
    import urllib.request

    monkeypatch.setenv("GENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("GENAI_BASE_URL", "http://127.0.0.1:9/v1/chat/completions")

    def _raise_timeout(*args, **kwargs):
        raise TimeoutError("fake timeout")

    monkeypatch.setattr(urllib.request, "urlopen", _raise_timeout)
    with pytest.raises(generative.GenerativeServiceError):
        generative.call_generative("tes prompt dummy")


def test_call_generative_raises_on_malformed_response(fake_server, monkeypatch):
    _set_fake_env(monkeypatch, fake_server)
    FakeOpenAIHandler.payload = {"no_choices_here": True}
    with pytest.raises(generative.GenerativeServiceError):
        generative.call_generative("tes prompt dummy")


def test_no_key_raises_not_configured(monkeypatch):
    monkeypatch.delenv("GENAI_API_KEY", raising=False)
    assert generative.generative_configured() is False
    with pytest.raises(generative.NotConfiguredError):
        generative.call_generative("tes prompt dummy")


def test_chat_without_key_answers_from_rag_honestly(monkeypatch):
    monkeypatch.delenv("GENAI_API_KEY", raising=False)
    client = TestClient(app)
    r = client.post("/chat", json={"message": IN_SCOPE_QUESTION})
    assert r.status_code == 200
    body = r.json()
    assert body["generative_ai"] == "disabled_no_api_key"
    assert body["route"] == "rag"
    # The answer must be the RAG document, labelled dummy, and must
    # not pretend to come from a generative model.
    assert body["answer"] == body["retrieved_docs"][0]
    assert "Nike Air Force 1" in body["answer"]

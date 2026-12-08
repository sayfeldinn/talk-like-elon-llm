"""Contract tests for the HTTP API.

The model is stubbed out: these tests check the *contract* (validation rules,
status codes, response shape), not answer quality. That makes them fast enough to
run in CI and in a Codespace before the GGUF is published.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient

from app import main

if TYPE_CHECKING:
    from collections.abc import Iterator


CANNED_ANSWER = "Well, I think we need to become a multiplanetary species."


@pytest.fixture
def calls() -> list[main.ChatRequest]:
    return []


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, calls: list[main.ChatRequest]) -> Iterator[TestClient]:
    # Replace the network download + llama.cpp load with a no-op.
    monkeypatch.setattr(main.engine, "load", lambda: None)
    monkeypatch.setattr(main.engine, "_llm", object())

    def fake_answer(request: main.ChatRequest) -> tuple[str, int]:
        calls.append(request)
        return CANNED_ANSWER, 12

    monkeypatch.setattr(main.engine, "answer", fake_answer)
    with TestClient(main.app) as test_client:
        yield test_client


# --------------------------------------------------------------------------- #
# GET /health
# --------------------------------------------------------------------------- #
def test_health_matches_the_required_shape(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": main.config.HF_REPO_ID,
        "base_model": "unsloth/Llama-3.2-3B-Instruct",
        "quantization": "Q4_K_M",
    }


def test_docs_are_served(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/chat" in schema["paths"]
    assert "/health" in schema["paths"]


# --------------------------------------------------------------------------- #
# POST /chat, happy path
# --------------------------------------------------------------------------- #
def test_chat_returns_answer_and_latency(client: TestClient) -> None:
    response = client.post("/chat", json={"question": "What do you think about Mars?"})

    assert response.status_code == 200
    body = response.json()
    assert body == {"answer": CANNED_ANSWER, "latency_ms": 12}
    assert isinstance(body["latency_ms"], int)


def test_defaults_are_applied(client: TestClient, calls: list[main.ChatRequest]) -> None:
    client.post("/chat", json={"question": "Mars?"})

    assert len(calls) == 1
    assert calls[0].max_new_tokens == 256
    assert calls[0].temperature == 0.7
    assert calls[0].seed is None


def test_optional_fields_are_forwarded(client: TestClient, calls: list[main.ChatRequest]) -> None:
    body = {
        "question": "Mars?",
        "max_new_tokens": 128,
        "temperature": 0.0,
        "seed": 42,
    }
    assert client.post("/chat", json=body).status_code == 200

    request = calls[0]
    assert request.max_new_tokens == 128
    assert request.temperature == 0.0
    assert request.seed == 42


def test_question_is_stripped(client: TestClient, calls: list[main.ChatRequest]) -> None:
    client.post("/chat", json={"question": "   Mars?   "})
    assert calls[0].question == "Mars?"


# --------------------------------------------------------------------------- #
# POST /chat, 422 cases
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({}, id="question missing"),
        pytest.param({"question": ""}, id="question empty"),
        pytest.param({"question": "   \n\t "}, id="question only whitespace"),
        pytest.param({"question": "x" * 2001}, id="question too long"),
        pytest.param({"question": "Mars?", "max_new_tokens": 0}, id="max_new_tokens below 1"),
        pytest.param({"question": "Mars?", "max_new_tokens": 513}, id="max_new_tokens above 512"),
        pytest.param({"question": "Mars?", "max_new_tokens": 12.5}, id="max_new_tokens not an integer"),
        pytest.param({"question": "Mars?", "temperature": -0.1}, id="temperature below 0"),
        pytest.param({"question": "Mars?", "temperature": 1.6}, id="temperature above 1.5"),
        pytest.param({"question": "Mars?", "seed": "abc"}, id="seed not an integer"),
        pytest.param({"question": 42}, id="question not a string"),
    ],
)
def test_invalid_requests_return_422(client: TestClient, payload: dict) -> None:
    assert client.post("/chat", json=payload).status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"question": "x" * 2000}, id="question at the 2000 limit"),
        pytest.param({"question": "Mars?", "max_new_tokens": 1}, id="max_new_tokens at 1"),
        pytest.param({"question": "Mars?", "max_new_tokens": 512}, id="max_new_tokens at 512"),
        pytest.param({"question": "Mars?", "temperature": 0}, id="temperature at 0"),
        pytest.param({"question": "Mars?", "temperature": 1.5}, id="temperature at 1.5"),
    ],
)
def test_boundary_requests_are_accepted(client: TestClient, payload: dict) -> None:
    assert client.post("/chat", json=payload).status_code == 200


# --------------------------------------------------------------------------- #
# Failure handling
# --------------------------------------------------------------------------- #
def test_generation_failure_returns_500(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_: main.ChatRequest) -> tuple[str, int]:
        raise RuntimeError("llama.cpp died")

    monkeypatch.setattr(main.engine, "answer", boom)
    assert client.post("/chat", json={"question": "Mars?"}).status_code == 500

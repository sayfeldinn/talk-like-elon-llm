"""Contract tests for the HTTP API defined in ``docs/contract.md``.

The model is stubbed out: these tests check the *contract* (validation rules,
status codes, response shape, CORS), not answer quality. They never download or
load a model and never touch the network.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import main

FAKE_ANSWER = "fake answer"
FAKE_LATENCY_MS = 123

HEALTH_KEYS = {"status", "model", "base_model", "quantization"}
CHAT_KEYS = {"answer", "latency_ms"}


# --------------------------------------------------------------------------- #
# GET /health
# --------------------------------------------------------------------------- #
def test_health_has_exactly_the_contract_keys(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert set(response.json()) == HEALTH_KEYS


def test_health_values_match_the_contract(client: TestClient) -> None:
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["base_model"] == "unsloth/Llama-3.2-3B-Instruct"
    assert body["quantization"] == "Q4_K_M"
    assert body["model"] == main.config.HF_REPO_ID
    assert body["model"].count("/") == 1


def test_health_reports_loading_when_model_is_not_loaded(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main.engine, "_llm", None)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "loading"


# --------------------------------------------------------------------------- #
# POST /chat, success
# --------------------------------------------------------------------------- #
def test_chat_returns_answer_and_latency(
    client: TestClient, calls: list[main.ChatRequest]
) -> None:
    response = client.post(
        "/chat",
        json={
            "question": "What do you think about Mars?",
            "max_new_tokens": 128,
            "temperature": 0.0,
            "seed": 42,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == CHAT_KEYS
    assert isinstance(body["answer"], str)
    assert body["answer"] == FAKE_ANSWER
    assert isinstance(body["latency_ms"], int)
    assert not isinstance(body["latency_ms"], bool)
    assert body["latency_ms"] == FAKE_LATENCY_MS

    assert len(calls) == 1
    assert calls[0].max_new_tokens == 128
    assert calls[0].temperature == 0.0
    assert calls[0].seed == 42


def test_chat_applies_defaults(
    client: TestClient, calls: list[main.ChatRequest]
) -> None:
    assert client.post("/chat", json={"question": "hi"}).status_code == 200

    assert len(calls) == 1
    assert calls[0].max_new_tokens == 256
    assert calls[0].temperature == 0.7
    assert calls[0].seed is None


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"question": "q", "max_new_tokens": 1}, id="max_new_tokens=1"),
        pytest.param({"question": "q", "max_new_tokens": 512}, id="max_new_tokens=512"),
        pytest.param({"question": "q", "temperature": 0.0}, id="temperature=0.0"),
        pytest.param({"question": "q", "temperature": 1.5}, id="temperature=1.5"),
        pytest.param({"question": "a" * 2000}, id="question=2000-chars"),
    ],
)
def test_chat_accepts_boundary_values(
    client: TestClient, calls: list[main.ChatRequest], payload: dict
) -> None:
    assert client.post("/chat", json=payload).status_code == 200
    assert len(calls) == 1


def test_chat_strips_the_question(
    client: TestClient, calls: list[main.ChatRequest]
) -> None:
    assert client.post("/chat", json={"question": "  hello  "}).status_code == 200

    assert calls[0].question == "hello"


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"question": "hi"}, id="seed-omitted"),
        pytest.param({"question": "hi", "seed": None}, id="seed-null"),
    ],
)
def test_chat_accepts_missing_or_null_seed(
    client: TestClient, calls: list[main.ChatRequest], payload: dict
) -> None:
    assert client.post("/chat", json=payload).status_code == 200
    assert len(calls) == 1
    assert calls[0].seed is None


# --------------------------------------------------------------------------- #
# POST /chat, validation -> 422 and the engine is never called
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({}, id="question-missing"),
        pytest.param({"question": ""}, id="question-empty"),
        pytest.param({"question": "   "}, id="question-whitespace-only"),
        pytest.param({"question": "a" * 2001}, id="question-too-long"),
        pytest.param({"question": "q", "max_new_tokens": 0}, id="max_new_tokens=0"),
        pytest.param({"question": "q", "max_new_tokens": 513}, id="max_new_tokens=513"),
        pytest.param({"question": "q", "max_new_tokens": -1}, id="max_new_tokens=-1"),
        pytest.param({"question": "q", "max_new_tokens": "abc"}, id="max_new_tokens-string"),
        pytest.param({"question": "q", "temperature": -0.1}, id="temperature=-0.1"),
        pytest.param({"question": "q", "temperature": 1.6}, id="temperature=1.6"),
        pytest.param({"question": "q", "temperature": "hot"}, id="temperature-string"),
        pytest.param({"question": "q", "seed": "abc"}, id="seed-string"),
    ],
)
def test_chat_rejects_invalid_input_with_422(
    client: TestClient, calls: list[main.ChatRequest], payload: dict
) -> None:
    response = client.post("/chat", json=payload)

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)
    assert calls == []


def test_chat_rejects_malformed_json_with_422(
    client: TestClient, calls: list[main.ChatRequest]
) -> None:
    response = client.post(
        "/chat",
        content="{not json",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)
    assert calls == []


# --------------------------------------------------------------------------- #
# POST /chat, failure path
# --------------------------------------------------------------------------- #
def test_chat_generation_failure_returns_clean_500(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_: main.ChatRequest) -> tuple[str, int]:
        raise RuntimeError("boom")

    monkeypatch.setattr(main.engine, "answer", boom)

    response = client.post("/chat", json={"question": "hi"})

    assert response.status_code == 500
    assert response.json()["detail"] == "The model failed to generate an answer."
    assert "boom" not in response.text


# --------------------------------------------------------------------------- #
# Other contract points
# --------------------------------------------------------------------------- #
def test_docs_and_openapi_are_served(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200

    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    paths = openapi.json()["paths"]
    assert "/health" in paths
    assert "/chat" in paths


def test_chat_endpoint_is_post_only(client: TestClient) -> None:
    assert client.get("/chat").status_code == 405


def test_cors_preflight_allows_the_ui_origin(client: TestClient) -> None:
    origin = "https://example.app.github.dev"
    response = client.options(
        "/chat",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200
    allowed = response.headers.get("access-control-allow-origin")
    assert allowed in ("*", origin)


def test_chat_keeps_no_conversation_history(
    client: TestClient, calls: list[main.ChatRequest]
) -> None:
    assert client.post("/chat", json={"question": "first"}).status_code == 200
    assert client.post("/chat", json={"question": "second"}).status_code == 200

    assert len(calls) == 2
    assert calls[0].question == "first"
    assert calls[1].question == "second"
    for request in calls:
        assert set(request.model_dump()) == {
            "question",
            "max_new_tokens",
            "temperature",
            "seed",
        }


# --------------------------------------------------------------------------- #
# Engine._options (pure, no model needed)
# --------------------------------------------------------------------------- #
def test_engine_options_forward_seed_and_limits() -> None:
    request = main.ChatRequest(
        question="q", max_new_tokens=10, temperature=0.0, seed=42
    )

    options = main.Engine()._options(request)

    assert options["seed"] == 42
    assert options["max_tokens"] == 10
    assert options["temperature"] == 0.0
    assert "<|eot_id|>" in options["stop"]


def test_engine_options_omit_seed_when_none() -> None:
    request = main.ChatRequest(question="q", seed=None)

    options = main.Engine()._options(request)

    assert "seed" not in options

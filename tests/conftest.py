"""Shared fixtures for the HTTP API contract tests.

The real engine downloads a GGUF from Hugging Face and loads it with llama.cpp.
Every test swaps that out for an in-memory stub, so the suite is fast, runs
offline, and does not need ``llama-cpp-python`` installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient

from app import main

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[main.ChatRequest]:
    """Record every ChatRequest forwarded to the engine and answer it with a stub."""
    received: list[main.ChatRequest] = []

    def fake_answer(request: main.ChatRequest) -> tuple[str, int]:
        received.append(request)
        return "fake answer", 123

    monkeypatch.setattr(main.engine, "answer", fake_answer)
    return received


@pytest.fixture
def stub_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the startup download/load with a no-op and mark the model as loaded."""
    monkeypatch.setattr(main.engine, "load", lambda: None)
    monkeypatch.setattr(main.engine, "_llm", object())


@pytest.fixture
def client(
    stub_engine: None,
    calls: list[main.ChatRequest],
) -> Iterator[TestClient]:
    """A TestClient whose lifespan runs against the stubbed engine.

    It depends on ``stub_engine`` and ``calls`` so those patches are applied
    *before* the context manager enters and triggers the lifespan.
    """
    with TestClient(main.app) as test_client:
        yield test_client

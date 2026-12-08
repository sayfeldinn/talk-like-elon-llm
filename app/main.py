"""Talk Like Elon: FastAPI service for a Q4_K_M Llama 3.2 3B fine-tune.

The GGUF is downloaded from Hugging Face and loaded **once** at startup, then
every request is answered on its own on CPU with llama-cpp-python.

Run from the repository root:

    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from app import config

if TYPE_CHECKING:
    from llama_cpp import Llama

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
LOG = logging.getLogger("talk_like_elon")


# --------------------------------------------------------------------------- #
# Request and response models
# --------------------------------------------------------------------------- #
class ChatRequest(BaseModel):
    """Body of POST /chat, validated with the rules from the assignment."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The interviewer's question. Must not be empty.",
        examples=["What do you think about Mars?"],
    )
    max_new_tokens: int = Field(
        256, ge=1, le=512, description="How many tokens to generate (1-512)."
    )
    temperature: float = Field(
        0.7, ge=0.0, le=1.5, description="0 is greedy decoding, higher is more random."
    )
    seed: int | None = Field(
        None, description="Random seed. Fix it with temperature 0 for a reproducible answer."
    )

    @field_validator("question")
    @classmethod
    def question_is_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        return value


class ChatResponse(BaseModel):
    answer: str
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    model: str
    base_model: str
    quantization: str


class ServiceInfo(BaseModel):
    service: str
    docs: str
    health: str
    chat: str


# --------------------------------------------------------------------------- #
# Model engine: loaded once, shared by every request
# --------------------------------------------------------------------------- #
LLAMA3_PROMPT = (
    "<|begin_of_text|>"
    "<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
    "<|start_header_id|>user<|end_header_id|>\n\n{question}<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)

STOP_SEQUENCES = ["<|eot_id|>", "<|eot|>", "<|end_of_text|>"]


class Engine:
    """Owns the llama.cpp model and serialises access to it.

    A single ``llama_cpp.Llama`` instance reuses one context and is not safe to
    call from several threads at once, so generation is guarded by a lock and the
    blocking work is pushed to a worker thread by the endpoint.
    """

    def __init__(self) -> None:
        self._llm: Llama | None = None
        self._has_chat_template = False
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._llm is not None

    def load(self) -> None:
        """Download (if needed) and load the GGUF. Called once from the lifespan."""
        # Imported here so the module (and the contract tests) can be imported
        # without the compiled llama.cpp binding being present.
        try:
            from llama_cpp import Llama as LlamaCpp
        except ImportError as exc:  # pragma: no cover - environment problem
            raise RuntimeError(
                "llama-cpp-python is not installed. Run: "
                "pip install -r requirements.txt"
            ) from exc

        path = config.MODEL_PATH or hf_hub_download(
            repo_id=config.HF_REPO_ID,
            filename=config.GGUF_FILENAME,
            token=os.getenv("HF_TOKEN") or None,
        )
        LOG.info("Loading model %s from %s", config.GGUF_FILENAME, path)
        started = time.perf_counter()
        self._llm = LlamaCpp(
            model_path=path,
            n_ctx=config.N_CTX,
            n_threads=config.N_THREADS,
            n_batch=config.N_BATCH,
            verbose=False,
        )
        metadata = self._llm.metadata or {}
        self._has_chat_template = bool(metadata.get("tokenizer.chat_template"))
        LOG.info(
            "Model ready in %.1fs (chat template: %s, %d threads)",
            time.perf_counter() - started,
            "yes" if self._has_chat_template else "no, using Llama 3 prompt",
            config.N_THREADS,
        )

    def _options(self, request: ChatRequest) -> dict:
        options: dict = {
            "max_tokens": request.max_new_tokens,
            "temperature": request.temperature,
            "top_p": 0.95,
            "repeat_penalty": 1.1,
            "stop": STOP_SEQUENCES,
        }
        # Only forward the seed when it is given: llama.cpp picks a random one otherwise.
        if request.seed is not None:
            options["seed"] = request.seed
        return options

    def answer(self, request: ChatRequest) -> tuple[str, int]:
        """Return (answer, latency_ms). Latency covers generation only."""
        if self._llm is None:
            raise RuntimeError("model is not loaded")

        with self._lock:
            started = time.perf_counter()
            if self._has_chat_template:
                result = self._llm.create_chat_completion(
                    messages=[
                        {"role": "system", "content": config.SYSTEM_PROMPT},
                        {"role": "user", "content": request.question},
                    ],
                    **self._options(request),
                )
                text = result["choices"][0]["message"]["content"]
            else:
                # Fallback for a GGUF without an embedded chat template.
                prompt = LLAMA3_PROMPT.format(
                    system=config.SYSTEM_PROMPT, question=request.question
                )
                result = self._llm(prompt, **self._options(request))
                text = result["choices"][0]["text"]
            latency_ms = int((time.perf_counter() - started) * 1000)

        return text.strip(), latency_ms


engine = Engine()


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(_: FastAPI):
    # Fail loudly at startup rather than on the first user request.
    engine.load()
    yield


app = FastAPI(
    title="Talk Like Elon",
    description=(
        "A Q4_K_M Llama 3.2 3B fine-tune that answers in the style of Elon Musk. "
        "AI Platforms, Fall 2026 — FCDS Alexandria University."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# The UI is served from the browser on a different origin (Codespaces port), so
# it has to be allowed to call this API directly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/", response_model=ServiceInfo, include_in_schema=False)
def root() -> ServiceInfo:
    return ServiceInfo(
        service="talk-like-elon",
        docs="/docs",
        health="/health",
        chat="/chat",
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness and model metadata. Shape is fixed by the assignment."""
    return HealthResponse(
        status="ok" if engine.loaded else "loading",
        model=config.HF_REPO_ID,
        base_model=config.BASE_MODEL,
        quantization=config.QUANTIZATION,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Answer one question. No conversation history is kept."""
    try:
        answer, latency_ms = await run_in_threadpool(engine.answer, request)
    except Exception as exc:  # noqa: BLE001 - report a clean 500 to the client
        LOG.exception("Generation failed")
        raise HTTPException(status_code=500, detail="The model failed to generate an answer.") from exc

    LOG.info(
        "answered %d-char question with %d tokens in %d ms",
        len(request.question),
        request.max_new_tokens,
        latency_ms,
    )
    return ChatResponse(answer=answer, latency_ms=latency_ms)

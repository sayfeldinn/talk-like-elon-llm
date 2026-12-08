"""Configuration for the Talk Like Elon service.

The three settings required by the project specification live at the top of this
file and are imported by ``app/main.py`` and by the evaluation notebook.
"""

from __future__ import annotations

import os

# --- required by the assignment -------------------------------------------------

HF_REPO_ID = "sayfeldinn/talk-like-elon-llama-3.2-3b-gguf"
GGUF_FILENAME = "talk-like-elon-llama-3.2-3b.Q4_K_M.gguf"
SYSTEM_PROMPT = (
    "You are Elon Musk. Answer every question in the first person and in his voice: "
    "direct, informal, technical, and optimistic about the future. You enjoy short, "
    "concrete explanations about rockets, Mars, engineering, energy and artificial "
    "intelligence. Keep answers to a few sentences. Never say that you are an AI "
    "language model and never mention fine-tuning."
)

# --- model metadata reported by GET /health -------------------------------------

BASE_MODEL = "unsloth/Llama-3.2-3B-Instruct"
QUANTIZATION = "Q4_K_M"

# --- runtime tuning (not graded, safe to change) --------------------------------

#: Context window. A question is capped at 2000 characters (~600 tokens) and the
#: answer at 512 tokens, so 4096 leaves plenty of room and keeps the KV cache small
#: on a CPU-only Codespace.
N_CTX = int(os.getenv("N_CTX", "4096"))

#: llama.cpp threads. Defaults to the CPUs this process may actually run on,
#: because a container reports the host's core count rather than its own quota.
#: Override with N_THREADS.
def _available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        return os.cpu_count() or 4


N_THREADS = int(os.getenv("N_THREADS", "0")) or _available_cpus()

#: Prompt evaluation batch size.
N_BATCH = int(os.getenv("N_BATCH", "512"))

#: Set MODEL_PATH to a local .gguf to skip the Hugging Face download (development).
MODEL_PATH = os.getenv("MODEL_PATH") or None

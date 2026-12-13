#!/usr/bin/env python3
"""Publish the exported GGUF and a model card to Hugging Face.

The notebook uploads its own artifacts when it runs with a token (Colab, or a
local run with `HF_TOKEN` set). A headless Kaggle run has no token, so this
script publishes what that run produced: the GGUF downloaded from
`kaggle kernels output` and the numbers from `eval/results.json`.

It is deliberately the same content the notebook's card cell writes, so the two
cannot disagree about the model, the filename or the metrics.

Usage:
    python tools/publish_model.py --gguf artifacts/gguf/talk-like-elon-llama-3.2-3b.Q4_K_M.gguf
    python tools/publish_model.py --gguf ... --results eval/results.json
    python tools/publish_model.py --gguf ... --dry-run     # print the card only

Authentication: a write token in `HF_TOKEN`, or the one `huggingface-cli login`
cached.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HF_REPO_ID = "sayfeldinn/talk-like-elon-llama-3.2-3b-gguf"
GGUF_FILENAME = "talk-like-elon-llama-3.2-3b.Q4_K_M.gguf"
BASE_MODEL = "unsloth/Llama-3.2-3B-Instruct"


def metric_block(results: dict | None) -> str:
    if not results:
        return "_Run the notebook to fill this table: it reads `eval/results.json`._"

    rows = [
        ("Model", "ROUGE-L", "Semantic similarity", "Perplexity", "Size"),
        ("---", "---", "---", "---", "---"),
    ]
    for key, label in (
        ("base", "base (Llama 3.2 3B Instruct)"),
        ("finetuned", "fine-tuned (4-bit base + LoRA)"),
        ("quantized", "fine-tuned, Q4_K_M"),
    ):
        entry = results.get(key)
        if not entry:
            continue
        size = entry.get("size_mb")
        if size is None and key == "finetuned":
            size = results.get("artifacts", {}).get("merged_16bit_mb")
        rows.append(
            (
                label,
                f"{entry.get('rouge_l', '-')}",
                f"{entry.get('semantic_similarity', '-')}",
                f"{entry.get('perplexity', '-')}",
                f"{size} MB" if size else "-",
            )
        )
    table = "\n".join("| " + " | ".join(row) + " |" for row in rows)

    training = results.get("training", {})
    rows_of_training = [
        ("Dataset", training.get("dataset")),
        ("Training pairs", training.get("n_train")),
        ("Validation pairs", training.get("n_val")),
        ("Test pairs", training.get("n_test")),
    ]
    if "lora_r" in training and "lora_alpha" in training:
        rows_of_training.append(("LoRA r / alpha", f"{training['lora_r']} / {training['lora_alpha']}"))
    rows_of_training += [
        ("Learning rate", training.get("learning_rate")),
        ("Steps", training.get("max_steps")),
        ("GPU", training.get("gpu")),
        (
            "Training time",
            f"{training['train_minutes']:.1f} min" if "train_minutes" in training else None,
        ),
        ("Final loss", training.get("train_loss")),
    ]
    details = "\n".join(
        f"- {name}: **{value}**" for name, value in rows_of_training if value is not None
    )
    return f"{table}\n\n{details}"


def model_card(size_mb: float, results: dict | None) -> str:
    return f"""---
license: llama3.2
base_model: {BASE_MODEL}
tags:
  - gguf
  - llama.cpp
  - unsloth
  - lora
language:
  - en
---

# Talk Like Elon — Llama 3.2 3B, Q4_K_M

A LoRA fine-tune of [{BASE_MODEL}](https://huggingface.co/{BASE_MODEL}) on question/answer pairs
extracted from Elon Musk interviews. It answers questions in his voice.

This is a course project for **AI Platforms, Fall 2026, FCDS Alexandria University**. It is not
affiliated with Elon Musk.

## Files

| File | Quantization | Size |
| --- | --- | --- |
| `{GGUF_FILENAME}` | Q4_K_M | {size_mb:.0f} MB |

## Usage

```python
from llama_cpp import Llama

llm = Llama.from_pretrained(repo_id="{HF_REPO_ID}", filename="{GGUF_FILENAME}", n_ctx=4096)
print(llm.create_chat_completion(messages=[{{"role": "user", "content": "What about Mars?"}}]))
```

## Evaluation

{metric_block(results)}

ROUGE-L and semantic similarity are measured against the real answer on held-out interviews
(split by source page); perplexity is measured on those real answers. The quantized row runs through
`llama-cpp-python` on CPU, which is how the FastAPI service serves it.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True, help="the Q4_K_M file to upload")
    parser.add_argument("--results", type=Path, default=Path("eval/results.json"))
    parser.add_argument("--repo-id", default=HF_REPO_ID)
    parser.add_argument("--dry-run", action="store_true", help="print the card, upload nothing")
    args = parser.parse_args()

    if not args.gguf.exists():
        print(f"error: {args.gguf} does not exist", file=sys.stderr)
        return 1
    if args.gguf.suffix != ".gguf":
        print(f"error: {args.gguf} is not a .gguf file", file=sys.stderr)
        return 1

    size_mb = args.gguf.stat().st_size / 1e6
    results = None
    if args.results.exists():
        results = json.loads(args.results.read_text())
        print(f"metrics: {args.results}")
    else:
        print(f"metrics: {args.results} not found, the card will say so")

    card = model_card(size_mb, results)
    if args.dry_run:
        print(card)
        return 0

    from huggingface_hub import HfApi

    token = os.getenv("HF_TOKEN")
    api = HfApi(token=token)
    print("authenticated as", api.whoami()["name"])

    api.create_repo(repo_id=args.repo_id, repo_type="model", private=False, exist_ok=True)
    # The local filename is not the published one: the service expects this exact name.
    api.upload_file(
        path_or_fileobj=str(args.gguf),
        path_in_repo=GGUF_FILENAME,
        repo_id=args.repo_id,
        commit_message=f"upload {GGUF_FILENAME} ({size_mb:.0f} MB)",
    )
    api.upload_file(
        path_or_fileobj=card.encode(),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        commit_message="model card",
    )
    print(f"published https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

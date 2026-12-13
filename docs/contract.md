# Frozen contract

Everything here is agreed before code is written. If something has to change, it changes in a PR
that updates this file **first**, so nobody builds against a moving target.

## 1. Dataset schema

`data/elon_qa.json` is a single JSON array. Every element has exactly these keys:

```json
{
  "question": "What do you think about Mars?",
  "answer": "Well, I think we need to become a multiplanetary species...",
  "source": "https://elon-musk-interviews.com/..."
}
```

| Field | Type | Rule |
| --- | --- | --- |
| `question` | string | The interviewer's question, cleaned, no stage directions, 5–500 characters |
| `answer` | string | Elon's answer, first person, no interviewer text leaking in, 20–1500 characters |
| `source` | string | Absolute URL of the transcript page the pair came from |

A second file, `data/splits.json`, records the split so it is reproducible:

```json
{
  "seed": 42,
  "train": [0, 1, 2, 5],
  "val": [3],
  "test": [4]
}
```

The indices refer to positions in `elon_qa.json`. The split is **by source page**, not by pair, so
two pairs from the same interview cannot land on both sides of the split.

- train: about 85 %
- val: about 5 % (used during training to watch for overfitting)
- test: about 10 %, at least 50 pairs, never seen during training

`data/elon_qa.dummy.json` follows the same schema and is only used to smoke-test the pipeline before
the real data exists. It is never used for a reported result.

## 2. Model

| Decision | Value |
| --- | --- |
| Base model | `unsloth/Llama-3.2-3B-Instruct` |
| Fine-tuning | Unsloth LoRA, 4-bit base weights, chat template from the tokenizer |
| Export | `Q4_K_M` GGUF, single file |
| Serving | `llama-cpp-python`, CPU, one model loaded at startup |

`base_model` in `/health` must be exactly `unsloth/Llama-3.2-3B-Instruct`. If we fall back to a
smaller model for latency reasons, this file and the `/health` example change together, in one PR.

## 3. HTTP API

### `GET /health`

```json
{
  "status": "ok",
  "model": "<hf_username>/<repo_name>",
  "base_model": "unsloth/Llama-3.2-3B-Instruct",
  "quantization": "Q4_K_M"
}
```

### `POST /chat`

Request:

```json
{
  "question": "What do you think about Mars?",
  "max_new_tokens": 128,
  "temperature": 0.0,
  "seed": 42
}
```

| Field | Required | Rule |
| --- | --- | --- |
| `question` | yes | text, not empty (not just whitespace), at most 2000 characters |
| `max_new_tokens` | no | integer 1–512, default 256 |
| `temperature` | no | number 0–1.5, default 0.7 |
| `seed` | no | integer |

Response, status 200:

```json
{
  "answer": "Well, I think we need to become a multiplanetary species...",
  "latency_ms": 4200
}
```

`latency_ms` is wall-clock time around generation only, measured inside the service, as an integer.

A request that breaks any rule returns **422** with FastAPI's standard validation body. No other
status code is used for bad input. `temperature: 0.0` means greedy decoding, and passing `seed: 42`
makes a rerun reproducible.

Every question is answered on its own. The service never keeps conversation history.

## 4. UI contract

The interface only needs the two endpoints above. It keeps the API base URL in one place, sends
`max_new_tokens` and `temperature`, displays `latency_ms` for every answer, and shows a readable
error when the request fails or the host is unreachable.

## 5. Ownership at the seams

| File | Owner | Seam |
| --- | --- | --- |
| `data/*` | Moatasem | must match section 1 |
| `notebook.ipynb`, `app/main.py`, `app/config.py` | Seif | must match sections 2 and 3 |
| `requirements.txt`, `.devcontainer/`, `ui/` | Refaat | must boot a Codespace with one command |

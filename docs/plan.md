# Talk Like Elon: Project Plan and Split of Work

AI Platforms, Fall 2026 (Dr. Yasser Foad, TA Ahmed Yousri). Team of 3. Deadline: Tuesday, December 15, 2026.

You have 6 days, so the plan is built around the critical path: **dataset → fine-tune → GGUF → Hugging Face → service → UI/report**. The goal is to unblock every other task as early as possible.

## Split of work

| Owner | Area | Deliverables |
| --- | --- | --- |
| **Seif** | Model side and service | Fine-tuning in `notebook.ipynb`, evaluation design and runs, Q4\_K\_M export, Hugging Face upload, `app/main.py`, `app/config.py`, final integration and QA |
| **Moatasem** | Data | Transcript scraping, cleaning, Q&A pair extraction, train/val/test split, `data/elon_qa.json`, report sections 1 and 9 (dataset, limitations and ethics) |
| **Ahmed Refaat** | Deployment and presentation | `.devcontainer/devcontainer.json`, `requirements.txt`, UI in `ui/`, contract tests, latency measurements in Codespaces, screenshots, report sections 6, 7 and 8, final report assembly |

## Repository workflow

Two long-lived branches:

| Branch | Role |
| --- | --- |
| `develop` | **integration branch.** All work lands here. |
| `main` | **release branch.** Updated only by a pull request from `develop` at release points. |

- One branch per unit of work, named `type/short-scope`, where `type` is one of `feat`, `fix`,
  `docs`, `chore`, `data`, `eval`.
  Examples: `feat/api-service`, `data/elon-qa-v1`, `eval/quantization-comparison`,
  `docs/report-section-6`.
- **Branch off `develop`** and keep it short-lived. Rebase or merge `develop` in before opening the
  PR.
- **Open the PR against `develop`.** Never push to `main` directly, and never open a feature PR
  against it; a `develop`-based branch that targets `main` bypasses review of everything else in
  flight.
- Open the PR with a description that says **what changed, why, and how it was checked**. Add the
  issue it closes (`Closes #12`) when there is one.
- Squash-merge, so `develop` keeps one commit per change.
- Commits follow Conventional Commits: `feat: add /chat endpoint`, `fix: reject blank question`,
  `data: first 120 pairs`, `docs: plan`.
- Never commit a model file, a virtual environment or `__pycache__`. The GGUF lives on Hugging Face.
- `data/elon_qa.json` and `notebook.ipynb` change through PRs like everything else.

### Releasing to `main`

`main` moves only by a **release pull request from `develop`**, opened when the team declares a
freeze — the last one before the deadline, and again any time a graded, presentable state must exist.
The release PR is the one place where the full diff since the last release is visible in a single
page. After it merges, `develop` is fast-forwarded to `main` so the two are identical until work
resumes on `develop`.

Only the last commit before the deadline is graded, so a release PR must be merged **before** the
freeze, not after.

## Timeline

Work through the stages in order. A stage starts when the previous one's output is ready, so everyone knows what to wait for and what to hand over.

### Stage 1: Kickoff and setup

- **Seif:** Create the public repo with the required structure and add the team as collaborators. Agree the JSON schema with Moatasem today, for example `{"question": ..., "answer": ..., "source": ...}`, so everyone builds against it. Pick the base model (`unsloth/Llama-3.2-3B-Instruct` matches the `/health` example). Set up the Colab/Kaggle notebook with a **tiny dummy dataset** so the whole pipeline runs end to end before the real data arrives.
- **Moatasem:** Start collecting transcripts and writing the pair-extraction script.
- **Refaat:** Write the FastAPI skeleton with Pydantic validation, CORS and `/health`, plus a devcontainer that installs requirements. Test it with any small public GGUF, for development only.

**Unblocking handover (done early so nobody waits):** `docs/contract.md` freezes the API contract and
the dataset schema, `app/main.py` and `app/config.py` are written and testable, and
`notebook.ipynb` runs end to end on `data/dummy_elon_qa.json`. Refaat and Moatasem extend their own
files on top of that baseline instead of starting from zero.

### Stage 2: Data freeze (the key milestone)

- Moatasem delivers `elon_qa.json` with a fixed split, for example about 85% train and 15% held out, including at least 50 held-out questions.
- Check quality together on a sample of 20 pairs. Look for interviewer text leaking into answers, very short answers, and duplicates.

### Stage 3: Fine-tune

- **Seif:** Run the LoRA training on the real data. Log the GPU, training time, hyperparameters and the loss curve, since the report needs all of them. Run an evaluation on the base model while training is going.
- **Refaat:** Finish the UI with these features:
  - one API URL setting,
  - controls for `max_new_tokens` and `temperature`,
  - `latency_ms` shown with each answer,
  - a clear error message when the API is unreachable.

### Stage 4: Quantize and deploy

- **Seif:** Export Q4\_K\_M GGUF and upload it to a public Hugging Face repo. Fill in `config.py` with `HF_REPO_ID`, `GGUF_FILENAME` and `SYSTEM_PROMPT`. Finish `main.py` so it loads the model once at startup, runs on CPU, and uses the `llama-cpp-python` backend. Run the before/after quantization comparison.
- **Refaat:** Open a fresh Codespace and check that the one command `uvicorn app.main:app --host 0.0.0.0 --port 8000` works. Make port 8000 public, test the UI against it, and record latencies and the two example requests/responses.

### Stage 5: Report and polish

- Everyone writes their own report sections. Refaat assembles `report.pdf`.
- Run the full checklist below.
- **Freeze one day early** so there is a buffer day.

### Stage 6: Spare day only

Only the last commit before the deadline is graded. Submit the Team ID and repo link in the form a day early if possible.

## Key technical decisions

- **Evaluation.** Use the same held-out questions for every model: base, fine-tuned (before quantization), and Q4\_K\_M. Combine:
  - automatic metrics: ROUGE-L or embedding similarity against the real answers, plus perplexity on the held-out set for the before/after quantization comparison;
  - a small **blind human rating** of about 20 questions, where all three of us score base versus fine-tuned answers on "sounds like Elon" and "answers the question" without knowing which model wrote which.

  Keep a list of failure examples as we go, because the report requires them.
- **Serving.** Use `llama-cpp-python`. In Codespaces, install a prebuilt CPU wheel rather than compiling, because compiling is slow and can fail.
- **Seed and temperature.** Pass `seed` through to the generation call so `temperature: 0.0` with `seed: 42` is reproducible. Validate `question` (non-empty, at most 2000 characters), `max_new_tokens` (1–512, default 256) and `temperature` (0–1.5, default 0.7).
- **No external AI APIs anywhere in the service.** That gives a zero for Section 5. Using one for eval judging in the notebook is a gray area, so stay local or use human rating.
- **Latency.** A Codespace has few CPU cores, so a 3B Q4\_K\_M model may take a while for long answers. Measure it early, and have a fallback plan (a smaller base model such as a 1B) if it is unusable.

## Final checklist (before the freeze)

- [ ] Repo is public and the Hugging Face model is public
- [ ] Structure matches exactly: `notebook.ipynb`, `report.pdf`, `requirements.txt`, `data/elon_qa.json`, `app/main.py`, `app/config.py`, `ui/` (with a short run note at the top), `.devcontainer/devcontainer.json`
- [ ] Notebook is committed **with outputs**
- [ ] No model file, venv or `__pycache__` committed
- [ ] `/health` response matches the contract exactly: `status`, `model`, `base_model`, `quantization`
- [ ] Invalid requests return 422, and `/docs` works
- [ ] A fresh Codespace boots and serves with no manual steps
- [ ] The report covers all 9 required sections
- [ ] Every member can explain every part, since the spec says so

## Risks

1. **Data is late or messy.** This is the biggest one. Run the pipeline on dummy data first so a late dataset costs hours, not days.
2. **Colab free-tier GPU limits or disconnects.** Save LoRA checkpoints to Drive or Hugging Face as we go, and keep Kaggle as a backup.
3. **GGUF export problems.** Do a small test export early on the dummy run, not for the first time in the quantize and deploy stage.
4. **Codespaces CPU is too slow.** Measure it during the fine-tune stage, before quantizing.

## Status

| Stage | Owner | State |
| --- | --- | --- |
| 1 · repo, contract, base model | Seif | done |
| 1 · service skeleton (`/health`, `/chat`, validation, CORS) | Seif | done |
| 1 · notebook runs end to end on dummy data | Seif | done |
| 1 · devcontainer + `requirements.txt` baseline | Seif (handover to Refaat) | done |
| 1 · transcripts + extraction script | Moatasem | in progress |
| 1 · UI | Refaat | in progress |
| 2 · `data/elon_qa.json` freeze | Moatasem | rule-based baseline ready for review |
| 3 · real fine-tune | Seif | **done** (90 steps on a T4, loss 1.67, 2.9 min) |
| 3 · evaluation + blind rating | Seif + everyone | automated metrics done; **blind rating sheet needs all three of us** |
| 3 · UI against a live API | Refaat | a public GGUF is on Hugging Face now, so the UI can be built against it |
| 4 · Q4\_K\_M export + Hugging Face | Seif | final file uploading with the metrics card |
| 4 · Codespaces latency run | Refaat | ready: the public model + `docs/plan.md` reference run |
| 5 · report | everyone | Sections 3–5 drafted with final numbers in `docs/report/model-sections-draft.md` |

### Run log (model side)

Final numbers, from `eval/results.json` of the committed run:

| Model | ROUGE-L | Semantic similarity | Perplexity | Size | Tokens/s |
| --- | --- | --- | --- | --- | --- |
| base | 0.1145 | 0.2795 | 21.37 | — | 39.8 |
| fine-tuned | 0.1480 | 0.2247 | 18.02 | 6 443 MB | 37.3 |
| fine-tuned Q4\_K\_M (CPU) | 0.1451 | 0.2154 | 16.63 | 2 019 MB | 5.5 |

Training: Tesla T4, 90 steps, 3.1 minutes, loss 1.6919, peak VRAM 9.8 GB, 24.3 M trainable
parameters (0.75 %). The evaluation ran on 25 held-out questions from 7 interviews of the rebuilt
dataset (266 train / 22 val / 88 test). ROUGE-L is **+29 % relative** over base; semantic similarity
drops (voice versus tight topicality — the blind rating adjudicates).

Observations from the runs, kept because the report has to explain them:

- **Training** completed on a T4 with the configured 90 steps and LoRA r=16 on all attention and MLP
  projections. The exact loss, GPU and wall-clock numbers land in `eval/results.json` with the rerun.
- **The GGUF export lands in a sibling directory.** `save_pretrained_gguf("artifacts/gguf")` writes the
  quantized file to `artifacts/gguf_gguf/`; the notebook now searches both and asserts it found something.
- **Greedy decoding loops without a repetition penalty.** With `temperature=0` and no penalty, both the
  base and the fine-tuned model repeat a sentence until `max_tokens`. The service passes
  `repeat_penalty=1.1`; the evaluation now decodes the same way, otherwise the metrics would measure
  the decoder rather than the model.
- **Latency is linear in tokens and dominated by thread count.** On this 6-core laptop, Q4\_K\_M
  generates ~10 tokens/s on 6 threads and ~8 tok/s on 12, with answers of 20–40 tokens after the
  penalty, so a request is a few seconds. A Codespace with 2 vCPUs will do better than that relative
  to a 4 GB laptop GPU, but the UI should still expect single-digit tokens per second.
- **Evaluation questions are picked, not the first N.** The pairs are stored in date order, so the
  first held-out questions all come from one 2015 interview and one transcript would dominate the
  metrics. The evaluation round-robins across interviews (the final run's 25 questions come from 7)
  and guards against 2 artifact classes: questions that refer to something on screen, and gold
  answers that contain a transcript editing note. On the first dataset the guard excluded 13 of 55
  test pairs; Moatasem's rebuilt dataset removes both classes at the source, so on the final run the
  guard excluded **0 of 88**. `check_dataset.py` warns about both patterns.

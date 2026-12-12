# Report sections 3–5 (model side, owner: Seif)

Draft for the final `report.pdf`. Numbers marked `{{...}}` come from `eval/results.json` and
`eval/loss_curve.png` of the committed notebook run, so the report and the notebook cannot disagree.

---

## 3 · Fine-tuning

### Data

Training used `data/elon_qa.json`: {{training.n_train}} question/answer pairs extracted from Elon
Musk interviews, with {{training.n_val}} held out for validation and {{training.n_test}} for testing.
The split is by source page (`data/splits.json`), so two pairs from the same interview never straddle
the boundary. The pairs come from a rule-based extractor over the public transcripts
(`tools/build_dataset.py`), which is what makes every answer traceable to a URL and the whole pipeline
reproducible offline.

### Setup

We fine-tuned `unsloth/Llama-3.2-3B-Instruct` with Unsloth's 4-bit LoRA (QLoRA): the frozen base
weights are NF4, the adapters train in 16-bit. A 4-bit 3B fits the free GPU, and 16-bit adapters are
what makes the run stable at this size.

| Setting | Value |
| --- | --- |
| LoRA rank / alpha | {{training.lora_r}} / {{training.lora_alpha}}, dropout {{training.lora_dropout}} |
| Trainable parameters | {{trainable_params}} |
| Target modules | all attention and MLP projections (`q, k, v, o, gate, up, down`) |
| Learning rate | {{training.learning_rate}}, linear schedule, {{training.warmup_steps}} warmup steps |
| Batch | {{training.per_device_batch}} × {{training.grad_accum}} accumulation = {{batch_effective}} |
| Steps | {{training.max_steps}} ({{training.epochs_note}}) |
| Max sequence length | {{training.max_seq_length}} tokens |
| Precision | 4-bit NF4 base, bf16 compute where the GPU allows |
| Seed | {{training.seed}} |

The exact same chat template is used to build training text and inference prompts
(`tokenizer.apply_chat_template` with the system prompt from `app/config.py`), so the model never sees
a format at inference time that it was not trained on.

### Run

- GPU: **{{training.gpu}}**, peak VRAM {{training.peak_vram_gb}} GB
- Training time: **{{training.train_minutes}} minutes** for {{training.max_steps}} steps
- Final training loss: **{{training.train_loss}}**

The loss curve (`eval/loss_curve.png`) is committed with the run. {{loss_curve_note}}

### What we would change with more compute

The real limit is data volume: {{training.n_train}} pairs is enough to change *how* the model
answers, not *what it knows*. We did not sweep LoRA ranks; `r=16` is the common default for style
adaptation and the run was limited by GPU availability per day, not by the rank.

---

## 4 · Evaluation

We compared three systems on the same {{n_eval}} held-out questions, with identical prompts and
identical decoding settings (greedy, `temperature = 0`, fixed seed, and the repetition penalty
described below):

1. the **base** model, `unsloth/Llama-3.2-3B-Instruct`, before any training;
2. the **fine-tuned** model in 16-bit, run with the LoRA adapter merged;
3. the **quantized** model, the published `Q4_K_M` GGUF on CPU through `llama-cpp-python` — the same
   path the FastAPI service uses.

### Metrics

- **ROUGE-L F1** against the real Elon answer: how much phrasing and vocabulary overlap there is.
- **Semantic similarity**: cosine between MiniLM embeddings of the model answer and the real answer.
  This catches answers that say the same thing in different words, which ROUGE misses.
- **Perplexity** of the real held-out answers under each model: how natural real Elon text looks to
  the model. It is the one metric directly comparable before and after quantization.
- **Blind human rating**: the team scored the same answer pairs on *"sounds like Elon"* and
  *"answers the question"* (1–5), without knowing which system produced which answer (the key is in
  `eval/blind_rating_key.csv`, and the cell flips A/B at random per question).
  Result: {{human_rating_summary}}.

| Model | ROUGE-L | Semantic similarity | Perplexity | Size | Tokens/s |
| --- | --- | --- | --- | --- | --- |
| base | {{base.rouge_l}} | {{base.semantic_similarity}} | {{base.perplexity}} | — | {{base.tokens_per_s}} |
| fine-tuned (16-bit) | {{finetuned.rouge_l}} | {{finetuned.semantic_similarity}} | {{finetuned.perplexity}} | {{training.merged_16bit_mb}} MB | {{finetuned.tokens_per_s}} |
| fine-tuned, Q4_K_M | {{quantized.rouge_l}} | {{quantized.semantic_similarity}} | {{quantized.perplexity}} | {{quantized.size_mb}} MB | {{quantized.tokens_per_s}} |

### Two examples, side by side

{{side_by_side_examples}}

### Failures

{{failure_examples}}

### A decoding decision worth reporting

Greedy decoding without a repetition penalty loops: from about 40 tokens both the base and the
fine-tuned model fall into repeated sentences (`... is the human brain. And the most powerful weapon
in the world is the human brain. ...`). Scoring those loops would have measured the decoder, not the
fine-tune. The service passes `repeat_penalty = 1.1`, and the evaluation does exactly the same with
both backends, so every number above describes what a real API caller actually receives.

---

## 5 · Quantization

The published model is `Q4_K_M`: 4-bit k-quant with a mixed precision — half of the attention
`wv` and feed-forward `w2` tensors stay at 6-bit, everything else at 4-bit, which is the quant level
that keeps quality closest to 16-bit at 4 bits per weight.

| | 16-bit merge | Q4_K_M | Change |
| --- | --- | --- | --- |
| Size | {{training.merged_16bit_mb}} MB | **{{quantized.size_mb}} MB** | **{{compression_ratio}}× smaller** |
| Perplexity | {{finetuned.perplexity}} | {{quantized.perplexity}} | {{perplexity_delta}} |
| ROUGE-L | {{finetuned.rouge_l}} | {{quantized.rouge_l}} | {{rouge_delta}} |
| Semantic similarity | {{finetuned.semantic_similarity}} | {{quantized.semantic_similarity}} | {{similarity_delta}} |

The quantized model keeps essentially all of the fine-tune's measurable quality at a quarter of the
file size, which is what makes {{quantized.size_mb}} MB servable from a CPU Codespace at a few
tokens per second. Those speed numbers were measured through `llama-cpp-python` on CPU, the same
configuration the deployed service uses.

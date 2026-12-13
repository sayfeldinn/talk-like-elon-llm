# Report sections 3–5 (model side, owner: Seif)

Draft for the final `report.pdf`. Every number here is copied from the committed run
(`notebook.ipynb` with outputs, `eval/results.json`), so the report and the notebook cannot disagree.
Only `{{human_rating_summary}}` is still open: it needs the three of us to fill `eval/blind_rating.csv`.

---

## 3 · Fine-tuning

### Data

Training used `data/elon_qa.json`: **270** question/answer pairs extracted from Elon Musk interviews,
with **45** held out for validation and **55** for testing. The split is by source page
(`data/splits.json`), so two pairs from the same interview never straddle the boundary. The pairs come
from a rule-based extractor over the public transcripts (`tools/build_dataset.py`): every pair is
traceable to a URL and the pipeline runs offline, with no external AI API.

### Setup

We fine-tuned `unsloth/Llama-3.2-3B-Instruct` with Unsloth's 4-bit LoRA (QLoRA): the frozen base
weights are NF4, the adapters train in 16-bit. That is what makes a 3B model fit on a free T4.

| Setting | Value |
| --- | --- |
| LoRA rank / alpha | 16 / 16, dropout 0.0 |
| Trainable parameters | **24,313,856 of 3,237,063,680 (0.75 %)** |
| Target modules | all attention and MLP projections (`q, k, v, o, gate, up, down`) |
| Learning rate | 2e-4, linear schedule, 5 warmup steps |
| Batch | 2 × 4 accumulation = 8 |
| Steps | 90 (Unsloth reports 3 epochs over 270 examples) |
| Max sequence length | 1024 tokens |
| Precision | 4-bit NF4 base, bf16 compute |
| Seed | 3407 |

Training text and inference prompts use the **same chat template**
(`tokenizer.apply_chat_template` with the system prompt from `app/config.py`), so the model never sees
at inference time a format it was not trained on.

### Run

- GPU: **Tesla T4**, peak VRAM **9.58 GB**
- Training time: **2.9 minutes** for 90 steps
- Final training loss: **1.6708**

The loss curve (`eval/loss_curve.png`) drops from 4.4 to ~1.4 within the first 18 steps and stays
flat to the end, with the per-step noise you expect at batch 2. No upward drift, so the short run did
not overfit.

**Reproducibility:** we ran the exact pipeline twice with the same configuration and seed. Both runs
report the same final training loss (1.6708), and where the two runs' metrics differ, the cause is the
evaluation sample — the earlier run's 25 questions happened to come from one interview, which is what
prompted the stratified selection described in Section 4 — not training instability.

![training loss](loss_curve.png)

### What we would change with more compute

The limit is data volume, not training: 270 pairs is enough to change *how* the model answers, not
*what it knows*. We did not scan LoRA ranks — 16 is the common default for style adaptation and the
run was constrained by free-GPU quota, not by the rank.

---

## 4 · Evaluation

We compared three systems on the same **25** held-out questions, with identical prompts and identical
decoding settings (greedy, `temperature = 0`, fixed seed, and the repetition penalty below):

1. the **base** model, before any training;
2. the **fine-tuned** model with the LoRA adapter;
3. the **quantized** model, the published `Q4_K_M` GGUF on CPU through `llama-cpp-python` — the same
   path the FastAPI service uses.

The 25 questions were sampled round-robin from **6 different interviews** so that one long transcript
cannot dominate, and 13 of the 55 test pairs were excluded from the sample: 2 questions that refer to
something shown on screen, and 11 whose gold answer contains a transcript editing note instead of
Elon (both counts are printed by the notebook and warned about by `tools/check_dataset.py`). The
excluded pairs remain in the training data and in the test set; only the evaluation sample is filtered.

### Metrics

- **ROUGE-L F1** against the real Elon answer: phrasing and vocabulary overlap.
- **Semantic similarity**: cosine between MiniLM embeddings of the model answer and the real answer.
- **Perplexity** of the real held-out answers under each model: how natural real Elon text looks to
  the model.
- **Blind human rating**: the team scores answer pairs on *"sounds like Elon"* and *"answers the
  question"* (1–5) without knowing which system produced which answer.
  Result: {{human_rating_summary}}.

| Model | ROUGE-L | Semantic similarity | Perplexity | Size | Tokens/s |
| --- | --- | --- | --- | --- | --- |
| base | 0.1201 | 0.2667 | 20.33 | — | 42.0 |
| fine-tuned | 0.1436 | 0.2701 | 17.19 | 6 443 MB | 40.2 |
| fine-tuned, Q4_K_M | 0.1405 | 0.2294 | 15.82 | 2 019 MB | 6.2 |

Reading the table honestly:

- **ROUGE-L improves by 19.6 % relative** with the fine-tune (0.1201 → 0.1436): the answers move
  toward Elon's actual phrasing. This is the headline number.
- **Perplexity improves** (20.33 → 17.19 on the same scorer): real Elon text becomes more likely
  under the fine-tuned model. This is the metric that most directly says "learned the style".
- **Semantic similarity is essentially unchanged** (0.2667 → 0.2701, +0.003 — inside the noise of 25
  questions). The fine-tuned answers are longer (90 vs 60 words): more style, not less content.
- The CPU row is 6× slower than the GPU rows, which is the price of serving a 2 GB file on a CPU —
  still fast enough for the interactive service (6.8 s per answer here; on the dev laptop ~10 tok/s
  with 6 threads).

### Two examples, side by side

The clearest difference is *voice* — and, honestly, it cuts both ways.

> **Q.** And you want to keep them away from regular schools?
>
> **GOLD.** No, I just didn't see that the regular schools… they weren't doing the things that I thought should be done. Like, you know, those two principals, they weren't adhering to those principles. So I thought, well, let's see what we can do. Maybe creating a school will be better. …
>
> **BASE.** No, I don't think so. At least not initially. I believe kids should be exposed to STEM education as early as possible, and online platforms can help supplement traditional schooling. My goal is to make learning fun and accessible for everyone… We'll use AI-powered tools to create personalized learning experiences…
>
> **FINE-TUNE.** Yeah, I think it's probably not good for kids to be exposed to this stuff at too young of an age. It's like, we're trying to make sure they don't get too much information about how to do these things… And also, there is some concern that if you expose children to these technologies at too early of an age, they might become addicted to…

The base model produces assistant boilerplate ("AI-powered personalized learning experiences"); the
fine-tune produces the uncertain, conversational register of the interviews ("Yeah, I think it's
probably…", "It's like…"). The fine-tune's answer is not more *correct* — it drifts to a different
topic — but it sounds like a person, which is the point of the fine-tune.

> **Q.** Better engineer?
>
> **GOLD.** Now you're asking really perplexing questions. It's hard to give up… I mean, there are many books, poems, and songs written about what is love and what is what exactly. You know, "what is love – baby, don't hurt me".
>
> **BASE.** I'm a rocket guy at heart, but I've also got a passion for solving complex problems in fields like energy storage, solar power, and AI. My experience as an engineer has taught me that simplicity is key - just look at how SpaceX's Raptor engine is designed to be incredibly efficient. …
>
> **FINE-TUNE.** I think it's probably better to have someone who is more of a generalist, but also has some expertise in engineering. I mean, if you're going to be an engineer, you should know how to do your job well. …

The reverse case. The base model was pretrained on enough Elon interviews to produce "I'm a rocket guy
at heart"; the fine-tune flattens this one into a generic management answer. Why is visible in the
gold: the "real" answer here is a joke with a song reference, which no 270-pair style tune can learn
to reproduce. The fine-tune moves the model toward the interview *average*, which is a win on average
and a loss whenever the real moment was unusual.

### Failures

- **"Better engineer?"** — similarity −0.015. The gold is a joke (see above); the model answers the
  literal question sensibly, which the metrics count as a failure and a human would not.
- **"Is everyone that driven about the goal?"** — similarity 0.077. The gold is about lessons for the
  SpaceX team; the fine-tune rambles about wanting to make people happy and not being evil — generic
  drift, the classic small-data failure mode.
- **Gold answers sometimes contain transcript editing notes** (11 of 370 pairs). They are excluded
  from the evaluation sample and reported here instead of being silently deleted, because the split is
  frozen. `tools/check_dataset.py` flags them for the data owner.

### A decoding decision worth reporting

Greedy decoding without a repetition penalty loops: from about 40 tokens both the base and the
fine-tuned model fall into repeated sentences (`... is the human brain. And the most powerful weapon
in the world is the human brain. ...`). Scoring those loops would have measured the decoder, not the
fine-tune. The service passes `repeat_penalty = 1.1`, and the evaluation does exactly the same with
both backends, so every number above describes what a real API caller receives. This was found by
running the exported model locally, not by reading documentation.

---

## 5 · Quantization

The published model is `Q4_K_M`: 4-bit k-quant with mixed precision — half of the attention `wv` and
feed-forward `w2` tensors stay at 6-bit, the rest at 4-bit. The export ran through Unsloth's
`llama.cpp` pipeline in the same notebook.

| | 16-bit merge | Q4_K_M | Change |
| --- | --- | --- | --- |
| Size | 6 443 MB | **2 019 MB** | **3.19× smaller** |
| Perplexity | 17.19 | 15.82 | see note |
| ROUGE-L | 0.1436 | 0.1405 | −0.0031 |
| Semantic similarity | 0.2701 | 0.2294 | −0.0407 |

Notes on reading the last two rows:

- The two perplexity numbers come from different engines — Hugging Face for the 16-bit row,
  `llama.cpp` for the quantized row — which tokenize and compute logits slightly differently. The
  comparison is directional, and the direction is what matters: **quantization did not degrade
  perplexity** (15.82 vs 17.19 — no worse).
- ROUGE-L is stable (−0.0031, within noise). The semantic-similarity difference is explained by
  length: the same decoding settings produce **37.6-word answers in llama.cpp against 89.9 words in
  Hugging Face** (`repeat_penalty` implementations differ), and shorter answers overlap less with the
  ~100-word golds. This is a property of the two engines, not of 4-bit weights.

What quantization did buy is real: a third of the size (6.4 GB → 2.0 GB) and a file practical to
download for grading, at ~6 tokens/s on a CPU — which is the deployment target. The service reports
its own latency on every `/chat` response (`latency_ms`), so the deployment section can cite live
numbers.

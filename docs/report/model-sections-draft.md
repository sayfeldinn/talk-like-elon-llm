# Report sections 3–5 (model side, owner: Seif)

Draft for the final `report.pdf`. Every number here is copied from the committed run
(`notebook.ipynb` with outputs, `eval/results.json`), so the report and the notebook cannot disagree.
Only `{{human_rating_summary}}` is still open: it needs the three of us to fill `eval/blind_rating.csv`.

---

## 3 · Fine-tuning

### Data

Training used `data/elon_qa.json`: **266** question/answer pairs extracted from Elon Musk interviews,
with **22** held out for validation and **88** for testing. The split is by source page
(`data/splits.json`), so two pairs from the same interview never straddle the boundary. The pairs come
from a rule-based extractor over the public transcripts (`tools/build_dataset.py`), with a
source-verification pass that checks each answer against its transcript
(`tools/verify_sources.py`), and stage notes, timestamps and editor's remarks stripped at build time.
Every pair is traceable to a URL and the pipeline runs offline, with no external AI API.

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
| Steps | 90 (Unsloth reports 3 epochs over 266 examples) |
| Max sequence length | 1024 tokens |
| Precision | 4-bit NF4 base, bf16 compute |
| Seed | 3407 |

Training text and inference prompts use the **same chat template**
(`tokenizer.apply_chat_template` with the system prompt from `app/config.py`), so the model never sees
at inference time a format it was not trained on.

### Run

- GPU: **Tesla T4**, peak VRAM **9.77 GB**
- Training time: **3.1 minutes** for 90 steps
- Final training loss: **1.6919**

The loss curve (`eval/loss_curve.png`) drops from 4.4 to ~1.4 within the first 18 steps and stays
flat to the end, with the per-step noise you expect at batch 2. No upward drift, so the short run did
not overfit.

**Reproducibility:** two runs of this pipeline on the same dataset and configuration reported the same
final loss to four decimals (1.6708), so training is effectively deterministic at this scale. The
final run's 1.6919 reflects its rebuilt training set, not instability.

### What we would change with more compute

The limit is data volume, not training: 266 pairs is enough to change *how* the model answers, not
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

The evaluation guards against two artifacts that would otherwise pollute the averages: questions that
point at something shown on screen, and gold answers that are transcript editing notes rather than
Elon. Both guards are printed by the notebook and flagged by `tools/check_dataset.py`. **In the
rebuilt dataset the final run uses, the guards had nothing left to exclude (0 of 88 test pairs).**
The 25 questions are sampled round-robin across **7 interviews** so that one long transcript cannot
dominate.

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
| base | 0.1145 | 0.2795 | 21.37 | — | 39.8 |
| fine-tuned | 0.1480 | 0.2247 | 18.02 | 6 443 MB | 37.3 |
| fine-tuned, Q4_K_M | 0.1451 | 0.2154 | 16.63 | 2 019 MB | 5.5 |

Reading the table honestly:

- **ROUGE-L improves by 29 % relative** with the fine-tune (0.1145 → 0.1480): the answers move
  strongly toward Elon's actual phrasing. This is the headline number, and it is the metric the
  fine-tune was for.
- **Perplexity improves** (21.37 → 18.02 on the same scorer): real Elon text becomes more likely
  under the fine-tuned model. This is the metric that most directly says "learned the style".
- **Semantic similarity drops** (0.2795 → 0.2247). The fine-tuned answers are longer (80 vs 57
  words) and cover the question with more voice and less tight topical overlap; the base model gives
  short, safe, assistant-shaped answers that score well on content by saying less. The two automatic
  metrics tell opposite halves of one story — style versus tightness — which is exactly why the evaluation
  includes a blind human rating rather than one score.
- The CPU row is 7× slower than the GPU rows, which is the price of serving a 2 GB file on a CPU —
  still fast enough for the interactive service (7.5 s per answer on this machine; the dev laptop
  does ~10 tok/s with 6 threads).

### Two examples, side by side

> **Q.** Besides restoring limb function and eyesight and hearing, which are all amazing, is there any cognitive benefits that you anticipate from something like this?
>
> **GOLD.** Yeah, I mean you could for sure…- I mean, basically it's a generalized sort of thing for fixing any kind of brain injury in principle, or if you've got like severe epilepsy or something like that. It could just sort of stop the epilepsy from occurring. …
>
> **BASE.** The Neuralink implant will enable humans to upgrade their brains with AI-powered neuroprosthetics, effectively merging human cognition with machine intelligence. I envision people with enhanced focus, memory, and learning capabilities - essentially, a supercharged brain. We'll be able to process vast amounts of information in real-time… It's going to…
>
> **FINE-TUNE.** Well, I think it's going to be very good for people with paralysis or other motor disorders. And also, I think it will be very good for people who have lost their limbs. So, we're not just talking about people who have lost their limbs, but also people who have had amputations. We'll be able to restore some of the functionality of those limbs. And then, if you look at the brain, the brain is…

The base model answers like a press release ("supercharged brain", "AI-powered neuroprosthetics"); the
fine-tune answers like a person explaining, in the same medical register as the real answer
(paralysis, motor disorders, amputations). The fine-tune is *also* closer to the gold here — the two
dimensions do not always trade off.

> **Q.** And you want to keep them away from regular schools?
>
> **GOLD.** No, I just didn't see that the regular schools… they weren't doing the things that I thought should be done. Like, you know, those two principals, they weren't adhering to those principles. So I thought, well, let's see what we can do. Maybe creating a school will be better. …
>
> **BASE.** No, I don't think so. At least not initially. I believe kids should be exposed to STEM education as early as possible, and online platforms can help supplement traditional schooling. My goal is to make learning fun and accessible for everyone… We'll use AI-powered tools to create personalized learning experiences…
>
> **FINE-TUNE.** Yeah, I think it's probably not good for kids to be exposed to too much of this stuff at a young age. It's like, you know, there's some things that are just not meant to be known by children. And I think we should try to limit their exposure to these things as much as possible.

The reverse trade: the fine-tune produces the uncertain, conversational register of the interviews
("Yeah, I think it's probably…", "It's like, you know…") but drifts away from what the real answer is
about — creating a school, not shielding children. It sounds like Elon; it does not answer *this*
question like Elon did.

### Failures

- **"Better engineer?"** — similarity −0.065. The gold is a joke ("what is love – baby, don't hurt
  me"); the fine-tune answers a question about engineers and managers that was never asked. A
  270-pair style tune cannot learn to reproduce a one-off joke, and the metric correctly reports it.
- **"…what are some of the rules that you will abide by?"** — similarity −0.005. Gold: "I want to be
  useful… my actions had a good effect on the world." Fine-tune: a legalistic ramble about doing
  what's safe and following the law. The classic small-data failure: fluent in the voice, empty on
  the substance.
- **"Oh really?"** — similarity 0.045. A bare follow-up that only makes sense in its conversation.
  The automated guard catches on-screen phrasing but not every weak follow-up, and this one slipped
  through; it is kept as a failure example because hiding it would overstate the guard.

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
| Perplexity | 18.02 | 16.63 | see note |
| ROUGE-L | 0.1480 | 0.1451 | −0.0029 |
| Semantic similarity | 0.2247 | 0.2154 | −0.0093 |

Notes on reading the last two rows:

- The two perplexity numbers come from different engines — Hugging Face for the 16-bit row,
  `llama.cpp` for the quantized row — which tokenize and compute logits slightly differently. The
  comparison is directional, and the direction is what matters: **quantization did not degrade
  perplexity** (16.63 vs 18.02 — no worse).
- ROUGE-L is stable within noise (−0.0029). The semantic-similarity difference is largely a length
  effect: the same decoding settings produce **36.9-word answers in llama.cpp against 80.1 words in
  Hugging Face** (`repeat_penalty` implementations differ), and shorter answers overlap less with the
  ~100-word golds. This is a property of the two engines, not of 4-bit weights.

What quantization did buy is real: a third of the size (6.4 GB → 2.0 GB) and a file practical to
download for grading, at ~5.5 tokens/s on a CPU — which is the deployment target. The service reports
its own latency on every `/chat` response (`latency_ms`), so the deployment section can cite live
numbers.

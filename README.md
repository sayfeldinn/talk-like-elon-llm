# Talk Like Elon

Fine-tune a small open LLM to answer questions in the style of Elon Musk, quantize it to 4-bit
GGUF, publish it on Hugging Face, and serve it through a FastAPI app in GitHub Codespaces.

**Course:** AI Platforms, Fall 2026 — Faculty of Computers and Data Science, Alexandria University
**Professor:** Dr. Yasser Foad · **TA:** Ahmed Yousri
**Deadline:** Tuesday, 15 December 2026

## Team

| Member | Area |
| --- | --- |
| Seif | Model side and service: fine-tuning, evaluation, GGUF export, Hugging Face, FastAPI |
| Moatasem | Data: transcripts, cleaning, Q&A pairs, split, dataset report sections |
| Ahmed Refaat | Deployment and presentation: devcontainer, UI, contract tests, latency, report assembly |

## Repository layout

```
.
├── notebook.ipynb          # Unsloth fine-tuning, evaluation, GGUF export (committed WITH outputs)
├── report.pdf              # final report
├── requirements.txt        # everything needed to run the service
├── data/
│   └── elon_qa.json        # the dataset
├── app/
│   ├── main.py             # FastAPI service
│   └── config.py           # HF repo, GGUF filename, system prompt
├── ui/                     # web interface (run note at the top of the folder)
├── .devcontainer/
│   └── devcontainer.json
├── eval/
│   ├── results.json        # every metric the report cites, written by the notebook
│   ├── loss_curve.png      # training loss
│   └── blind_rating.csv    # the team's blind scores of base vs fine-tuned answers
├── tools/                  # dataset builder, data checker, GGUF publisher, API smoke test
└── docs/
    ├── plan.md             # project plan, timeline and split of work
    ├── contract.md         # frozen API contract and dataset schema
    └── report/             # report sections owned by the model side
```

## Quick start

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The model is downloaded from Hugging Face on first start. Interactive docs: `/docs`.

```bash
curl localhost:8000/health
curl -X POST localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"What do you think about Mars?","max_new_tokens":128,"temperature":0.0,"seed":42}'
```

## Links

- Hugging Face model: [sayfeldinn/talk-like-elon-llama-3.2-3b-gguf](https://huggingface.co/sayfeldinn/talk-like-elon-llama-3.2-3b-gguf) — Q4_K_M, 2.0 GB, public
- Open in Codespaces: the port 8000 URL is published per session (see `report.pdf`, Section 6)

## License

Code in this repository is released under the MIT License. The fine-tuned weights are a derivative
of Llama 3.2 and are distributed under the
[Llama 3.2 Community License](https://www.llama.com/llama3_2/license/).

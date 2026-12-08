# Data

Owner: **Moatasem**. Schema and split rules: [`docs/contract.md`](../docs/contract.md).

| File | What it is |
| --- | --- |
| `elon_qa.json` | the real dataset, built from the interview transcripts |
| `splits.json` | the reproducible train/val/test split, by index into `elon_qa.json` |
| `dummy_elon_qa.json` | 12 hand-written pairs that only smoke-test the pipeline |
| `raw/` | downloaded transcript pages, git-ignored if large |

## Rules

- One JSON array, three string keys per element: `question`, `answer`, `source`.
- `answer` is only Elon's words. Strip interviewer interjections, timestamps, stage directions and
  anything in brackets.
- `source` is the absolute URL of the transcript page, so any pair can be traced back.
- Split by source page, never by pair.
- The test split is at least 50 pairs and is never trained on.
- Run the checker before opening a data PR:

```bash
python tools/check_dataset.py data/elon_qa.json --splits data/splits.json
```

It reports duplicate questions, near-duplicate answers, answers that are too short, and interviewer
text that leaked into an answer.

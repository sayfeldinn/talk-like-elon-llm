# Data

Owner: **Moatasem**. Schema and split rules: [`docs/contract.md`](../docs/contract.md).

| File | What it is |
| --- | --- |
| `elon_qa.json` | the real dataset, built from the interview transcripts |
| `splits.json` | the reproducible train/val/test split, by index into `elon_qa.json` |
| `dummy_elon_qa.json` | 12 hand-written pairs that only smoke-test the pipeline |
| `raw/` | cached WordPress API responses from the builder, git-ignored |

## Current baseline

`tools/build_dataset.py` builds a reproducible first version from the 57 English transcripts on
elon-musk-interviews.com. The site is WordPress, so the transcripts come from its public REST API and
each speaker is labelled in the HTML (`<strong>Bill Maher:</strong>`). Extraction is rule-based:

1. split a transcript into speaker turns,
2. for every Elon turn, take the interviewer turn right before it,
3. keep the last question sentence of that turn,
4. drop short answers, timestamps, stage directions, duplicate questions and context-only fragments.

```bash
python tools/build_dataset.py            # writes data/elon_qa.json + data/splits.json
python tools/build_dataset.py --dry-run  # stats only
```

Result: **370 pairs from 38 interviews**, split 270 / 45 / 55 by source page. No external AI API is
involved, so every pair is traceable to a URL and the method is describable in the report.

This is a baseline, not the final word: Moatasem owns this file and can replace it, as long as the
schema, the split-by-source rule and the checker still hold.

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

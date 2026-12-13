# Data

Owner: **Moatasem**. Schema and split rules: [`docs/contract.md`](../docs/contract.md).

| File | What it is |
| --- | --- |
| `elon_qa.json` | the real dataset, built from the interview transcripts |
| `splits.json` | the reproducible train/val/test split, by index into `elon_qa.json` |
| `test_exclusions.txt` | questions removed from the dataset because they need context to make sense |
| `dummy_elon_qa.json` | 12 hand-written pairs that only smoke-test the pipeline |
| `raw/` | cached WordPress API responses from the builder, git-ignored |

## Current baseline

`tools/build_dataset.py` builds a reproducible dataset from the 57 English transcripts on elon-musk-interviews.com. The site is WordPress, so the transcripts come from its public REST API, and each speaker is labelled in the HTML (`<strong>Bill Maher:</strong>`). Extraction is rule-based:

1. split a transcript into speaker turns,
2. for every Elon turn, take the interviewer turn right before it,
3. keep the last question sentence of that turn,
4. remove timestamps and stage notes such as `(Applause)`, and cut the answer where another speaker starts,
5. drop short answers, editor notes, questions about the screen, answers with `(…)` gaps, and duplicate questions (keeping the longest answer),
6. remove the questions listed in `test_exclusions.txt`,
7. split by source page.

```bash
python tools/build_dataset.py            # writes data/elon_qa.json and data/splits.json
python tools/build_dataset.py --dry-run  # print stats only
```

Result: **376 pairs from 38 interviews**, split **266 / 22 / 88** (train / val / test) by source page.

## Rules

- One JSON array, three string keys per element: `question`, `answer`, `source`.
- `answer` is only Elon's words. Timestamps, stage directions and interviewer lines are removed.
- `source` is the absolute URL of the transcript page, so any pair can be traced back.
- Split by source page, never by pair.
- The test split is at least 50 pairs and is never trained on.
- Run both checks before opening a data PR:

```bash
python tools/check_dataset.py data/elon_qa.json --splits data/splits.json
python tools/verify_sources.py data/elon_qa.json
```

`check_dataset.py` checks the shape of the file and the split. Its warnings about answers that end with `?` are heuristic.

`verify_sources.py` opens each pair's transcript and checks that every sentence of the answer was said by Elon, and that the question was said by someone else. It is the authority on who said what.
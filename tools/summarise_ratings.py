#!/usr/bin/env python3
"""Summarise the blind human ratings for report Section 4.

Each rater fills their own copy of `eval/blind_rating.csv` and saves it as
`eval/blind_rating_<name>.csv`. The key (`eval/blind_rating_key.csv`) says which
answer (A or B) came from which model; this script joins the two, flips the
scores accordingly, and prints a report-ready summary.

Usage:
    python tools/summarise_ratings.py                       # all eval/blind_rating_*.csv
    python tools/summarise_ratings.py eval/blind_rating_seif.csv ...
    python tools/summarise_ratings.py --json                # machine-readable

The CSV must keep the original columns: the four score columns are named
`sounds_like_elon_{A,B} (1-5)` and `answers_question_{A,B} (1-5)`.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

EVAL_DIR = Path("eval")
KEY_FILE = "blind_rating_key.csv"
SCORE_COLUMNS = (
    ("sounds_like_elon", "sounds like Elon"),
    ("answers_question", "answers the question"),
)


def rater_name(path: Path) -> str:
    return re.sub(r"^blind_rating_?", "", path.stem) or path.stem


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_scores(rows: list[dict], path: Path) -> list[dict]:
    """One record per rated answer: (rater, id, model, metric, score)."""
    key = {row["id"]: row for row in load_rows(EVAL_DIR / KEY_FILE)}
    rater = rater_name(path)
    records = []
    for row in rows:
        row_id = row["id"]
        if row_id not in key:
            raise SystemExit(f"{path}: id {row_id!r} is not in {KEY_FILE}")
        for side in ("A", "B"):
            model = key[row_id][f"{side}_is"]
            for column, metric in SCORE_COLUMNS:
                raw = (row.get(f"{column}_{side} (1-5)") or "").strip()
                if not raw:
                    continue
                score = float(raw)
                if not 1 <= score <= 5:
                    raise SystemExit(f"{path}: id {row_id} {column}_{side}: {score} outside 1-5")
                records.append(
                    {"rater": rater, "id": row_id, "model": model, "metric": metric, "score": score}
                )
    return records


def summarise(records: list[dict]) -> dict:
    summary: dict[str, dict] = {}
    for metric_label in (label for _, label in SCORE_COLUMNS):
        per_model: dict[str, list[float]] = {}
        for record in records:
            if record["metric"] != metric_label:
                continue
            per_model.setdefault(record["model"], []).append(record["score"])
        summary[metric_label] = {
            model: {
                "mean": round(statistics.fmean(scores), 2),
                "n": len(scores),
                "wins": None,  # filled below
            }
            for model, scores in sorted(per_model.items())
        }
    return summary


def pairwise(records: list[dict]) -> dict:
    """Per question and rater, which model wins on a metric."""
    outcome: dict[str, dict[str, int]] = {}
    by_question: dict[tuple, dict] = {}
    for record in records:
        key = (record["rater"], record["id"], record["metric"])
        by_question.setdefault(key, {})[record["model"]] = record["score"]

    for (_, _, metric), scores in by_question.items():
        if "base" not in scores or "finetuned" not in scores:
            continue
        bucket = outcome.setdefault(metric, {"finetuned": 0, "base": 0, "tie": 0})
        if scores["finetuned"] > scores["base"]:
            bucket["finetuned"] += 1
        elif scores["base"] > scores["finetuned"]:
            bucket["base"] += 1
        else:
            bucket["tie"] += 1
    return outcome


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--json", action="store_true", help="print the raw summary as JSON")
    args = parser.parse_args()

    files = args.files or sorted(
        path
        for path in EVAL_DIR.glob("blind_rating_*.csv")
        if path.name != KEY_FILE
    )
    if not files:
        print("no filled rating files found (expected eval/blind_rating_<name>.csv)", file=sys.stderr)
        return 1

    records: list[dict] = []
    for path in files:
        if path.name == KEY_FILE:
            continue
        records.extend(parse_scores(load_rows(path), path))
    if not records:
        print("the rating files exist but no scores are filled in", file=sys.stderr)
        return 1

    summary = summarise(records)
    pairwise_result = pairwise(records)
    result = {
        "raters": sorted({record["rater"] for record in records}),
        "judgements": len({(r["rater"], r["id"]) for r in records}),
        "summary": summary,
        "wins": pairwise_result,
    }

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(f"raters: {', '.join(result['raters'])}")
    print(f"judged answer pairs: {result['judgements']}\n")
    print("| Metric | Model | Mean (1-5) | n |")
    print("| --- | --- | --- | --- |")
    for metric_label, per_model in summary.items():
        for model, stats in per_model.items():
            print(f"| {metric_label} | {model} | {stats['mean']} | {stats['n']} |")
    print()
    for metric_label, bucket in pairwise_result.items():
        print(
            f"{metric_label}: fine-tuned higher in {bucket['finetuned']}, "
            f"base higher in {bucket['base']}, ties {bucket['tie']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

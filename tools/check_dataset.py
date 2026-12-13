#!/usr/bin/env python3
"""Check data/elon_qa.json before it is merged.

Catches the mistakes that actually happen when pairs are extracted from interview
transcripts: duplicates, answers that are really interviewer text, answers that are
too short, and splits that leak a source page across train and test.

Usage:
    python tools/check_dataset.py data/elon_qa.json
    python tools/check_dataset.py data/elon_qa.json --splits data/splits.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

MIN_QUESTION = 5
MAX_QUESTION = 500
MIN_ANSWER = 20
MAX_ANSWER = 1500
NEAR_DUPLICATE = 0.92

INTERVIEWER_MARKERS = (
    "interviewer",
    "lex fridman",
    "joe rogan",
    "khan academy",
    "audience",
    "moderator",
)

BROKEN = re.compile(r"\[(music|laughter|applause|inaudible|silence)[^\]]*\]", re.I)
# A question that hangs off whatever was on screen ("(refers to the sequence shown
# before) ...", "This is from ...") carries no subject in the text. Fine to train
# on in small amounts; unusable for evaluation, where it just adds noise.
META_QUESTION = re.compile(
    r"^\s*\(|^\s*(this|these|those)\s+is\b|\b(refers? to|shown|seen on|on screen)\b", re.I
)


def check_pair(index: int, pair: dict, errors: list[str], warnings: list[str]) -> None:
    where = f"pair {index}"

    if not isinstance(pair, dict):
        errors.append(f"{where}: not an object")
        return

    for key in ("question", "answer", "source"):
        if key not in pair:
            errors.append(f"{where}: missing {key!r}")
            return
        if not isinstance(pair[key], str):
            errors.append(f"{where}: {key!r} is not a string")
            return

    question = pair["question"].strip()
    answer = pair["answer"].strip()

    if not MIN_QUESTION <= len(question) <= MAX_QUESTION:
        errors.append(f"{where}: question length {len(question)} outside {MIN_QUESTION}-{MAX_QUESTION}")
    if not MIN_ANSWER <= len(answer) <= MAX_ANSWER:
        errors.append(f"{where}: answer length {len(answer)} outside {MIN_ANSWER}-{MAX_ANSWER}")
    if not pair["source"].startswith("http"):
        errors.append(f"{where}: source is not an absolute URL: {pair['source']!r}")

    lowered = answer.lower()
    for marker in INTERVIEWER_MARKERS:
        if lowered.startswith(marker) or f"{marker}:" in lowered[:40]:
            errors.append(f"{where}: interviewer text leaked into the answer ({marker!r})")
            break

    if answer.endswith("?"):
        warnings.append(f"{where}: answer ends with a question mark, check for leaked interviewer text")
    if BROKEN.search(question) or BROKEN.search(answer):
        warnings.append(f"{where}: contains a [music]/[laughter] style marker")
    if META_QUESTION.search(question):
        warnings.append(f"{where}: question points at whatever was on screen; unusable as an evaluation question")


def check_duplicates(pairs: list[dict], errors: list[str]) -> None:
    questions = [
        pair.get("question", "").strip().lower() for pair in pairs if isinstance(pair, dict)
    ]
    for text, count in Counter(questions).items():
        if count > 1 and text:
            errors.append(f"duplicate question x{count}: {text[:80]!r}")


def check_near_duplicates(pairs: list[dict], warnings: list[str]) -> None:
    seen: list[tuple[int, str]] = []
    for index, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            continue
        answer = pair.get("answer", "").strip()
        if not answer:
            continue
        for other_index, other in seen:
            ratio = difflib.SequenceMatcher(None, answer, other).ratio()
            if ratio >= NEAR_DUPLICATE:
                warnings.append(
                    f"pairs {other_index} and {index} look identical ({ratio:.2f}): {answer[:60]!r}"
                )
                break
        seen.append((index, answer))


def check_splits(pairs: list[dict], splits: dict, errors: list[str]) -> None:
    train = splits.get("train", [])
    val = splits.get("val", [])
    test = splits.get("test", [])

    for name, indices in (("train", train), ("val", val), ("test", test)):
        if not isinstance(indices, list):
            errors.append(f"splits.{name} is not a list")
            return
        for index in indices:
            if not isinstance(index, int) or not 0 <= index < len(pairs):
                errors.append(f"splits.{name} has an invalid index: {index!r}")

    overlap = (set(train) & set(test)) | (set(val) & set(test)) | (set(train) & set(val))
    if overlap:
        errors.append(f"indices appear in more than one split: {sorted(overlap)[:10]}")

    missing = set(range(len(pairs))) - set(train) - set(val) - set(test)
    if missing:
        errors.append(f"{len(missing)} pairs are in no split, first: {sorted(missing)[:10]}")

    # The split must be by source page: no source may appear on two sides.
    sources = {
        name: {
            pairs[i]["source"]
            for i in indices
            if isinstance(pairs[i], dict) and "source" in pairs[i]
        }
        for name, indices in (("train", train), ("val", val), ("test", test))
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = sources[a] & sources[b]
        if shared:
            errors.append(f"{a} and {b} share {len(shared)} source page(s): {sorted(shared)[:3]}")

    if len(test) < 50:
        errors.append(f"test split has {len(test)} pairs, the contract asks for at least 50")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--splits", type=Path, default=None)
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    try:
        pairs = json.loads(args.dataset.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"cannot read {args.dataset}: {exc}", file=sys.stderr)
        return 2

    if not isinstance(pairs, list) or not pairs:
        print("dataset must be a non-empty JSON array", file=sys.stderr)
        return 2

    for index, pair in enumerate(pairs):
        check_pair(index, pair, errors, warnings)

    check_duplicates(pairs, errors)
    check_near_duplicates(pairs, warnings)

    splits = None
    if args.splits:
        try:
            splits = json.loads(args.splits.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(f"cannot read {args.splits}: {exc}", file=sys.stderr)
            return 2
        check_splits(pairs, splits, errors)

    print(
        f"{args.dataset}: {len(pairs)} pairs, "
        f"{len({p.get('source') for p in pairs if isinstance(p, dict)})} sources"
    )
    if splits:
        print(
            "split: "
            f"train {len(splits.get('train', []))}, "
            f"val {len(splits.get('val', []))}, "
            f"test {len(splits.get('test', []))}"
        )

    for warning in warnings:
        print(f"WARN  {warning}")
    for error in errors:
        print(f"ERROR {error}")

    if errors:
        print(f"\n{len(errors)} error(s), {len(warnings)} warning(s)")
        return 1

    print(f"OK, {len(warnings)} warning(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

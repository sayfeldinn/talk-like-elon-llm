

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import (  # noqa: E402
    CANONICAL_HOST,
    ORIGINAL_HOST,
    fetch_all,
    is_elon,
    parse_turns,
    strip_notes,
)

MIN_SENTENCE = 15  # shorter sentences ("Yes.", "Right.") match too easily to be evidence
SPEAKER_LABEL = re.compile(r"\b[A-Z][A-Za-z.\-]+(?: [A-Z][A-Za-z.\-]+)?: ")


def norm(text: str) -> str:
    """Same text on both sides of the comparison: curly quotes, case, punctuation, spaces."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(text.split())


def load_transcripts(cache: Path) -> dict[str, list[tuple[str, str]]]:
    """Map each canonical source URL to its list of (speaker, normalized text) turns."""
    transcripts: dict[str, list[tuple[str, str]]] = {}
    for post in fetch_all(cache, refresh=False):
        source = post["link"].replace(ORIGINAL_HOST, CANONICAL_HOST)
        # Remove the same timestamps and stage notes the builder removes, or sentences
        # that contain "(35:00)" in the middle will never match.
        turns = [
            (speaker, norm(strip_notes(text)))
            for speaker, text in parse_turns(post["content"]["rendered"])
        ]
        transcripts[source] = turns
    return transcripts


def check_pair(pair: dict, turns: list[tuple[str, str]]) -> dict:
    result = {"leaks": [], "unverified": [], "labels": [], "question": None}

    for match in SPEAKER_LABEL.finditer(pair["answer"]):
        result["labels"].append(match.group(0).strip())

    for sentence in re.split(r"(?<=[.!?])\s+", pair["answer"].strip()):
        target = norm(sentence)
        if len(target) < MIN_SENTENCE:
            continue
        speakers = {speaker for speaker, text in turns if target in text}
        if any(is_elon(speaker) for speaker in speakers):
            continue  # found in Elon's words: verified
        if speakers:
            result["leaks"].append((sorted(speakers), sentence[:90]))
        else:
            result["unverified"].append(sentence[:90])

    question = norm(pair["question"])
    question_speakers = {speaker for speaker, text in turns if question and question in text}
    if not question_speakers:
        result["question"] = "question text not found in the transcript"
    elif all(is_elon(speaker) for speaker in question_speakers):
        result["question"] = "question was spoken by Elon, not by the interviewer"

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("data/raw"))
    parser.add_argument("--verbose", action="store_true", help="also print unverified sentences")
    args = parser.parse_args()

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    transcripts = load_transcripts(args.cache)

    clean = 0
    flagged = 0
    missing = 0
    for index, pair in enumerate(dataset):
        turns = transcripts.get(pair["source"])
        if turns is None:
            print(f"pair {index}: transcript not in cache ({pair['source']})")
            missing += 1
            continue

        result = check_pair(pair, turns)
        has_problem = result["leaks"] or result["labels"] or result["question"]

        if has_problem:
            flagged += 1
            print(f"pair {index}:")
            for speakers, text in result["leaks"]:
                print(f"  LEAK    spoken by {', '.join(speakers)}: {text!r}")
            for label in result["labels"]:
                print(f"  LABEL   speaker label inside answer: {label!r}")
            if result["question"]:
                print(f"  QUESTION {result['question']}")
        else:
            clean += 1

        if args.verbose:
            for text in result["unverified"]:
                print(f"pair {index}: UNVERIFIED {text!r}")

    print(f"\n{len(dataset)} pairs: {clean} clean, {flagged} flagged, {missing} missing transcript")
    if missing:
        return 2
    return 1 if flagged else 0


if __name__ == "__main__":
    raise SystemExit(main())
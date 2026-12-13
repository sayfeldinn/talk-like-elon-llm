

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

API = "https://public-api.wordpress.com/wp/v2/sites/elonmuskinterviews.wordpress.com/posts"
# 3205 is the "English" category: one post per English transcript.
ENGLISH_CATEGORY = 3205
CANONICAL_HOST = "elon-musk-interviews.com"
ORIGINAL_HOST = "elonmuskinterviews.wordpress.com"

SEED = 42
MIN_QUESTION = 10
MAX_QUESTION = 400
MIN_ANSWER = 60
MAX_ANSWER = 1200

SPEAKER_TAG = re.compile(r"<(strong|b)>\s*([^<:]{1,40}):\s*</\1>", re.I)
TIMESTAMP = re.compile(r"^\(\s*(?:…\s*)?\d{1,2}:\d{2}(?::\d{2})?\s*\)\s*")
BROKEN_MARKERS = re.compile(r"\((?:…\s*)?\d{1,2}:\d{2}(?::\d{2})?\)")
# Notes that describe the video, not Elon's words: "(35:00)", "(15:40 – 16:17)",
# "(Applause)", "(showing)". Removed from answers, questions and transcripts.
STAGE_NOTE = re.compile(
    r"\((?:…\s*)?\d{1,2}:\d{2}(?::\d{2})?(?:\s*[–-]\s*\d{1,2}:\d{2}(?::\d{2})?)?\s*\)"
    r"|\((?:applause|laughter|laughs?|showing[^)]*|cheering|inaudible|crosstalk|music|silence|reads? aloud[^)]*)\)",
    re.I,
)
# A speaker label hidden inside Elon's turn, e.g. "... Joe Rogan: But what ..."
HIDDEN_LABEL = re.compile(r"\b[A-Z][A-Za-z.\-]+(?: [A-Z][A-Za-z.\-]+)?: ")
# Editor's notes about a clip ("A documentary sequence about ...").
EDITOR_NOTE = re.compile(r"documentary sequence", re.I)
# Parenthetical stage note in the answer, e.g. "(to the person in charge of the screen)".
SCREEN_ANSWER = re.compile(r"\(to [^)]{0,120}\)", re.I)
# Questions that only make sense with the video on screen.
SCREEN_QUESTION = re.compile(r"^\s*this (is|was)\b|\b(shown|on screen)\b", re.I)
# "(…)" marks a gap in the transcript: the sentences on either side were joined by the source.
SPLICE_MARK = re.compile(r"\(…\)|\(\.\.\.\)")
STAGE_DIRECTION = re.compile(
    r"\[(?:music|laughter|applause|inaudible|silence|crosstalk|cheering)[^\]]*\]", re.I
)
# Conversational follow-ups that only make sense with the previous turn.
WEAK_QUESTION = re.compile(
    r"^(you mean|like what|such as|right\??$|okay\??$|and\?|so\?|what\?|why\?|really\??$)",
    re.I,
)


# --------------------------------------------------------------------------- #
# Fetch
# --------------------------------------------------------------------------- #
def fetch_page(page: int, cache: Path) -> list[dict]:
    cache_file = cache / f"page{page}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    url = (
        f"{API}?categories={ENGLISH_CATEGORY}&per_page=50&page={page}"
        "&_fields=id,title,link,date,content"
    )
    request = urllib.request.Request(url, headers={"User-Agent": "talk-like-elon-course-project/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        posts = json.load(response)
    cache.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(posts))
    time.sleep(1)  # be polite to a free public API
    return posts


def fetch_all(cache: Path, refresh: bool) -> list[dict]:
    posts: list[dict] = []
    page = 1
    while True:
        cache_file = cache / f"page{page}.json"
        if refresh and cache_file.exists():
            cache_file.unlink()
        try:
            batch = fetch_page(page, cache)
        except urllib.error.HTTPError as exc:
            if exc.code == 400:  # past the last page
                break
            raise
        if not batch:
            break
        posts.extend(batch)
        if len(batch) < 50:
            break
        page += 1
    return posts


# --------------------------------------------------------------------------- #
# Parse
# --------------------------------------------------------------------------- #
def clean_fragment(fragment: str) -> str:
    fragment = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", fragment, flags=re.S | re.I)
    fragment = re.sub(r"<br\s*/?>|</p>|</li>|</h[1-6]>", "\n", fragment, flags=re.I)
    fragment = re.sub(r"<[^>]+>", " ", fragment)
    fragment = html.unescape(fragment).replace("\u00ad", "")
    fragment = re.sub(r"\s+", " ", fragment)
    return fragment.strip()


def parse_turns(raw_html: str) -> list[tuple[str, str]]:
    """Split a transcript into (speaker, text) turns."""
    matches = list(SPEAKER_TAG.finditer(raw_html))
    turns: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw_html)
        text = clean_fragment(raw_html[match.end():end])
        if text:
            turns.append((match.group(2).strip(), text))
    return turns


def last_question(text: str) -> str | None:
    """The interviewer turn often ends with the actual question."""
    sentences = [part.strip() for part in re.split(r"(?<=\?)\s+", text) if part.strip()]
    if not sentences or not sentences[-1].endswith("?"):
        return None
    return sentences[-1]


def is_elon(speaker: str) -> bool:
    return "elon" in speaker.lower()


def strip_notes(text: str) -> str:
    """Remove timestamps and stage notes such as (Applause) from the middle of a text."""
    return re.sub(r"\s+", " ", STAGE_NOTE.sub(" ", text)).strip()


def extract_pairs(post: dict) -> list[dict]:
    source = post["link"].replace(ORIGINAL_HOST, CANONICAL_HOST)
    pairs: list[dict] = []
    turns = parse_turns(post["content"]["rendered"])

    for index in range(1, len(turns)):
        speaker, answer = turns[index]
        if not is_elon(speaker) or is_elon(turns[index - 1][0]):
            continue

        question = last_question(turns[index - 1][1])
        if question is None:
            continue
        question = strip_notes(question)
        question = re.sub(r"^\([^)]{0,120}\)\s*", "", question)  # leading "(repeating ...)" etc.

        answer = TIMESTAMP.sub("", answer)
        answer = STAGE_DIRECTION.sub(" ", answer)
        answer = BROKEN_MARKERS.sub(" ", answer)
        answer = strip_notes(answer)
        answer = HIDDEN_LABEL.split(answer, maxsplit=1)[0]  # cut where another speaker starts
        answer = re.sub(r"\s+", " ", answer).strip()

        if not (MIN_QUESTION <= len(question) <= MAX_QUESTION):
            continue
        if not (MIN_ANSWER <= len(answer) <= MAX_ANSWER):
            continue
        if STAGE_DIRECTION.search(question) or BROKEN_MARKERS.search(question):
            continue
        if WEAK_QUESTION.search(question.strip()):
            continue
        if SCREEN_QUESTION.search(question):
            continue
        if EDITOR_NOTE.search(answer) or SCREEN_ANSWER.search(answer):
            continue
        if SPLICE_MARK.search(answer):
            continue

        pairs.append({"question": question, "answer": answer, "source": source})

    return pairs


def dedupe(pairs: list[dict]) -> list[dict]:
    """One pair per question. Keep the longest answer, which carries the most style."""
    best: dict[str, dict] = {}
    for pair in pairs:
        key = hashlib.sha1(
            re.sub(r"\W+", " ", pair["question"].lower()).strip().encode()
        ).hexdigest()
        current = best.get(key)
        if current is None or len(pair["answer"]) > len(current["answer"]):
            best[key] = pair
    return sorted(best.values(), key=lambda p: (p["source"], p["question"]))


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
EXCLUDE_FILE = Path("data/test_exclusions.txt")


def norm_question(text: str) -> str:
    """Compare questions ignoring case, punctuation and spacing."""
    return " ".join(re.sub(r"\W+", " ", text.lower()).split())


def load_exclusions(path: Path) -> frozenset[str]:
    """Questions listed in data/test_exclusions.txt, one per line. Lines starting with # are notes."""
    if not path.exists():
        return frozenset()
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return frozenset(norm_question(line) for line in lines if line and not line.startswith("#"))


def make_splits(pairs: list[dict], seed: int = SEED) -> dict:
    """Split by source page, growing the test split until it has >= 50 pairs."""
    by_source: dict[str, list[int]] = {}
    for index, pair in enumerate(pairs):
        by_source.setdefault(pair["source"], []).append(index)

    sources = list(by_source)
    random.Random(seed).shuffle(sources)

    test: list[int] = []
    target_test = max(50, round(len(pairs) * 0.10))
    remaining = list(sources)
    while remaining and len(test) < target_test:
        test.extend(by_source[remaining.pop(0)])

    val: list[int] = []
    target_val = max(10, round(len(pairs) * 0.05))
    while remaining and len(val) < target_val:
        val.extend(by_source[remaining.pop(0)])

    train: list[int] = []
    for source in remaining:
        train.extend(by_source[source])

    return {
        "seed": seed,
        "train": sorted(train),
        "val": sorted(val),
        "test": sorted(test),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/elon_qa.json"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw"))
    parser.add_argument("--refresh", action="store_true", help="ignore the raw HTML cache")
    parser.add_argument("--dry-run", action="store_true", help="print stats, write nothing")
    args = parser.parse_args()

    posts = fetch_all(args.cache, args.refresh)
    print(f"transcripts fetched : {len(posts)}")

    every_pair = [pair for post in posts for pair in extract_pairs(post)]
    print(f"candidate pairs     : {len(every_pair)}")

    pairs = dedupe(every_pair)
    print(f"after dedupe        : {len(pairs)}")

    excluded = load_exclusions(EXCLUDE_FILE)
    pairs = [p for p in pairs if norm_question(p["question"]) not in excluded]
    print(f"excluded questions  : {len(excluded)} listed in {EXCLUDE_FILE}, now {len(pairs)} pairs")
    print(f"distinct sources    : {len({p['source'] for p in pairs})}")

    lengths = [len(p["answer"]) for p in pairs]
    print(
        "answer length       : "
        f"min {min(lengths)} | mean {sum(lengths) // len(lengths)} | max {max(lengths)}"
    )

    counts = Counter(p["source"] for p in pairs)
    print(f"pairs per interview : max {max(counts.values())} | median {sorted(counts.values())[len(counts) // 2]}")

    splits = make_splits(pairs)
    print(
        f"split               : train {len(splits['train'])} | "
        f"val {len(splits['val'])} | test {len(splits['test'])}"
    )
    if len(splits["test"]) < 50:
        print("WARNING: test split has fewer than 50 pairs, the contract asks for at least 50")

    if args.dry_run:
        print("dry run, nothing written")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(pairs, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    args.splits.write_text(json.dumps(splits, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out} and {args.splits}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
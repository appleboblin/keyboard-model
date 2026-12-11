"""Cleaning rules for the text that goes into the training shards.

Section 1.7 of ``docs/ml/CHAT_DATA.md`` in appleboblin/zhuyin-keyboard is the
spec: keep casing and punctuation, drop empty and duplicate lines, drop URLs,
emails, phone numbers, IP addresses and PII placeholders from chat text, strip
IRC timestamps and speaker names, and keep English.
"""

from __future__ import annotations

import re
from typing import Iterable

from .config import Source

URL_RE = re.compile(r"(?:https?://|ftp://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
PHONE_RE = re.compile(
    r"(?<![\w.])(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)[\s.\-]?)?"
    r"\d{3}[\s.\-]\d{3}[\s.\-]\d{4}(?![\w.])"
)
PLACEHOLDER_RE = re.compile(r"<[A-Z][A-Z0-9_]{2,}>")

TIMESTAMP_RE = re.compile(r"^\[\d{1,2}:\d{2}(?::\d{2})?\]\s*")
ACTION_RE = re.compile(r"^\*\s+(\S+)\s+(.*)$")
ANGLE_NICK_RE = re.compile(r"^<([^>]{1,64})>\s*(.*)$")
NICK_PREFIX_RE = re.compile(
    r"^([A-Za-z0-9_\-\[\]^{}|`\\]{1,64})\s*[,:]\s+(.*)$"
)
SPEAKER_LABEL_RE = re.compile(
    r"^\s*(?:USER|ASSISTANT|PROMPTER|HUMAN|BOT|SYSTEM)\s*:\s*", re.IGNORECASE
)
USER_MENTION_RE = re.compile(r"(?<![\w@])@[A-Za-z0-9_\-]{2,}")
SIGNATURE_RE = re.compile(
    r"(?:\s*(?:--|—|–|~{3,})\s*[A-Za-z][\w .'\-]{0,40})\s*$"
)
SYSTEM_RE = re.compile(
    r"^(?:has joined|has left|has quit|has parted|joined|left|quit|parted|"
    r"is now known as|changed the topic|sets mode|was kicked|has been kicked)\b",
    re.IGNORECASE,
)

# Distinctive English function words. Short lines are accepted on their script
# alone; longer ones need at least a few of these. It is a cheap heuristic, not
# a full language detector.
STOPWORDS = frozenset(
    """
    the be to of and a in that have it for not on with he as you do at this but
    his by from they we say her she or an will my one all would there their what
    so up out if about who get which go me when make can like time no just him
    know take people into year your good some could them see other than then now
    look only come its over think also back after use two how our work first well
    way even new want because any these give day most us is are was were has had
    did does don't i'm it's that's i'll you're we're they're isn't wasn't
    """.split()
)

MIN_CHARS = {"web": 200, "irc": 40, "transcript": 100, "oasst": 40, "forum": 100}
MAX_CHARS = 200_000


def contains_pii(text: str) -> bool:
    return bool(
        URL_RE.search(text)
        or EMAIL_RE.search(text)
        or IPV4_RE.search(text)
        or PHONE_RE.search(text)
        or PLACEHOLDER_RE.search(text)
    )


def looks_english(text: str) -> bool:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return False
    ascii_letters = sum(char.isascii() for char in letters)
    if ascii_letters / len(letters) < 0.95:
        return False
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())
    if len(words) < 8:
        return True
    hits = sum(word in STOPWORDS for word in words)
    return hits / len(words) >= 0.04


def _normalise(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = "".join(
        char
        for char in text
        if char == "\n" or char == "\t" or ord(char) >= 32
    )
    return text


def _dedupe_lines(lines: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    kept: list[str] = []
    for line in lines:
        line = line.strip()
        if not line or line in seen:
            continue
        seen.add(line)
        kept.append(line)
    return kept


def _remove_pii(text: str) -> str:
    for pattern in (URL_RE, EMAIL_RE, IPV4_RE, PHONE_RE):
        text = pattern.sub(" ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def clean_irc_lines(text: str) -> list[str]:
    """Turn an IRC channel-day into plain lines without nicks or timestamps."""
    raw_lines = text.split("\n")
    speakers: set[str] = set()
    for line in raw_lines:
        line = TIMESTAMP_RE.sub("", line.strip())
        match = ANGLE_NICK_RE.match(line)
        if match:
            speakers.add(match.group(1).lower())

    kept: list[str] = []
    for line in raw_lines:
        line = TIMESTAMP_RE.sub("", line.strip())
        if not line or line.startswith("***"):
            continue

        action = ACTION_RE.match(line)
        if action:
            rest = action.group(2).strip()
            if rest and not contains_pii(rest) and not SYSTEM_RE.match(rest):
                kept.append(rest)
            continue

        angle = ANGLE_NICK_RE.match(line)
        if angle:
            rest = angle.group(2).strip()
        else:
            prefix = NICK_PREFIX_RE.match(line)
            if prefix and prefix.group(1).lower() in speakers:
                rest = prefix.group(2).strip()
            else:
                rest = line

        addressed = NICK_PREFIX_RE.match(rest)
        if addressed and addressed.group(1).lower() in speakers:
            rest = addressed.group(2).strip()

        if not rest or contains_pii(rest) or SYSTEM_RE.match(rest):
            continue
        kept.append(rest)

    return [line for line in _dedupe_lines(kept) if looks_english(line)]


def _clean_web(text: str) -> str | None:
    if PLACEHOLDER_RE.search(text):
        return None
    lines = []
    for line in text.split("\n"):
        line = _remove_pii(line)
        if line:
            lines.append(line)
    cleaned = "\n".join(_dedupe_lines(lines))
    return cleaned or None


def _clean_irc(text: str) -> str | None:
    cleaned = "\n".join(clean_irc_lines(text))
    return cleaned or None


def _clean_transcript(text: str) -> str | None:
    if not looks_english(text):
        return None
    lines = []
    for line in text.split("\n"):
        if PLACEHOLDER_RE.search(line):
            # <PHONE_NUMBER> and similar markers must never be learned.
            continue
        line = _remove_pii(line)
        if line and looks_english(line):
            lines.append(line)
    cleaned = "\n".join(_dedupe_lines(lines))
    return cleaned or None


def _clean_forum(text: str) -> str | None:
    """Clean a Q&A or discussion document: no mentions or signatures."""
    lines = []
    for line in text.split("\n"):
        if PLACEHOLDER_RE.search(line):
            continue
        line = _remove_pii(line)
        line = USER_MENTION_RE.sub("", line)
        line = SIGNATURE_RE.sub("", line)
        line = re.sub(r"\s{2,}", " ", line).strip()
        if line and looks_english(line):
            lines.append(line)
    cleaned = "\n".join(_dedupe_lines(lines))
    return cleaned or None


def _clean_oasst(text: str) -> str | None:
    lines = []
    for line in text.split("\n"):
        line = SPEAKER_LABEL_RE.sub("", line.strip())
        if not line or contains_pii(line) or not looks_english(line):
            continue
        lines.append(line)
    cleaned = "\n".join(_dedupe_lines(lines))
    return cleaned or None


def clean_document(text: str, source: Source) -> str | None:
    """Clean one source document, or return ``None`` if it should be dropped."""
    text = _normalise(text)
    if not text.strip():
        return None

    if source.clean == "web":
        cleaned = _clean_web(text)
    elif source.clean == "irc":
        cleaned = _clean_irc(text)
    elif source.clean == "transcript":
        cleaned = _clean_transcript(text)
    elif source.clean == "oasst":
        cleaned = _clean_oasst(text)
    elif source.clean == "forum":
        cleaned = _clean_forum(text)
    else:  # pragma: no cover - config validation stops this
        raise ValueError(f"unknown clean mode {source.clean!r}")

    if cleaned is None:
        return None
    minimum = source.min_chars if source.min_chars is not None else MIN_CHARS[source.clean]
    maximum = source.max_chars if source.max_chars is not None else MAX_CHARS
    if len(cleaned) < minimum or len(cleaned) > maximum:
        return None
    return cleaned

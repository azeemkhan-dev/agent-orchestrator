"""Tokenization and chunking.

The tokenizer keeps identifiers whole *and* adds their parts, so `CVE-2021-44228`, `IL-6`
and `TP53` match exactly while `IL 6` still matches `IL-6`. Plain words get a light
suffix stemmer so "cells" matches "cell".
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*")
_SPLIT = re.compile(r"[-_./]")

# Queries that contain an acronym (DNA, HIV) or an alphanumeric ID (TP53, IL-6, p53, CVE-...).
ACRONYM_OR_ID = re.compile(
    r"\b(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Za-z])[A-Za-z0-9][A-Za-z0-9-]*\b"
    r"|\b[A-Z]{2,}s?\b"
)

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers herself him himself his how i if in into is it
    its itself just me more most my myself no nor not now of off on once only or other our ours
    ourselves out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up very was we were
    what when where which while who whom why will with would you your yours yourself
    yourselves""".split()
)


def stem(word: str) -> str:
    """A deliberately small suffix stripper (plural and common verb endings)."""
    if len(word) <= 4 or not word.isalpha():
        return word
    for suffix, replacement in (
        ("ies", "y"), ("sses", "ss"), ("ing", ""), ("edly", ""), ("ed", ""),
        ("es", ""), ("s", ""),
    ):
        if word.endswith(suffix) and not word.endswith("ss"):
            base = word[: -len(suffix)] + replacement
            if len(base) >= 3:
                return base
    return word


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN.finditer(text):
        token = match.group().lower()
        if _SPLIT.search(token):
            tokens.append(token)  # the identifier as written
            tokens.extend(stem(p) for p in _SPLIT.split(token) if p and p not in STOPWORDS)
        elif token not in STOPWORDS:
            tokens.append(stem(token))
    return tokens


def has_acronym_or_id(text: str) -> bool:
    return ACRONYM_OR_ID.search(text) is not None


def chunk_words(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    """Split text into overlapping windows of `size` words."""
    if size <= overlap:
        raise ValueError("chunk size must be larger than the overlap")
    words = text.split()
    if len(words) <= size:
        return [text.strip()] if text.strip() else []
    step = size - overlap
    return [" ".join(words[i : i + size]) for i in range(0, len(words) - overlap, step)]

"""Text utilities: normalization, tokenization, light stemming, sentences, numbers."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been before
    being below between both but by can could did do does doing done down during each either
    else etc few for from further get gets got had has have having he her here hers him his how
    i if in into is it its itself just let me might more most must my myself no nor not now of
    off on once only or other our ours out over own please same shall she should so some such
    than that the their theirs them then there these they this those through to too under
    until up us very was we were what when where which while who whom whose why will with
    would yes yet you your yours yourself
    hi hello thanks thank regards kindly however therefore unfortunately currently simply
    really actually basically still ok okay
    """.split()
)

# Words that flip the polarity of a claim. "no" is deliberately excluded because it
# mostly appears in non-polar phrases such as "no longer".
NEGATIONS = frozenset({"not", "never", "nor", "neither"})

_NUMBER_WORDS = {
    "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "fifteen": "15", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "ninety": "90", "hundred": "100",
}

_CONTRACTIONS = [
    (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcannot\b"), "can not"),
    (re.compile(r"n't\b"), " not"),
]

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.:][0-9]+)*")
_NUMBER_RE = re.compile(r"\d+(?:[.,:/]\d+)*")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")

# Longest suffix first. (suffix, replacement)
_SUFFIXES = (
    ("ication", "ify"),
    ("ingly", ""),
    ("ally", "al"),
    ("able", ""),
    ("ible", ""),
    ("ies", "y"),
    ("ied", "y"),
    ("ing", ""),
    ("ly", ""),
    ("ed", ""),
    ("es", ""),
    ("s", ""),
)


def normalize(text: str) -> str:
    text = text.lower().replace("’", "'").replace("‘", "'")
    for pattern, repl in _CONTRACTIONS:
        text = pattern.sub(repl, text)
    return text


def stem(word: str) -> str:
    """Tiny suffix stemmer: enough to match manually/manual, withdrawals/withdrawal."""
    if len(word) <= 3 or not word.isalpha():
        return word
    for suffix, repl in _SUFFIXES:
        if not word.endswith(suffix) or len(word) - len(suffix) < 3:
            continue
        if suffix == "s" and (word.endswith("ss") or word.endswith("us")):
            continue
        word = word[: -len(suffix)] + repl
        break
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


def raw_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(normalize(text))


def content_tokens(text: str) -> list[str]:
    """Stemmed tokens with stopwords removed (order preserved, duplicates kept)."""
    out = []
    for tok in raw_tokens(text):
        if tok in STOPWORDS or (len(tok) == 1 and not tok.isdigit()):
            continue
        out.append(stem(tok))
    return out


def content_set(text: str) -> set[str]:
    return set(content_tokens(text))


def unique_in_order(items) -> list:
    return list(dict.fromkeys(items))


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_RE.split(text.strip())]
    return [p for p in parts if p]


def extract_numbers(text: str) -> set[str]:
    lowered = normalize(text)
    nums = {m.group(0).replace(",", "") for m in _NUMBER_RE.finditer(lowered)}
    for word in re.findall(r"[a-z]+", lowered):
        if word in _NUMBER_WORDS:
            nums.add(_NUMBER_WORDS[word])
    return nums


def has_negation(text: str) -> bool:
    return any(tok in NEGATIONS for tok in raw_tokens(text))

"""Uzbek text normalization and keyword extraction utilities."""

from __future__ import annotations

import re

_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff\u00ad]")
_APOSTROPHE_RE = re.compile(r"[’ʼʻ‘`´ʹˈ′]")
_PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)

_NEW_LATIN_MAP: dict[str, str] = {
    "ç": "ch",
    "Ç": "Ch",
    "ş": "sh",
    "Ş": "Sh",
    "ö": "o'",
    "Ö": "O'",
    "ğ": "g'",
    "Ğ": "G'",
}

_CYRILLIC_TO_LATIN: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo",
    "ж": "j", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "x", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sh",
    "ъ": "'", "ы": "i", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h",
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Е": "E", "Ё": "Yo",
    "Ж": "J", "З": "Z", "И": "I", "Й": "Y", "К": "K", "Л": "L", "М": "M",
    "Н": "N", "О": "O", "П": "P", "Р": "R", "С": "S", "Т": "T", "У": "U",
    "Ф": "F", "Х": "X", "Ц": "Ts", "Ч": "Ch", "Ш": "Sh", "Щ": "Sh",
    "Ъ": "'", "Ы": "I", "Ь": "", "Э": "E", "Ю": "Yu", "Я": "Ya",
    "Ў": "O'", "Қ": "Q", "Ғ": "G'", "Ҳ": "H",
}

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "uchun",
        "va",
        "bilan",
        "ayrim",
        "ham",
        "bu",
        "esa",
        "yoki",
        "shu",
        "o'z",
        "bir",
        "har",
        "barcha",
        "bo'yicha",
        "haqida",
        "deb",
        "deya",
        "edi",
        "ekan",
        "hali",
        "endi",
        "yana",
        "boshqa",
        "qaysi",
        "nima",
    }
)


def norm_apos(text: str) -> str:
    """Normalize all apostrophe-like characters (‘ ’ ʻ ʼ ` ´ ′ ʹ ˈ) to ASCII '."""
    if not text:
        return ""
    return _APOSTROPHE_RE.sub("'", text)


def normalize_uz(text: str) -> str:
    """Normalize Uzbek text across new/old Latin, Cyrillic, apostrophes, and spaces."""
    if not text:
        return ""

    cleaned = _INVISIBLE_RE.sub("", text)
    cleaned = norm_apos(cleaned)

    out: list[str] = []
    for ch in cleaned:
        if ch in _NEW_LATIN_MAP:
            out.append(_NEW_LATIN_MAP[ch])
        elif ch in _CYRILLIC_TO_LATIN:
            out.append(_CYRILLIC_TO_LATIN[ch])
        else:
            out.append(ch)

    return " ".join("".join(out).split())


def query_variants(q: str) -> list[str]:
    """Return unique search query variants: [with ', without ', with ʻ]."""
    base = normalize_uz(q)
    if not base:
        return []
    variants = [base, " ".join(base.replace("'", "").split()), base.replace("'", "\u02bb")]
    return list(dict.fromkeys(v for v in variants if v))


def uz_stem(word: str, n: int = 6) -> str:
    """Prefix stemmer for Uzbek words: normalize apostrophe, lowercase, first n chars."""
    w = norm_apos(word).lower().strip("'")
    return w[:n] if len(w) > n else w


def extract_keywords(text: str, max_words: int = 6) -> list[str]:
    """Extract informative lowercase keywords from normalized Uzbek text."""
    normalized = normalize_uz(text).lower()
    no_punct = _PUNCT_RE.sub(" ", normalized)
    words: list[str] = []
    seen: set[str] = set()
    for token in no_punct.split():
        word = token.strip("'")
        if len(word) < 3 or word in _STOP_WORDS or word in seen:
            continue
        seen.add(word)
        words.append(word)
        if len(words) >= max_words:
            break
    return words


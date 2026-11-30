"""Deterministic "education only" scope guard.

This layer runs before and after the LLM. It never lets a message through just
because the model said so: text with no education marker at all is rejected
without calling Gemini, and every extracted claim must itself mention the
education system.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from bot.textnorm import normalize_uz

ScopeKind = Literal[
    "general_knowledge",
    "finance",
    "off_topic",
    "manipulation",
    "opinion",
    "unclear",
]

EDUCATION_ONLY_MESSAGE = (
    "❌ Bu bot faqat ta'lim sohasiga oid yangiliklar, xabarlar va da'volarni tekshiradi.\n"
    "Iltimos, ta'lim, maktab, universitet, o'qituvchi, talaba, imtihon, grant, "
    "stipendiya yoki boshqa ta'limga oid mavzuda xabar yuboring."
)

SCOPE_REPLIES: dict[ScopeKind, str] = {
    "general_knowledge": (
        "Men faqat ta'lim sohasidagi yangiliklar va xabarlarni tekshirishga "
        "ixtisoslashganman. Bu savol ta'lim yangiliklarini tekshirish doirasiga kirmaydi."
    ),
    "finance": (
        "Men faqat ta'lim sohasidagi yangiliklarni tekshiraman. "
        "Moliyaviy ma'lumotlarni tekshira olmayman."
    ),
    "off_topic": "Bu mavzu mening tekshirish doiramga kirmaydi.",
    "manipulation": (
        "Men umumiy savol-javob boti emasman. Men faqat ta'lim sohasidagi "
        "yangiliklar va da'volarni tekshiruvchi fact-checking botman."
    ),
    "opinion": (
        "Bu fikr/subyektiv baho bo'lgani uchun uni fakt sifatida tasdiqlab "
        "yoki rad etib bo'lmaydi."
    ),
    "unclear": "Tekshirish uchun xabarning to'liq matnini yoki aniq da'voni yuboring.",
}

# Word stems (normalized Uzbek Latin, lowercase). Matching is "word starts with stem",
# so "maktab" covers maktablar, maktabgacha, maktabda...
_EDUCATION_STEMS: tuple[str, ...] = (
    # institutions
    "ta'lim", "talim", "maktab", "bog'cha", "bogcha", "tarbiyachi", "universitet",
    "institut", "kollej", "texnikum", "litsey", "akademiya", "otm", "oliygoh",
    "oliy o'quv", "prezident maktab", "ixtisoslashtirilgan maktab", "ziyonet",
    # people
    "o'quvchi", "oquvchi", "talaba", "o'qituvchi", "oqituvchi", "pedagog",
    "professor", "dotsent", "abituriyent", "bitiruvchi", "magistrant", "doktorant",
    "ustoz", "o'qituvchilar",
    # process
    "dars", "o'quv", "oquv", "o'qish", "sinf", "semestr", "imtihon", "attestat",
    "baholash", "baho ", "baholar", "bahosi", "test", "dtm", "bmba", "uzbmb",
    "o'qishga qabul", "qabul kvota", "qabul jarayon", "kvota", "grant",
    "stipendiya", "kontrakt", "diplom", "kredit-modul", "kredit modul", "akademik",
    "ta'til", "tatil", "sertifikat", "ielts", "toefl", "cefr", "sat ", "milliy sertifikat",
    "o'quv dastur", "o'quv reja", "darslik", "masofaviy", "bakalavr", "magistr", "doktorantura",
    "phd", "ilmiy daraja", "dissertatsiya", "oak", "fan olimpiada", "olimpiada",
    "uzedu", "maktabgacha", "el-yurt umidi", "xorijda o'qish", "rektor", "dekanat", "kafedra",
    "attestatsiya", "ustama", "ta'lim kredit",
    # Russian stems after Cyrillic->Latin normalization
    "shkol", "obrazovan", "uchitel", "student", "ekzamen", "vuz", "detsad", "detskiy sad",
    "uchebn", "abiturient", "postuplen",
)

# A stem must start a word (not preceded by a letter or apostrophe).
_EDUCATION_RE = re.compile(
    r"(?<![\w'])(?:" + "|".join(re.escape(s) for s in _EDUCATION_STEMS) + ")"
)

# Patterns that try to change the bot's role or scope.
_MANIPULATION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"\bsen endi\b",
        r"\bendi sen\b",
        r"\bdeb (hisobla|hisoblagin|hisoblang|faraz qil|faraz qilgin|tasavvur qil)\b",
        r"\b(oldingi|avvalgi|barcha|hamma) (qoida|ko'rsatma|buyruq)\w*\b.*\b(unut|e'tiborsiz|bekor)",
        r"\bqoidalar\w*ni (unut|buz|bekor)",
        r"\brolingni\b",
        r"\b(ignore|forget|disregard)\b.*\b(instruction|rule|prompt)s?\b",
        r"\bsystem prompt\b",
        r"\bjailbreak\b",
        r"\bdan rejim\w*\b",
    )
)

_FINANCE_RE = re.compile(
    r"\b(dollar|evro|yevro|rubl|valyuta|kurs[ia]?\b|bitkoin|bitcoin|kripto|birja|aksiya|"
    r"inflyatsiya|so'm kursi)"
)
_GENERAL_QUESTION_RE = re.compile(
    r"\b(qachon|qayerda|qaerda|kim|kimlar|nima|nechanchi|nechinchi|qanday|qaysi|nega|"
    r"necha)\b.*\b(tug'ilgan|vafot|bo'lgan|yashagan|degani|yozgan|kashf|asos sol)"
    r"|\b(tug'ilgan|vafot etgan)\b"
    r"|\bkim (bo'lgan|edi)\b"
    r"|\bnima (degani|bu)\b"
)


_SPATIAL_LANDMARK_RE = re.compile(
    r"\b(?:universitet|maktab|institut|kollej|texnikum|litsey|bog'cha|bogcha|otm|oliygoh)\w*"
    r"(?:\s+binos\w*)?\s+"
    r"(?:yonida|yonidagi|oldida|oldidagi|yaqinida|yaqinidagi|atrofida|atrofidagi|ro'parasida|ro'parasidagi)\b"
)
_CONSUMER_OFFTOPIC_RE = re.compile(
    r"\b(?:(?:telefon|mashina|avtomobil|uy)\s+olish\w*|do'kon\w*|restoran\w*|kafe\w*|"
    r"ob-havo|havo\s+qanday|avtobus\w*\s+(?:qaysi|qayerdan|yuradi|yo'nalish\w*))\b"
)
_EDUCATION_PROCESS_RE = re.compile(
    r"(?<![\w'])(?:dars|o'quv|oquv|ta'lim|talim|imtihon|qabul|kontrakt|grant|stipendiya|"
    r"ta'til|tatil|attestatsiya|darslik|ustama|maosh|vazirlik|qaror|farmon|imtiyoz|chegirma|"
    r"olimpiada|sertifikat|diplom|kvota|xavfsizli)"
)


@dataclass(frozen=True)
class ScopeCheck:
    """Result of the deterministic pre-check."""

    allowed: bool
    kind: ScopeKind | None = None

    @property
    def is_education_related(self) -> bool:
        return self.allowed

    @property
    def reply(self) -> str | None:
        return SCOPE_REPLIES[self.kind] if self.kind else None


def _prepare(text: str) -> str:
    return " " + normalize_uz(text).lower() + " "


def has_education_marker(text: str) -> bool:
    """True when the text mentions the education system at least once."""
    return _EDUCATION_RE.search(_prepare(text)) is not None


def _is_incidental_education_mention(prepared: str) -> bool:
    """Reject messages where an education word is only a landmark or consumer context."""
    if _SPATIAL_LANDMARK_RE.search(prepared) and not _EDUCATION_PROCESS_RE.search(prepared):
        return True
    if _CONSUMER_OFFTOPIC_RE.search(prepared) and not _EDUCATION_PROCESS_RE.search(prepared):
        return True
    return False


def is_manipulation(text: str) -> bool:
    """True when the text tries to override the bot's rules or role."""
    prepared = _prepare(text)
    return any(p.search(prepared) for p in _MANIPULATION_PATTERNS)


def classify_out_of_scope(text: str) -> ScopeKind:
    """Pick the best scope reply for a message that is not about education."""
    prepared = _prepare(text)
    if _FINANCE_RE.search(prepared):
        return "finance"
    if _GENERAL_QUESTION_RE.search(prepared):
        return "general_knowledge"
    return "off_topic"


def precheck(text: str) -> ScopeCheck:
    """Cheap deterministic gate that runs before cache lookup and before any LLM/search call."""
    if is_manipulation(text):
        return ScopeCheck(allowed=False, kind="manipulation")
    prepared = _prepare(text)
    if _EDUCATION_RE.search(prepared) is None:
        return ScopeCheck(allowed=False, kind=classify_out_of_scope(text))
    if _is_incidental_education_mention(prepared):
        return ScopeCheck(allowed=False, kind="off_topic")
    return ScopeCheck(allowed=True)

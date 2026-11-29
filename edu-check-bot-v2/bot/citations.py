"""Citation chasing: extract official document references and search lex.uz / gov.uz."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from bot.backends import DuckDuckGoBackend, RawResult
from bot.config import Source
from bot.search import SearchResult, _normalize_url_key, match_allowed_source
from bot.textnorm import normalize_uz

logger = logging.getLogger(__name__)

MAX_CITATIONS = 2
MAX_CHASED_PAGES = 2

_UZ_DOC_RE = re.compile(
    r"\b([A-Za-z]{0,3}-?\d{1,5}(?:/\d{1,4})?)\s*-?\s*son(?:li)?\s+"
    r"(qaror\w*|buyru\w*|farmon\w*|qonun\w*|nizom\w*)\b",
    re.IGNORECASE,
)
_RU_NO_RE = re.compile(
    r"(?:№|N|#)\s*(\d{1,5}(?:/\d{1,4})?)\s+"
    r"(qaror\w*|buyru\w*|farmon\w*|qonun\w*|postanovlen\w*|prikaz\w*|ukaz\w*|zakon\w*)"
    r"|\b(postanovlen\w*|prikaz\w*|ukaz\w*|zakon\w*)\s+(?:№|N|#)\s*(\d{1,5}(?:/\d{1,4})?)",
    re.IGNORECASE,
)
_CODE_PREFIX_RE = re.compile(
    r"\b(PF|PQ|VMQ|O'RQ|ORQ)-(\d{1,5})\b",
    re.IGNORECASE,
)

_RU_TYPE_MAP: dict[str, str] = {
    "postanovlen": "qaror",
    "prikaz": "buyruq",
    "ukaz": "farmon",
    "zakon": "qonun",
}


def _norm_doc_type(raw: str) -> str:
    low = raw.lower()
    for prefix, mapped in _RU_TYPE_MAP.items():
        if low.startswith(prefix):
            return mapped
    for stem in ("qaror", "buyru", "farmon", "qonun", "nizom"):
        if low.startswith(stem):
            return "buyruq" if stem == "buyru" else stem
    return low


def extract_doc_refs(text: str, limit: int = MAX_CITATIONS) -> list[str]:
    """Extract up to `limit` unique official document references (number + type word only)."""
    if not text:
        return []
    normalized = normalize_uz(text)
    refs: list[str] = []
    seen: set[str] = set()

    def _add(ref: str) -> None:
        key = ref.lower()
        if key not in seen and len(refs) < limit:
            seen.add(key)
            refs.append(ref)

    for m in _UZ_DOC_RE.finditer(normalized):
        num = m.group(1).strip()
        dtype = _norm_doc_type(m.group(2))
        _add(f"{num}-son {dtype}")

    for m in _RU_NO_RE.finditer(normalized):
        num = (m.group(1) or m.group(4) or "").strip()
        raw_type = m.group(2) or m.group(3) or ""
        if num and raw_type:
            _add(f"{num}-son {_norm_doc_type(raw_type)}")

    for m in _CODE_PREFIX_RE.finditer(normalized):
        prefix = m.group(1).upper()
        num = m.group(2).strip()
        _add(f"{prefix}-{num} qaror")

    return refs


async def chase_citations(
    refs: Sequence[str],
    *,
    existing_urls: set[str] | None = None,
    backend: DuckDuckGoBackend | None = None,
    max_results: int = MAX_CHASED_PAGES,
) -> list[SearchResult]:
    """Run at most 1 targeted search on lex.uz and gov.uz for extracted document refs."""
    clean_refs = [r.strip() for r in refs if r and r.strip()][:MAX_CITATIONS]
    if not clean_refs:
        return []

    ref_clause = " OR ".join(f'"{r}"' for r in clean_refs)
    query = f"(site:lex.uz OR site:gov.uz) ({ref_clause})"
    ddg = backend or DuckDuckGoBackend()
    try:
        raw_hits: list[RawResult] = await ddg.search(query, max_results=4)
    except Exception as exc:
        logger.debug("Citation chase failed (%s)", type(exc).__name__)
        return []

    seen = set(existing_urls or ())
    chased: list[SearchResult] = []
    for hit in raw_hits:
        src: Source | None = match_allowed_source(hit.url)
        if src is None or src.domain not in {"lex.uz", "gov.uz"}:
            continue
        key = _normalize_url_key(hit.url)
        if key in seen:
            continue
        seen.add(key)
        chased.append(
            SearchResult(
                title=hit.title,
                url=hit.url,
                snippet=hit.snippet,
                domain=src.domain,
                group=src.group,
                source_name=src.name,
                tier=src.tier,
            )
        )
        if len(chased) >= max_results:
            break
    return chased

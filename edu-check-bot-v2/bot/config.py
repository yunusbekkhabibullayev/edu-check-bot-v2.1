"""Configuration and allowed source definitions for edu-check-bot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv

SourceGroup = Literal["official", "media", "aggregator", "encyclopedia", "web"]

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GEMINI_TIMEOUT_SECONDS = 25
DEFAULT_MAX_LISTING_PAGES = 4
DEFAULT_LISTING_CACHE_MINUTES = 10
DEFAULT_MAX_SELECTED_RESULTS = 10
DEFAULT_MAX_PER_DOMAIN = 2
DEFAULT_MAX_PAGE_CHARS = 6000
DEFAULT_SEARCH_BACKENDS: tuple[str, ...] = ("ddg",)
DEFAULT_GROUNDING_MAX_QUERIES_PER_CHECK = 5
DEFAULT_ENABLE_CITATION_CHASING = True

DEFAULT_AGGREGATOR_DOMAINS: tuple[str, ...] = (
    "talimxabarlari.uz",
    "infoedu.uz",
    "oliygoh.uz",
    "bilimlar.uz",
    "sinovtest.uz",
    "abt.uz",
    "mentalaba.uz",
)

MIN_SCORE_BY_TIER: dict[int, float] = {
    1: 0.10,
    2: 0.10,
    3: 0.15,
    4: 0.25,
    5: 0.30,
}


@dataclass(frozen=True)
class Source:
    """An allowed source.

    tier: lower is more trustworthy.
      1 - ministry / agency pages on gov.uz
      2 - official legal database (lex.uz)
      3 - other official education institutions
      4 - state news agency
      5 - national media
    """

    name: str
    domain: str
    group: SourceGroup
    path_prefix: str | None = None
    category_urls: tuple[str, ...] = ()
    tier: int = 5


ALLOWED_SOURCES: tuple[Source, ...] = (
    # Official sources: ministries, president, government, legal DB, agencies & universities
    Source(
        name="Oliy ta'lim, fan va innovatsiyalar vazirligi",
        domain="gov.uz",
        path_prefix="/oz/edu",
        group="official",
        tier=1,
    ),
    Source(
        name="Maktabgacha va maktab ta'limi vazirligi",
        domain="gov.uz",
        path_prefix="/oz/uzedu",
        group="official",
        tier=1,
    ),
    Source(
        name="Bilim va malakalarni baholash agentligi",
        domain="gov.uz",
        path_prefix="/oz/uzbmb",
        group="official",
        tier=1,
    ),
    Source(
        name="O'zbekiston Respublikasi Hukumati (hujjatlar)",
        domain="gov.uz",
        path_prefix="/oz/documents",
        group="official",
        tier=1,
    ),
    Source(
        name="O'zbekiston Respublikasi Prezidentining rasmiy veb-sayti",
        domain="president.uz",
        group="official",
        tier=1,
    ),
    Source(name="LexUZ (qonunchilik bazasi)", domain="lex.uz", group="official", tier=2),
    Source(name="Oliy attestatsiya komissiyasi", domain="oak.uz", group="official", tier=3),
    Source(name="O'zbekiston Fanlar akademiyasi", domain="academy.uz", group="official", tier=3),
    Source(name="My.uzedu.uz", domain="my.uzedu.uz", group="official", tier=3),
    Source(name="ZiyoNET", domain="ziyonet.uz", group="official", tier=3),
    Source(name="Avloniy instituti", domain="avloniy.uz", group="official", tier=3),
    # Official university websites
    Source(name="O'zbekiston Milliy universiteti (O'zMU)", domain="nuu.uz", group="official", tier=3),
    Source(name="Toshkent davlat texnika universiteti (TDTU)", domain="tdtu.uz", group="official", tier=3),
    Source(name="Toshkent axborot texnologiyalari universiteti (TATU)", domain="tuit.uz", group="official", tier=3),
    Source(name="Samarqand davlat universiteti (SamDU)", domain="samdu.uz", group="official", tier=3),
    Source(name="Toshkent davlat yuridik universiteti (TDYU)", domain="tsul.uz", group="official", tier=3),
    Source(name="Toshkent davlat iqtisodiyot universiteti (TDIU)", domain="tsue.uz", group="official", tier=3),
    # Media sources
    Source(name="O'zA", domain="uza.uz", group="media", tier=4),
    Source(
        name="Kun.uz",
        domain="kun.uz",
        group="media",
        category_urls=("https://kun.uz/news/category/talim",),
    ),
    Source(
        name="Daryo.uz",
        domain="daryo.uz",
        group="media",
        category_urls=("https://daryo.uz/category/talim/",),
    ),
    Source(name="Gazeta.uz", domain="gazeta.uz", group="media"),
    Source(name="Qalampir.uz", domain="qalampir.uz", group="media"),
    Source(name="Xabar.uz", domain="xabar.uz", group="media"),
)


def _require_env(name: str) -> str:
    """Return a non-empty environment variable or raise ValueError."""
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(
            f"Majburiy muhit o'zgaruvchisi topilmadi: {name}. "
            f".env faylida {name} qiymatini kiriting."
        )
    return value


def _parse_positive_int(name: str, default: int) -> int:
    """Parse a positive integer environment variable with a default."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} butun son bo'lishi kerak, olingan qiymat: {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} musbat son bo'lishi kerak, olingan qiymat: {value}")
    return value


def get_positive_env_int(name: str, default: int) -> int:
    """Lenient variant for module-level knobs: invalid values fall back to default."""
    raw = os.getenv(name, "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return default


def get_env_bool(name: str, default: bool = True) -> bool:
    """Parse a boolean environment variable with a default."""
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def get_search_backends(raw: str | None = None) -> tuple[str, ...]:
    """Parse SEARCH_BACKENDS env var (e.g. 'gemini_grounding,ddg') into an ordered tuple."""
    val = (os.getenv("SEARCH_BACKENDS", "") if raw is None else raw).strip()
    if not val:
        return DEFAULT_SEARCH_BACKENDS
    parts = [p.strip().lower() for p in val.split(",") if p.strip()]
    valid = [p for p in dict.fromkeys(parts) if p in {"ddg", "gemini_grounding"}]
    return tuple(valid) or DEFAULT_SEARCH_BACKENDS


def get_aggregator_domains() -> frozenset[str]:
    """Load aggregator domains from AGGREGATOR_DOMAINS_FILE or AGGREGATOR_DOMAINS env."""
    domains = set(DEFAULT_AGGREGATOR_DOMAINS)
    env_list = os.getenv("AGGREGATOR_DOMAINS", "").strip()
    if env_list:
        domains.update(d.strip().lower() for d in env_list.split(",") if d.strip())
    file_path = os.getenv("AGGREGATOR_DOMAINS_FILE", "").strip()
    if file_path and os.path.isfile(file_path):
        with open(file_path, encoding="utf-8") as fh:
            for line in fh:
                item = line.strip().lower()
                if item and not item.startswith("#"):
                    domains.add(item)
    return frozenset(domains)


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    telegram_bot_token: str
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    groq_api_key: str = ""
    groq_model: str = DEFAULT_GROQ_MODEL
    max_results_per_query: int = 8
    daily_limit_per_user: int = 20
    daily_llm_limit_per_user: int = 60
    rate_limit_per_minute: int = 6
    max_claims: int = 3
    cache_ttl_hours: int = 6
    gemini_timeout_seconds: int = DEFAULT_GEMINI_TIMEOUT_SECONDS
    max_listing_pages: int = DEFAULT_MAX_LISTING_PAGES
    listing_cache_minutes: int = DEFAULT_LISTING_CACHE_MINUTES
    max_selected_results: int = DEFAULT_MAX_SELECTED_RESULTS
    max_page_chars: int = DEFAULT_MAX_PAGE_CHARS
    search_backends: tuple[str, ...] = DEFAULT_SEARCH_BACKENDS
    grounding_max_queries_per_check: int = DEFAULT_GROUNDING_MAX_QUERIES_PER_CHECK
    enable_open_web_search: bool = True
    enable_wikipedia_search: bool = True
    enable_citation_chasing: bool = DEFAULT_ENABLE_CITATION_CHASING
    db_path: str = "edu_check.db"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env_path: str | None = None) -> Settings:
        """Load and validate settings from .env and environment variables."""
        load_dotenv(dotenv_path=env_path)

        log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"
        if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            raise ValueError(f"LOG_LEVEL noto'g'ri: {log_level!r}")

        return cls(
            telegram_bot_token=_require_env("TELEGRAM_BOT_TOKEN"),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL,
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip()
            or os.getenv("GROK_API_KEY", "").strip(),
            groq_model=os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL,
            max_results_per_query=_parse_positive_int("MAX_RESULTS_PER_QUERY", 8),
            daily_limit_per_user=_parse_positive_int("DAILY_LIMIT_PER_USER", 20),
            daily_llm_limit_per_user=_parse_positive_int("DAILY_LLM_LIMIT_PER_USER", 60),
            rate_limit_per_minute=_parse_positive_int("RATE_LIMIT_PER_MINUTE", 6),
            max_claims=_parse_positive_int("MAX_CLAIMS", 3),
            cache_ttl_hours=_parse_positive_int("CACHE_TTL_HOURS", 6),
            gemini_timeout_seconds=_parse_positive_int(
                "GEMINI_TIMEOUT_SECONDS", DEFAULT_GEMINI_TIMEOUT_SECONDS
            ),
            max_listing_pages=_parse_positive_int("MAX_LISTING_PAGES", DEFAULT_MAX_LISTING_PAGES),
            listing_cache_minutes=_parse_positive_int(
                "LISTING_CACHE_MINUTES", DEFAULT_LISTING_CACHE_MINUTES
            ),
            max_selected_results=_parse_positive_int(
                "MAX_SELECTED_RESULTS", DEFAULT_MAX_SELECTED_RESULTS
            ),
            max_page_chars=_parse_positive_int("MAX_PAGE_CHARS", DEFAULT_MAX_PAGE_CHARS),
            search_backends=get_search_backends(),
            grounding_max_queries_per_check=_parse_positive_int(
                "GROUNDING_MAX_QUERIES_PER_CHECK", DEFAULT_GROUNDING_MAX_QUERIES_PER_CHECK
            ),
            enable_open_web_search=get_env_bool("ENABLE_OPEN_WEB_SEARCH", True),
            enable_wikipedia_search=get_env_bool("ENABLE_WIKIPEDIA_SEARCH", True),
            enable_citation_chasing=get_env_bool(
                "ENABLE_CITATION_CHASING", DEFAULT_ENABLE_CITATION_CHASING
            ),
            db_path=os.getenv("DB_PATH", "").strip() or "edu_check.db",
            log_level=log_level,
        )

    def __repr__(self) -> str:  # never leak secrets into logs/tracebacks
        return (
            f"Settings(model={self.gemini_model!r}, db_path={self.db_path!r}, "
            f"telegram_bot_token='***', gemini_api_key='***')"
        )

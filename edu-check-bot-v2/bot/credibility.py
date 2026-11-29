"""Source credibility scoring and open-web URL classification."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from bot.config import Source, get_aggregator_domains
from bot.netsafe import normalized_host

_COMMERCIAL_DOMAINS: frozenset[str] = frozenset(
    {
        "olx.uz",
        "uzum.uz",
        "wildberries.ru",
        "ozon.ru",
        "aliexpress.com",
        "amazon.com",
        "ebay.com",
        "avito.ru",
        "market.yandex.uz",
        "texnomart.uz",
        "mediapark.uz",
        "asaxiy.uz",
        "zoodmall.uz",
    }
)

_COMMERCIAL_PATH_RE = re.compile(r"/(shop|store|product|item|cart|buy|checkout)/", re.IGNORECASE)

_SOCIAL_DOMAINS: frozenset[str] = frozenset(
    {
        "instagram.com",
        "t.me",
        "telegram.me",
        "telegram.org",
        "facebook.com",
        "fb.com",
        "youtube.com",
        "youtu.be",
        "tiktok.com",
        "x.com",
        "twitter.com",
        "vk.com",
        "ok.ru",
        "threads.net",
        "linkedin.com",
        "pinterest.com",
        "reddit.com",
    }
)

_RECOGNIZED_MEDIA_DOMAINS: frozenset[str] = frozenset(
    {
        "spot.uz",
        "podrobno.uz",
        "nuz.uz",
        "anhor.uz",
        "nova24.uz",
        "repost.uz",
        "yuz.uz",
        "xs.uz",
        "oyina.uz",
        "zamon.uz",
        "zamin.uz",
        "aniq.uz",
        "sof.uz",
        "xabardor24.uz",
        "uzbekhub.uz",
        "kun.uz",
        "daryo.uz",
        "gazeta.uz",
        "qalampir.uz",
        "xabar.uz",
        "uza.uz",
        "bbc.com",
        "reuters.com",
        "apnews.com",
        "euronews.com",
        "tass.ru",
        "ria.ru",
    }
)


def extract_domain(url: str) -> str:
    """Return normalized lowercase domain without www."""
    host = normalized_host(url)
    if host:
        return host
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def is_commercial_or_marketplace(url: str, domain: str = "", title: str = "") -> bool:
    """Filter out e-commerce, marketplaces, and product listings from open-web search."""
    dom = (domain or extract_domain(url)).lower()
    if any(dom == c or dom.endswith(f".{c}") for c in _COMMERCIAL_DOMAINS):
        return True
    path = urlparse(url or "").path or ""
    if _COMMERCIAL_PATH_RE.search(path):
        return True
    lower_title = (title or "").lower()
    if any(word in lower_title for word in ("sotib olish", "narxi so'm", "buy online", "add to cart")):
        return True
    return False


def is_social_media(url: str, domain: str = "") -> bool:
    """Return True if URL belongs to a social network (never accepted as evidence)."""
    dom = (domain or extract_domain(url)).lower()
    return any(dom == s or dom.endswith(f".{s}") for s in _SOCIAL_DOMAINS)


def classify_open_source(url: str) -> Source | None:
    """Classify a public URL outside ALLOWED_SOURCES into a tiered Source.

    Tier 2: adliya.uz
    Tier 3: other .gov.uz / .edu.uz official or university domains
    Tier 4: recognized national/international media
    Tier 5: Wikipedia (encyclopedia) and general web sources
    Social media and commercial/marketplace URLs return None.
    """
    host = normalized_host(url)
    if not host:
        return None
    if is_social_media(url, host) or is_commercial_or_marketplace(url, host):
        return None

    if host == "wikipedia.org" or host.endswith(".wikipedia.org"):
        return Source(name="Wikipedia", domain="wikipedia.org", group="encyclopedia", tier=5)

    if host.endswith(".gov.uz") or host.endswith(".edu.uz") or host == "adliya.uz" or host.endswith(".adliya.uz"):
        return Source(name=host, domain=host, group="official", tier=2 if "adliya.uz" in host else 3)

    aggregators = get_aggregator_domains()
    if any(host == a or host.endswith(f".{a}") for a in aggregators):
        return Source(name=host, domain=host, group="aggregator", tier=4)

    if any(host == m or host.endswith(f".{m}") for m in _RECOGNIZED_MEDIA_DOMAINS):
        return Source(name=host, domain=host, group="media", tier=4)

    return Source(name=host, domain=host, group="web", tier=5)


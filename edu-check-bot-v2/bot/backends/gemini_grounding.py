"""Gemini Google Search grounding discovery backend.

Uses google-genai SDK (`tools=[types.Tool(google_search=types.GoogleSearch())]`)
strictly for URL discovery (`grounding_metadata.grounding_chunks`), never using
generated model prose as evidence. Every grounding redirect URL is resolved via
`bot.netsafe.resolves_to_public_ips` (manual redirects <= 3, SSRF-safe).
"""

from __future__ import annotations

import asyncio
import logging
from urllib.parse import urljoin, urlparse

import httpx

from bot.backends.base import RawResult
from bot.config import DEFAULT_GEMINI_MODEL
from bot.netsafe import resolves_to_public_ips

logger = logging.getLogger(__name__)

_MAX_REDIRECTS = 3
_RESOLVE_TIMEOUT_SECONDS = 5.0
_USER_AGENT = "edu-check-bot/2.0 (+https://t.me/checkedubot)"
_REDIRECTOR_HOSTS = frozenset({"vertexaisearch.cloud.google.com"})

_PROMPT_TEMPLATE = (
    "O'zbekistondagi ta'lim sohasiga oid quyidagi mavzu/da'vo haqida rasmiy saytlar va "
    "yangilik maqolalarini Google orqali qidir. O'zbek (lotin va kirill) hamda rus tilidagi "
    "manbalarni ham qidir. Aynan shu sarlavhali maqola bo'lishi shart emas, mazmunan yaqin "
    "maqolalar ham kerak. Javobda faqat qisqa ro'yxat ber.\n\nMavzu: {query}"
)


def _is_redirector(url: str) -> bool:
    """True for Google's grounding redirect host (the only host we ever need to GET)."""
    try:
        return (urlparse(url).hostname or "").lower() in _REDIRECTOR_HOSTS
    except ValueError:
        return False


async def resolve_grounding_url(
    url: str, *, http_client: httpx.AsyncClient | None = None
) -> str | None:
    """Resolve a grounding redirect URL safely via SSRF checks. Returns final URL or None."""
    current = (url or "").strip()
    if not current:
        return None

    async def _resolve(client: httpx.AsyncClient) -> str | None:
        nonlocal current
        for _ in range(_MAX_REDIRECTS + 1):
            if not await resolves_to_public_ips(current):
                return None
            if not _is_redirector(current):
                # Real target reached. Do NOT request it here: many news sites answer
                # 403/429 to bots, and a failed GET used to drop a perfectly good source.
                return current
            try:
                async with client.stream("GET", current) as resp:
                    if 300 <= resp.status_code < 400:
                        loc = resp.headers.get("location")
                        if not loc:
                            return None
                        current = urljoin(current, loc)
                        continue
                    return None  # the redirector itself gave no redirect
            except Exception:
                return None
        return None  # too many redirects

    if http_client is not None:
        return await _resolve(http_client)

    async with httpx.AsyncClient(
        timeout=_RESOLVE_TIMEOUT_SECONDS,
        follow_redirects=False,
        headers={"User-Agent": _USER_AGENT},
    ) as client:
        return await _resolve(client)


class GeminiGroundingBackend:
    """Discovery backend powered by Gemini Google Search grounding."""

    name = "gemini_grounding"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        *,
        timeout_seconds: float = 20.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds
        self._http_client = http_client
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai  # lazy import so tests never need credentials

            self._client = genai.Client(
                api_key=self._api_key,
                http_options={"api_version": "v1beta"},
            )
        return self._client

    async def _call_grounding(self, query: str):
        from google.genai import types

        client = self._get_client()
        return await asyncio.wait_for(
            client.aio.models.generate_content(
                model=self._model,
                contents=_PROMPT_TEMPLATE.format(query=query),
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.0,
                ),
            ),
            timeout=self._timeout,
        )

    async def search(self, query: str, max_results: int) -> list[RawResult]:
        if not self._api_key and self._client is None:
            return []
        try:
            response = await self._call_grounding(query)
        except Exception as exc:
            logger.warning("Gemini grounding failed (%s)", type(exc).__name__)
            return []

        chunks_raw: list[tuple[str, str]] = []
        candidates = getattr(response, "candidates", None) or []
        for cand in candidates:
            meta = getattr(cand, "grounding_metadata", None)
            chunks = getattr(meta, "grounding_chunks", None) or []
            for chunk in chunks:
                web = getattr(chunk, "web", None)
                uri = (getattr(web, "uri", None) or "").strip()
                title = (getattr(web, "title", None) or "").strip()
                if uri:
                    chunks_raw.append((uri, title))

        if not chunks_raw:
            return []

        limited = chunks_raw[: max_results * 2]
        resolved_urls = await asyncio.gather(
            *(resolve_grounding_url(uri, http_client=self._http_client) for uri, _ in limited)
        )

        out: list[RawResult] = []
        seen: set[str] = set()
        for (_, title), final_url in zip(limited, resolved_urls):
            if not final_url or final_url in seen:
                continue
            seen.add(final_url)
            out.append(
                RawResult(
                    url=final_url,
                    title=title,
                    snippet="",
                    source_backend=self.name,
                )
            )
            if len(out) >= max_results:
                break
        return out


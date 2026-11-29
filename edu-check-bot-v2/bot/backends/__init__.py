"""Pluggable search backends for discovery."""

from bot.backends.base import RawResult, SearchBackend
from bot.backends.ddg import DuckDuckGoBackend
from bot.backends.gemini_grounding import GeminiGroundingBackend, resolve_grounding_url

__all__ = [
    "DuckDuckGoBackend",
    "GeminiGroundingBackend",
    "RawResult",
    "SearchBackend",
    "resolve_grounding_url",
]


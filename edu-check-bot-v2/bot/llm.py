"""Thin async wrapper around Gemini structured (JSON) output.

One client is created at startup and shared by every request. Anything that
goes wrong (network, quota, timeout, invalid JSON) surfaces as LLMError, so
callers never have to know about google-genai exceptions.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Raised when the model call fails or returns unusable output."""


class JSONModel(Protocol):
    """Anything that can turn (system prompt, user content) into a validated pydantic object."""

    async def generate(self, *, system: str, contents: str, schema: type[T]) -> T: ...


class GeminiJSON:
    """Gemini client returning validated pydantic objects."""

    _FALLBACK_MODELS: tuple[str, ...] = ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.5-flash")

    def __init__(self, api_key: str, model: str, timeout_seconds: float) -> None:
        from google import genai  # imported lazily so tests never need credentials

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._timeout = timeout_seconds

    async def generate(self, *, system: str, contents: str, schema: type[T]) -> T:
        from google.genai import errors, types

        models_to_try = [self._model] + [m for m in self._FALLBACK_MODELS if m != self._model]
        last_exc: Exception | None = None

        for model_name in models_to_try:
            for attempt in range(2):
                try:
                    response = await asyncio.wait_for(
                        self._client.aio.models.generate_content(
                            model=model_name,
                            contents=contents,
                            config=types.GenerateContentConfig(
                                system_instruction=system,
                                response_mime_type="application/json",
                                response_schema=schema,
                                temperature=0.0,
                            ),
                        ),
                        timeout=self._timeout,
                    )
                    if isinstance(response.parsed, schema):
                        return response.parsed
                    raw = response.text
                    if not raw:
                        raise ValueError("empty response")
                    return schema.model_validate_json(raw)
                except (errors.ServerError, asyncio.TimeoutError) as exc:
                    last_exc = exc
                    logger.warning(
                        "Gemini transient error (%s, model=%s, attempt=%d)",
                        type(exc).__name__,
                        model_name,
                        attempt + 1,
                    )
                    if attempt == 0:
                        await asyncio.sleep(0.5)
                    continue
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "Gemini call failed (%s, schema=%s)", type(exc).__name__, schema.__name__
                    )
                    raise LLMError(type(exc).__name__) from exc

        logger.warning(
            "Gemini call failed after fallbacks (%s, schema=%s)",
            type(last_exc).__name__ if last_exc else "Unknown",
            schema.__name__,
        )
        raise LLMError(type(last_exc).__name__ if last_exc else "LLMError") from last_exc

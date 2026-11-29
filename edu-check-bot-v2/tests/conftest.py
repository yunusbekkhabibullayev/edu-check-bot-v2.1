"""Shared test helpers: fake LLM, fake DNS, listing cache reset."""

from __future__ import annotations

import socket
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from bot.llm import LLMError


class FakeLLM:
    """Returns queued responses (dicts or exceptions) per schema name; records prompts."""

    def __init__(self, responses: dict[str, list[Any]] | None = None) -> None:
        self.responses = {k: list(v) for k, v in (responses or {}).items()}
        self.calls: list[tuple[str, str, str]] = []  # (schema, system, contents)

    def queue(self, schema_name: str, *items: Any) -> FakeLLM:
        self.responses.setdefault(schema_name, []).extend(items)
        return self

    def count(self, schema_name: str) -> int:
        return sum(1 for s, _, _ in self.calls if s == schema_name)

    async def generate(self, *, system: str, contents: str, schema: type[BaseModel]):
        name = schema.__name__
        self.calls.append((name, system, contents))
        queue = self.responses.get(name) or []
        if not queue:
            raise LLMError(f"no fake response queued for {name}")
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return schema.model_validate(item)


def triage_response(category: str = "education_claim", claims: list[str] | None = None) -> dict:
    return {"category": category, "claims": claims or [], "reason": "test"}


def analysis_response(
    assessments: list[tuple[int, str]], *, outdated: bool = False, summary: str = "Tekshirilgan manbalarga ko'ra."
) -> dict:
    return {
        "assessments": [{"source_id": i, "stance": s} for i, s in assessments],
        "outdated": outdated,
        "summary": summary,
    }


def fake_getaddrinfo(host: str, port, *args, **kwargs):
    """Public IP for normal hosts, private/loopback/metadata for the dangerous ones."""
    mapping = {
        "127.0.0.1": "127.0.0.1",
        "localhost": "127.0.0.1",
        "169.254.169.254": "169.254.169.254",
        "cgnat.kun.uz": "100.64.0.1",
    }
    ip = mapping.get(host, "93.184.216.34")
    return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, 0))]


@pytest.fixture
def fake_dns():
    with patch("bot.netsafe.socket.getaddrinfo", side_effect=fake_getaddrinfo):
        yield


@pytest.fixture(autouse=True)
def _reset_listing_state(monkeypatch: pytest.MonkeyPatch):
    from bot.listing import _listing_cache, _listing_locks

    monkeypatch.setenv("ENABLE_WIKIPEDIA_SEARCH", "false")
    monkeypatch.setenv("ENABLE_OPEN_WEB_SEARCH", "false")
    monkeypatch.setenv("ENABLE_CITATION_CHASING", "false")
    _listing_cache.clear()
    _listing_locks.clear()
    yield
    _listing_cache.clear()
    _listing_locks.clear()

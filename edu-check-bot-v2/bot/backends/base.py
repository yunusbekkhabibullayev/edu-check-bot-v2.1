"""Search backend protocol and normalized raw result type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RawResult:
    """A raw search hit returned by any discovery backend."""

    url: str
    title: str
    snippet: str = ""
    source_backend: str = ""


class SearchBackend(Protocol):
    """Discovery backend interface."""

    name: str

    async def search(self, query: str, max_results: int) -> list[RawResult]: ...


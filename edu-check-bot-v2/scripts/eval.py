"""Manual evaluation runner for tests/eval/claims.yaml (not part of pytest).

Usage:
    python scripts/eval.py
    python scripts/eval.py --claims tests/eval/claims.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from bot.config import DEFAULT_GEMINI_MODEL
from bot.llm import GeminiJSON
from bot.pipeline import FactChecker

_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CLAIMS = _ROOT / "tests" / "eval" / "claims.yaml"
_RESULTS_DIR = _ROOT / "eval_results"


class _CountingLLM:
    """Wrapper around GeminiJSON that counts total LLM calls."""

    def __init__(self, inner: GeminiJSON) -> None:
        self._inner = inner
        self.calls = 0

    async def generate(self, *, system: str, contents: str, schema):
        self.calls += 1
        return await self._inner.generate(system=system, contents=contents, schema=schema)


def _load_claims_yaml(path: Path) -> list[dict]:
    """Minimal dependency-free parser for tests/eval/claims.yaml."""
    items: list[dict] = []
    current: dict | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- claim:"):
            if current is not None:
                items.append(current)
            val = line.split(":", 1)[1].strip().strip('"').strip("'")
            current = {"claim": val, "expected_status": "unverified", "expected_sources": []}
        elif current is not None and line.startswith("expected_status:"):
            current["expected_status"] = line.split(":", 1)[1].strip().strip('"').strip("'")
        elif current is not None and line.startswith("expected_sources:"):
            arr = line.split(":", 1)[1].strip()
            current["expected_sources"] = [
                s.strip().strip('"').strip("'")
                for s in re.findall(r'[^,\[\]]+', arr)
                if s.strip().strip('"').strip("'")
            ]
    if current is not None:
        items.append(current)
    return items


async def _evaluate(claims_path: Path) -> dict:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print(".env faylida GEMINI_API_KEY yo'q")
        sys.exit(1)

    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    base_llm = GeminiJSON(api_key, model, 25.0)
    entries = _load_claims_yaml(claims_path)
    if not entries:
        print("claims.yaml bo'sh")
        sys.exit(1)

    total_expected_src = 0
    matched_expected_src = 0
    correct_verdicts = 0
    total_time = 0.0
    total_llm_calls = 0
    rows: list[dict] = []

    for idx, entry in enumerate(entries, start=1):
        claim = entry["claim"]
        expected_status = entry["expected_status"]
        expected_sources = entry["expected_sources"]

        counter_llm = _CountingLLM(base_llm)
        checker = FactChecker(counter_llm)
        started = time.monotonic()
        report = await checker.run(claim)
        elapsed = round(time.monotonic() - started, 2)
        total_time += elapsed
        total_llm_calls += counter_llm.calls

        actual_status = (
            report.claims[0].verdict.status if report.claims else f"rejected:{report.rejection}"
        )
        found_urls = [r.url.lower() for c in report.claims for r in c.results]
        matched = sum(
            1 for needle in expected_sources if any(needle.lower() in u for u in found_urls)
        )
        total_expected_src += len(expected_sources)
        matched_expected_src += matched

        is_correct = actual_status == expected_status
        if is_correct:
            correct_verdicts += 1

        print(
            f"[{idx}/{len(entries)}] expected={expected_status} actual={actual_status} "
            f"src={matched}/{len(expected_sources)} llm={counter_llm.calls} ({elapsed:.1f}s)"
        )
        rows.append(
            {
                "claim": claim,
                "expected_status": expected_status,
                "actual_status": actual_status,
                "correct": is_correct,
                "expected_sources": expected_sources,
                "matched_sources": matched,
                "found_urls": found_urls,
                "llm_calls": counter_llm.calls,
                "elapsed_seconds": elapsed,
            }
        )

    recall = round(matched_expected_src / total_expected_src, 3) if total_expected_src else 1.0
    accuracy = round(correct_verdicts / len(entries), 3)
    avg_time = round(total_time / len(entries), 2)
    avg_llm = round(total_llm_calls / len(entries), 2)

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "claims_count": len(entries),
        "recall": recall,
        "verdict_accuracy": accuracy,
        "avg_time_seconds": avg_time,
        "total_llm_calls": total_llm_calls,
        "avg_llm_calls": avg_llm,
        "details": rows,
    }


def _print_comparison(prev: dict | None, curr: dict) -> None:
    print("\n=== EVAL NATIJASI ===")
    print(f"{'Metrika':<22} | {'Oldingi':<12} | {'Joriy':<12}")
    print("-" * 52)
    for key in ("recall", "verdict_accuracy", "avg_time_seconds", "avg_llm_calls"):
        old_val = str(prev.get(key, "-")) if prev else "-"
        print(f"{key:<22} | {old_val:<12} | {curr[key]!s:<12}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run manual evaluation on claims.yaml.")
    parser.add_argument("--claims", type=Path, default=_DEFAULT_CLAIMS)
    args = parser.parse_args()

    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(_RESULTS_DIR.glob("*.json"))
    prev_data = json.loads(existing[-1].read_text(encoding="utf-8")) if existing else None

    result = asyncio.run(_evaluate(args.claims))
    out_file = _RESULTS_DIR / f"{datetime.now().strftime('%Y-%m-%d_%H%M%S')}.json"
    out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_comparison(prev_data, result)
    print(f"\nSaqlandi: {out_file}")


if __name__ == "__main__":
    main()


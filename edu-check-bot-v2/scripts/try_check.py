"""Run the full fact-checking pipeline from the command line (needs GEMINI_API_KEY in .env).

    python scripts/try_check.py "2026-yildan maktablarda yangi baholash tizimi joriy qilinadi"
    python scripts/try_check.py --trace "Talaba kontraktni o'z vaqtida to'lamagani uchun o'qishdan chetlashtiriladi"
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from bot.analyzer import analyze
from bot.config import DEFAULT_GEMINI_MODEL
from bot.formatter import format_report, format_sources
from bot.llm import GeminiJSON
from bot.pipeline import CheckReport, ClaimResult, FactChecker
from bot.query_gen import generate_search_queries
from bot.scope import SCOPE_REPLIES, precheck
from bot.search import search_sources
from bot.triage import triage

_TAGS = re.compile(r"<[^>]+>")


async def _run_traced(text: str, llm: GeminiJSON) -> None:
    """Execute pipeline step-by-step printing detailed trace to stdout only."""
    scope = precheck(text)
    print(f"[PRECHECK] allowed={scope.allowed} kind={scope.kind}")
    if not scope.allowed:
        print(f"[scope:{scope.kind}] {SCOPE_REPLIES[scope.kind]}")
        return

    decision = await triage(text, llm)
    print(
        f"[TRIAGE] accepted={decision.accepted} rejection={decision.rejection} "
        f"claims={len(decision.claims)} dropped={len(decision.dropped_claims)}"
    )
    if not decision.accepted:
        print(f"[scope:{decision.rejection}] {SCOPE_REPLIES[decision.rejection or 'unclear']}")
        return

    claim_results: list[ClaimResult] = []
    items = decision.structured_claims or decision.claims
    for idx, item in enumerate(items, start=1):
        claim_text = item if isinstance(item, str) else item.text
        print(f"\n=== DA'VO #{idx}: {claim_text} ===")
        if not isinstance(item, str) and item.atomic_claims:
            print(f"[ATOMIC_CLAIMS] {list(item.atomic_claims)}")

        plan = await generate_search_queries(claim_text, llm)
        triage_q = () if isinstance(item, str) else item.search_queries
        if plan is not None:
            print(f"[QUERY_GEN] typed={list(plan.typed_queries)}")
            merged_q = tuple(dict.fromkeys([*plan.queries, *triage_q]))[:10]
        else:
            print("[QUERY_GEN] fallback to triage queries")
            merged_q = triage_q

        stats: dict = {}
        results = await search_sources(claim_text, semantic_queries=merged_q, debug_stats=stats)
        print(f"[SEARCH] variants={stats.get('variants_tried')} grounding_calls={stats.get('grounding_calls', 0)}")
        for pv in stats.get("per_variant", []):
            print(f"  - {pv['variant']}: raw={pv['raw_count']}, added={pv['added']}")

        print("[FILTER]")
        for row in stats.get("scored_items", []):
            status = "KEPT" if row["kept"] else "DROP"
            print(
                f"  [{status}] tier={row.get('tier', '?')} group={row['group']} "
                f"score={row['score']:.2f} ({row['reason']}) -> {row['url']}"
            )

        verdict, _pages = await analyze(
            claim_text,
            results,
            llm,
            structured_claim=None if isinstance(item, str) else item,
        )
        print("[ANALYZE]")
        for s_idx, res in enumerate(results, start=1):
            stance, dims = verdict.assessment_details.get(s_idx, ("IRRELEVANT", None))
            dim_str = (
                f"subj={dims.subject}, act={dims.action}, num={dims.number}, "
                f"time={dims.time}, scope={dims.scope}, loc={dims.location}, cond={dims.condition}"
                if dims
                else "none"
            )
            print(f"  [{s_idx}] {res.domain} ({res.group}, tier={res.tier}) -> stance={stance} | {dim_str}")

        print(
            f"[VERDICT] status={verdict.status} reason={verdict.reason} "
            f"rule={verdict.rule_applied}"
        )
        claim_results.append(ClaimResult(claim=claim_text, verdict=verdict, results=results))

    report = CheckReport(claims=claim_results)
    print("\n" + "=" * 60 + "\n")
    print(_TAGS.sub("", format_report(report)))
    print("\n" + "-" * 60 + "\n")
    print(_TAGS.sub("", format_sources(report)))


async def _main(text: str, trace: bool) -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print(".env faylida GEMINI_API_KEY yo'q")
        sys.exit(1)
    llm = GeminiJSON(api_key, os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL, 25.0)
    if trace:
        await _run_traced(text, llm)
        return

    report = await FactChecker(llm).run(text)
    if report.rejection:
        print(f"[scope:{report.rejection}] {SCOPE_REPLIES[report.rejection]}")
        return
    print(_TAGS.sub("", format_report(report)))
    print("\n" + "-" * 60 + "\n")
    print(_TAGS.sub("", format_sources(report)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run edu-check-bot pipeline from CLI.")
    parser.add_argument("--trace", action="store_true", help="Print detailed step-by-step trace")
    parser.add_argument("text", nargs="+", help="Claim or news text to check")
    args = parser.parse_args()
    asyncio.run(_main(" ".join(args.text), args.trace))

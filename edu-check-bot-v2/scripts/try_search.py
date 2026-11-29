"""Manual CLI script to test bot.search.search_sources with listing & DDG debug info."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Ensure project root is on sys.path when executed directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bot.search import search_sources


async def _main(claim: str) -> None:
    stats: dict = {}
    results = await search_sources(claim, debug_stats=stats)

    print("Bo'lim ro'yxatlari (category listing):")
    for entry in stats.get("listings", []):
        print(
            f"  - {entry['domain']}: jami={entry['total_items']} | "
            f"eng eski={entry['oldest']} | eng yangi={entry['newest']}"
        )
        for m in entry["matches"]:
            print(f"      * [{m['score']:.2f}] {m['title']} -> {m['url']}")

    unavailable = stats.get("listing_unavailable", [])
    if unavailable:
        print(f"  - listing_unavailable (DDG zaxiraga o'tdi): {unavailable}")

    print("\nDDG variantlari natijasi:")
    for row in stats.get("per_variant", []):
        print(f"  - {row['variant']}: xom={row['raw_count']}, yangi_unikal={row['added']}")

    print(f"\nJami DDG xom natijalar: {stats.get('raw_count', 0)}")
    print(f"Jami nomzodlar (listing + DDG): {stats.get('accepted_count', 0)}\n")

    scored_items = stats.get("scored_items", [])
    if scored_items:
        print("Moslik bali bo'yicha tahlil:")
        for item in scored_items:
            mark = "QOLDI" if item["kept"] else "TASHLANDI"
            print(
                f"  [{mark}] {item['score']:.2f} | {item['group']} | {item['domain']} "
                f"({item['reason']}) — {item['url']}"
            )
        print()

    if not results:
        print("Tanlangan natijalar: 0 ta (topilmadi).")
        return

    print(f"Analyzer'ga yuboriladigan eng yaxshi {len(results)} ta natija:\n")
    for idx, item in enumerate(results, start=1):
        print(f"{idx}. [{item.group}] {item.domain} — {item.title}")
        print(f"   URL: {item.url}")
        print(f"   Matn: {item.snippet}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Foydalanish: python scripts/try_search.py "Qidiruv matni"')
        sys.exit(1)
    asyncio.run(_main(" ".join(sys.argv[1:])))

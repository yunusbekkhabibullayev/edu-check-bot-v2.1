"""Gemini Google Search grounding diagnostikasi.

Joylashtirish: edu-check-bot-v2/scripts/test_grounding.py
Ishga tushirish (loyiha papkasidan, .venv yoqilgan holda):

    python scripts/test_grounding.py

Skript API kalitni chop etmaydi. Har bir model uchun grounding ishlaydimi yoki
qanday xato qaytarishini ko'rsatadi.
"""

from __future__ import annotations

import asyncio
import os
import sys

from dotenv import load_dotenv

QUERY = "Talaba kontraktni o'z vaqtida to'lamagani uchun o'qishdan chetlashtirilishi mumkinmi"
MODELS = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.5-flash"]


async def try_model(client, types, model: str) -> None:
    print(f"\n=== {model} ===")
    try:
        resp = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=model,
                contents=f"O'zbekistondagi ta'lim haqida Google'dan qidir: {QUERY}",
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.0,
                ),
            ),
            timeout=30,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"XATO: {type(exc).__name__}")
        print(str(exc)[:600])
        return

    urls = []
    for cand in getattr(resp, "candidates", None) or []:
        meta = getattr(cand, "grounding_metadata", None)
        for chunk in getattr(meta, "grounding_chunks", None) or []:
            web = getattr(chunk, "web", None)
            title = (getattr(web, "title", "") or "").strip()
            if title:
                urls.append(title)
    print(f"OK. Grounding manbalari: {len(urls)}")
    for t in urls[:8]:
        print("  -", t)


async def main() -> None:
    load_dotenv()
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        print("GEMINI_API_KEY topilmadi (.env ni tekshiring)")
        sys.exit(1)

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    for model in MODELS:
        await try_model(client, types, model)


if __name__ == "__main__":
    asyncio.run(main())
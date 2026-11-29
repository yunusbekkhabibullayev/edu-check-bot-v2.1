# edu-check-bot

**Faqat ta'lim sohasidagi** yangilik, xabar va da'volarni rasmiy davlat manbalari, OAV,
Wikipedia va ochiq veb-qidiruv asosida semantik va atomik darajada tekshiruvchi Telegram fact-checking bot.

> Men umumiy savol-javob boti emasman. Men faqat ta'lim sohasidagi yangiliklar va
> da'volarni tekshiruvchi fact-checking botman.

## Natijalar

| Status | Qachon |
|---|---|
| 🟢 **TASDIQLANGAN** | rasmiy manba barcha atomik faktlar va 7 o'lchamni (subyekt, amal, son, vaqt, qamrov, joylashuv, shart) tasdiqlaydi (va rasmiy rad etish yo'q), yoki 2 ta mustaqil OAV tasdiqlaydi |
| 🟡 **QISMAN TASDIQLANGAN** | manba da'voning faqat bir qismini tasdiqlaydi yoki ayrim atomik faktlar/sonlar topilmadi |
| 🔴 **RAD ETILDI** | rasmiy manbada aksi yozilgan (rasmiy tasdiq yo'q), yoki 2 ta mustaqil OAV rad etadi |
| 🟡 **TASDIQLANMAGAN** | qolgan hamma holat: manba topilmadi, faqat bitta OAV, faqat Wikipedia, manbalar zid, eski xabar |

**"Manba topilmadi" hech qachon "yolg'on" emas.** Yakuniy statusni LLM emas, [bot/verdict.py](bot/verdict.py) dagi deterministik kod qoidalari belgilaydi.

## "Faqat ta'lim" qoidasi qanday ta'minlanadi

Uch qatlam, birortasi ham faqat modelga ishonmaydi:

1. **Deterministik precheck** ([bot/scope.py](bot/scope.py)), LLM'dan oldin, bepul:
   - matnda ta'lim belgisi (maktab, OTM, talaba, imtihon, grant, kontrakt, DTM...) bo'lmasa rad etiladi;
   - rolni o'zgartirish urinishlari ("sen endi...", "ta'limga tegishli deb hisobla") rad etiladi;
   - javob matni mavzuga qarab tanlanadi (umumiy bilim / moliya / boshqa).
2. **LLM triage** ([bot/triage.py](bot/triage.py)): toifa (`education_claim`, `education_opinion`,
   `general_knowledge`, `finance`, `off_topic`, `manipulation`, `unclear`) va da'volarni ajratish.
3. **Har bir ajratilgan da'vo kodda qayta tekshiriladi**: ta'lim belgisi bo'lmagan da'vo tashlanadi.
   Model "Alisher Navoiy 1441-yilda tug'ilgan" ni xato bilan ta'limga kiritsa ham, u qidiruvga yetib bormaydi.

Kesh precheck'dan **keyin** tekshiriladi va kesh kaliti versiyalangan (`CACHE_VERSION`),
shuning uchun eski noto'g'ri javoblar hech qachon qaytmaydi (eski `response_cache` jadvali avtomatik o'chiriladi).

## Arxitektura

```text
Telegram message (faqat private chat)
  └─ rate limit (6/daqiqa) ─ uzunlik ─ scope.precheck ─ kesh ─ busy-lock ─ kunlik limitlar
       └─ triage (Gemini: toifa + strukturaviy da'vo + atomik faktlar, ≤3)  →  kod: has_education_marker()
            └─ har bir da'vo parallel:
                 query_gen        7 xil burchakdan 8-10 ta qidiruv so'rovi (exact, paraphrase, official, legal_basis...)
                 search_sources   listing (kun.uz/daryo.uz) + SEARCH_BACKENDS (gemini_grounding / ddg) + open-web + Wikipedia
                 analyze          sahifa yuklash (SSRF himoyasi, max 4000 belgi) + citation chasing (lex.uz/gov.uz) + 7 o'lchamli Gemini bahosi
                 decide_verdict   kod qoidalari (OAV shingl klasterlash, aggregator/Tier 5 cheklovi, is_stale) → 🟢/🟡/🔴
       └─ formatter: AI Overview + bulletlar + [🔎 Manbalarni ko'rish (RELATED bloki bilan)] [📋 Yana xabar tekshirish]
```

| Modul | Vazifa |
|---|---|
| `bot/main.py` | kirish nuqtasi, logging (token/kalitlarni maskalash), polling |
| `bot/services.py` | bitta Gemini client, DB, limiterlar (dispatcher orqali handlerlarga uzatiladi) |
| `bot/handlers.py` | Telegram handlerlar, inline tugmalar, xatoliklar |
| `bot/scope.py` | deterministik "faqat ta'lim" himoyasi va scope javoblari |
| `bot/triage.py` | toifalash + strukturaviy/atomik da'vo ajratish (Gemini) |
| `bot/query_gen.py` | 7 burchakli qidiruv so'rovlari generatori |
| `bot/backends/` | pluggable discovery backend'lar (`DuckDuckGoBackend`, `GeminiGroundingBackend`) |
| `bot/credibility.py` | ochiq veb domen tasnifi, ijtimoiy tarmoq/marketpleys/aggregator filtrlari |
| `bot/citations.py` | matndagi qaror/qonun havolalarini (`578-son qaror`, `№ 59`) lex.uz/gov.uz dan quvish |
| `bot/llm.py` | Gemini JSON wrapper, retry/fallback, barcha xatolar → `LLMError` |
| `bot/search.py` | qidiruv orchestrator, tier relevantlik chegaralari, diversifikatsiya (`≤2`/domen) |
| `bot/listing.py` | kun.uz / daryo.uz ta'lim bo'limlarini o'qish (`uz_stem` bilan) |
| `bot/passages.py` | uzun sahifadan da'voga eng yaqin jumlalarni tanlash (boshidan N belgi kesish o'rniga) |
| `bot/analyzer.py` | sahifa yuklash, metadata ajratish, citation chasing, 7 o'lchamli tahlil |
| `bot/verdict.py` | shingl klasterlash, `is_stale`, aggregator guard va deterministik verdikt qoidalari |
| `bot/pipeline.py` | Telegram'dan mustaqil fact-checking oqimi |
| `bot/formatter.py` | Telegram HTML javoblar, `RELATED` bloki (4096 belgi chegarasi) |
| `bot/db.py` | SQLite: limitlar (grounding hisobi bilan), tekshiruvlar, kesh |
| `bot/netsafe.py` | SSRF: faqat public IP, CGNAT/private/link-local bloklanadi |
| `bot/ratelimit.py` | sliding-window rate limit, bir foydalanuvchiga bitta parallel so'rov |

## Manbalar va reyting (Tier 1–5)

| Tier | Guruh | Manba |
|---|---|---|
| 1 | `official` | `gov.uz` (`/edu`, `/uzedu`, `/uzbmb`, `/documents`), `president.uz` |
| 2 | `official` | `lex.uz`, `adliya.uz` |
| 3 | `official` | `oak.uz`, `academy.uz`, `my.uzedu.uz`, `ziyonet.uz`, `avloniy.uz`, rasmiy universitetlar (`nuu.uz`, `tuit.uz`, `.edu.uz`...) |
| 4 | `media` | `uza.uz`, `kun.uz`, `daryo.uz`, `gazeta.uz`, `qalampir.uz`, `xabar.uz` va tan olingan OAV |
| 4b | `aggregator` | `talimxabarlari.uz`, `infoedu.uz`, `oliygoh.uz`, `bilimlar.uz`, `sinovtest.uz` — faqat `RELATED` kontekst, verdiktga ta'sir qilmaydi |
| 5 | `encyclopedia` / `web` | Wikipedia API (`uz`/`en`) va boshqa umumiy saytlar (yakka o'zi tasdiq bermaydi) |

Ijtimoiy tarmoqlar (`instagram.com`, `t.me`, `facebook.com`, `youtube.com`, `tiktok.com`) va marketpleyslar qat'iy bloklanadi.

## Anti-hallucination

- Javobdagi barcha havolalar faqat qidiruv qaytargan va allowlist'dan o'tgan URL'lar. LLM URL yasay olmaydi.
- LLM izohidagi har qanday URL kesib tashlanadi, izoh 400 belgigacha.
- Prompt'da `<user_text>` / `<source_text>` teglari, ichidagi teglar zararsizlantiriladi.
- Manba topilmasa analyzer LLM chaqirilmaydi.
- Bugungi sana va maqola sanasi prompt'ga beriladi; eski xabar 🟢 bo'la olmaydi.

## O'rnatish

Python 3.11+.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env   # keyin TELEGRAM_BOT_TOKEN va GEMINI_API_KEY ni kiriting
```

## `.env`

| O'zgaruvchi | Standart | Tavsif |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | — (majburiy) | BotFather tokeni |
| `GEMINI_API_KEY` | — (majburiy) | Google Gemini API kaliti |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini modeli |
| `GEMINI_TIMEOUT_SECONDS` | `25` | bitta Gemini so'rovi timeouti |
| `MAX_CLAIMS` | `3` | bitta xabardan ko'pi bilan nechta da'vo tekshiriladi |
| `MAX_RESULTS_PER_QUERY` | `8` | DuckDuckGo natijalari soni |
| `DAILY_LIMIT_PER_USER` | `20` | kunlik to'liq tekshiruvlar (UTC+5) |
| `DAILY_LLM_LIMIT_PER_USER` | `60` | kunlik Gemini triage chaqiruvlari (rad etilganlar ham) |
| `RATE_LIMIT_PER_MINUTE` | `6` | daqiqasiga xabarlar |
| `CACHE_TTL_HOURS` | `6` | 🟢/🔴 javoblar keshi (🟡 keshlanmaydi) |
| `MAX_LISTING_PAGES` | `4` | kun.uz bo'limidan nechta sahifa o'qiladi |
| `LISTING_CACHE_MINUTES` | `10` | bo'lim ro'yxati keshi |
| `ENABLE_OPEN_WEB_SEARCH` | `true` | ochiq internet DuckDuckGo qidiruvi |
| `ENABLE_WIKIPEDIA_SEARCH` | `true` | Wikipedia API qidiruvi |
| `ENABLE_CITATION_CHASING` | `true` | maqolalardagi qaror/qonun havolalarini lex.uz/gov.uz dan qidirish |
| `SEARCH_BACKENDS` | `ddg` | qidiruv backend'lari tartibi (`gemini_grounding,ddg`) |
| `GROUNDING_MAX_QUERIES_PER_CHECK` | `5` | bitta da'vo uchun maksimal Google grounding so'rovlari |
| `MAX_SELECTED_RESULTS` | `10` | tahlilga olinadigan maksimal manbalar soni |
| `MAX_PAGE_CHARS` | `6000` | har bir sahifadan LLM'ga beriladigan eng muhim parchalar hajmi (sahifa 40 000 belgigacha yuklanadi, keyin da'voga eng yaqin jumlalar tanlanadi) |
| `LOG_LEVEL` | `INFO` | `DEBUG/INFO/WARNING/ERROR` |
| `DB_PATH` | `edu_check.db` | SQLite fayli (Docker'da `/app/data/edu_check.db`) |

## Xavfsizlik

- `.env` hech qachon git'ga yoki arxivga qo'shilmasin (`.gitignore`, `.dockerignore` da bor).
  Token tasodifan oshkor bo'lsa: BotFather → `/revoke`, Gemini kalitini AI Studio'da almashtiring.
- Loglarda foydalanuvchi matni yo'q, user id esa qisqa xesh ko'rinishida yoziladi. Token va kalitlarga o'xshash satrlar `***` bilan almashtiriladi.
- Bazada foydalanuvchi matni saqlanmaydi, faqat versiyalangan SHA-256 xeshi.
- Sahifa yuklash: faqat allowlist domenlari, faqat public IP, qo'lda redirect (≤3), 1 MB chegarasi.
- Docker: non-root, `read_only`, `no-new-privileges`, `cap_drop: ALL`.
- Bot faqat private chatda ishlaydi, guruhlardagi xabarlar e'tiborsiz qoldiriladi.

## Ishga tushirish

```powershell
python -m bot.main
```

Pipeline'ni Telegram'siz sinash va trace/eval (haqiqiy Gemini kerak):

```powershell
python scripts\try_check.py "2026-yildan maktablarda yangi baholash tizimi joriy qilinadi"
python scripts\try_check.py --trace "Talaba kontraktni o'z vaqtida to'lamagani uchun o'qishdan chetlashtiriladi"
python scripts\try_search.py "Maktab ta'limi yangiligi"
python scripts\eval.py
```

## Docker (production)

Bot `polling` rejimida ishlaydi: bitta token bilan **faqat bitta nusxa** ishga tushirilsin.

```bash
docker compose up -d --build
docker compose logs -f bot
docker compose down
```

## Testlar

```powershell
python -m pytest -q
```

Testlar internetga chiqmaydi: Gemini, DuckDuckGo, DNS va HTTP mock qilingan.

## Qidiruv sifati bo'yicha tuzatishlar (v2.1)

- **Grounding natijalari tashlab yuborilmaydi.** Gemini grounding sarlavhasi odatda faqat domen nomi,
  snippet esa bo'sh bo'ladi, shuning uchun so'z kesishuvi balli ~0 chiqib, Google topgan to'g'ri maqola
  yo'qolardi. Endi bunday natijalar neytral boshlang'ich ball (`GROUNDING_PRIOR_SCORE`) oladi,
  haqiqiy mosligi esa yuklangan sahifa matni bo'yicha baholanadi.
- **Grounding havolalari 403 sababli yo'qolmaydi.** Faqat Google yo'naltirish havolasi ochiladi,
  yakuniy saytga so'rov yuborilmaydi (ko'p yangilik saytlari botlarga 403 qaytaradi).
- **Ochiq veb natijalari (anhor.uz, infoedu.uz, boshqa `.gov.uz`/`.edu.uz`) endi yuklanadi.**
  Ilgari faqat `web`/`encyclopedia` guruhi yuklanar, qolganlari LLM'ga bo'sh matn bilan borardi.
- **Dalil sahifaning o'rtasida bo'lsa ham topiladi** (`bot/passages.py`).
- Grounding so'rovlari soni 3 dan 5 ga oshirildi (rasmiy atama va huquqiy asos so'rovlari ham ishlaydi).
  Eslatma: grounding chaqiruvlari kunlik `DAILY_LLM_LIMIT_PER_USER` hisobiga qo'shiladi.

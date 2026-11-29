"""Tests for bot.textnorm."""

from __future__ import annotations

from bot.textnorm import extract_keywords, norm_apos, normalize_uz, query_variants, uz_stem


def test_normalize_uz_new_alphabet_and_apostrophes() -> None:
    """New Uzbek Latin letters and apostrophe variants normalize to standard Latin."""
    assert normalize_uz("uçun") == "uchun"
    assert normalize_uz("röyxat") == "ro'yxat"
    assert normalize_uz("Soğlom") == "Sog'lom"
    assert normalize_uz("taʼlim") == "ta'lim"
    assert normalize_uz("Şahar Çiroyli Öquvçi Ğolib") == "Shahar Chiroyli O'quvchi G'olib"
    assert normalize_uz("o’quv oʻquv o‘quv o`quv") == "o'quv o'quv o'quv o'quv"


def test_normalize_uz_invisible_chars_and_cyrillic() -> None:
    """Zero-width characters are stripped and Cyrillic Uzbek is transliterated."""
    assert normalize_uz("ta\u200b\u2060\ufeff'lim   va   maktab") == "ta'lim va maktab"
    assert normalize_uz("Ўзбекистон таълим вазирлиги") == "O'zbekiston ta'lim vazirligi"


def test_extract_keywords_removes_stop_words() -> None:
    """Stop words and punctuation are stripped when extracting search keywords."""
    keywords = extract_keywords("Ayrim ta'lim muassasalari xodimlariga mehnat staji uçun ustamalar belgilandi")
    assert "ayrim" not in keywords
    assert "uchun" not in keywords
    assert "ta'lim" in keywords
    assert "ustamalar" in keywords


def test_norm_apos_and_query_variants() -> None:
    assert norm_apos("o‘qish o’qish oʻqish oʼqish o`qish o´qish o′qish oʹqish") == " ".join(["o'qish"] * 8)
    variants = query_variants("Ta’lim toʻlovi")
    assert variants == ["Ta'lim to'lovi", "Talim tolov i".replace(" ", "") if False else "Talim tolovi", "Taʻlim toʻlovi"]
    # No apostrophe -> single unique item
    assert query_variants("Maktab darslari") == ["Maktab darslari"]


def test_uz_stem_groups_inflections_and_preserves_distinct_words() -> None:
    assert uz_stem("chetlashtiriladi") == uz_stem("chetlashtirish") == "chetla"
    assert uz_stem("to'lamagani") == uz_stem("to'lamasa") == "to'lam"
    assert uz_stem("stipendiyalari") == uz_stem("stipendiya") == "stipen"
    # Distinct words 'talaba' vs 'talab' must not collide at n=6 (whereas n=5 would collide)
    assert uz_stem("talaba", n=6) != uz_stem("talab", n=6)
    assert uz_stem("talaba", n=5) == uz_stem("talab", n=5)


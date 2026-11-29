"""Settings and allowed sources."""

from __future__ import annotations

import pytest

from bot.config import ALLOWED_SOURCES, Settings

_ENV_KEYS = (
    "TELEGRAM_BOT_TOKEN", "GEMINI_API_KEY", "GEMINI_MODEL", "MAX_CLAIMS", "LOG_LEVEL",
    "DAILY_LIMIT_PER_USER", "RATE_LIMIT_PER_MINUTE", "DB_PATH",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_allowed_sources_count_groups_and_tiers() -> None:
    assert len(ALLOWED_SOURCES) == 23
    assert sum(s.group == "official" for s in ALLOWED_SOURCES) == 17
    assert sum(s.group == "media" for s in ALLOWED_SOURCES) == 6
    assert all(s.tier <= 3 for s in ALLOWED_SOURCES if s.group == "official")
    assert all(s.tier >= 4 for s in ALLOWED_SOURCES if s.group == "media")


def test_settings_missing_keys_raises(tmp_path) -> None:
    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN"):
        Settings.from_env(env_path=str(tmp_path / "missing.env"))


def test_settings_loads_env_and_hides_secrets(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi")
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    monkeypatch.setenv("MAX_CLAIMS", "5")
    s = Settings.from_env(env_path=str(tmp_path / "missing.env"))
    assert s.max_claims == 5
    assert s.rate_limit_per_minute == 6
    assert "secret-key" not in repr(s) and "ABCDEFG" not in repr(s)


def test_settings_rejects_bad_numbers(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("DAILY_LIMIT_PER_USER", "-1")
    with pytest.raises(ValueError, match="DAILY_LIMIT_PER_USER"):
        Settings.from_env(env_path=str(tmp_path / "missing.env"))

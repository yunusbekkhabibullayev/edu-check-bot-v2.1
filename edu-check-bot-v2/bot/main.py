"""Application entrypoint for edu-check-bot."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand

from bot.config import Settings
from bot.handlers import router
from bot.services import build_services

_SECRET_PATTERNS = (
    re.compile(r"\b\d{6,12}:[A-Za-z0-9_-]{30,}\b"),  # Telegram bot token
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),  # Google API key
)


class RedactSecretsFilter(logging.Filter):
    """Mask anything that looks like a bot token or API key before it is written."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = message
        for pattern in _SECRET_PATTERNS:
            redacted = pattern.sub("***", redacted)
        if redacted != message:
            record.msg, record.args = redacted, ()
        return True


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.addFilter(RedactSecretsFilter())
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[handler],
        force=True,
    )
    for noisy in ("httpx", "httpcore", "aiogram", "google_genai", "primp", "ddgs"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


async def _handle_health_client(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """Minimal HTTP/1.1 responder for Render Free Web Service port/health checks."""
    try:
        raw_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
        request_line = raw_line.decode("ascii", errors="ignore").strip()
        parts = request_line.split()
        method = parts[0].upper() if parts else "GET"
        path = parts[1].split("?", 1)[0] if len(parts) > 1 else "/"

        # Drain remaining headers quickly so clients don't see a connection reset.
        while True:
            hdr = await asyncio.wait_for(reader.readline(), timeout=2.0)
            if hdr in (b"", b"\r\n", b"\n"):
                break

        if path in {"/", "/health"} and method in {"GET", "HEAD"}:
            body = b"" if method == "HEAD" else b"ok\n"
            header = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/plain; charset=utf-8\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(header + body)
        else:
            body = b"" if method == "HEAD" else b"not found\n"
            header = (
                "HTTP/1.1 404 Not Found\r\n"
                "Content-Type: text/plain; charset=utf-8\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(header + body)
        await writer.drain()
    except Exception:
        pass
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def _start_health_server(port: int) -> asyncio.AbstractServer:
    """Bind a lightweight HTTP server on 0.0.0.0:port for Render Web Service."""
    return await asyncio.start_server(_handle_health_client, host="0.0.0.0", port=port)


async def main() -> None:
    configure_logging()
    logger = logging.getLogger(__name__)

    try:
        settings = Settings.from_env()
    except ValueError as exc:
        logger.error("Sozlamalar xatosi: %s", exc)
        sys.exit(1)

    configure_logging(settings.log_level)
    services = build_services(settings)

    health_server: asyncio.AbstractServer | None = None
    raw_port = os.getenv("PORT", "").strip()
    if raw_port.isdigit() and int(raw_port) > 0:
        port = int(raw_port)
        health_server = await _start_health_server(port)
        logger.info("Health server ishga tushdi (port=%d)", port)

    bot = Bot(
        token=settings.telegram_bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher(services=services)
    dp.include_router(router)

    try:
        await bot.delete_webhook(drop_pending_updates=False)
        await bot.set_my_commands(
            [
                BotCommand(command="start", description="Bot haqida"),
                BotCommand(command="help", description="Qanday ishlatiladi"),
            ]
        )
        logger.info("Bot ishga tushirildi (manba qidirish rejimi)")
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        if health_server is not None:
            health_server.close()
            await health_server.wait_closed()
        await bot.session.close()
        logger.info("Bot sessiyasi yopildi")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass

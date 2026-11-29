"""Shared SSRF protection: URL host checks and public-IP-only DNS resolution."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urlparse


def is_blocked_ip(ip_str: str) -> bool:
    """Return True for any address that is not globally routable (private, CGNAT, loopback...)."""
    ip = ipaddress.ip_address(ip_str.split("%")[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not ip.is_global or ip.is_multicast


def normalized_host(url: str) -> str | None:
    """Return lowercase host without trailing dot and leading www., or None if not http(s)."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return None
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return None
    host = parsed.hostname.lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return host or None


def host_matches_domain(url: str, allowed_domain: str) -> bool:
    """True when url's host equals allowed_domain or is its subdomain."""
    host = normalized_host(url)
    if host is None:
        return False
    target = allowed_domain.lower()
    return host == target or host.endswith(f".{target}")


async def resolves_to_public_ips(url: str) -> bool:
    """Resolve url's host and require every returned address to be public."""
    hostname = urlparse(url.strip()).hostname
    if not hostname:
        return False
    try:
        addr_info = await asyncio.to_thread(socket.getaddrinfo, hostname, None)
    except OSError:
        return False
    if not addr_info:
        return False
    try:
        return not any(is_blocked_ip(entry[4][0]) for entry in addr_info)
    except ValueError:
        return False

"""Dependency-free security helpers for the single-tenant document API."""
import hmac
from pathlib import PurePath
from typing import BinaryIO


def safe_filename(name: str, allowed: tuple[str, ...]) -> tuple[str, str]:
    """Strip directory components, reject unusual names and unsupported suffixes."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not base or len(base) > 180 or any(ord(c) < 32 for c in base):
        raise ValueError("Invalid document name")
    suffix = PurePath(base).suffix.lower()
    if suffix not in allowed:
        raise ValueError("Unsupported file format")
    return base, suffix


def read_bounded(stream: BinaryIO, limit: int) -> bytes:
    """Read at most limit+1 bytes; reject empty or oversized uploads."""
    content = stream.read(limit + 1)
    if len(content) > limit:
        raise ValueError("Upload exceeds size limit")
    if not content:
        raise ValueError("Empty upload")
    return content


def matches_key(expected: str, supplied: str | None) -> bool:
    return bool(expected and supplied and hmac.compare_digest(expected.encode(), supplied.encode()))

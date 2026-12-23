"""On-disk cache for the all-market stock-name catalog (v2.5).

Why this exists
---------------
The all-market stock-name list costs ~12 seconds to download and is the same for
every run, so it is cached. v2.4 kept it in the in-process TTL cache only, which
meant every ``streamlit run`` paid the download again on its first query.

The user asked for a pre-start warmup script: it checks a cache **file**, refreshes
it when missing or older than 24 hours, and only then starts Streamlit. Because
the file lives on disk, the warmup process and the app process can share it —
which an in-process cache cannot do.

This is a deliberate change to the v1 rule "nothing is written to disk". Only the
public stock-name mapping is stored: no API keys, no query history, no personal
data.

File format: JSON with ``{"saved_at": <iso8601>, "stocks": {symbol: name}, ...}``.
Writing is atomic (temp file + replace) so a crash mid-write cannot corrupt it.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

#: The cache is refreshed when the file is older than this.
CATALOG_MAX_AGE_SECONDS = 24 * 60 * 60

DEFAULT_CACHE_PATH = Path(__file__).resolve().parent.parent / ".cache" / "stock_catalog.json"

#: Serialises refresh checks so two concurrent first queries cannot both
#: download the same catalog at once (Streamlit runs one process for all users).
_REFRESH_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class CatalogCacheStatus:
    """Whether the on-disk catalog can be reused."""

    path: Path
    exists: bool
    fresh: bool
    age_seconds: float | None
    stock_count: int

    @property
    def usable(self) -> bool:
        return self.exists and self.fresh and self.stock_count > 0


def cache_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the catalog cache file path."""

    if path is not None:
        return Path(path)
    override = os.environ.get("STOCK_ASSISTANT_CACHE_FILE")
    if override:
        return Path(override)
    return DEFAULT_CACHE_PATH


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def read_catalog(path: str | os.PathLike[str] | None = None) -> dict[str, str] | None:
    """Return the cached symbol -> name mapping, or ``None`` when unreadable."""

    file_path = cache_path(path)
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Catalog cache unreadable (%s): %s", file_path, exc)
        return None
    stocks = payload.get("stocks") if isinstance(payload, dict) else None
    if not isinstance(stocks, dict) or not stocks:
        return None
    return {str(key): str(value) for key, value in stocks.items()}


def status(path: str | os.PathLike[str] | None = None) -> CatalogCacheStatus:
    """Report existence, freshness and size of the catalog cache."""

    file_path = cache_path(path)
    if not file_path.exists():
        return CatalogCacheStatus(file_path, False, False, None, 0)

    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        stocks = payload.get("stocks") if isinstance(payload, dict) else {}
        count = len(stocks) if isinstance(stocks, dict) else 0
    except (OSError, json.JSONDecodeError):
        return CatalogCacheStatus(file_path, True, False, None, 0)

    age = _age_seconds(file_path)
    fresh = age is not None and age <= CATALOG_MAX_AGE_SECONDS
    return CatalogCacheStatus(file_path, True, fresh, age, count)


def _age_seconds(file_path: Path) -> float | None:
    """Age from the file's modification time (cheap and robust)."""

    try:
        mtime = file_path.stat().st_mtime
    except OSError:
        return None
    return max(0.0, time.time() - mtime)


def write_catalog(
    stocks: dict[str, str], path: str | os.PathLike[str] | None = None
) -> Path:
    """Persist the catalog atomically and return the file path."""

    file_path = cache_path(path)
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "saved_at": now_utc().isoformat(),
            "count": len(stocks),
            "stocks": stocks,
        }
        # Write to a sibling temp file first, then replace: a crash mid-write
        # must not leave a half-written cache that later reads would trust.
        temp_path = file_path.with_suffix(file_path.suffix + ".tmp")
        temp_path.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        temp_path.replace(file_path)
    except OSError as exc:
        logger.warning("Failed to write catalog cache (%s): %s", file_path, exc)
    return file_path


def needs_refresh(path: str | os.PathLike[str] | None = None) -> bool:
    """True when the cache is missing, unreadable, stale or empty."""

    return not status(path).usable


def refresh_if_needed(
    refresh: Callable[[], object],
    path: str | os.PathLike[str] | None = None,
) -> bool:
    """Run ``refresh`` only when the cache needs it, one caller at a time.

    The check and the refresh happen under a process-wide lock: two concurrent
    first queries would otherwise both see a stale cache and download the
    catalog twice. The second caller observes the freshly written file and
    does nothing. Returns ``True`` when ``refresh`` actually ran.

    ``refresh`` failures propagate to the caller (the app swallows them and
    falls back to the existing cache).
    """

    with _REFRESH_LOCK:
        if not needs_refresh(path):
            return False
        refresh()
        return True
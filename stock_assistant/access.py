"""Access gate, shared-password review quota and deployment helpers.

Two passwords guard the app on the public Streamlit deployment:

* the **main** password is for the owner and is not limited;
* the **share** password may be shared, and is limited to
  ``SHARE_DAILY_REVIEW_LIMIT`` AI review generations per day.

The quota is a best-effort counter in a JSON file next to the other caches. It
is deliberately *weak*: Streamlit Community Cloud has an ephemeral filesystem,
so a restart can reset the count. That trade-off was accepted for the free
tier; the file is only meaningful while the same container keeps running.

Passwords are read from Streamlit secrets (``st.secrets``) or the environment,
never hard-coded. A process-wide lock serialises quota updates so two sessions
cannot both take the last slot.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import disk_cache
from .config import PROJECT_ROOT

logger = logging.getLogger(__name__)

#: Role of the current session.
ROLE_MAIN = "main"
ROLE_SHARE = "share"

#: AI review generations allowed per day for the share password.
SHARE_DAILY_REVIEW_LIMIT = 10

DEFAULT_USAGE_PATH = PROJECT_ROOT / ".cache" / "review_usage.json"

#: Process-wide lock for quota read-modify-write cycles.
_QUOTA_LOCK = threading.Lock()

#: Last known counts when the usage file could not be read or written. The
#: quota is explicitly a weak limit (a restart resets it), but losing the
#: count on every write would make the limit meaningless, so the process
#: keeps a memory fallback keyed by (path, date). Never written to disk.
_MEMORY_USAGE: dict[tuple[str, str], int] = {}


@dataclass(frozen=True, slots=True)
class AccessConfig:
    main_password: str
    share_password: str

    @property
    def gate_enabled(self) -> bool:
        return bool(self.main_password or self.share_password)


@dataclass(frozen=True, slots=True)
class UsageState:
    date: str
    count: int

    @property
    def remaining(self) -> int:
        return max(0, SHARE_DAILY_REVIEW_LIMIT - self.count)


# ----------------------------------------------------------------------
# Password configuration
# ----------------------------------------------------------------------
def load_access_config(secrets: Any | None = None) -> AccessConfig:
    """Read the passwords from Streamlit secrets, then the environment."""

    def lookup(key: str) -> str:
        if secrets is not None:
            try:
                value = secrets.get(key)
            except Exception:  # noqa: BLE001 - secrets may be absent/broken
                value = None
            if isinstance(value, str) and value.strip():
                return value.strip()
        return (os.environ.get(key) or "").strip()

    return AccessConfig(
        main_password=lookup("APP_MAIN_PASSWORD"),
        share_password=lookup("APP_SHARE_PASSWORD"),
    )


def identify_role(password: str, config: AccessConfig) -> str | None:
    """Return the role for a password, or ``None`` when it does not match."""

    candidate = (password or "").strip()
    if not candidate:
        return None
    # Compare against both so the result does not depend on evaluation order.
    if config.main_password and _same(candidate, config.main_password):
        return ROLE_MAIN
    if config.share_password and _same(candidate, config.share_password):
        return ROLE_SHARE
    return None


def _same(a: str, b: str) -> bool:
    import hmac

    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


# ----------------------------------------------------------------------
# Persistent auth token (cookie-based, 5-hour expiry)
# ----------------------------------------------------------------------
#: Auth cookie name stored in the browser.
AUTH_COOKIE = "stock_auth_token"

#: Cookie lifetime in seconds (5 hours).
AUTH_COOKIE_MAX_AGE = 5 * 3600

_TOKEN_SEP = "."
_TOKEN_PREFIX = "v1"


def _derive_hmac_key(config: AccessConfig) -> bytes:
    """Derive a stable HMAC key from the configured passwords.

    The key is derived from both passwords so it changes only when the
    passwords change.  When no passwords are configured the gate is
    disabled anyway, so the key is never used.
    """
    material = f"{config.main_password}|{config.share_password}"
    return hashlib.sha256(material.encode("utf-8")).digest()


def generate_auth_token(role: str, key: bytes) -> str:
    """Return a signed auth token for *role*."""
    expires_at = int(time.time()) + AUTH_COOKIE_MAX_AGE
    payload = f"{_TOKEN_PREFIX}{_TOKEN_SEP}{role}{_TOKEN_SEP}{expires_at}"
    sig = hmac.new(key, payload.encode("utf-8"), "sha256").hexdigest()
    return f"{payload}{_TOKEN_SEP}{sig}"


def verify_auth_token(token: str, key: bytes) -> str | None:
    """Return the role if *token* is valid and not expired, else ``None``."""
    if not token or _TOKEN_SEP not in token:
        return None
    try:
        prefix, role, expires_str, sig = token.rsplit(_TOKEN_SEP, 3)
    except ValueError:
        return None
    if prefix != _TOKEN_PREFIX:
        return None
    payload = f"{prefix}{_TOKEN_SEP}{role}{_TOKEN_SEP}{expires_str}"
    expected_sig = hmac.new(key, payload.encode("utf-8"), "sha256").hexdigest()
    if not hmac.compare_digest(expected_sig.encode("utf-8"), sig.encode("utf-8")):
        return None
    try:
        if int(expires_str) < int(time.time()):
            return None
    except (ValueError, TypeError):
        return None
    return role


# ----------------------------------------------------------------------
# Daily quota
# ----------------------------------------------------------------------
def local_date(now: datetime | None = None) -> str:
    """Calendar date in Asia/Shanghai as ``YYYY-MM-DD``."""

    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    try:
        from zoneinfo import ZoneInfo

        moment = moment.astimezone(ZoneInfo("Asia/Shanghai"))
    except Exception:  # noqa: BLE001 - tzdata missing; fall back to UTC+8
        from datetime import timedelta

        moment = moment.astimezone(timezone(timedelta(hours=8)))
    return moment.strftime("%Y-%m-%d")


def usage_path(path: str | os.PathLike[str] | None = None) -> Path:
    if path is not None:
        return Path(path)
    override = os.environ.get("STOCK_ASSISTANT_USAGE_FILE")
    if override:
        return Path(override)
    return DEFAULT_USAGE_PATH


def read_usage(
    path: str | os.PathLike[str] | None = None,
    *,
    today: str | None = None,
) -> UsageState:
    """Return today's count; a count from another day is treated as zero."""

    day = today or local_date()
    file_path = usage_path(path)
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return UsageState(day, _memory_count(file_path, day))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Review usage file unreadable (%s): %s", file_path, exc)
        return UsageState(day, _memory_count(file_path, day))
    if not isinstance(payload, dict) or payload.get("date") != day:
        return UsageState(day, 0)
    try:
        count = int(payload.get("count", 0))
    except (TypeError, ValueError):
        count = 0
    return UsageState(day, max(0, count))


def _memory_count(file_path: Path, day: str) -> int:
    return _MEMORY_USAGE.get((str(file_path), day), 0)


def _write_usage(
    state: UsageState, path: str | os.PathLike[str] | None
) -> None:
    file_path = usage_path(path)
    key = (str(file_path), state.date)
    _MEMORY_USAGE.clear()
    _MEMORY_USAGE[key] = state.count
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"date": state.date, "count": state.count}
        temp_path = file_path.with_suffix(file_path.suffix + ".tmp")
        temp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temp_path.replace(file_path)
    except OSError as exc:
        logger.warning("Failed to write review usage (%s): %s", file_path, exc)


def remaining_reviews(
    path: str | os.PathLike[str] | None = None,
    *,
    today: str | None = None,
) -> int:
    return read_usage(path, today=today).remaining


def quota_exhausted(
    path: str | os.PathLike[str] | None = None,
    *,
    today: str | None = None,
) -> bool:
    return remaining_reviews(path, today=today) <= 0


def record_review_use(
    path: str | os.PathLike[str] | None = None,
    *,
    today: str | None = None,
) -> UsageState:
    """Increment today's count atomically and return the new state."""

    with _QUOTA_LOCK:
        state = read_usage(path, today=today)
        updated = UsageState(state.date, state.count + 1)
        _write_usage(updated, path)
        return updated


# ----------------------------------------------------------------------
# Deployment helpers
# ----------------------------------------------------------------------
def is_cloud() -> bool:
    """True when running on a hosted Streamlit deployment."""

    return bool(
        os.environ.get("STREAMLIT_SHARING_MODE")
        or os.environ.get("STREAMLIT_SERVER_HEADLESS", "").lower() in {"1", "true"}
    )


def catalog_refresh_enabled() -> bool:
    """Whether the first query should refresh the catalog itself.

    Locally, ``run_app.bat`` runs ``warmup.py`` before Streamlit so the cache is
    already warm. On the cloud that script never runs, so the first query has to
    do the check/download instead.
    """

    override = os.environ.get("STOCK_ASSISTANT_PRELOAD")
    if override is not None:
        return override.strip() == "1"
    if os.environ.get("STOCK_ASSISTANT_NO_PRELOAD") == "1":
        return False
    return is_cloud()


# ----------------------------------------------------------------------
# Metrics only used for diagnostics
# ----------------------------------------------------------------------
def describe() -> dict[str, Any]:
    """Small diagnostics payload (no secrets)."""

    return {
        "cloud": is_cloud(),
        "catalog_refresh_enabled": catalog_refresh_enabled(),
        "usage_file": str(usage_path()),
        "catalog_file": str(disk_cache.cache_path()),
    }

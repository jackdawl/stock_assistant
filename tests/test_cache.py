from __future__ import annotations

from stock_assistant import disk_cache
from stock_assistant.cache import TTLCache


def test_cache_get_set_expiry_and_clear():
    now = [0.0]
    cache = TTLCache(clock=lambda: now[0])
    cache.set("a", 1, ttl_seconds=10)
    assert cache.get("a") == 1
    now[0] = 9.9
    assert cache.get("a") == 1
    now[0] = 10.0
    assert cache.get("a") is None
    assert len(cache) == 0


def test_cache_get_or_set_calls_factory_once_and_clear():
    now = [0.0]
    cache = TTLCache(clock=lambda: now[0])
    calls = []

    def factory():
        calls.append(1)
        return {"value": 42}

    assert cache.get_or_set("key", 30, factory) == {"value": 42}
    assert cache.get_or_set("key", 30, factory) == {"value": 42}
    assert len(calls) == 1
    cache.clear()
    assert cache.get("key") is None


def test_cache_nonpositive_ttl_is_not_stored():
    now = [0.0]
    cache = TTLCache(clock=lambda: now[0])
    cache.set("a", 1, ttl_seconds=0)
    assert cache.get("a") is None


def test_cache_delete_removes_only_that_key():
    cache = TTLCache()
    cache.set("a", 1, ttl_seconds=60)
    cache.set("b", 2, ttl_seconds=60)
    cache.delete("a")
    assert cache.get("a") is None
    assert cache.get("b") == 2
    # Deleting a missing key is a no-op.
    cache.delete("missing")


def test_refresh_if_needed_runs_only_when_stale(tmp_path):
    path = tmp_path / "stock_catalog.json"
    calls: list[int] = []

    def refresh():
        calls.append(1)
        disk_cache.write_catalog({"sh600000": "浦发银行"}, path)

    # Missing file -> refresh runs once and writes it.
    assert disk_cache.refresh_if_needed(refresh, path) is True
    assert calls == [1]

    # Fresh file -> no refresh.
    assert disk_cache.refresh_if_needed(refresh, path) is False
    assert calls == [1]

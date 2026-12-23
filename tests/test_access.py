from __future__ import annotations

from datetime import datetime, timezone

from stock_assistant import access


def _reset_memory() -> None:
    access._MEMORY_USAGE.clear()


def test_identify_role_matches_main_and_share():
    config = access.AccessConfig("main-pass", "share-pass")

    assert access.identify_role("main-pass", config) == access.ROLE_MAIN
    assert access.identify_role("share-pass", config) == access.ROLE_SHARE
    assert access.identify_role("wrong", config) is None
    assert access.identify_role("", config) is None


def test_share_and_main_are_independent():
    config = access.AccessConfig("only-main", "")

    assert access.identify_role("only-main", config) == access.ROLE_MAIN
    assert access.identify_role("", config) is None


def test_quota_counts_ten_and_resets_on_a_new_day(tmp_path):
    _reset_memory()
    path = tmp_path / "usage.json"

    for _ in range(access.SHARE_DAILY_REVIEW_LIMIT):
        access.record_review_use(path, today="2026-12-23")

    state = access.read_usage(path, today="2026-12-23")
    assert state.count == 10
    assert state.remaining == 0
    assert access.quota_exhausted(path, today="2026-12-23")

    # A new day starts from zero even though yesterday's count is on disk.
    assert access.read_usage(path, today="2026-12-24").count == 0
    assert not access.quota_exhausted(path, today="2026-12-24")


def test_local_date_uses_shanghai_timezone():
    moment = datetime(2026, 12, 23, 16, 30, tzinfo=timezone.utc)

    assert access.local_date(moment) == "2026-12-24"
    assert (
        access.local_date(datetime(2026, 12, 23, 15, 59, tzinfo=timezone.utc))
        == "2026-12-23"
    )


def test_unreadable_usage_file_does_not_crash(tmp_path):
    _reset_memory()
    path = tmp_path / "usage.json"
    path.write_text("not json", encoding="utf-8")

    assert access.read_usage(path, today="2026-12-23").count == 0
    assert not access.quota_exhausted(path, today="2026-12-23")


def test_unwritable_usage_file_falls_back_to_memory(monkeypatch, tmp_path):
    """The count must survive a write failure within the process."""

    _reset_memory()
    path = tmp_path / "usage.json"
    real_write = access._write_usage
    failures = {"left": 1}

    def write_then_fail(state, p):
        real_write(state, p)
        if failures["left"]:
            failures["left"] -= 1
            raise OSError("disk full")

    monkeypatch.setattr(access, "_write_usage", write_then_fail)
    try:
        access.record_review_use(path, today="2026-12-23")
    except OSError:
        pass
    # Remove the file: the next read must fall back to the in-memory count.
    path.unlink(missing_ok=True)

    assert access.read_usage(path, today="2026-12-23").count == 1


def test_preload_flag_rules(monkeypatch):
    for key in ("STOCK_ASSISTANT_PRELOAD", "STOCK_ASSISTANT_NO_PRELOAD",
                "STREAMLIT_SHARING_MODE", "STREAMLIT_SERVER_HEADLESS"):
        monkeypatch.delenv(key, raising=False)

    # Local run without warmup flag: get_service does not preload.
    assert not access.catalog_refresh_enabled()

    # Hosted Streamlit: the first query refreshes the catalog.
    monkeypatch.setenv("STREAMLIT_SHARING_MODE", "1")
    assert access.catalog_refresh_enabled()

    # Explicit override wins.
    monkeypatch.setenv("STOCK_ASSISTANT_PRELOAD", "0")
    assert not access.catalog_refresh_enabled()
    monkeypatch.setenv("STOCK_ASSISTANT_PRELOAD", "1")
    assert access.catalog_refresh_enabled()

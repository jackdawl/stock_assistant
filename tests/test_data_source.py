from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from stock_assistant.cache import TTLCache
from stock_assistant.codes import normalize_code
from stock_assistant.config import Settings
from stock_assistant.data_source import (
    AkShareDataSource,
    build_annual_fundamentals,
    normalize_balance_sheet,
    normalize_cash_flow,
    normalize_income_statement,
    normalize_monthly_shares,
    normalize_repurchases,
)
from stock_assistant.errors import DataSourceError, StockNotFoundError


def settings(retry_count: int = 0) -> Settings:
    return Settings(
        config_path=Path("config.toml"),
        history_years=10,
        timezone="Asia/Shanghai",
        disclaimer="数据仅供参考，不构成投资建议。",
        show_data_source=True,
        show_data_timestamp=True,
        display_decimals=2,
        business_model_enabled=False,
        request_timeout_seconds=15,
        retry_count=retry_count,
        provider="akshare",
    )


def raw_income() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "报告日": ["20251231", "20250630", "20241231", "20231231"],
            "类型": ["合并期末"] * 4,
            "营业收入": [200.0, 90.0, 180.0, 160.0],
            "营业成本": [120.0, 55.0, 100.0, 90.0],
            "销售费用": [8.0, 4.0, 7.0, 6.0],
            "管理费用": [4.0, 2.0, 3.0, 3.0],
            "研发费用": [6.0, 3.0, 5.0, 4.0],
            "归属于母公司所有者的净利润": [40.0, 18.0, 30.0, 20.0],
            "基本每股收益": [1.1, 0.5, 0.9, 0.7],
        }
    )


def raw_balance() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "报告日": ["20251231", "20241231", "20231231"],
            "类型": ["合并期末"] * 3,
            "存货": [30.0, 28.0, 26.0],
            "应收账款": [5.0, 4.0, 3.0],
            "固定资产": [999.0, 999.0, 999.0],
            "固定资产净额": [210.0, 200.0, 190.0],
            "短期借款": [10.0, 9.0, 8.0],
            "长期借款": [40.0, 39.0, 38.0],
        }
    )


def raw_cash() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "报告日": ["20251231", "20241231", "20231231"],
            "类型": ["合并期末"] * 3,
            "期末现金及现金等价物余额": [60.0, 55.0, 50.0],
            "购建固定资产、无形资产和其他长期资产所支付的现金": [5.0, 4.0, 3.0],
        }
    )


def raw_shares() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2025-12-31", "2025-11-28", "2024-12-31", "2023-12-29"],
            "outstanding_share": [1_000.0, 900.0, 950.0, 900.0],
        }
    )


class FakeAkShare:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []
        self.spot = pd.DataFrame(
            {
                "代码": ["sh600519", "sz300750", "bj920001"],
                "名称": ["贵州茅台", "宁德时代", "北交所样例"],
            }
        )
        self.individual_info = pd.DataFrame(
            {"item": ["股票简称"], "value": ["贵州茅台"]}
        )

    def _record(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))

    def stock_zh_a_spot_sina(self):
        self._record("stock_zh_a_spot_sina")
        return self.spot

    def stock_individual_info_em(self, symbol):
        self._record("stock_individual_info_em", symbol=symbol)
        return self.individual_info

    def stock_financial_report_sina(self, symbol, indicator):
        self._record("stock_financial_report_sina", symbol=symbol, indicator=indicator)
        return {
            "利润表": raw_income(),
            "资产负债表": raw_balance(),
            "现金流量表": raw_cash(),
        }[indicator]

    def stock_zh_a_hist_sina(self, symbol, period, start_date, end_date, adjust):
        self._record(
            "stock_zh_a_hist_sina",
            symbol=symbol,
            period=period,
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
        )
        return raw_shares()

    def stock_repurchase_em(self):
        self._record("stock_repurchase_em")
        return pd.DataFrame(
            {
                "股票代码": ["600519", "000001", "600519"],
                "回购起始时间": ["2024-01-02", "2023-01-02", "2024-01-02"],
                "实施进度": ["实施中", "完成", "实施中"],
                "已回购股份数量": [1_000_000.0, 2_000_000.0, 1_000_000.0],
                "已回购金额": [50_000_000.0, 20_000_000.0, 50_000_000.0],
                "最新公告日期": ["2024-06-01", "2023-12-01", "2024-06-01"],
            }
        )


def test_income_statement_normalization_uses_annual_consolidated_rows():
    result = normalize_income_statement(raw_income())
    assert list(result["year"]) == [2023, 2024, 2025]
    row_2025 = result.loc[result["year"] == 2025].iloc[0]
    assert row_2025["revenue"] == 200.0
    assert row_2025["net_profit_parent"] == 40.0
    assert row_2025["basic_eps"] == 1.1


def test_income_statement_supports_net_profit_label_variant():
    raw = pd.DataFrame(
        {
            "报告日": ["20251231", "20241231"],
            "类型": ["合并期末", "合并期末"],
            "营业收入": [1000.0, 900.0],
            "归属于母公司的净利润": [135.0, 127.0],
            "基本每股收益": [7.68, 7.16],
        }
    )
    result = normalize_income_statement(raw)
    assert result["net_profit_parent"].tolist() == [127.0, 135.0]


@pytest.mark.parametrize(
    ("name", "normalizer", "expected_columns"),
    [
        (
            "balance",
            normalize_balance_sheet,
            {
                "inventory",
                "accounts_receivable",
                "fixed_assets",
                "short_term_borrowings",
                "long_term_borrowings",
            },
        ),
        (
            "cash",
            normalize_cash_flow,
            {"cash_and_equivalents", "capex"},
        ),
    ],
)
def test_balance_and_cash_normalization(name, normalizer, expected_columns):
    raw = raw_balance() if name == "balance" else raw_cash()
    result = normalizer(raw)
    assert set(expected_columns).issubset(result.columns)
    assert result["year"].tolist() == [2023, 2024, 2025]
    assert result.iloc[-1]["year"] == 2025


def test_balance_chooses_fixed_assets_net_amount_before_other_variants():
    result = normalize_balance_sheet(raw_balance())
    assert result.iloc[-1]["fixed_assets"] == 210.0


def test_monthly_shares_use_december_last_trading_day():
    result = normalize_monthly_shares(raw_shares())
    assert result.index.tolist() == [2023, 2024, 2025]
    assert result.loc[2025] == 1_000.0
    assert result.loc[2024] == 950.0


def test_build_annual_fundamentals_merges_statements_and_shares():
    merged = build_annual_fundamentals(
        normalize_income_statement(raw_income()),
        normalize_balance_sheet(raw_balance()),
        normalize_cash_flow(raw_cash()),
        normalize_monthly_shares(raw_shares()),
    )
    assert merged.index.tolist() == [2023, 2024, 2025]
    assert merged.loc[2025, "revenue"] == 200.0
    assert merged.loc[2025, "inventory"] == 30.0
    assert merged.loc[2025, "cash_and_equivalents"] == 60.0
    assert merged.loc[2025, "capex"] == 5.0
    assert merged.loc[2025, "circulating_a_shares"] == 1_000.0
    assert merged.loc[2023, "circulating_a_shares"] == 900.0


def test_missing_balance_fields_stay_missing():
    raw = raw_balance().drop(columns=["长期借款"])
    result = normalize_balance_sheet(raw)
    assert result["long_term_borrowings"].isna().all()


def test_repurchase_normalization_filters_code_and_deduplicates():
    raw = FakeAkShare().stock_repurchase_em()
    records = normalize_repurchases(raw, "600519")
    assert len(records) == 1
    record = records[0]
    assert record.plan_start == date(2024, 1, 2)
    assert record.progress == "实施中"
    assert record.repurchased_shares == 1_000_000.0
    assert record.repurchased_amount == 50_000_000.0
    assert record.latest_announcement == date(2024, 6, 1)


def test_data_source_fetches_and_caches_with_fake_akshare():
    fake = FakeAkShare()
    cache = TTLCache()
    source = AkShareDataSource(settings(), cache=cache, akshare_module=fake)
    code = normalize_code("600519")

    profile = source.fetch_profile(code)
    assert profile.name == "贵州茅台"
    assert profile.exchange == "上交所"
    assert source.fetch_profile(code).name == "贵州茅台"

    frame = source.fetch_annual_fundamentals(code)
    assert frame.loc[2025, "revenue"] == 200.0
    assert frame.loc[2025, "circulating_a_shares"] == 1_000.0
    assert source.fetch_listing_year(code) == 2023
    hist_calls = [
        call for call in fake.calls if call[0] == "stock_zh_a_hist_sina"
    ]
    assert hist_calls[0][2]["start_date"] == "19900101"

    records = source.fetch_repurchases(code)
    assert len(records) == 1

    # Second calls are served by cache; remote calls remain one each.
    source.fetch_annual_fundamentals(code)
    source.fetch_repurchases(code)
    call_names = [call[0] for call in fake.calls]
    assert call_names.count("stock_zh_a_spot_sina") == 1
    assert call_names.count("stock_financial_report_sina") == 3
    assert call_names.count("stock_zh_a_hist_sina") == 1
    assert call_names.count("stock_repurchase_em") == 1

    source.clear_cache()
    assert len(cache) == 0


def test_data_source_rejects_unknown_supported_prefix_code():
    fake = FakeAkShare()
    source = AkShareDataSource(settings(), akshare_module=fake)
    with pytest.raises(StockNotFoundError):
        source.fetch_profile(normalize_code("600999"))


def test_data_source_falls_back_to_individual_info_when_catalog_fails():
    class CatalogFails(FakeAkShare):
        def stock_zh_a_spot_sina(self):
            self._record("stock_zh_a_spot_sina")
            raise RuntimeError("catalog unavailable")

    fake = CatalogFails()
    source = AkShareDataSource(settings(), akshare_module=fake)
    profile = source.fetch_profile(normalize_code("600519"))
    assert profile.name == "贵州茅台"
    assert [call[0] for call in fake.calls].count("stock_individual_info_em") == 1


def test_preload_catalog_warms_the_cache_for_the_first_query(tmp_path):
    """v2.4: the startup preload must let the first query skip the download."""

    fake = FakeAkShare()
    source = AkShareDataSource(settings(), akshare_module=fake)
    source._disk_cache_path = tmp_path / "catalog.json"  # isolated from the repo

    assert source.catalog_ready() is False
    assert source.preload_catalog() is True
    assert source.catalog_ready() is True

    # The preload already populated the cache, so resolving a name must not
    # download the all-market list a second time.
    before = [call[0] for call in fake.calls].count("stock_zh_a_spot_sina")
    profile = source.fetch_profile(normalize_code("600519"))
    after = [call[0] for call in fake.calls].count("stock_zh_a_spot_sina")
    assert profile.name == "贵州茅台"
    assert after == before


def test_preload_catalog_is_idempotent_and_survives_failure(tmp_path):
    """A failed preload must not raise; the query falls back to per-stock info."""

    class CatalogDown(FakeAkShare):
        def stock_zh_a_spot_sina(self):
            self._record("stock_zh_a_spot_sina")
            raise RuntimeError("offline")

    source = AkShareDataSource(settings(), akshare_module=CatalogDown())
    source._disk_cache_path = tmp_path / "catalog.json"

    assert source.preload_catalog() is False
    assert source.catalog_ready() is False
    # Failure is swallowed, so a later query still resolves via the fallback.
    assert source.fetch_profile(normalize_code("600519")).name == "贵州茅台"


# ----------------------------------------------------------------------
# v2.5: on-disk catalog cache
# ----------------------------------------------------------------------
def test_catalog_round_trips_through_the_disk_cache(tmp_path):
    from stock_assistant import disk_cache

    cache_file = tmp_path / "catalog.json"
    assert disk_cache.read_catalog(cache_file) is None
    assert disk_cache.needs_refresh(cache_file) is True

    disk_cache.write_catalog({"sh600519": "贵州茅台"}, cache_file)

    assert disk_cache.read_catalog(cache_file) == {"sh600519": "贵州茅台"}
    state = disk_cache.status(cache_file)
    assert state.exists is True
    assert state.usable is True
    assert state.stock_count == 1
    assert disk_cache.needs_refresh(cache_file) is False


def test_catalog_cache_is_refreshed_after_24_hours(tmp_path):
    import os
    import time

    from stock_assistant import disk_cache

    cache_file = tmp_path / "catalog.json"
    disk_cache.write_catalog({"sh600519": "贵州茅台"}, cache_file)
    assert disk_cache.needs_refresh(cache_file) is False

    # Age the file artificially: 25 hours in the past.
    old = time.time() - 25 * 60 * 60
    os.utime(cache_file, (old, old))

    state = disk_cache.status(cache_file)
    assert state.fresh is False
    assert state.usable is False
    assert disk_cache.needs_refresh(cache_file) is True


def test_preload_reads_the_disk_catalog_without_downloading(tmp_path):
    """The warmup process writes the file; the app must read it, not re-download."""

    from stock_assistant import disk_cache

    cache_file = tmp_path / "catalog.json"
    disk_cache.write_catalog({"sh600519": "贵州茅台", "sz300750": "宁德时代"}, cache_file)

    fake = FakeAkShare()
    source = AkShareDataSource(settings(), akshare_module=fake)
    source._disk_cache_path = cache_file

    assert source.preload_catalog() is True
    assert source.catalog_ready() is True
    downloads = [call[0] for call in fake.calls].count("stock_zh_a_spot_sina")
    assert downloads == 0, "a warm disk cache must not trigger a download"

    profile = source.fetch_profile(normalize_code("600519"))
    assert profile.name == "贵州茅台"


def test_download_writes_the_disk_cache_for_the_next_process(tmp_path):
    from stock_assistant import disk_cache

    cache_file = tmp_path / "catalog.json"
    fake = FakeAkShare()
    source = AkShareDataSource(settings(), akshare_module=fake)
    source._disk_cache_path = cache_file

    catalog = source.fetch_name_catalog()

    assert catalog["sh600519"] == "贵州茅台"
    assert disk_cache.read_catalog(cache_file) == catalog


def test_force_fetch_ignores_the_in_process_cache(tmp_path):
    """v2.5: the 24-hour refresh must really re-download, not reuse memory."""

    from stock_assistant import disk_cache

    cache_file = tmp_path / "catalog.json"
    fake = FakeAkShare()
    source = AkShareDataSource(settings(), akshare_module=fake)
    source._disk_cache_path = cache_file

    source.preload_catalog()
    assert source.catalog_ready() is True
    before = [call[0] for call in fake.calls].count("stock_zh_a_spot_sina")

    source.fetch_name_catalog()  # force=True by default

    after = [call[0] for call in fake.calls].count("stock_zh_a_spot_sina")
    assert after == before + 1, "a forced refresh must hit the network"
    assert disk_cache.read_catalog(cache_file)["sh600519"] == "贵州茅台"


def test_stale_disk_cache_is_refreshed_not_reused(tmp_path):
    """A file older than 24 hours must trigger a download, not be trusted."""

    import os
    import time

    from stock_assistant import disk_cache

    cache_file = tmp_path / "catalog.json"
    disk_cache.write_catalog({"sh600519": "旧名称"}, cache_file)
    old = time.time() - 25 * 60 * 60
    os.utime(cache_file, (old, old))

    fake = FakeAkShare()
    source = AkShareDataSource(settings(), akshare_module=fake)
    source._disk_cache_path = cache_file

    assert source.preload_catalog() is True

    downloads = [call[0] for call in fake.calls].count("stock_zh_a_spot_sina")
    assert downloads == 1, "a stale cache must be refreshed"
    assert disk_cache.read_catalog(cache_file)["sh600519"] == "贵州茅台"


def test_remote_failure_is_wrapped_as_user_facing_data_source_error():
    class AlwaysFails(FakeAkShare):
        def stock_zh_a_spot_sina(self):
            self._record("stock_zh_a_spot_sina")
            raise RuntimeError("offline")

        def stock_individual_info_em(self, symbol):
            self._record("stock_individual_info_em", symbol=symbol)
            raise RuntimeError("offline")

    source = AkShareDataSource(settings(), akshare_module=AlwaysFails())
    with pytest.raises(DataSourceError):
        source.fetch_profile(normalize_code("600519"))

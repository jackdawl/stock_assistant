from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from stock_assistant.codes import InvalidStockCodeError
from stock_assistant.config import Settings
from stock_assistant.errors import DataSourceError
from stock_assistant.models import BusinessModelProfile, RepurchaseRecord, StockProfile
from stock_assistant.report_service import ReportService


def settings() -> Settings:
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
        retry_count=2,
        provider="akshare",
    )


def make_annual() -> pd.DataFrame:
    years = list(range(2015, 2026))
    return pd.DataFrame(
        {
            "revenue": [100.0 + i for i in range(len(years))],
            "operating_cost": [60.0] * len(years),
            "selling_expense": [8.0] * len(years),
            "admin_expense": [4.0] * len(years),
            "rd_expense": [6.0] * len(years),
            "net_profit_parent": [20.0 + i for i in range(len(years))],
            "cash_and_equivalents": [50.0] * len(years),
            "inventory": [30.0] * len(years),
            "accounts_receivable": [25.0] * len(years),
            "fixed_assets": [200.0] * len(years),
            "short_term_borrowings": [10.0] * len(years),
            "long_term_borrowings": [40.0] * len(years),
            "capex": [5.0] * len(years),
            "basic_eps": [1.0] * len(years),
            "circulating_a_shares": [1_000_000.0] * len(years),
        },
        index=pd.Index(years, name="year"),
    )


class FakeProvider:
    def __init__(
        self,
        *,
        fail_repurchases: bool = False,
        annual: pd.DataFrame | None = None,
        listing_year: int | None = None,
        latest_period: pd.DataFrame | None = None,
    ):
        self.fail_repurchases = fail_repurchases
        self.annual = make_annual() if annual is None else annual
        self.listing_year = listing_year
        self.latest_period = latest_period
        self.calls: list[tuple[str, str]] = []
        self.cleared = False

    def fetch_profile(self, code):
        self.calls.append(("profile", code.code))
        return StockProfile(code=code.code, name="测试股票", exchange=code.exchange)

    def fetch_annual_fundamentals(self, code):
        self.calls.append(("annual", code.code))
        return self.annual.copy()

    def fetch_listing_year(self, code):
        self.calls.append(("listing_year", code.code))
        return self.listing_year

    def fetch_repurchases(self, code):
        self.calls.append(("repurchases", code.code))
        if self.fail_repurchases:
            raise RuntimeError("network down")
        return (
            RepurchaseRecord(
                plan_start=date(2024, 1, 2),
                progress="实施中",
                repurchased_shares=1_000_000.0,
                repurchased_amount=50_000_000.0,
                latest_announcement=date(2024, 6, 1),
            ),
        )

    def fetch_latest_period(self, code):
        self.calls.append(("latest_period", code.code))
        if self.latest_period is None:
            return None
        return self.latest_period.copy()

    def clear_cache(self):
        self.cleared = True


def test_build_report_assembles_profile_indicators_years_and_repurchases():
    provider = FakeProvider()
    service = ReportService(provider, settings())

    report = service.build_report("600519")

    assert report.profile.code == "600519"
    assert report.profile.exchange == "上交所"
    assert len(report.indicators) == 13
    assert report.latest_year == 2025
    assert report.earliest_year == 2016
    assert len(report.repurchases) == 1
    assert report.repurchase_error is None
    assert report.fetched_at.tzinfo is not None
    # v2.3 runs the stages in page order; the annual figures are fetched in
    # stage 2, alongside the latest period.
    assert ("profile", "600519") in provider.calls
    assert ("annual", "600519") in provider.calls
    assert ("latest_period", "600519") in provider.calls
    assert ("repurchases", "600519") in provider.calls
    assert ("listing_year", "600519") in provider.calls


def test_invalid_code_is_rejected_before_any_provider_call():
    provider = FakeProvider()
    service = ReportService(provider, settings())

    with pytest.raises(InvalidStockCodeError):
        service.build_report("600519.SH")
    assert provider.calls == []


def test_empty_annual_data_raises_user_facing_error():
    provider = FakeProvider(annual=make_annual().iloc[0:0])
    service = ReportService(provider, settings())

    with pytest.raises(DataSourceError, match="年度财务数据"):
        service.build_report("600519")


def test_repurchase_failure_does_not_hide_the_rest_of_the_report():
    provider = FakeProvider(fail_repurchases=True)
    service = ReportService(provider, settings())

    report = service.build_report("600519")

    assert len(report.indicators) == 13
    assert report.repurchases == ()
    assert report.repurchase_error is not None
    assert "回购" in report.repurchase_error


def test_listing_year_limits_displayed_indicators_but_keeps_prior_growth_data():
    provider = FakeProvider(listing_year=2020)
    service = ReportService(provider, settings())

    report = service.build_report("600519")

    assert report.listing_year == 2020
    assert report.earliest_year == 2020
    assert report.latest_year == 2025
    growth = next(
        indicator for indicator in report.indicators if indicator.key == "net_profit_growth"
    )
    point_2020 = next(point for point in growth.points if point.year == 2020)
    assert point_2020.value == pytest.approx((25.0 - 24.0) / 24.0 * 100.0)


def test_refresh_clears_provider_cache():
    provider = FakeProvider()
    service = ReportService(provider, settings())
    service.refresh()
    assert provider.cleared is True


def test_stage1_returns_industry_and_business_only():
    """Stage 1 (page top) must not carry annual indicators yet."""

    service = ReportService(
        FakeProvider(), settings(), industry_provider=FakeIndustry()
    )

    report = service.build_industry_base("600519")

    assert report.industry == "白酒Ⅱ"
    assert report.business_model is not None
    # Annual figures belong to stage 2; the report is intentionally partial here.
    assert report.indicators == ()
    assert report.comparison is None
    assert report.latest_period is None
    assert report.latest_year is None


def test_stage2_adds_annual_indicators_and_latest_period():
    service = ReportService(
        FakeProvider(), settings(), industry_provider=FakeIndustry()
    )
    report = service.build_industry_base("600519")

    report = service.with_annual_sections(report)

    assert len(report.indicators) == 13
    assert report.latest_year == 2025
    assert report.earliest_year == 2016
    assert report.annual_error is None
    # Stage 1 content is still there.
    assert report.industry == "白酒Ⅱ"


def test_stage3_adds_comparison_using_stage2_indicators():
    service = ReportService(
        FakeProvider(), settings(), industry_provider=FakeIndustry()
    )
    report = service.build_industry_base("600519")
    report = service.with_annual_sections(report)

    report = service.with_comparison(report)

    assert report.comparison is not None
    assert report.comparison_error is None
    assert len(report.indicators) == 13


def test_stage3_recovers_indicators_when_stage2_missing():
    """方案 B: stage 3 re-fetches (cached) indicators if the report has none."""

    service = ReportService(
        FakeProvider(), settings(), industry_provider=FakeIndustry()
    )
    report = service.build_industry_base("600519")
    assert report.indicators == ()

    report = service.with_comparison(report)

    # The indicators were fetched inside the comparison, so a comparison exists.
    assert report.comparison is not None
    assert report.comparison.target_row is not None


def test_stage2_runs_period_and_annual_concurrently():
    """The latest period and the annual statements must overlap."""

    import time

    class SlowPeriodProvider(FakeProvider):
        def fetch_latest_period(self, code):
            time.sleep(0.2)
            return None

        def fetch_annual_fundamentals(self, code):
            time.sleep(0.2)
            return self.annual.copy()

    service = ReportService(
        SlowPeriodProvider(), settings(), industry_provider=FakeIndustry()
    )
    started = time.perf_counter()
    report = service.with_annual_sections(service.build_industry_base("600519"))
    elapsed = time.perf_counter() - started

    # Two 0.2s tasks: sequential would be >=0.4s; concurrent should be <0.35s.
    assert elapsed < 0.35, f"stage 2 did not run concurrently: {elapsed:.2f}s"
    assert len(report.indicators) == 13


class FakeAssignment:
    industry = "白酒Ⅱ"
    industry_code = "1277"
    candidate_pool_complete = True
    peer_pool = ("000858",)
    peer_names = {"000858": "五粮液"}


class FakeIndustry:
    def fetch_industry_assignment(self, code, *, name):
        return FakeAssignment()

    def fetch_business_model(self, code):
        return BusinessModelProfile(main_business="测试业务")

    def fetch_latest_revenue(self, code):
        return 1.0e12


def test_stage_failures_keep_renderable_report():
    """A failing section must not remove what earlier stages produced."""

    class BoomIndustry:
        def fetch_industry_assignment(self, code, *, name):
            raise RuntimeError("industry down")

        def fetch_business_model(self, code):
            raise RuntimeError("business down")

        def fetch_latest_revenue(self, code):
            return None

    service = ReportService(
        FakeProvider(), settings(), industry_provider=BoomIndustry()
    )
    report = service.build_industry_base("600519")
    report = service.with_annual_sections(report)
    report = service.with_comparison(report)

    assert report.business_model_error is not None
    assert report.comparison_error is not None
    assert len(report.indicators) == 13


def test_concurrency_helper_preserves_order():
    service = ReportService(FakeProvider(), settings())
    assert service._run_concurrently(lambda: "a", lambda: "b", lambda: "c") == (
        "a",
        "b",
        "c",
    )


def make_period() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "revenue": [1.3e11, 1.0e11],
            "operating_cost": [1.2e10, 1.0e10],
            "selling_expense": [3.0e9, 2.0e9],
            "admin_expense": [6.0e9, 5.0e9],
            "rd_expense": [2.5e8, 2.0e8],
            "net_profit_parent": [6.45e10, 6.0e10],
            "cash_and_equivalents": [1.96e11, 1.2e11],
            "inventory": [6.14e10, 6.1e10],
            "accounts_receivable": [3.65e8, 3.0e8],
            "fixed_assets": [2.25e10, 2.2e10],
            "short_term_borrowings": [float("nan")] * 2,
            "long_term_borrowings": [float("nan")] * 2,
            "capex": [1.45e9, 1.0e9],
            "basic_eps": [43.0, 40.0],
        },
        index=pd.to_datetime(["2026-09-30", "2025-09-30"]),
    )


def test_latest_period_is_attached_when_newer_than_annual_year():
    provider = FakeProvider(latest_period=make_period())
    service = ReportService(provider, settings())

    report = service.build_report("600519")

    assert report.latest_period is not None
    assert report.latest_period.report_date.isoformat() == "2026-09-30"
    assert report.latest_period.period_label == "三季报"
    assert report.latest_period_error is None


def test_latest_period_absent_leaves_report_intact():
    """年报已出时没有季报区块，报告其余部分照常返回。"""

    provider = FakeProvider(latest_period=None)
    service = ReportService(provider, settings())

    report = service.build_report("600519")

    assert report.latest_period is None
    assert report.latest_period_error is None
    assert len(report.indicators) == 13


def test_latest_period_failure_does_not_break_report():
    class Boom(FakeProvider):
        def fetch_latest_period(self, code):
            raise RuntimeError("network down")

    service = ReportService(Boom(), settings())
    report = service.build_report("600519")

    assert report.latest_period is None
    assert "季报" in report.latest_period_error
    assert len(report.indicators) == 13

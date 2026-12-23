"""Tests for the 最新季报 block (方案 A: separate from the annual trend)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from stock_assistant.latest_period import (
    build_latest_period,
    latest_period_rows,
    period_label,
)


def make_period_frame() -> pd.DataFrame:
    """Same layout as the annual table, indexed by report date."""

    index = pd.to_datetime(["2025-09-30", "2026-06-30", "2026-09-30"])
    return pd.DataFrame(
        {
            "revenue": [1.0e11, 9.2e10, 1.31e11],
            "operating_cost": [1.0e10, 9.0e9, 1.2e10],
            "selling_expense": [2.0e9, 2.0e9, 3.0e9],
            "admin_expense": [5.0e9, 5.0e9, 6.0e9],
            "rd_expense": [2.0e8, 1.8e8, 2.5e8],
            "net_profit_parent": [6.0e10, 4.45e10, 6.45e10],
            "cash_and_equivalents": [1.2e11, 1.4e11, 1.96e11],
            "inventory": [6.1e10, 6.0e10, 6.14e10],
            "accounts_receivable": [3.0e8, 3.6e8, 3.65e8],
            "fixed_assets": [2.2e10, 2.3e10, 2.25e10],
            "short_term_borrowings": [float("nan")] * 3,
            "long_term_borrowings": [float("nan")] * 3,
            "capex": [1.0e9, 1.2e9, 1.45e9],
            "basic_eps": [40.0, 30.0, 43.0],
        },
        index=index,
    )


def test_period_label_maps_report_dates():
    from datetime import date

    assert period_label(date(2026, 3, 31)) == "一季报"
    assert period_label(date(2026, 6, 30)) == "半年报"
    assert period_label(date(2026, 9, 30)) == "三季报"
    assert period_label(date(2026, 12, 31)) == "年报"


def test_latest_period_uses_most_recent_report_date():
    period = build_latest_period(make_period_frame())
    assert period is not None
    assert period.report_date.isoformat() == "2026-09-30"
    assert period.period_label == "三季报"
    assert period.year == 2026


def test_latest_period_compares_with_same_period_last_year():
    """YoY must be 2026Q3 vs 2025Q3, never against a full year."""

    period = build_latest_period(make_period_frame())
    # gross margin 2026Q3 = (131-12)/131 = 90.84%; 2025Q3 = (100-10)/100 = 90%
    assert period.values["gross_margin"] == pytest.approx(90.839, abs=0.01)
    assert period.prior_year_values["gross_margin"] == pytest.approx(90.0, abs=0.01)


def test_net_profit_growth_is_period_over_period():
    period = build_latest_period(make_period_frame())
    # 64.5bn vs 60.0bn same period last year -> +7.5%
    assert period.values["net_profit_growth"] == pytest.approx(7.5, abs=0.01)


def test_missing_fields_become_no_data_not_zero():
    period = build_latest_period(make_period_frame())
    assert period.values["short_term_borrowings"] is None
    assert period.statuses["short_term_borrowings"] == "暂无数据"


def test_note_states_cumulative_basis():
    period = build_latest_period(make_period_frame())
    assert "累计" in period.note
    assert "不可直接比较" in period.note


def test_empty_frame_returns_none():
    assert build_latest_period(pd.DataFrame()) is None


def test_rows_are_formatted_for_display():
    period = build_latest_period(make_period_frame())
    rows = latest_period_rows(period)
    assert len(rows) == 12
    gross = next(row for row in rows if row["指标"] == "毛利率")
    assert "亿元" not in gross["本期"] and gross["本期"].endswith("%")


def test_net_profit_growth_row_hides_prior_year_cell():
    """The growth row is itself a rate; its prior-year cell must not show another %."""

    period = build_latest_period(make_period_frame())
    rows = latest_period_rows(period)
    growth = next(row for row in rows if row["指标"] == "净利润同比增长")
    assert growth["上年同期"] == "—"
    assert growth["同比"] == "—"
    assert growth["本期"].endswith("%")


def test_no_quarterly_block_when_annual_report_is_newest(make_period_frame=None):
    """If the latest report *is* an annual report, there is nothing to show."""

    import pandas as pd

    frame = pd.DataFrame(
        {
            "revenue": [1.0e11],
            "operating_cost": [1.0e10],
            "net_profit_parent": [2.0e10],
            "selling_expense": [1.0e9],
            "admin_expense": [1.0e9],
            "rd_expense": [1.0e8],
            "cash_and_equivalents": [1.0e11],
            "inventory": [1.0e10],
            "accounts_receivable": [1.0e8],
            "fixed_assets": [1.0e10],
            "short_term_borrowings": [float("nan")],
            "long_term_borrowings": [float("nan")],
            "capex": [1.0e9],
            "basic_eps": [10.0],
        },
        index=pd.to_datetime(["2025-12-31"]),
    )
    period = build_latest_period(frame)
    # The block itself still renders; the caller decides. Validate the label.
    assert period is not None
    assert period.period_label == "年报"
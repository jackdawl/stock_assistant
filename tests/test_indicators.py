from __future__ import annotations

import math

import pandas as pd
import pytest

from stock_assistant.indicators import compute_indicators
from stock_assistant.models import PointStatus


def make_annual_frame() -> pd.DataFrame:
    years = list(range(2015, 2026))
    rows = []
    for index, year in enumerate(years):
        revenue = 100.0 + index * 10
        cost = 60.0
        net_profit = 20.0 + index * 2
        rows.append(
            {
                "year": year,
                "revenue": revenue,
                "operating_cost": cost,
                "selling_expense": 8.0,
                "admin_expense": 4.0,
                "rd_expense": 6.0,
                "net_profit_parent": net_profit,
                "cash_and_equivalents": 50.0 + index,
                "inventory": 30.0 + index,
                "accounts_receivable": 25.0 + index,
                "fixed_assets": 200.0 + index,
                "short_term_borrowings": 10.0,
                "long_term_borrowings": 40.0,
                "capex": 5.0,
                "basic_eps": 1.0 + index / 100,
                "circulating_a_shares": 10_000.0,
            }
        )
    return pd.DataFrame(rows).set_index("year")


def indicator_map(result):
    return {indicator.key: indicator for indicator in result.indicators}


def test_indicator_labels_order_and_year_window():
    result = compute_indicators(make_annual_frame())

    assert result.years == tuple(range(2016, 2026))
    assert [indicator.label for indicator in result.indicators] == [
        "毛利率",
        "销售及管理费用率",
        "研发费用率",
        "净利润增长率",
        "基本每股收益",
        "现金和现金等价物",
        "存货",
        "应收账款净值",
        "房产、厂房和机器设备",
        "短期贷款",
        "长期贷款",
        "资本开支比例",
        "流通股本",
    ]
    assert all(len(indicator.points) == 10 for indicator in result.indicators)


def test_formulas_for_latest_year():
    indicators = indicator_map(compute_indicators(make_annual_frame()))
    latest_year = 2025

    gross_margin = indicators["gross_margin"].latest_point
    assert gross_margin.year == latest_year
    assert gross_margin.value == pytest.approx((200.0 - 60.0) / 200.0 * 100.0)

    selling_admin = indicators["selling_admin_expense_ratio"].latest_point
    assert selling_admin.value == pytest.approx((8.0 + 4.0) / (200.0 - 60.0) * 100.0)

    rd_ratio = indicators["rd_expense_ratio"].latest_point
    assert rd_ratio.value == pytest.approx(6.0 / 200.0 * 100.0)

    growth = indicators["net_profit_growth"].latest_point
    assert growth.value == pytest.approx((40.0 - 38.0) / 38.0 * 100.0)

    assert indicators["basic_eps"].latest_point.value == pytest.approx(1.1)
    assert indicators["cash_and_equivalents"].latest_point.value == 60.0
    assert indicators["inventory"].latest_point.value == 40.0
    assert indicators["accounts_receivable"].latest_point.value == 35.0
    assert indicators["fixed_assets"].latest_point.value == 210.0
    assert indicators["short_term_borrowings"].latest_point.value == 10.0
    assert indicators["long_term_borrowings"].latest_point.value == 40.0
    assert indicators["circulating_a_shares"].latest_point.value == 10_000.0

    capex = indicators["capex_ratio"].latest_point
    assert capex.value == pytest.approx(5.0 / 40.0 * 100.0)


def test_earliest_displayed_year_growth_uses_year_outside_window():
    indicators = indicator_map(compute_indicators(make_annual_frame()))
    earliest_growth = indicators["net_profit_growth"].points[0]
    assert earliest_growth.year == 2016
    # 2016 net profit 22, 2015 net profit 20, even though 2015 is not displayed.
    assert earliest_growth.value == pytest.approx(10.0)


def test_negative_prior_net_profit_uses_absolute_value():
    frame = make_annual_frame()
    frame.loc[2024, "net_profit_parent"] = -100.0
    frame.loc[2025, "net_profit_parent"] = -50.0
    indicators = indicator_map(compute_indicators(frame, history_years=2))
    points = {point.year: point for point in indicators["net_profit_growth"].points}
    assert points[2025].value == pytest.approx(50.0)
    assert points[2024].status is PointStatus.OK


def test_zero_prior_net_profit_and_nonpositive_capex_denominator_are_na():
    frame = make_annual_frame()
    frame.loc[2024, "net_profit_parent"] = 0.0
    frame.loc[2025, "net_profit_parent"] = -20.0
    indicators = indicator_map(compute_indicators(frame, history_years=2))

    growth_points = {p.year: p for p in indicators["net_profit_growth"].points}
    assert growth_points[2024].value == pytest.approx(-100.0)
    assert growth_points[2025].status is PointStatus.NOT_APPLICABLE
    assert growth_points[2025].value is None

    capex_points = {p.year: p for p in indicators["capex_ratio"].points}
    assert capex_points[2024].status is PointStatus.NOT_APPLICABLE
    assert capex_points[2025].status is PointStatus.NOT_APPLICABLE


def test_zero_prior_growth_is_not_applicable():
    frame = make_annual_frame()
    frame.loc[2024, "net_profit_parent"] = 0.0
    frame.loc[2025, "net_profit_parent"] = 5.0
    indicators = indicator_map(compute_indicators(frame, history_years=2))
    points = {p.year: p for p in indicators["net_profit_growth"].points}
    assert points[2025].status is PointStatus.NOT_APPLICABLE


def test_negative_gross_profit_makes_selling_admin_ratio_not_applicable():
    frame = make_annual_frame()
    frame.loc[2025, "operating_cost"] = 250.0
    indicators = indicator_map(compute_indicators(frame, history_years=1))
    point = indicators["selling_admin_expense_ratio"].latest_point
    assert point.status is PointStatus.NOT_APPLICABLE
    gross_margin = indicators["gross_margin"].latest_point
    assert gross_margin.value == pytest.approx((200.0 - 250.0) / 200.0 * 100.0)


def test_missing_fields_become_missing_points_without_filling_zero():
    frame = make_annual_frame()
    frame.loc[2025, "inventory"] = float("nan")
    frame.loc[2025, "rd_expense"] = float("nan")
    frame = frame.drop(columns=["accounts_receivable"])
    indicators = indicator_map(compute_indicators(frame, history_years=1))

    assert indicators["inventory"].latest_point.status is PointStatus.MISSING
    assert indicators["inventory"].latest_point.value is None
    assert indicators["rd_expense_ratio"].latest_point.status is PointStatus.MISSING
    assert indicators["accounts_receivable"].latest_point.status is PointStatus.MISSING
    # Other values in the same year remain available.
    assert indicators["gross_margin"].latest_point.status is PointStatus.OK


def test_min_year_hides_earlier_years_but_growth_uses_full_table():
    result = compute_indicators(make_annual_frame(), history_years=10, min_year=2019)
    assert result.years == tuple(range(2019, 2026))
    indicators = indicator_map(result)
    growth_2019 = next(
        point for point in indicators["net_profit_growth"].points if point.year == 2019
    )
    assert growth_2019.value == pytest.approx((28.0 - 26.0) / 26.0 * 100.0)


def test_min_year_after_all_data_returns_no_indicators():
    result = compute_indicators(make_annual_frame(), history_years=10, min_year=2030)
    assert result.indicators == ()
    assert result.years == ()


def test_short_history_and_empty_frame():
    frame = make_annual_frame()
    short = compute_indicators(frame, history_years=10)
    assert short.years == tuple(range(2016, 2026))

    empty = compute_indicators(pd.DataFrame(), history_years=10)
    assert empty.indicators == ()
    assert empty.years == ()

    only_two = compute_indicators(frame.tail(2), history_years=10)
    assert only_two.years == (2024, 2025)
    growth_points = {p.year: p for p in indicator_map(only_two)["net_profit_growth"].points}
    assert growth_points[2024].status is PointStatus.MISSING
    assert growth_points[2025].status is PointStatus.OK


def test_duplicate_years_keep_last_and_input_is_not_mutated():
    frame = make_annual_frame()
    original = frame.copy(deep=True)
    duplicate = frame.loc[[2025]].copy()
    duplicate.loc[2025, "revenue"] = 300.0
    combined = pd.concat([frame, duplicate])
    indicators = indicator_map(compute_indicators(combined, history_years=1))
    assert indicators["gross_margin"].latest_point.value == pytest.approx(
        (300.0 - 60.0) / 300.0 * 100.0
    )
    pd.testing.assert_frame_equal(frame, original)
    assert not math.isnan(indicators["gross_margin"].latest_point.value)

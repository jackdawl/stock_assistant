from __future__ import annotations

from stock_assistant.charts import build_indicator_chart
from stock_assistant.models import Indicator, IndicatorPoint, PointStatus


def test_chart_skips_non_ok_points_and_keeps_all_years():
    indicator = Indicator(
        key="inventory",
        label="存货",
        kind="amount",
        points=(
            IndicatorPoint(2023, 120_000_000.0),
            IndicatorPoint(2024, None, PointStatus.MISSING),
            IndicatorPoint(2025, 150_000_000.0),
        ),
    )
    figure = build_indicator_chart(indicator)
    assert figure is not None
    trace = figure.data[0]
    assert list(trace.x) == ["2023", "2024", "2025"]
    assert list(trace.y[:1]) == [1.2]
    assert trace.y[1] is None
    assert trace.y[2] == 1.5
    assert figure.layout.yaxis.title.text == "亿元"
    assert "%{x} 年" in trace.hovertemplate


def test_chart_returns_none_when_all_points_are_missing():
    indicator = Indicator(
        key="borrowings",
        label="短期贷款",
        kind="amount",
        points=(IndicatorPoint(2025, None, PointStatus.MISSING),),
    )
    assert build_indicator_chart(indicator) is None


def test_chart_percent_uses_percent_unit_and_tooltip():
    indicator = Indicator(
        key="gross_margin",
        label="毛利率",
        kind="percent",
        points=(IndicatorPoint(2025, 12.345),),
    )
    figure = build_indicator_chart(indicator)
    assert figure is not None
    assert figure.layout.yaxis.title.text == "%"
    assert list(figure.data[0].customdata) == ["12.35%"]

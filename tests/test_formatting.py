from __future__ import annotations

from datetime import date

import pytest

from stock_assistant.formatting import (
    display_number,
    format_date,
    format_indicator_value,
    format_optional_amount,
    format_optional_shares,
    unit_label,
)
from stock_assistant.models import PointStatus


def test_display_units_and_number_conversion():
    assert unit_label("percent") == "%"
    assert unit_label("amount") == "亿元"
    assert unit_label("per_share") == "元/股"
    assert unit_label("shares") == "亿股"

    assert display_number(1_234_567_890.0, "amount") == pytest.approx(12.3456789)
    assert display_number(123_456_789.0, "shares") == pytest.approx(1.23456789)
    assert display_number(12.3456, "percent") == pytest.approx(12.3456)
    assert display_number(None, "amount") is None


def test_format_indicator_values():
    assert format_indicator_value(12.3456, "percent") == "12.35%"
    assert format_indicator_value(1_234_567_890.0, "amount") == "12.35 亿元"
    assert format_indicator_value(-1_234_567_890.0, "amount") == "-12.35 亿元"
    assert format_indicator_value(1.2345, "per_share") == "1.23 元/股"
    assert format_indicator_value(123_456_789.0, "shares") == "1.23 亿股"
    assert format_indicator_value(0.0, "amount") == "0.00 亿元"
    assert format_indicator_value(None, "percent") == "暂无数据"
    assert (
        format_indicator_value(
            None, "percent", status=PointStatus.NOT_APPLICABLE
        )
        == "不适用"
    )


def test_format_optional_amounts_and_shares():
    assert format_optional_amount(123_456_789.0) == "1.23"
    assert format_optional_amount(None) == "暂无数据"
    assert format_optional_shares(123_456_789.0) == "1.23"
    assert format_optional_shares(None) == "暂无数据"


def test_format_date():
    assert format_date(date(2025, 12, 31)) == "2025-12-31"
    assert format_date(None) == "—"

"""Display formatting for indicator values and repository rows."""

from __future__ import annotations

import math
from datetime import date

from .models import PointStatus, ValueKind

AMOUNT_SCALE = 1e8  # 元 -> 亿元
SHARE_SCALE = 1e8   # 股 -> 亿股
MISSING_LABEL = "暂无数据"
NOT_APPLICABLE_LABEL = "不适用"

_KIND_UNITS: dict[ValueKind, str] = {
    "percent": "%",
    "amount": "亿元",
    "per_share": "元/股",
    "shares": "亿股",
}


def unit_label(kind: ValueKind) -> str:
    return _KIND_UNITS[kind]


def to_display_number(value: float | None, kind: ValueKind) -> float | None:
    """Convert a raw value to the configured display unit."""

    if value is None or not math.isfinite(value):
        return None
    if kind == "amount":
        return value / AMOUNT_SCALE
    if kind == "shares":
        return value / SHARE_SCALE
    return float(value)


def display_number(value: float | None, kind: ValueKind) -> float | None:
    """Return the display-unit number used by charts (maybe ``None``)."""

    return to_display_number(value, kind)


def format_number(value: float | None, decimals: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return MISSING_LABEL
    return f"{value:,.{decimals}f}"


def format_indicator_value(
    value: float | None,
    kind: ValueKind,
    *,
    status: PointStatus = PointStatus.OK,
    decimals: int = 2,
    with_unit: bool = True,
) -> str:
    """Format a raw indicator value for display."""

    if status is PointStatus.NOT_APPLICABLE:
        return NOT_APPLICABLE_LABEL
    number = to_display_number(value, kind)
    if number is None:
        return MISSING_LABEL
    text = format_number(number, decimals)
    if with_unit:
        if kind == "percent":
            text = f"{text}%"
        else:
            text = f"{text} {unit_label(kind)}"
    return text


def format_optional_amount(value: float | None, decimals: int = 2) -> str:
    """Format a raw yuan amount as 亿元, or 暂无数据."""

    return format_number(to_display_number(value, "amount"), decimals)


def format_optional_shares(value: float | None, decimals: int = 2) -> str:
    """Format a raw share count as 亿股, or 暂无数据."""

    return format_number(to_display_number(value, "shares"), decimals)


def format_date(value: date | None) -> str:
    return value.isoformat() if value is not None else "—"

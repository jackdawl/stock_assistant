"""The "最新季报" block: latest interim report when the year's annual report is out.

Why it exists
-------------
The report's annual series stops at the last **disclosed** fiscal year. Early in a
new year (or whenever the current year's annual report is not out yet), users
still want to see where the company stands now. The user confirmed 方案 A: show
the latest quarterly report **separately**, never mixed into the annual trend.

Why it cannot be merged into the annual series
----------------------------------------------
A-share quarterly statements are **year-to-date cumulative** (三季报 is January to
September, not Q3 alone). Putting "2026: 130.9bn" next to "2025: 168.8bn" would
compare 9 months against 12. This module therefore:

* computes the same formulas as :mod:`stock_assistant.indicators`,
* uses **same-period-last-year** for a YoY comparison instead of the prior full
  year, so quarters are compared with quarters.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import pandas as pd

from .formatting import to_display_number
from .models import LatestPeriod, ValueKind

#: Indicator keys reported in the 最新季报 block. Flows (revenue-based ratios) and
#: stock (balance-sheet) items are both included; the value types are marked below.
_QUARTER_SPECS: tuple[tuple[str, str, ValueKind], ...] = (
    ("gross_margin", "毛利率", "percent"),
    ("selling_admin_expense_ratio", "销售及管理费用率", "percent"),
    ("rd_expense_ratio", "研发费用率", "percent"),
    ("net_profit_growth", "净利润同比增长", "percent"),
    ("basic_eps", "基本每股收益", "per_share"),
    ("cash_and_equivalents", "现金和现金等价物", "amount"),
    ("inventory", "存货", "amount"),
    ("accounts_receivable", "应收账款净值", "amount"),
    ("fixed_assets", "房产、厂房和机器设备", "amount"),
    ("short_term_borrowings", "短期贷款", "amount"),
    ("long_term_borrowings", "长期贷款", "amount"),
    ("capex_ratio", "资本开支比例", "percent"),
)

_PERIOD_LABELS = {3: "一季报", 6: "半年报", 9: "三季报", 12: "年报"}


def period_label(report_date: date) -> str:
    """Map a report date to its Chinese period name."""

    return _PERIOD_LABELS.get(report_date.month, f"{report_date.month} 月报告")


def build_latest_period(period_data: pd.DataFrame) -> LatestPeriod | None:
    """Build the latest-period block from normalized period fundamentals.

    ``period_data`` is indexed by report date (``Timestamp``) and holds the same
    columns as the annual table. The most recent report is used, together with the
    same period one year earlier for YoY figures.
    """

    if period_data is None or period_data.empty:
        return None

    data = period_data.copy()
    data.index = pd.to_datetime(data.index)
    data = data.sort_index()
    latest_date = data.index.max()
    latest_row = data.loc[latest_date]

    prior_date = _same_period_prior_year(latest_date, data.index)
    prior_row = data.loc[prior_date] if prior_date is not None else None

    values: dict[str, float | None] = {}
    statuses: dict[str, str] = {}
    prior_values: dict[str, float | None] = {}
    yoy: dict[str, float | None] = {}

    for key, _label, kind in _QUARTER_SPECS:
        raw = _metric(latest_row, key)
        if raw is None:
            values[key] = None
            statuses[key] = "暂无数据"
        else:
            values[key] = to_display_number(raw, kind)
            statuses[key] = ""

        if prior_row is not None and key != "net_profit_growth":
            prior_raw = _metric(prior_row, key)
            prior_values[key] = (
                None if prior_raw is None else to_display_number(prior_raw, kind)
            )
            yoy[key] = _growth(values[key], prior_values[key])
        else:
            prior_values[key] = None
            yoy[key] = None

    # 净利润同比增长 is a rate, not a level. Compute it directly from the two
    # profit figures so a raw 千亿 amount can never be mistaken for a percentage.
    current_profit = _raw_number(latest_row, "net_profit_parent")
    prior_profit = (
        _raw_number(prior_row, "net_profit_parent") if prior_row is not None else None
    )
    profit_growth = _growth(current_profit, prior_profit)
    if profit_growth is not None:
        values["net_profit_growth"] = profit_growth
        statuses["net_profit_growth"] = ""
        # Same-period last year is the prior profit level, shown for context only.
        prior_values["net_profit_growth"] = (
            None if prior_profit is None else prior_profit / 1e8
        )
    else:
        values["net_profit_growth"] = None
        statuses["net_profit_growth"] = "暂无数据"
        prior_values["net_profit_growth"] = None
    yoy["net_profit_growth"] = None

    return LatestPeriod(
        report_date=latest_date.date(),
        period_label=period_label(latest_date.date()),
        year=int(latest_date.year),
        values=values,
        statuses=statuses,
        prior_year_values=prior_values,
        year_over_year=yoy,
        note=(
            f"最新季报为 {latest_date.date().isoformat()} {period_label(latest_date.date())}，"
            "数据为年初至今累计口径，与年度数据不可直接比较。"
        ),
    )


def _same_period_prior_year(latest: pd.Timestamp, index: Any) -> pd.Timestamp | None:
    """Find the same report date a year earlier, if it exists."""

    target_year = latest.year - 1
    candidates = [stamp for stamp in index if stamp.year == target_year and stamp.month == latest.month]
    return max(candidates) if candidates else None


def _raw_number(row: Any, column: str) -> float | None:
    """Read one raw numeric field from a period row."""

    value = row.get(column)
    if value is None or pd.isna(value):
        return None
    number_value = float(value)
    return number_value if math.isfinite(number_value) else None


def _metric(row: pd.Series, key: str) -> float | None:
    """Evaluate one indicator on a period row, mirroring the annual formulas."""

    def number(column: str) -> float | None:
        value = row.get(column)
        if value is None or pd.isna(value):
            return None
        number_value = float(value)
        return number_value if math.isfinite(number_value) else None

    revenue = number("revenue")
    cost = number("operating_cost")
    if key == "gross_margin":
        if revenue is None or cost is None or revenue == 0:
            return None
        return (revenue - cost) / revenue * 100.0
    if key == "selling_admin_expense_ratio":
        selling = number("selling_expense")
        admin = number("admin_expense")
        if selling is None or admin is None or revenue is None or cost is None:
            return None
        gross_profit = revenue - cost
        if gross_profit <= 0:
            return None
        return (selling + admin) / gross_profit * 100.0
    if key == "rd_expense_ratio":
        rd = number("rd_expense")
        if rd is None or revenue is None or revenue == 0:
            return None
        return rd / revenue * 100.0
    if key == "net_profit_growth":
        # YoY growth for the interim period uses the same period last year; the
        # caller computes the change itself, so this reports the raw profit.
        return number("net_profit_parent")
    if key == "capex_ratio":
        capex = number("capex")
        net_profit = number("net_profit_parent")
        if capex is None or net_profit is None or net_profit <= 0:
            return None
        return capex / net_profit * 100.0
    column = {
        "basic_eps": "basic_eps",
        "cash_and_equivalents": "cash_and_equivalents",
        "inventory": "inventory",
        "accounts_receivable": "accounts_receivable",
        "fixed_assets": "fixed_assets",
        "short_term_borrowings": "short_term_borrowings",
        "long_term_borrowings": "long_term_borrowings",
    }.get(key)
    if column is None:
        return None
    return number(column)


def _growth(current: float | None, prior: float | None) -> float | None:
    if current is None or prior is None or prior == 0:
        return None
    return (current - prior) / abs(prior) * 100.0


def latest_period_rows(period: LatestPeriod, decimals: int = 2) -> list[dict[str, str]]:
    """Flatten the latest period into display rows for the Streamlit table."""

    rows: list[dict[str, str]] = []
    for key, label, kind in _QUARTER_SPECS:
        status = period.statuses.get(key, "")
        value = period.values.get(key)
        if status:
            value_text = status
        else:
            value_text = _format(value, kind, decimals)
        prior = period.prior_year_values.get(key)
        # 净利润同比增长 is itself a rate; its "上年同期" cell would hold a profit
        # level, which read as another percentage. Leave it as an em dash.
        if key == "net_profit_growth":
            prior_text = "—"
        else:
            prior_text = _format(prior, kind, decimals) if prior is not None else "—"
        yoy = period.year_over_year.get(key)
        if key == "net_profit_growth" or yoy is None:
            yoy_text = "—"
        else:
            yoy_text = f"{yoy:,.{decimals}f}%"
        rows.append(
            {
                "指标": label,
                "本期": value_text,
                "上年同期": prior_text,
                "同比": yoy_text,
            }
        )
    return rows


def _format(value: float | None, kind: ValueKind, decimals: int) -> str:
    if value is None:
        return "暂无数据"
    if kind == "percent":
        return f"{value:,.{decimals}f}%"
    if kind == "amount":
        return f"{value:,.{decimals}f} 亿元"
    if kind == "per_share":
        return f"{value:,.{decimals}f} 元/股"
    return f"{value:,.{decimals}f}"
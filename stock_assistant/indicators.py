"""Turn normalized annual financial data into the report's indicator series."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from .models import Indicator, IndicatorPoint, PointStatus

# Required raw fields. Missing optional columns are treated as missing data.
ANNUAL_COLUMNS = (
    "revenue",
    "operating_cost",
    "selling_expense",
    "admin_expense",
    "rd_expense",
    "net_profit_parent",
    "cash_and_equivalents",
    "inventory",
    "accounts_receivable",
    "fixed_assets",
    "short_term_borrowings",
    "long_term_borrowings",
    "capex",
    "basic_eps",
    "circulating_a_shares",
)


@dataclass(frozen=True, slots=True)
class IndicatorComputation:
    indicators: tuple[Indicator, ...]
    years: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _Spec:
    key: str
    label: str
    kind: str
    note: str


_SPECS: tuple[_Spec, ...] = (
    _Spec(
        "gross_margin",
        "毛利率",
        "percent",
        "（营业收入 − 营业成本）÷ 营业收入；合并报表年度数据。",
    ),
    _Spec(
        "selling_admin_expense_ratio",
        "销售及管理费用率",
        "percent",
        "（销售费用 + 管理费用）÷ 毛利润；毛利润 = 营业收入 − 营业成本。"
        "2018 年以前研发费用未单列时，管理费用可能包含研发费用。",
    ),
    _Spec(
        "rd_expense_ratio",
        "研发费用率",
        "percent",
        "研发费用 ÷ 营业收入；早年未单独披露研发费用时显示“暂无数据”。",
    ),
    _Spec(
        "net_profit_growth",
        "净利润增长率",
        "percent",
        "（本期归母净利润 − 上期归母净利润）÷ |上期归母净利润|；"
        "上期为 0 时显示“不适用”。",
    ),
    _Spec(
        "basic_eps",
        "基本每股收益",
        "per_share",
        "采用年报披露的会计准则基本每股收益，不用流通股本重算。",
    ),
    _Spec(
        "cash_and_equivalents",
        "现金和现金等价物",
        "amount",
        "现金流量表“期末现金及现金等价物余额”。",
    ),
    _Spec(
        "inventory",
        "存货",
        "amount",
        "合并资产负债表“存货”期末金额。",
    ),
    _Spec(
        "accounts_receivable",
        "应收账款净值",
        "amount",
        "合并资产负债表“应收账款”期末账面价值（净额）。",
    ),
    _Spec(
        "fixed_assets",
        "房产、厂房和机器设备",
        "amount",
        "合并资产负债表“固定资产”期末账面价值；不含在建工程、使用权资产等。",
    ),
    _Spec(
        "short_term_borrowings",
        "短期贷款",
        "amount",
        "合并资产负债表“短期借款”。",
    ),
    _Spec(
        "long_term_borrowings",
        "长期贷款",
        "amount",
        "合并资产负债表“长期借款”；不含应付债券和一年内到期部分。",
    ),
    _Spec(
        "capex_ratio",
        "资本开支比例",
        "percent",
        "购建固定资产、无形资产和其他长期资产支付的现金 ÷ 归母净利润；"
        "归母净利润 ≤ 0 时显示“不适用”。",
    ),
    _Spec(
        "circulating_a_shares",
        "流通股本",
        "shares",
        "年末 A 股流通股本；不含限售股、B 股和 H 股。",
    ),
)


def compute_indicators(
    annual_data: pd.DataFrame,
    *,
    history_years: int = 10,
    min_year: int | None = None,
) -> IndicatorComputation:
    """Compute all 13 year-series indicators.

    ``annual_data`` is indexed by integer fiscal year and contains the raw fields
    listed in :data:`ANNUAL_COLUMNS`. The most recent ``history_years`` years
    present in the table are returned, optionally restricted to ``min_year`` and
    later (used to hide pre-listing financial statements). The earliest displayed
    year's growth rate may use the previous year from the full table (which is
    not displayed).
    """

    data = _normalize_frame(annual_data)
    if data.empty:
        return IndicatorComputation(indicators=(), years=())

    all_years = [int(year) for year in data.index.tolist()]
    candidate_years = [
        year for year in all_years if min_year is None or year >= int(min_year)
    ]
    selected_years = tuple(
        candidate_years[-history_years:] if history_years > 0 else candidate_years
    )
    if not selected_years:
        return IndicatorComputation(indicators=(), years=())

    indicators = tuple(
        Indicator(
            key=spec.key,
            label=spec.label,
            kind=spec.kind,  # type: ignore[arg-type]
            points=tuple(_point_for(data, year, spec.key) for year in selected_years),
            note=spec.note,
        )
        for spec in _SPECS
    )
    return IndicatorComputation(indicators=indicators, years=selected_years)


def _normalize_frame(annual_data: pd.DataFrame) -> pd.DataFrame:
    if annual_data is None or annual_data.empty:
        return pd.DataFrame(columns=ANNUAL_COLUMNS)

    data = annual_data.copy()
    years = pd.to_numeric(pd.Series(data.index), errors="coerce")
    valid = years.notna().to_numpy()
    data = data.loc[valid].copy()
    data.index = years.loc[valid].astype("Int64").astype(int).to_numpy()
    data.index.name = "year"
    data = data[~data.index.duplicated(keep="last")].sort_index()

    for column in ANNUAL_COLUMNS:
        if column not in data.columns:
            data[column] = float("nan")
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


def _point_for(data: pd.DataFrame, year: int, key: str) -> IndicatorPoint:
    if key == "gross_margin":
        return _ratio_point(
            data, year, _gross_profit(data, year), _number(data, year, "revenue")
        )
    if key == "selling_admin_expense_ratio":
        selling = _number(data, year, "selling_expense")
        admin = _number(data, year, "admin_expense")
        gross_profit = _gross_profit(data, year)
        return _ratio_point(
            data,
            year,
            _sum_optional(selling, admin),
            gross_profit,
            non_positive_denominator_is_na=True,
        )
    if key == "rd_expense_ratio":
        return _ratio_point(
            data,
            year,
            _number(data, year, "rd_expense"),
            _number(data, year, "revenue"),
        )
    if key == "net_profit_growth":
        return _growth_point(data, year)
    if key == "capex_ratio":
        net_profit = _number(data, year, "net_profit_parent")
        return _ratio_point(
            data,
            year,
            _number(data, year, "capex"),
            net_profit,
            non_positive_denominator_is_na=True,
        )

    column = {
        "basic_eps": "basic_eps",
        "cash_and_equivalents": "cash_and_equivalents",
        "inventory": "inventory",
        "accounts_receivable": "accounts_receivable",
        "fixed_assets": "fixed_assets",
        "short_term_borrowings": "short_term_borrowings",
        "long_term_borrowings": "long_term_borrowings",
        "circulating_a_shares": "circulating_a_shares",
    }[key]
    return _direct_point(year, _number(data, year, column))


def _gross_profit(data: pd.DataFrame, year: int) -> float | None:
    revenue = _number(data, year, "revenue")
    cost = _number(data, year, "operating_cost")
    if revenue is None or cost is None:
        return None
    return revenue - cost


def _growth_point(data: pd.DataFrame, year: int) -> IndicatorPoint:
    current = _number(data, year, "net_profit_parent")
    prior = _number(data, year - 1, "net_profit_parent")
    if current is None or prior is None:
        return IndicatorPoint(year, None, PointStatus.MISSING)
    if prior == 0:
        return IndicatorPoint(year, None, PointStatus.NOT_APPLICABLE)
    return IndicatorPoint(year, (current - prior) / abs(prior) * 100.0)


def _ratio_point(
    data: pd.DataFrame,
    year: int,
    numerator: float | None,
    denominator: float | None,
    *,
    non_positive_denominator_is_na: bool = False,
) -> IndicatorPoint:
    if numerator is None or denominator is None:
        return IndicatorPoint(year, None, PointStatus.MISSING)
    if denominator == 0:
        return IndicatorPoint(year, None, PointStatus.NOT_APPLICABLE)
    if non_positive_denominator_is_na and denominator < 0:
        return IndicatorPoint(year, None, PointStatus.NOT_APPLICABLE)
    return IndicatorPoint(year, numerator / denominator * 100.0)


def _direct_point(year: int, value: float | None) -> IndicatorPoint:
    if value is None:
        return IndicatorPoint(year, None, PointStatus.MISSING)
    return IndicatorPoint(year, value)


def _sum_optional(first: float | None, second: float | None) -> float | None:
    if first is None or second is None:
        return None
    return first + second


def _number(data: pd.DataFrame, year: int, column: str) -> float | None:
    if year not in data.index:
        return None
    value = data.at[year, column]
    if pd.isna(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number

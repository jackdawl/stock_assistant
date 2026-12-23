"""Industry comparison: rank peers by revenue, then compare the common indicators.

Rules confirmed by the user
--------------------------
* Peers are the **top 5 by annual revenue** drawn from the industry candidate
  pool (the target company is always included as the reference row).
* Of the 13 v1 indicators, **股票回购 (方案明细, not comparable) and 流通股本
  (not a financial figure) are excluded**, leaving 11 candidates.
* An indicator is kept only when **at least 3 companies** (target + peers) have a
  usable value; otherwise the whole column is dropped and reported.
* Presentation: a table plus a bar chart whose yardstick is the **industry
  median**.
"""

from __future__ import annotations

from statistics import median

import pandas as pd

from .formatting import to_display_number
from .models import (
    ComparisonColumn,
    Indicator,
    IndustryComparison,
    PeerRow,
    PointStatus,
    ValueKind,
)

#: Confirmed by the user: 回购 is a plan table, 流通股本 is not a financial metric.
STRUCTURALLY_EXCLUDED: tuple[str, ...] = ("repurchase", "circulating_a_shares")

#: An indicator needs at least this many companies with real values.
MIN_VALID_COMPANIES = 3

PEER_COUNT = 5


def rank_peers_by_revenue(
    revenues: dict[str, float | None],
    *,
    target_code: str,
    limit: int = PEER_COUNT,
) -> tuple[str, ...]:
    """Pick the ``limit`` highest-revenue stocks, always keeping the target.

    ``revenues`` maps stock code -> annual revenue in yuan. Codes without a usable
    revenue cannot be ranked and are excluded from the peer set, though the target
    is always returned first so the report still renders.
    """

    ranked = sorted(
        (
            (code, value)
            for code, value in revenues.items()
            if value is not None and code != target_code
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    return tuple(code for code, _ in ranked[:limit])


def build_comparison(
    *,
    industry: str,
    industry_code: str,
    target_code: str,
    target_name: str,
    target_indicators: tuple[Indicator, ...],
    peer_indicators: dict[str, tuple[Indicator, ...]],
    peer_names: dict[str, str],
    peer_revenues: dict[str, float | None],
    candidate_pool_size: int,
    candidate_pool_complete: bool,
    peer_limit: int = PEER_COUNT,
) -> IndustryComparison:
    """Assemble the comparison table, medians and exclusions."""

    selected = rank_peers_by_revenue(
        {**peer_revenues, target_code: 0.0},
        target_code=target_code,
        limit=peer_limit,
    )
    # rank_peers_by_revenue excludes the target; re-add it as the reference row.
    ordered_codes = (target_code, *selected)

    rows_by_code: dict[str, dict[str, tuple[float | None, str]]] = {}
    rows_by_code[target_code] = _indicator_values(target_indicators)
    for code in selected:
        rows_by_code[code] = _indicator_values(peer_indicators.get(code, ()))

    labels = {indicator.key: indicator for indicator in target_indicators}
    kinds = {indicator.key: indicator.kind for indicator in target_indicators}

    candidate_keys = [
        indicator.key
        for indicator in target_indicators
        if indicator.key not in STRUCTURALLY_EXCLUDED
    ]

    columns: list[ComparisonColumn] = []
    excluded: list[str] = []
    for key in candidate_keys:
        values: list[float] = []
        for code in ordered_codes:
            value, status = rows_by_code[code].get(key, (None, ""))
            if value is not None and status == "":
                values.append(value)
        if len(values) < MIN_VALID_COMPANIES:
            excluded.append(key)
            continue
        target_value, target_status = rows_by_code[target_code].get(key, (None, ""))
        usable_target = target_value if target_status == "" else None
        columns.append(
            ComparisonColumn(
                key=key,
                label=_display_label(labels.get(key), key),
                kind=kinds.get(key, "percent"),  # type: ignore[arg-type]
                median=float(median(values)),
                target_value=usable_target,
                valid_count=len(values),
                target_missing=usable_target is None,
            )
        )

    peer_rows: list[PeerRow] = []
    for code in ordered_codes:
        values = rows_by_code.get(code, {})
        # The target's revenue must be shown too, so the revenue ranking is
        # verifiable in the table instead of leaving the target blank.
        peer_rows.append(
            PeerRow(
                code=code,
                name=target_name if code == target_code else peer_names.get(code, code),
                is_target=code == target_code,
                revenue=to_display_number(peer_revenues.get(code), "amount"),
                values={column.key: values.get(column.key, (None, ""))[0] for column in columns},
                statuses={column.key: values.get(column.key, (None, ""))[1] for column in columns},
            )
        )

    note = _build_note(
        industry=industry,
        selected=selected,
        candidate_pool_size=candidate_pool_size,
        candidate_pool_complete=candidate_pool_complete,
        excluded=excluded,
        labels=labels,
    )

    return IndustryComparison(
        industry=industry,
        peer_pool_size=len(selected),
        candidate_pool_complete=candidate_pool_complete,
        peers=tuple(peer_rows),
        columns=tuple(columns),
        excluded_indicators=tuple(excluded),
        structurally_excluded=STRUCTURALLY_EXCLUDED,
        note=note,
    )


def _indicator_values(
    indicators: tuple[Indicator, ...],
) -> dict[str, tuple[float | None, str]]:
    """Take each indicator's latest point, converted to display units."""

    result: dict[str, tuple[float | None, str]] = {}
    for indicator in indicators:
        latest = indicator.latest_point
        if latest is None:
            result[indicator.key] = (None, "暂无数据")
            continue
        if latest.status is PointStatus.NOT_APPLICABLE:
            result[indicator.key] = (None, "不适用")
            continue
        if latest.status is PointStatus.MISSING or latest.value is None:
            result[indicator.key] = (None, "暂无数据")
            continue
        result[indicator.key] = (
            to_display_number(latest.value, indicator.kind),
            "",
        )
    return result


def _display_label(indicator: Indicator | None, key: str) -> str:
    return indicator.label if indicator is not None else key


def _build_note(
    *,
    industry: str,
    selected: tuple[str, ...],
    candidate_pool_size: int,
    candidate_pool_complete: bool,
    excluded: list[str],
    labels: dict[str, Indicator],
) -> str:
    parts: list[str] = []
    if candidate_pool_complete:
        parts.append(
            f"同行按最新年度营业收入从“{industry}”行业可见成分股中选取前 "
            f"{len(selected)} 名。"
        )
    else:
        parts.append(
            f"同行按最新年度营业收入从同花顺“{industry}”行业首页可见的前 "
            f"{candidate_pool_size} 只成分股中选取前 {len(selected)} 名；"
            "该行业公司数量可能多于此，因此不保证等同于全行业前 "
            f"{len(selected)} 名。"
        )
    parts.append("股票回购、流通股本不参与对比。")
    if excluded:
        names = "、".join(labels[key].label if key in labels else key for key in excluded)
        parts.append(
            f"以下指标因有效数据公司少于 {MIN_VALID_COMPANIES} 家，未纳入对比：{names}。"
        )
    return "".join(parts)


def comparison_median_kind(kind: ValueKind) -> ValueKind:
    return kind


def build_comparison_frame(comparison: IndustryComparison) -> pd.DataFrame:
    """Flatten the comparison into a DataFrame for Streamlit's table widget."""

    rows: list[dict[str, str]] = []
    for peer in comparison.peers:
        row: dict[str, str] = {
            "公司": f"{peer.name}（{peer.code}）" + ("【本股】" if peer.is_target else ""),
            "营业收入（亿元）": _format_cell(peer.revenue),
        }
        for column in comparison.columns:
            value = peer.values.get(column.key)
            status = peer.statuses.get(column.key, "")
            row[column.label] = status or _format_cell(value)
        rows.append(row)
    median_row: dict[str, str] = {"公司": "行业中位数", "营业收入（亿元）": "—"}
    for column in comparison.columns:
        median_row[column.label] = _format_cell(column.median)
    rows.append(median_row)
    return pd.DataFrame(rows)


def _format_cell(value: float | None) -> str:
    if value is None:
        return "暂无数据"
    return f"{value:,.2f}"
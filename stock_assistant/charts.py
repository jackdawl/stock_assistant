"""Plotly chart builders for annual indicator trends."""

from __future__ import annotations

import plotly.graph_objects as go

from .formatting import display_number, format_indicator_value, unit_label
from .models import ComparisonColumn, Indicator, IndustryComparison, PointStatus

_BAR_COLOR = "#4C78A8"
_TARGET_COLOR = "#E45756"
_MEDIAN_COLOR = "#72B7B2"


def build_indicator_chart(indicator: Indicator, *, decimals: int = 2) -> go.Figure | None:
    """Return a bar chart, or ``None`` when the indicator has no numeric values."""

    if not indicator.has_values:
        return None

    years = [str(point.year) for point in indicator.points]
    values = [
        display_number(point.value, indicator.kind)
        if point.status is PointStatus.OK
        else None
        for point in indicator.points
    ]
    formatted = [
        format_indicator_value(
            point.value,
            indicator.kind,
            status=point.status,
            decimals=decimals,
        )
        for point in indicator.points
    ]

    figure = go.Figure(
        go.Bar(
            x=years,
            y=values,
            customdata=formatted,
            marker_color=_BAR_COLOR,
            marker_line_width=0,
            name=indicator.label,
            cliponaxis=False,
            hovertemplate="%{x} 年<br>%{customdata}<extra></extra>",
        )
    )
    figure.update_layout(
        height=300,
        margin=dict(l=8, r=8, t=18, b=8),
        showlegend=False,
        bargap=0.35,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hovermode="closest",
        hoverlabel=dict(namelength=0),
        xaxis=dict(type="category", fixedrange=True, title=None),
        yaxis=dict(
            title=unit_label(indicator.kind),
            fixedrange=True,
            tickformat=",.2f",
            zeroline=True,
            zerolinecolor="rgba(128,128,128,0.45)",
            gridcolor="rgba(128,128,128,0.18)",
        ),
        font=dict(size=12),
    )
    return figure


def build_comparison_chart(
    comparison: IndustryComparison,
    column: ComparisonColumn,
    *,
    target_name: str,
    decimals: int = 2,
) -> go.Figure | None:
    """Bar chart of one indicator across peers, with the industry median marked.

    The target company is highlighted so its position against the median is
    readable at a glance.
    """

    rows = [peer for peer in comparison.peers]
    if not rows:
        return None

    labels: list[str] = []
    values: list[float | None] = []
    colors: list[str] = []
    hover: list[str] = []
    for peer in rows:
        status = peer.statuses.get(column.key, "")
        value = None if status else peer.values.get(column.key)
        label = peer.name if not peer.is_target else f"{peer.name}（本股）"
        labels.append(label)
        values.append(value)
        colors.append(_TARGET_COLOR if peer.is_target else _BAR_COLOR)
        if status:
            hover.append(f"{label}<br>{status}")
        elif value is None:
            hover.append(f"{label}<br>暂无数据")
        else:
            hover.append(f"{label}<br>{_format_metric(value, column.kind, decimals)}")

    if all(value is None for value in values):
        return None

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=labels,
            y=values,
            customdata=hover,
            marker_color=colors,
            marker_line_width=0,
            cliponaxis=False,
            hovertemplate="%{customdata}<extra></extra>",
            name=column.label,
        )
    )
    if column.median is not None:
        figure.add_hline(
            y=column.median,
            line_dash="dash",
            line_color=_MEDIAN_COLOR,
            line_width=2,
            annotation_text=f"行业中位数 {_format_metric(column.median, column.kind, decimals)}",
            annotation_position="top left",
            annotation_font_size=11,
        )
    figure.update_layout(
        height=320,
        margin=dict(l=8, r=8, t=28, b=8),
        showlegend=False,
        bargap=0.35,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hovermode="closest",
        hoverlabel=dict(namelength=0),
        xaxis=dict(type="category", fixedrange=True, title=None, tickangle=-20),
        yaxis=dict(
            title=unit_label(column.kind),
            fixedrange=True,
            tickformat=",.2f",
            zeroline=True,
            zerolinecolor="rgba(128,128,128,0.45)",
            gridcolor="rgba(128,128,128,0.18)",
        ),
        font=dict(size=12),
        title=dict(text=column.label, font=dict(size=14), x=0.01),
    )
    return figure


def _format_metric(value: float, kind: str, decimals: int) -> str:
    if kind == "percent":
        return f"{value:,.{decimals}f}%"
    suffix = unit_label(kind)  # type: ignore[arg-type]
    return f"{value:,.{decimals}f} {suffix}"

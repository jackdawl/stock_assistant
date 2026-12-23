"""Domain models shared by the data, calculation and presentation layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Any, Literal

ValueKind = Literal["percent", "amount", "per_share", "shares"]


class PointStatus(str, Enum):
    OK = "ok"
    MISSING = "missing"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True, slots=True)
class StockProfile:
    code: str
    name: str
    exchange: str


@dataclass(frozen=True, slots=True)
class IndicatorPoint:
    year: int
    value: float | None
    status: PointStatus = PointStatus.OK

    def __post_init__(self) -> None:
        if self.status is PointStatus.OK and self.value is None:
            object.__setattr__(self, "status", PointStatus.MISSING)
        if self.status is not PointStatus.OK and self.value is not None:
            object.__setattr__(self, "value", None)


@dataclass(frozen=True, slots=True)
class Indicator:
    key: str
    label: str
    kind: ValueKind
    points: tuple[IndicatorPoint, ...]
    note: str = ""

    @property
    def latest_point(self) -> IndicatorPoint | None:
        return self.points[-1] if self.points else None

    @property
    def has_values(self) -> bool:
        return any(point.status is PointStatus.OK for point in self.points)


@dataclass(frozen=True, slots=True)
class RepurchaseRecord:
    plan_start: date | None
    progress: str
    repurchased_shares: float | None
    repurchased_amount: float | None
    latest_announcement: date | None


@dataclass(frozen=True, slots=True)
class BusinessModelProfile:
    """Objective business description. Deliberately contains NO subjective label.

    The user chose option (b): show what the company actually does (main business,
    product types, revenue split) instead of an opinionated classification such as
    "特别商品 / 特别服务 / 大众持续需求的商品或服务".
    """

    main_business: str = ""
    product_type: str = ""
    product_name: str = ""
    business_scope: str = ""
    #: Latest 主营构成 rows: {category, item, revenue, ratio, gross_margin, report_date}
    segments: tuple[dict[str, Any], ...] = ()

    @property
    def has_content(self) -> bool:
        return bool(
            self.main_business
            or self.product_type
            or self.segments
            or self.business_scope
        )


@dataclass(frozen=True, slots=True)
class PeerRow:
    """One company in the industry comparison table."""

    code: str
    name: str
    is_target: bool
    revenue: float | None
    #: indicator key -> display value (already converted to display units)
    values: dict[str, float | None] = field(default_factory=dict)
    #: indicator key -> status label ("暂无数据" / "不适用" / "")
    statuses: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ComparisonColumn:
    """One indicator column, with the industry median used as the yardstick."""

    key: str
    label: str
    kind: ValueKind
    median: float | None
    target_value: float | None
    #: Number of stocks (target + peers) that contributed a usable value.
    valid_count: int
    #: True when the target itself has no value, so the column cannot compare it.
    target_missing: bool = False

    @property
    def above_median(self) -> bool | None:
        if self.target_value is None or self.median is None:
            return None
        return self.target_value > self.median


@dataclass(frozen=True, slots=True)
class IndustryComparison:
    """Result of comparing the target against its revenue-ranked peers."""

    industry: str
    peer_pool_size: int
    candidate_pool_complete: bool
    peers: tuple[PeerRow, ...] = ()
    columns: tuple[ComparisonColumn, ...] = ()
    #: Indicator keys dropped because fewer than the threshold had data.
    excluded_indicators: tuple[str, ...] = ()
    #: Indicator keys excluded for structural reasons (回购/流通股本).
    structurally_excluded: tuple[str, ...] = ()
    note: str = ""
    ranking_basis: str = "营业收入（最新年度）"

    @property
    def target_row(self) -> PeerRow | None:
        for row in self.peers:
            if row.is_target:
                return row
        return None


@dataclass(frozen=True, slots=True)
class ReviewResult:
    """LLM commentary plus the numeric verification outcome."""

    text: str
    provider: str
    model: str
    generated_at: datetime
    #: Numbers quoted by the model that do not match any supplied datum.
    unverified_numbers: tuple[str, ...] = ()
    #: True when every quoted number traced back to the supplied data.
    verified: bool = True
    verification_note: str = ""
    error: str | None = None


@dataclass(frozen=True, slots=True)
class LatestPeriod:
    """The most recent interim report, shown **separately** from the annual trend.

    A-share quarterly statements are year-to-date cumulative, so mixing them into
    the annual bar series would compare a 9-month figure against full-year ones.
    This block is therefore displayed on its own (user-confirmed 方案 A).
    """

    #: e.g. 2026-09-30
    report_date: date
    #: "一季报" / "半年报" / "三季报" / "年报"
    period_label: str
    year: int
    #: indicator key -> value in display units (None when unavailable)
    values: dict[str, float | None] = field(default_factory=dict)
    #: indicator key -> reason when unavailable ("暂无数据" / "不适用")
    statuses: dict[str, str] = field(default_factory=dict)
    #: indicator key -> same-period-last-year value, when computable
    prior_year_values: dict[str, float | None] = field(default_factory=dict)
    #: indicator key -> YoY change in percent, when computable
    year_over_year: dict[str, float | None] = field(default_factory=dict)
    note: str = ""


@dataclass(frozen=True, slots=True)
class StockReport:
    profile: StockProfile
    indicators: tuple[Indicator, ...]
    repurchases: tuple[RepurchaseRecord, ...]
    fetched_at: datetime
    earliest_year: int | None
    latest_year: int | None
    listing_year: int | None = None
    warnings: tuple[str, ...] = ()
    repurchase_error: str | None = None
    # ---- v2 ----
    industry: str = ""
    industry_code: str = ""
    peer_pool_size: int = 0
    candidate_pool_complete: bool = False
    industry_notice: str = ""
    business_model: BusinessModelProfile | None = None
    business_model_error: str | None = None
    comparison: IndustryComparison | None = None
    comparison_error: str | None = None
    latest_period: LatestPeriod | None = None
    latest_period_error: str | None = None
    #: Set when stage 2 could not load the annual indicators.
    annual_error: str | None = None

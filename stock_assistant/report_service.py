"""Orchestration: validate a code, fetch data, calculate and assemble a report."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from typing import Any, Callable, Protocol
from zoneinfo import ZoneInfo

import pandas as pd

from .codes import StockCode, normalize_code
from .comparison import PEER_COUNT, build_comparison
from .config import Settings
from .errors import DataSourceError
from .indicators import compute_indicators
from .industry import peer_pool_notice
from .latest_period import build_latest_period
from .models import (
    BusinessModelProfile,
    IndustryComparison,
    LatestPeriod,
    RepurchaseRecord,
    StockProfile,
    StockReport,
)

logger = logging.getLogger(__name__)

#: Revenue lookups for the candidate pool (one HTTP call per peer).
PEX_REVENUE_WORKERS = 8
#: Full-statement fetches for the 5 selected peers.
PEER_FETCH_WORKERS = 5


class StockDataProvider(Protocol):
    def fetch_profile(self, code: StockCode) -> StockProfile: ...

    def fetch_annual_fundamentals(self, code: StockCode) -> pd.DataFrame: ...

    def fetch_listing_year(self, code: StockCode) -> int | None: ...

    def fetch_repurchases(self, code: StockCode) -> tuple[RepurchaseRecord, ...]: ...

    def fetch_latest_period(self, code: StockCode) -> pd.DataFrame | None: ...

    def clear_cache(self) -> None: ...


class IndustryDataProvider(Protocol):
    def fetch_industry_assignment(
        self, code: StockCode, *, name: str
    ) -> object: ...

    def fetch_business_model(self, code: StockCode) -> BusinessModelProfile: ...

    def fetch_latest_revenue(self, code: StockCode) -> float | None: ...


class ReportService:
    def __init__(
        self,
        provider: StockDataProvider,
        settings: Settings,
        *,
        industry_provider: IndustryDataProvider | None = None,
    ) -> None:
        self._provider = provider
        self._settings = settings
        self._industry = industry_provider

    def build_report(self, raw_code: object) -> StockReport:
        code = normalize_code(raw_code)

        profile = self._provider.fetch_profile(code)
        base = self._build_base(code, profile)
        return self._finish(code, base)

    # ------------------------------------------------------------------
    # Stage-based assembly (v2.3): stages follow the page order, so the
    # rendered report grows top-to-bottom as each fetch completes.
    #
    #   stage 1  所属行业 + 商业模式           (fast, ~2s)
    #   stage 2  最新季报 + 年度指标 + 回购     (medium, ~5s)
    #   stage 3  行业对比                      (slow, concurrent peer revenue)
    # ------------------------------------------------------------------
    def build_industry_base(self, raw_code: object) -> StockReport:
        """Stage 1: validate the code and fetch 所属行业 + 商业模式.

        Only these two sections are filled in; the annual indicators are not
        fetched yet (they arrive in stage 2), so the report is deliberately
        partial. Every renderer must tolerate empty ``indicators``.
        """

        code = normalize_code(raw_code)
        profile = self._provider.fetch_profile(code)
        industry = self._industry_only_section(code, profile)
        business_model, business_error = self._business_section(code)
        return StockReport(
            profile=profile,
            indicators=(),
            repurchases=(),
            fetched_at=datetime.now(ZoneInfo(self._settings.timezone)),
            earliest_year=None,
            latest_year=None,
            business_model=business_model,
            business_model_error=business_error,
            **industry,
        )

    def with_annual_sections(self, report: StockReport) -> StockReport:
        """Stage 2: latest quarter + annual indicators + repurchases.

        The latest-period fetch and the annual fundamentals are independent, so
        they run concurrently. A failure leaves the stage-1 content untouched.
        """

        code = normalize_code(report.profile.code)
        (period_result, annual_result) = self._run_concurrently(
            lambda: self._safe_latest_period(code),
            lambda: self._safe_annual_sections(code, report.profile),
        )
        latest_period, latest_period_error = period_result or (None, None)
        return replace(
            report,
            latest_period=latest_period,
            latest_period_error=latest_period_error,
            **annual_result,
        )

    def with_comparison(self, report: StockReport) -> StockReport:
        """Stage 3: industry comparison.

        Depends on this stock's indicators, which stage 2 produced. If they are
        missing (e.g. stage 2 failed) it fetches them itself from the cache —
        the annual statements are already cached by then, so this is cheap.
        """

        code = normalize_code(report.profile.code)
        indicators = report.indicators
        if not indicators:
            annual = self._safe_annual_sections(code, report.profile)
            indicators = annual.get("indicators", ())
        comparison, error, notice = self._comparison_section(
            code, report.profile, indicators
        )
        return replace(
            report,
            comparison=comparison,
            comparison_error=error,
            industry_notice=notice or report.industry_notice,
        )

    def _run_concurrently(self, *tasks: Callable[[], Any]) -> tuple[Any, ...]:
        """Run independent stages in threads, preserving order and errors.

        Streamlit already executes the script on a worker thread, so these are
        plain ``ThreadPoolExecutor`` jobs (the underlying HTTP calls are I/O
        bound and the TTL cache is lock-protected).
        """

        if len(tasks) == 1:
            return (tasks[0](),)
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            futures = [pool.submit(task) for task in tasks]
            return tuple(future.result() for future in futures)

    def _safe_annual_sections(
        self, code: StockCode, profile: StockProfile
    ) -> dict[str, Any]:
        """Annual indicators + repurchases, degrading to an error message."""

        try:
            base = self._build_base(code, profile)
        except DataSourceError as exc:
            return {"annual_error": str(exc)}
        except Exception:
            logger.exception("Annual section failed for %s", code.code)
            return {"annual_error": "年度财务数据暂时无法获取，请稍后重试。"}
        return {
            "indicators": base.indicators,
            "repurchases": base.repurchases,
            "repurchase_error": base.repurchase_error,
            "earliest_year": base.earliest_year,
            "latest_year": base.latest_year,
            "listing_year": base.listing_year,
            "annual_error": None,
        }

    def _build_base(self, code: StockCode, profile: StockProfile) -> StockReport:
        annual = self._provider.fetch_annual_fundamentals(code)
        listing_year = self._provider.fetch_listing_year(code)
        computation = compute_indicators(
            annual,
            history_years=self._settings.history_years,
            min_year=listing_year,
        )
        if not computation.indicators:
            if listing_year is not None and not annual.empty:
                latest_available = int(annual.index.max())
                if latest_available < listing_year:
                    raise DataSourceError(
                        f"该股票于 {listing_year} 年上市，目前暂无上市后的年度财务数据。"
                    )
            raise DataSourceError(
                "未获取到该股票的年度财务数据，请稍后重试或确认股票代码是否正确。"
            )

        repurchases, repurchase_error = self._safe_repurchases(code)
        fetched_at = datetime.now(ZoneInfo(self._settings.timezone))
        return StockReport(
            profile=profile,
            indicators=computation.indicators,
            repurchases=repurchases,
            fetched_at=fetched_at,
            earliest_year=computation.years[0],
            latest_year=computation.years[-1],
            listing_year=listing_year,
            repurchase_error=repurchase_error,
        )

    def _finish(
        self,
        code: StockCode,
        report: StockReport,
    ) -> StockReport:
        """Complete a report with every section (used by ``build_report``)."""

        business_model, business_error = self._business_section(code)
        report = replace(
            report,
            business_model=business_model,
            business_model_error=business_error,
            **self._industry_only_section(code, report.profile),
        )
        report = self.with_annual_sections(report)
        return self.with_comparison(report)

    # ------------------------------------------------------------------
    # Individual sections (each degrades on its own)
    # ------------------------------------------------------------------
    def _industry_only_section(
        self, code: StockCode, profile: StockProfile
    ) -> dict[str, object]:
        """Stage 1: the stock's industry and peer-candidate pool only.

        No comparison is computed here: that needs this stock's indicators, which
        stage 2 produces. Keeping them apart is what lets the page show 所属行业
        before the annual figures are loaded.
        """

        if self._industry is None:
            return {}
        try:
            assignment = self._industry.fetch_industry_assignment(
                code, name=profile.name
            )
        except DataSourceError as exc:
            return {"comparison_error": str(exc)}
        except Exception:
            logger.exception("Industry section failed for %s", code.code)
            return {"comparison_error": "行业信息暂时无法获取，请稍后重试。"}

        peer_pool = tuple(getattr(assignment, "peer_pool", ()))
        return {
            "industry": getattr(assignment, "industry", ""),
            "industry_code": getattr(assignment, "industry_code", ""),
            "peer_pool_size": len(peer_pool) + 1,
            "candidate_pool_complete": bool(
                getattr(assignment, "candidate_pool_complete", False)
            ),
            "industry_notice": peer_pool_notice(assignment),  # type: ignore[arg-type]
        }

    def with_business_section(self, report: StockReport) -> StockReport:
        """Stage 1 (second half): the objective business description."""

        business_model, business_error = self._business_section(
            normalize_code(report.profile.code)
        )
        return replace(
            report,
            business_model=business_model,
            business_model_error=business_error,
        )

    def _comparison_section(
        self,
        code: StockCode,
        profile: StockProfile,
        indicators: tuple,
    ) -> tuple[IndustryComparison | None, str | None, str]:
        """Stage 3: compare the stock against its revenue-ranked peers.

        The comparison needs the stock's own indicators (passed in), so this runs
        after stage 2. It reuses the industry assignment fetched in stage 1 when
        the cache still has it.
        """

        if self._industry is None:
            return None, None, ""
        try:
            assignment = self._industry.fetch_industry_assignment(
                code, name=profile.name
            )
        except DataSourceError as exc:
            return None, str(exc), ""
        except Exception:
            logger.exception("Industry section failed for %s", code.code)
            return None, "行业信息暂时无法获取，请稍后重试。", ""

        peer_pool = tuple(getattr(assignment, "peer_pool", ()))
        try:
            comparison = self._build_comparison(
                code=code,
                profile=profile,
                assignment=assignment,
                peer_pool=peer_pool,
                indicators=indicators,
            )
        except Exception:
            logger.exception("Comparison failed for %s", code.code)
            return None, "行业对比计算失败，请稍后重试。", ""

        return (
            comparison,
            None,
            peer_pool_notice(assignment),  # type: ignore[arg-type]
        )

    def _business_section(
        self, code: StockCode
    ) -> tuple[BusinessModelProfile | None, str | None]:
        if self._industry is None:
            return None, None
        try:
            model = self._industry.fetch_business_model(code)
            if not model.has_content:
                return None, "未获取到该股票的主营业务描述。"
            return model, None
        except Exception:
            logger.exception("Business model fetch failed for %s", code.code)
            return None, "商业模式信息暂时无法获取，请稍后重试。"

    def _safe_latest_period(
        self, code: StockCode
    ) -> tuple[LatestPeriod | None, str | None]:
        """Fetch the latest interim report; a failure must not break the report."""

        try:
            frame = self._provider.fetch_latest_period(code)
        except DataSourceError as exc:
            return None, str(exc)
        except Exception:
            logger.exception("Latest period fetch failed for %s", code.code)
            return None, "最新季报数据暂时无法获取。"
        if frame is None or frame.empty:
            return None, None
        return build_latest_period(frame), None

    def _build_comparison(
        self,
        *,
        code: StockCode,
        profile: StockProfile,
        assignment: object,
        peer_pool: tuple[str, ...],
        indicators: tuple,
    ) -> IndustryComparison | None:
        if not peer_pool:
            return None
        if self._industry is None:
            return None

        revenues: dict[str, float | None] = {}
        peer_indicators: dict[str, tuple] = {}
        peer_names: dict[str, str] = dict(
            getattr(assignment, "peer_names", {}) or {}
        )

        # Rank on revenue first; only the top 5 are worth full statement fetches.
        # The candidate pool can be large (半导体 has 186 members), so the revenue
        # lookups are issued concurrently: this is where most of stage 3 is spent.
        targets: list[tuple[str, StockCode]] = []
        for peer_code in peer_pool:
            peer_entity = _as_stock_code(peer_code)
            if peer_entity is not None:
                targets.append((peer_code, peer_entity))
        # The target's own revenue is needed so the ranking is verifiable in the
        # comparison table, not just used internally.
        targets.append((code.code, code))

        revenue_results = _map_concurrently(
            lambda item: self._industry.fetch_latest_revenue(item[1]),
            targets,
            max_workers=PEX_REVENUE_WORKERS,
        )
        for (peer_code, _entity), revenue in zip(targets, revenue_results):
            revenues[peer_code] = revenue

        from .comparison import rank_peers_by_revenue

        selected = rank_peers_by_revenue(
            revenues, target_code=code.code, limit=PEER_COUNT
        )

        # The 5 surviving peers are also independent: fetch their statements
        # concurrently rather than one by one.
        def load_peer(peer_code: str) -> tuple[str, tuple | None, str]:
            entity = _as_stock_code(peer_code)
            if entity is None:
                return peer_code, None, peer_code
            try:
                peer_annual = self._provider.fetch_annual_fundamentals(entity)
                name = peer_names.get(peer_code) or self._safe_peer_name(entity)
                computation = compute_indicators(
                    peer_annual,
                    history_years=self._settings.history_years,
                    min_year=self._provider.fetch_listing_year(entity),
                )
                return peer_code, computation.indicators, name
            except Exception:
                logger.warning("Peer data unavailable for %s", peer_code)
                return peer_code, None, ""

        for peer_code, indicators_or_none, name in _map_concurrently(
            load_peer, list(selected), max_workers=PEER_FETCH_WORKERS
        ):
            if indicators_or_none is None:
                revenues.pop(peer_code, None)
                continue
            peer_indicators[peer_code] = indicators_or_none
            if name:
                peer_names[peer_code] = name

        return build_comparison(
            industry=getattr(assignment, "industry", ""),
            industry_code=getattr(assignment, "industry_code", ""),
            target_code=code.code,
            target_name=profile.name,
            target_indicators=indicators,
            peer_indicators=peer_indicators,
            peer_names=peer_names,
            peer_revenues=revenues,
            candidate_pool_size=len(peer_pool) + 1,
            candidate_pool_complete=bool(
                getattr(assignment, "candidate_pool_complete", False)
            ),
            peer_limit=PEER_COUNT,
        )

    def _safe_peer_name(self, code: StockCode) -> str:
        try:
            return self._provider.fetch_profile(code).name
        except Exception:
            return code.code

    def _safe_repurchases(
        self, code: StockCode
    ) -> tuple[tuple[RepurchaseRecord, ...], str | None]:
        try:
            return self._provider.fetch_repurchases(code), None
        except Exception:
            logger.exception("Failed to fetch repurchase data for %s", code.code)
            return (), "股票回购数据暂时无法获取，请稍后刷新重试。"

    def refresh(self) -> None:
        """Drop in-process data caches so the next query refetches fresh data."""

        self._provider.clear_cache()

    def refresh_catalog_cache(self) -> None:
        """Download the stock-name list and persist it (v2.5).

        Called when the on-disk catalog has passed its 24-hour lifetime while the
        app keeps running. Delegates to the provider, which owns the download and
        the disk write.
        """

        fetch = getattr(self._provider, "fetch_name_catalog", None)
        if callable(fetch):
            fetch()


def _as_stock_code(code: str) -> StockCode | None:
    try:
        return normalize_code(code)
    except Exception:
        return None


def _map_concurrently(
    func: Callable[[Any], Any], items: list[Any], *, max_workers: int
) -> list[Any]:
    """Apply ``func`` to every item in a small thread pool, preserving order.

    Results are returned in input order so the caller's ranking stays identical
    to the sequential version. A single item skips the pool entirely.
    """

    if not items:
        return []
    if len(items) == 1:
        return [func(items[0])]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
        futures = [pool.submit(func, item) for item in items]
        return [future.result() for future in futures]
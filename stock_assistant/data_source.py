"""AkShare-backed data source and normalization helpers."""

from __future__ import annotations

import logging
import math
import re
import time
import unicodedata
from datetime import date
from typing import Any

import pandas as pd

from . import disk_cache
from .cache import TTLCache
from .codes import StockCode
from .config import Settings
from .errors import DataSourceError, StockNotFoundError
from .models import RepurchaseRecord, StockProfile

logger = logging.getLogger(__name__)

_CATALOG_TTL_SECONDS = 6 * 60 * 60
_STATEMENT_TTL_SECONDS = 6 * 60 * 60
_SHARES_TTL_SECONDS = 6 * 60 * 60
_REPURCHASE_TTL_SECONDS = 30 * 60
_FALLBACK_PROFILE_TTL_SECONDS = 60 * 60

_INCOME_FIELDS: dict[str, tuple[str, ...]] = {
    "revenue": ("营业收入",),
    "operating_cost": ("营业成本",),
    "selling_expense": ("销售费用",),
    "admin_expense": ("管理费用",),
    "rd_expense": ("研发费用",),
    "net_profit_parent": (
        "归属于母公司所有者的净利润",
        "归属于母公司的净利润",
        "归属于母公司股东的净利润",
    ),
    "basic_eps": ("基本每股收益",),
}

_BALANCE_FIELDS: dict[str, tuple[str, ...]] = {
    "inventory": ("存货",),
    "accounts_receivable": ("应收账款",),
    "fixed_assets": ("固定资产净额", "固定资产", "固定资产及清理合计"),
    "short_term_borrowings": ("短期借款",),
    "long_term_borrowings": ("长期借款",),
}

_CASH_FLOW_FIELDS: dict[str, tuple[str, ...]] = {
    "cash_and_equivalents": ("期末现金及现金等价物余额",),
    "capex": (
        "购建固定资产、无形资产和其他长期资产所支付的现金",
        "购建固定资产、无形资产和其他长期资产支付的现金",
    ),
}

_ANNUAL_COLUMN_ORDER = (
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

# Period (quarterly) fields: the three statements merged into one row. The same
# names as the annual columns, so indicator code can be reused unchanged.
_PERIOD_FIELDS: dict[str, tuple[str, ...]] = {
    **_INCOME_FIELDS,
    **_BALANCE_FIELDS,
    **_CASH_FLOW_FIELDS,
}

_PERIOD_COLUMN_ORDER = (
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
)


class AkShareDataSource:
    """Fetch the report's inputs from AkShare.

    All remote calls are wrapped so the UI only sees user-facing exceptions.
    Results are cached in memory for a short period. The one exception is the
    all-market stock-name catalog, which is also persisted to a JSON file so the
    pre-start warmup script and the app process can share it (v2.5).
    """

    def __init__(
        self,
        settings: Settings,
        *,
        cache: TTLCache | None = None,
        akshare_module: Any | None = None,
        disk_cache_path: Any | None = None,
    ) -> None:
        self._settings = settings
        self._cache = cache or TTLCache()
        self._akshare = akshare_module
        #: Optional override for the catalog cache file (tests isolate it).
        self._disk_cache_path = disk_cache_path

    # ------------------------------------------------------------------
    # Provider API
    # ------------------------------------------------------------------
    @property
    def cache(self) -> TTLCache:
        """Expose the shared TTL cache so v2 sources reuse the same store."""

        return self._cache

    def clear_cache(self) -> None:
        self._cache.clear()

    def fetch_profile(self, code: StockCode) -> StockProfile:
        cached_name = self._cache.get(f"fallback_profile:{code.prefixed_symbol}")
        if cached_name is not None:
            return StockProfile(code.code, cached_name, code.exchange)

        try:
            catalog = self._load_catalog()
        except DataSourceError:
            logger.warning("Share-name catalog unavailable; trying per-stock info")
            catalog = None

        if catalog is not None:
            name = catalog.get(code.prefixed_symbol)
            if not name:
                raise StockNotFoundError(
                    f"未找到代码为 {code.code} 的沪深 A 股股票，请检查代码是否正确。"
                )
            return StockProfile(code.code, name, code.exchange)

        try:
            info = self._call_akshare("stock_individual_info_em", symbol=code.code)
        except Exception as exc:
            raise DataSourceError(
                "获取股票基本信息失败，请检查网络连接后重试。"
            ) from exc

        name = _profile_name_from_info(info)
        if not name:
            raise StockNotFoundError(
                f"未找到代码为 {code.code} 的沪深 A 股股票，请检查代码是否正确。"
            )
        self._cache.set(
            f"fallback_profile:{code.prefixed_symbol}",
            name,
            _FALLBACK_PROFILE_TTL_SECONDS,
        )
        return StockProfile(code.code, name, code.exchange)

    def fetch_annual_fundamentals(self, code: StockCode) -> pd.DataFrame:
        try:
            income_raw = self._get_statement(code, "利润表")
            income = normalize_income_statement(income_raw)
            if income.empty:
                raise DataSourceError("未获取到该股票的年度利润表数据。")

            balance = normalize_balance_sheet(
                self._get_statement(code, "资产负债表")
            )
            cash_flow = normalize_cash_flow(
                self._get_statement(code, "现金流量表")
            )
            shares = self._fetch_share_series(code)

            return build_annual_fundamentals(income, balance, cash_flow, shares)
        except DataSourceError:
            raise
        except Exception as exc:
            logger.exception("Failed to build annual fundamentals for %s", code.code)
            raise DataSourceError(
                "获取年度财务数据失败，请检查网络连接后重试。"
            ) from exc

    def fetch_listing_year(self, code: StockCode) -> int | None:
        raw = self._get_monthly_shares_raw(code)
        return _listing_year_from_raw(raw)

    def fetch_latest_period(self, code: StockCode) -> pd.DataFrame | None:
        """Period fundamentals (quarterly + annual), indexed by report date.

        Used for the "最新季报" block (user-confirmed 方案 A). A-share quarterly
        statements are **year-to-date cumulative**, so they are shown separately
        and never merged into the annual trend series.

        The full series is returned (not just the latest row) because the block
        also needs the same period one year earlier for a like-for-like YoY.
        Returns ``None`` when no report is newer than the latest annual report,
        which lets the caller fall back to the existing annual-only behaviour.
        """

        try:
            income_raw = self._get_statement(code, "利润表")
            income = normalize_period_statement(income_raw)
            if income.empty:
                return None

            balance = normalize_period_statement(
                self._get_statement(code, "资产负债表")
            )
            cash_flow = normalize_period_statement(
                self._get_statement(code, "现金流量表")
            )
            frame = build_period_fundamentals(income, balance, cash_flow)
            if frame.empty:
                return None

            latest_annual_year = _latest_annual_year(income_raw)
            latest_period = frame.index.max()
            # ``frame`` is indexed by report date, so compare on the year.
            if (
                latest_annual_year is not None
                and int(latest_period.year) <= latest_annual_year
            ):
                return None
            return frame
        except DataSourceError:
            raise
        except Exception as exc:
            logger.exception("Failed to build latest period for %s", code.code)
            raise DataSourceError(
                "获取最新季报数据失败，请检查网络连接后重试。"
            ) from exc

    def fetch_repurchases(self, code: StockCode) -> tuple[RepurchaseRecord, ...]:
        try:
            raw = self._cache.get("repurchase_all")
            if raw is None:
                raw = self._call_akshare("stock_repurchase_em")
                if not isinstance(raw, pd.DataFrame) or raw.empty:
                    self._cache.set("repurchase_all", pd.DataFrame(), _REPURCHASE_TTL_SECONDS)
                    return ()
                self._cache.set("repurchase_all", raw, _REPURCHASE_TTL_SECONDS)
        except Exception as exc:
            raise DataSourceError(
                "股票回购数据暂时无法获取，请稍后刷新重试。"
            ) from exc

        return normalize_repurchases(raw, code.code)

    # ------------------------------------------------------------------
    # Remote calls and caches
    # ------------------------------------------------------------------
    def _ak(self) -> Any:
        if self._akshare is None:
            import akshare as ak  # imported lazily to keep app startup fast

            self._akshare = ak
        return self._akshare

    def _call_akshare(self, function_name: str, *args: Any, **kwargs: Any) -> Any:
        function = getattr(self._ak(), function_name)
        attempts = self._settings.retry_count + 1
        for attempt in range(1, attempts + 1):
            try:
                return function(*args, **kwargs)
            except Exception as exc:
                if _is_rate_limit_error(exc) or attempt >= attempts:
                    logger.error(
                        "AkShare call %s failed after %s attempt(s): %s",
                        function_name,
                        attempt,
                        exc,
                    )
                    raise
                delay = min(0.5 * attempt, 2.0)
                logger.warning(
                    "AkShare call %s failed (attempt %s/%s): %s; retrying in %.1fs",
                    function_name,
                    attempt,
                    attempts,
                    exc,
                    delay,
                )
                time.sleep(delay)
        raise AssertionError("unreachable")

    def preload_catalog(self) -> bool:
        """Warm the all-market name list at startup (v2.5).

        Order: in-process cache -> on-disk cache file (written by ``warmup.py``)
        -> live download. The disk file is what lets the warmup process hand a
        ready catalog to the app process, which an in-process cache cannot do.
        Returns ``True`` when the cache is warm; failures are swallowed because
        the catalog is only an optimisation — the per-stock fallback still works.
        """

        try:
            cached = self._cache.get("a_share_catalog")
            if cached is None:
                disk = disk_cache.read_catalog(self._disk_cache_path)
                # Only a *fresh* disk file is a hit; a stale one must be
                # refreshed, which is the whole point of the 24-hour rule.
                if disk and not disk_cache.needs_refresh(self._disk_cache_path):
                    self._cache.set("a_share_catalog", disk, _CATALOG_TTL_SECONDS)
                    cached = disk
            if cached is not None:
                return True
            self._load_catalog()
            return True
        except Exception:
            logger.warning("Startup catalog preload failed; will retry on demand")
            return False

    def catalog_ready(self) -> bool:
        """True when the all-market name list is already cached."""

        return self._cache.get("a_share_catalog") is not None

    def fetch_name_catalog(self, *, force: bool = True) -> dict[str, str]:
        """Download the all-market symbol -> name mapping (used by warmup.py).

        Used both by the warmup script and by the long-running refresh path, so it
        must bypass the in-process cache: otherwise refreshing a stale disk file
        would just return the cached copy and never actually re-download.
        """

        if not force:
            return self._load_catalog()
        # Drop the in-process copy so the loader really fetches and rewrites the
        # disk file.
        self._cache.delete("a_share_catalog")
        return self._load_catalog()

    def _load_catalog(self) -> dict[str, str]:
        cached = self._cache.get("a_share_catalog")
        if cached is not None:
            return cached
        try:
            spot = self._call_akshare("stock_zh_a_spot_sina")
        except Exception as exc:
            raise DataSourceError("获取股票名称列表失败。") from exc
        if not isinstance(spot, pd.DataFrame) or spot.empty:
            raise DataSourceError("获取股票名称列表失败：返回为空。")
        if "代码" not in spot.columns or "名称" not in spot.columns:
            raise DataSourceError("获取股票名称列表失败：字段不完整。")
        catalog: dict[str, str] = {}
        for raw_symbol, raw_name in zip(spot["代码"], spot["名称"]):
            if pd.isna(raw_name):
                continue
            symbol = str(raw_symbol).strip().lower()
            name = _clean_name(raw_name)
            if symbol and name:
                catalog[symbol] = name
        if not catalog:
            raise DataSourceError("获取股票名称列表失败：没有可用记录。")
        self._cache.set("a_share_catalog", catalog, _CATALOG_TTL_SECONDS)
        # Also persist so the next process (and the warmup script) can reuse it.
        disk_cache.write_catalog(catalog, self._disk_cache_path)
        return catalog

    def _get_statement(self, code: StockCode, statement_name: str) -> pd.DataFrame:
        cache_key = f"statement:{code.prefixed_symbol}:{statement_name}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            raw = self._call_akshare(
                "stock_financial_report_sina",
                symbol=code.prefixed_symbol,
                indicator=statement_name,
            )
        except Exception as exc:
            raise DataSourceError(
                f"获取{statement_name}数据失败，请检查网络连接后重试。"
            ) from exc
        if not isinstance(raw, pd.DataFrame) or raw.empty:
            raise DataSourceError(f"获取{statement_name}数据失败：返回为空。")
        self._cache.set(cache_key, raw, _STATEMENT_TTL_SECONDS)
        return raw

    def _fetch_share_series(self, code: StockCode) -> pd.Series:
        return normalize_monthly_shares(self._get_monthly_shares_raw(code))

    def _get_monthly_shares_raw(self, code: StockCode) -> pd.DataFrame:
        cache_key = f"monthly_shares:{code.prefixed_symbol}"
        raw = self._cache.get(cache_key)
        if raw is not None:
            return raw
        end_date = date.today().strftime("%Y%m%d")
        try:
            raw = self._call_akshare(
                "stock_zh_a_hist_sina",
                symbol=code.prefixed_symbol,
                period="monthly",
                start_date="19900101",
                end_date=end_date,
                adjust="",
            )
        except Exception as exc:
            raise DataSourceError(
                "获取流通股本数据失败，请检查网络连接后重试。"
            ) from exc
        if not isinstance(raw, pd.DataFrame) or raw.empty:
            raise DataSourceError("获取流通股本数据失败：返回为空。")
        self._cache.set(cache_key, raw, _SHARES_TTL_SECONDS)
        return raw


# ----------------------------------------------------------------------
# Normalization helpers (pure functions, unit-testable without network)
# ----------------------------------------------------------------------


def normalize_income_statement(raw: pd.DataFrame) -> pd.DataFrame:
    return _normalize_statement(raw, _INCOME_FIELDS, label="利润表")


def normalize_period_statement(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize a statement keeping **all** report periods (annual + quarterly).

    Used for the "最新季报" block. The index is the fiscal **year** of each report
    date, so the caller can tell whether a period is newer than the last annual
    report and read its quarter from ``report_date``.
    """

    return _normalize_statement(
        raw, _PERIOD_FIELDS, label="季报", annual_only=False
    )


def build_period_fundamentals(
    income: pd.DataFrame,
    balance: pd.DataFrame,
    cash_flow: pd.DataFrame,
) -> pd.DataFrame:
    """Merge period tables into the annual column layout, indexed by report date.

    Same column names as :func:`build_annual_fundamentals` so the indicator logic
    can be reused verbatim; the index is a ``Timestamp`` report date rather than a
    fiscal year.
    """

    if income is None or income.empty:
        return pd.DataFrame(columns=list(_PERIOD_COLUMN_ORDER))

    tables = [income]
    for table in (balance, cash_flow):
        if table is not None and not table.empty:
            tables.append(table)

    merged = tables[0].copy()
    for table in tables[1:]:
        merged = merged.merge(
            table, on="report_date", how="outer", suffixes=("", "_dup")
        )
        for column in list(merged.columns):
            if column.endswith("_dup") and column[:-4] in merged.columns:
                base = column[:-4]
                merged[base] = merged[base].combine_first(merged[column])
                merged = merged.drop(columns=[column])

    merged = merged.dropna(subset=["report_date"])
    merged = merged.drop_duplicates(subset=["report_date"], keep="last")
    merged = merged.sort_values("report_date").set_index("report_date")

    for column in _PERIOD_COLUMN_ORDER:
        if column not in merged.columns:
            merged[column] = float("nan")
        merged[column] = pd.to_numeric(merged[column], errors="coerce")
    return merged[list(_PERIOD_COLUMN_ORDER)]


def normalize_balance_sheet(raw: pd.DataFrame) -> pd.DataFrame:
    return _normalize_statement(raw, _BALANCE_FIELDS, label="资产负债表")


def normalize_cash_flow(raw: pd.DataFrame) -> pd.DataFrame:
    return _normalize_statement(raw, _CASH_FLOW_FIELDS, label="现金流量表")


def normalize_monthly_shares(raw: pd.DataFrame) -> pd.Series:
    if raw is None or raw.empty:
        return pd.Series(dtype="float64", name="circulating_a_shares")
    if "date" not in raw.columns or "outstanding_share" not in raw.columns:
        raise DataSourceError("流通股本数据字段不完整。")
    data = raw[["date", "outstanding_share"]].copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["outstanding_share"] = pd.to_numeric(
        data["outstanding_share"], errors="coerce"
    )
    data = data.dropna(subset=["date", "outstanding_share"])
    if data.empty:
        return pd.Series(dtype="float64", name="circulating_a_shares")
    data = data[data["date"].dt.month == 12]
    if data.empty:
        return pd.Series(dtype="float64", name="circulating_a_shares")
    data["year"] = data["date"].dt.year.astype(int)
    # If more than one row exists for a December (e.g. daily data was supplied),
    # keep the last trading day's value for that year.
    data = data.sort_values("date").groupby("year", as_index=False).last()
    series = data.set_index("year")["outstanding_share"].astype(float)
    series.name = "circulating_a_shares"
    return series


def build_annual_fundamentals(
    income: pd.DataFrame,
    balance: pd.DataFrame,
    cash_flow: pd.DataFrame,
    shares: pd.Series,
) -> pd.DataFrame:
    if income is None or income.empty:
        return pd.DataFrame(columns=list(_ANNUAL_COLUMN_ORDER))

    tables = [income]
    if balance is not None and not balance.empty:
        tables.append(balance)
    if cash_flow is not None and not cash_flow.empty:
        tables.append(cash_flow)

    merged = tables[0].copy()
    for table in tables[1:]:
        merged = merged.merge(table, on="year", how="outer", suffixes=("", "_dup"))
        for column in list(merged.columns):
            if column.endswith("_dup") and column[:-4] in merged.columns:
                base = column[:-4]
                merged[base] = merged[base].combine_first(merged[column])
                merged = merged.drop(columns=[column])

    if shares is not None and not shares.empty:
        share_frame = shares.rename("circulating_a_shares").reset_index()
        share_frame = share_frame.rename(columns={share_frame.columns[0]: "year"})
        share_frame["year"] = pd.to_numeric(share_frame["year"], errors="coerce")
        share_frame = share_frame.dropna(subset=["year"])
        share_frame["year"] = share_frame["year"].astype(int)
        merged = merged.merge(share_frame, on="year", how="left")
    else:
        if "circulating_a_shares" not in merged.columns:
            merged["circulating_a_shares"] = float("nan")

    merged["year"] = pd.to_numeric(merged["year"], errors="coerce")
    merged = merged.dropna(subset=["year"])
    merged["year"] = merged["year"].astype(int)
    merged = merged.drop_duplicates(subset=["year"], keep="last").sort_values("year")
    merged = merged.set_index("year")

    for column in _ANNUAL_COLUMN_ORDER:
        if column not in merged.columns:
            merged[column] = float("nan")
        merged[column] = pd.to_numeric(merged[column], errors="coerce")
    return merged[list(_ANNUAL_COLUMN_ORDER)].sort_index()


def normalize_repurchases(
    raw: pd.DataFrame, code: str
) -> tuple[RepurchaseRecord, ...]:
    if raw is None or raw.empty:
        return ()
    if "股票代码" not in raw.columns:
        raise DataSourceError("股票回购数据字段不完整。")
    data = raw.copy()
    data["股票代码"] = data["股票代码"].map(_normalize_code_value)
    data = data[data["股票代码"] == code]
    if data.empty:
        return ()

    records: list[RepurchaseRecord] = []
    seen: set[tuple[Any, ...]] = set()
    for _, row in data.iterrows():
        record = RepurchaseRecord(
            plan_start=_to_date(row.get("回购起始时间")),
            progress=_to_text(row.get("实施进度")),
            repurchased_shares=_to_float(row.get("已回购股份数量")),
            repurchased_amount=_to_float(row.get("已回购金额")),
            latest_announcement=_to_date(row.get("最新公告日期")),
        )
        key = (
            record.plan_start,
            record.progress,
            record.repurchased_shares,
            record.repurchased_amount,
            record.latest_announcement,
        )
        if key in seen:
            continue
        seen.add(key)
        records.append(record)

    records.sort(
        key=lambda record: (
            record.latest_announcement or date.min,
            record.plan_start or date.min,
        ),
        reverse=True,
    )
    return tuple(records)


# ----------------------------------------------------------------------
# Internal helpers
# ----------------------------------------------------------------------


def _normalize_statement(
    raw: pd.DataFrame,
    fields: dict[str, tuple[str, ...]],
    *,
    label: str,
    annual_only: bool = True,
) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["year", *fields])
    if "报告日" not in raw.columns:
        raise DataSourceError(f"{label}数据字段不完整：缺少报告日。")

    data = raw.copy()
    parsed_dates = pd.to_datetime(data["报告日"].astype(str), errors="coerce")
    if annual_only:
        mask = (
            parsed_dates.notna()
            & (parsed_dates.dt.month == 12)
            & (parsed_dates.dt.day == 31)
        )
    else:
        mask = parsed_dates.notna()
    data = data.loc[mask].copy()
    if data.empty:
        return pd.DataFrame(columns=["year", *fields])
    parsed_dates = parsed_dates.loc[mask]

    if "类型" in data.columns:
        consolidated = data["类型"].astype(str).str.contains("合并", na=False)
        if consolidated.any():
            data = data.loc[consolidated].copy()
            parsed_dates = parsed_dates.loc[data.index]

    data["year"] = parsed_dates.dt.year.astype(int).to_numpy()
    if not annual_only:
        # Keep the full report date so the caller can tell quarters apart
        # (a year can hold 03-31, 06-30, 09-30 and 12-31 rows).
        data["report_date"] = parsed_dates.to_numpy()
        data = data.sort_values("report_date")
    else:
        data = data.sort_values("year")

    key = "report_date" if not annual_only else "year"
    output = pd.DataFrame({key: data[key].to_numpy()})
    for target, candidates in fields.items():
        # Merge across aliases row by row: a quarterly report may carry a column
        # that exists but is blank, while a later alias (e.g. 固定资产及清理合计)
        # holds the number. Taking only the first *existing* column would lose it.
        series = pd.Series(float("nan"), index=data.index, dtype="float64")
        for candidate in candidates:
            column = _first_present(data.columns, (candidate,))
            if column is None:
                continue
            values = pd.to_numeric(data[column], errors="coerce")
            series = series.where(series.notna(), values)
        output[target] = series.to_numpy()
    output = output.drop_duplicates(subset=[key], keep="last").sort_values(key)
    return output.reset_index(drop=True)


def _first_present(columns: Any, candidates: tuple[str, ...]) -> str | None:
    available = {str(column).strip(): column for column in columns}
    for candidate in candidates:
        if candidate in available:
            return str(available[candidate])
    return None


def _latest_annual_year(raw: pd.DataFrame) -> int | None:
    """Fiscal year of the most recent 12-31 report in a statement table."""

    if raw is None or raw.empty or "报告日" not in raw.columns:
        return None
    dates = pd.to_datetime(raw["报告日"].astype(str), errors="coerce")
    annual = dates[
        dates.notna() & (dates.dt.month == 12) & (dates.dt.day == 31)
    ]
    if annual.empty:
        return None
    return int(annual.dt.year.max())


def _listing_year_from_raw(raw: pd.DataFrame) -> int | None:
    if raw is None or raw.empty or "date" not in raw.columns:
        return None
    dates = pd.to_datetime(raw["date"], errors="coerce").dropna()
    if dates.empty:
        return None
    return int(dates.min().year)


def _profile_name_from_info(info: Any) -> str | None:
    if not isinstance(info, pd.DataFrame) or info.empty:
        return None
    if "item" not in info.columns or "value" not in info.columns:
        return None
    mapping = {
        str(item).strip(): value
        for item, value in zip(info["item"], info["value"])
    }
    value = mapping.get("股票简称")
    if value is None or pd.isna(value):
        return None
    return _clean_name(value)


def _clean_name(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip()
    return re.sub(r"\s+", "", text)


def _is_rate_limit_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    text = str(exc)
    markers = ("ratelimit", "rate limit", "限流", "请求过多", "request too many")
    return "ratelimit" in name or any(marker in text.lower() for marker in markers)


def _normalize_code_value(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text.zfill(6) if text.isdigit() else text


def _to_date(value: Any) -> date | None:
    if value is None or pd.isna(value):
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()


def _to_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _to_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return "—"
    text = str(value).strip()
    return text or "—"

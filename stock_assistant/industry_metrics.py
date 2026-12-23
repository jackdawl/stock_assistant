"""Industry, business-model and peer data for v2.

All remote calls are wrapped so the UI only ever sees :class:`DataSourceError`
with a Chinese message. Nothing is written to disk; results live in the shared
in-process :class:`~stock_assistant.cache.TTLCache`.

Industry pipeline (verified 2026-12-22)
---------------------------------------
1. ``PC_HSF10/CoreConception/PageAjax`` -> ``ssbk``: the stock's boards, with
   ``BOARD_RANK`` 1 = level-1 industry, 2 = level-2 industry, plus ``BOARD_CODE``.
2. ``datacenter-web`` ``RPT_F10_CORETHEME_BOARDTYPE`` filtered by
   ``(BOARD_CODE="...")`` -> the **complete** member list of that board.

Neither step uses the rate-limited ``push2`` quote host, and neither needs
同花顺 (whose industry pages answer ``403`` to scripted clients).
"""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd

from .cache import TTLCache
from .codes import StockCode
from .errors import DataSourceError
from .industry import (
    EM_MEMBER_SOURCE_NOTE,
    EM_SOURCE_NOTE,
    IndustryAssignment,
    IndustryBoard,
    is_a_share_code,
    normalize_board_members,
)
from .models import BusinessModelProfile

logger = logging.getLogger(__name__)

# Longer TTLs, as confirmed by the user: this data is not real-time.
_INDUSTRY_TTL_SECONDS = 24 * 60 * 60
_BUSINESS_MODEL_TTL_SECONDS = 24 * 60 * 60

_EM_F10_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://emweb.securities.eastmoney.com/",
}
_EM_DATA_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://data.eastmoney.com/",
}

_F10_CONCEPT_URL = (
    "https://emweb.securities.eastmoney.com/PC_HSF10/CoreConception/PageAjax"
)
_EM_DATA_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
_BOARD_REPORT = "RPT_F10_CORETHEME_BOARDTYPE"


class IndustryDataSource:
    """Resolve a stock's industry, its full peer pool, and its business profile."""

    def __init__(
        self,
        cache: TTLCache,
        *,
        akshare_module: Any | None = None,
        http_getter: Any | None = None,
        http_get_headers: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self._cache = cache
        self._akshare = akshare_module
        self._http_get = http_getter
        self._headers = http_get_headers or {}

    # ------------------------------------------------------------------
    # Industry
    # ------------------------------------------------------------------
    def fetch_industry_assignment(
        self, code: StockCode, *, name: str
    ) -> IndustryAssignment:
        """Resolve the industry and the complete peer pool for one stock."""

        boards = self.fetch_stock_boards(code)
        if not boards:
            raise DataSourceError(
                f"未能获取股票 {code.code} 的行业分类，因此无法生成行业对比。"
            )

        level1 = _board_name(boards, rank=1)
        level2 = _board_name(boards, rank=2)
        board_code = _board_code(boards, rank=2) or _board_code(boards, rank=1)
        industry = level2 or level1

        members: tuple[tuple[str, str], ...] = ()
        degraded = ""
        if board_code:
            try:
                members = self.fetch_board_members(board_code)
            except DataSourceError as exc:
                degraded = (
                    f"已识别所属行业为“{industry}”，但获取行业成分股名单失败"
                    f"（{exc}），因此本次未生成行业对比。"
                )
        else:
            degraded = (
                f"已识别所属行业为“{industry}”，但缺少板块代码，"
                "因此本次未生成行业对比。"
            )

        peer_names = {member_code: member_name for member_code, member_name in members}
        peers = tuple(
            member_code
            for member_code, _ in members
            if member_code != code.code and is_a_share_code(member_code)
        )
        return IndustryAssignment(
            code=code.code,
            name=name,
            industry=industry,
            industry_code=board_code or "",
            source=EM_SOURCE_NOTE,
            peer_pool=peers,
            candidate_pool_complete=bool(members),
            industry_level1=level1,
            notice_extra=degraded,
            peer_names=peer_names,
        )

    def fetch_stock_boards(self, code: StockCode) -> list[dict[str, Any]]:
        """Return the stock's Eastmoney board list (``ssbk``)."""

        cache_key = f"em_boards:{code.code}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return list(cached)

        url = f"{_F10_CONCEPT_URL}?code={code.prefixed_symbol.upper()}"
        try:
            response = self._get(url, _EM_F10_HEADERS)
            payload = response.json()
        except Exception as exc:
            raise DataSourceError(
                f"获取股票 {code.code} 的行业分类失败，请稍后重试。"
            ) from exc

        boards = payload.get("ssbk") if isinstance(payload, dict) else None
        if not isinstance(boards, list):
            boards = []
        self._cache.set(cache_key, tuple(boards), _INDUSTRY_TTL_SECONDS)
        return boards

    def fetch_board_members(self, board_code: str) -> tuple[tuple[str, str], ...]:
        """Return every A-share member of an Eastmoney board, as (code, name)."""

        cache_key = f"em_board_members:{board_code}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return tuple(cached)

        params = {
            "reportName": _BOARD_REPORT,
            "columns": "ALL",
            "pageSize": "500",
            "pageNumber": "1",
            "filter": f'(BOARD_CODE="{board_code}")',
        }
        query = "&".join(
            f"{key}={_quote(value)}" for key, value in params.items()
        )
        try:
            response = self._get(f"{_EM_DATA_URL}?{query}", _EM_DATA_HEADERS)
            payload = response.json()
        except Exception as exc:
            raise DataSourceError(
                "获取行业成分股名单失败，请稍后重试。"
            ) from exc

        result = payload.get("result") if isinstance(payload, dict) else None
        rows = result.get("data") if isinstance(result, dict) else None
        if not rows:
            raise DataSourceError("行业成分股名单返回为空。")
        members = normalize_board_members(list(rows))
        if not members:
            raise DataSourceError("行业成分股名单中没有可用的 A 股代码。")
        self._cache.set(cache_key, members, _INDUSTRY_TTL_SECONDS)
        return members

    # ------------------------------------------------------------------
    # Business model (objective description only)
    # ------------------------------------------------------------------
    def fetch_business_model(self, code: StockCode) -> BusinessModelProfile:
        """Return the objective business description; never a subjective label."""

        cache_key = f"business_model:{code.code}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        main_business, product_type, product_name, scope = self._fetch_zyjs(code)
        segments = self._fetch_zygc(code)
        profile = BusinessModelProfile(
            main_business=main_business,
            product_type=product_type,
            product_name=product_name,
            business_scope=scope,
            segments=segments,
        )
        self._cache.set(cache_key, profile, _BUSINESS_MODEL_TTL_SECONDS)
        return profile

    def _fetch_zyjs(self, code: StockCode) -> tuple[str, str, str, str]:
        try:
            raw = self._ak().stock_zyjs_ths(symbol=code.code)
        except Exception as exc:
            logger.warning("stock_zyjs_ths failed for %s: %s", code.code, exc)
            return ("", "", "", "")
        if not isinstance(raw, pd.DataFrame) or raw.empty:
            return ("", "", "", "")
        row = raw.iloc[0]

        def pick(column: str) -> str:
            value = row.get(column)
            if value is None or pd.isna(value):
                return ""
            return str(value).strip()

        return (
            pick("主营业务"),
            pick("产品类型"),
            pick("产品名称"),
            pick("经营范围"),
        )

    def _fetch_zygc(self, code: StockCode) -> tuple[dict[str, Any], ...]:
        """Latest annual 主营构成, with ratios converted to percentages."""

        try:
            raw = self._ak().stock_zygc_em(symbol=code.prefixed_symbol.upper())
        except Exception as exc:
            logger.warning("stock_zygc_em failed for %s: %s", code.code, exc)
            return ()
        if not isinstance(raw, pd.DataFrame) or raw.empty:
            return ()
        if "报告日期" not in raw.columns:
            return ()

        aggregated: list[dict[str, Any]] = []
        data = raw.copy()
        data["报告日期"] = pd.to_datetime(data["报告日期"], errors="coerce")
        annual = data[
            data["报告日期"].notna()
            & (data["报告日期"].dt.month == 12)
            & (data["报告日期"].dt.day == 31)
        ]
        source = annual if not annual.empty else data
        latest = source["报告日期"].max()
        latest_rows = source[source["报告日期"] == latest]
        report_date = latest.date().isoformat() if latest is not None else ""

        for _, row in latest_rows.iterrows():
            category = row.get("分类类型")
            item = row.get("主营构成")
            if item is None or pd.isna(item):
                continue
            ratio = _to_float(row.get("收入比例"))
            margin = _to_float(row.get("毛利率"))
            aggregated.append(
                {
                    "category": ""
                    if category is None or pd.isna(category)
                    else str(category),
                    "item": str(item).strip(),
                    "revenue": _to_float(row.get("主营收入")),
                    # Eastmoney returns 0-1 fractions; store percentages so the
                    # page and the LLM payload read "99.96%", not "0.999624".
                    "ratio_percent": None if ratio is None else round(ratio * 100.0, 2),
                    "gross_margin_percent": (
                        None if margin is None else round(margin * 100.0, 2)
                    ),
                    "report_date": report_date,
                }
            )
        return tuple(aggregated)

    # ------------------------------------------------------------------
    # Annual revenue (for peer ranking)
    # ------------------------------------------------------------------
    def fetch_latest_revenue(self, code: StockCode) -> float | None:
        """Latest annual 营业收入 in yuan, used only to rank peers."""

        cache_key = f"latest_revenue:{code.code}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            raw = self._ak().stock_financial_report_sina(
                symbol=code.prefixed_symbol, indicator="利润表"
            )
        except Exception as exc:
            logger.warning("revenue fetch failed for %s: %s", code.code, exc)
            return None
        revenue = _latest_annual_revenue(raw)
        if revenue is not None:
            self._cache.set(cache_key, revenue, _BUSINESS_MODEL_TTL_SECONDS)
        return revenue

    # ------------------------------------------------------------------
    # Plumbing
    # ------------------------------------------------------------------
    def _ak(self) -> Any:
        if self._akshare is None:
            import akshare as ak

            self._akshare = ak
        return self._akshare

    def _get(self, url: str, headers: dict[str, str]) -> Any:
        if self._http_get is not None:
            return self._http_get(url, headers=headers, timeout=20)
        import requests

        last_error: Exception | None = None
        for attempt in range(2):
            try:
                return requests.get(url, headers=headers, timeout=20)
            except Exception as exc:  # noqa: BLE001 - retried below
                last_error = exc
                time.sleep(0.8 * (attempt + 1))
        raise last_error or RuntimeError("request failed")


def _quote(value: str) -> str:
    from urllib.parse import quote

    return quote(str(value), safe="")


def _board_name(boards: list[dict[str, Any]], *, rank: int) -> str:
    for board in boards:
        if isinstance(board, dict) and board.get("BOARD_RANK") == rank:
            name = str(board.get("BOARD_NAME") or "").strip()
            if name:
                return name
    return ""


def _board_code(boards: list[dict[str, Any]], *, rank: int) -> str:
    for board in boards:
        if isinstance(board, dict) and board.get("BOARD_RANK") == rank:
            code = str(board.get("BOARD_CODE") or "").strip()
            if code:
                return code
    return ""


def _latest_annual_revenue(raw: Any) -> float | None:
    """Pick the most recent annual 营业收入 out of a Sina income statement."""

    if not isinstance(raw, pd.DataFrame) or raw.empty:
        return None
    if "报告日" not in raw.columns:
        return None
    data = raw.copy()
    dates = pd.to_datetime(data["报告日"].astype(str), errors="coerce")
    annual = data[
        dates.notna() & (dates.dt.month == 12) & (dates.dt.day == 31)
    ].copy()
    if annual.empty:
        return None
    annual["__year"] = dates[annual.index].dt.year
    annual = annual.sort_values("__year")
    for column in ("营业收入", "营业总收入"):
        if column in annual.columns:
            value = _to_float(annual.iloc[-1][column])
            if value is not None:
                return value
    return None


def _to_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        text = value.replace(",", "").replace("%", "").strip()
        if not text or text in {"--", "-"}:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number


def _decode_ths(response: Any) -> str:
    """Kept for the THS parsing helpers; THS is no longer the industry source."""

    content = getattr(response, "content", None)
    if content:
        try:
            return content.decode("gbk", errors="replace")
        except (LookupError, AttributeError):
            pass
    text = getattr(response, "text", "")
    return text if isinstance(text, str) else ""


def _read_first_table(page_text: str) -> list[dict[str, Any]] | None:
    """Parse a constituent table out of an HTML page (used by tests/legacy)."""

    if not page_text:
        return None
    try:
        from io import StringIO

        tables = pd.read_html(StringIO(page_text))
    except ValueError:
        return None
    except Exception:  # noqa: BLE001 - pandas raises several parser errors
        return None
    for table in tables:
        columns = {str(column) for column in table.columns}
        if "代码" in columns and "名称" in columns:
            return table.to_dict("records")
    return None
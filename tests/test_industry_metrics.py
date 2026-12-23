"""Tests for the v2 industry/business-model data source.

The industry pipeline is Eastmoney based; no network is used here.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from stock_assistant.cache import TTLCache
from stock_assistant.codes import normalize_code
from stock_assistant.errors import DataSourceError
from stock_assistant.industry import EM_SOURCE_NOTE, peer_pool_notice
from stock_assistant.industry_metrics import (
    IndustryDataSource,
    _latest_annual_revenue,
    _to_float,
)

CONCEPT_PAYLOAD = {
    "ssbk": [
        {"BOARD_CODE": "438", "BOARD_NAME": "食品饮料", "BOARD_RANK": 1},
        {"BOARD_CODE": "1277", "BOARD_NAME": "白酒Ⅱ", "BOARD_RANK": 2},
        {"BOARD_CODE": "173", "BOARD_NAME": "贵州板块", "BOARD_RANK": 4},
    ],
    "hxtc": [],
}

BOARD_PAYLOAD = {
    "success": True,
    "result": {
        "count": 4,
        "data": [
            {"SECURITY_CODE": "600519", "SECURITY_NAME_ABBR": "贵州茅台"},
            {"SECURITY_CODE": "000858", "SECURITY_NAME_ABBR": "五粮液"},
            {"SECURITY_CODE": "000568", "SECURITY_NAME_ABBR": "泸州老窖"},
            {"SECURITY_CODE": "200596", "SECURITY_NAME_ABBR": "古井贡B"},
        ],
    },
}


class FakeResponse:
    def __init__(self, payload, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        text = json.dumps(payload) if not isinstance(payload, str) else payload
        self.text = text
        self.content = text.encode("utf-8")

    def json(self):
        if isinstance(self._payload, str):
            return json.loads(self._payload)
        return self._payload


class FakeAk:
    def __init__(self, *, zyjs=None, zygc=None, income=None):
        self._zyjs = zyjs
        self._zygc = zygc
        self._income = income

    def stock_zyjs_ths(self, symbol: str):
        return self._zyjs

    def stock_zygc_em(self, symbol: str):
        return self._zygc

    def stock_financial_report_sina(self, symbol: str, indicator: str):
        return self._income


def _source(*, concept=None, board=None, ak=None):
    concept_payload = CONCEPT_PAYLOAD if concept is None else concept
    board_payload = BOARD_PAYLOAD if board is None else board

    def get(url, **kwargs):
        if "CoreConception" in url:
            return FakeResponse(concept_payload)
        if "datacenter-web" in url:
            return FakeResponse(board_payload)
        raise AssertionError(f"unexpected url: {url}")

    return IndustryDataSource(
        TTLCache(), akshare_module=ak or FakeAk(), http_getter=get
    )


def test_assignment_uses_level2_name_and_full_peer_pool():
    source = _source()
    assignment = source.fetch_industry_assignment(
        normalize_code("600519"), name="贵州茅台"
    )
    assert assignment.industry == "白酒Ⅱ"
    assert assignment.industry_level1 == "食品饮料"
    assert assignment.industry_code == "1277"
    assert assignment.source == EM_SOURCE_NOTE
    # B share 200596 is excluded; target 600519 is not its own peer.
    assert assignment.peer_pool == ("000858", "000568")
    assert assignment.candidate_pool_complete is True
    assert assignment.peer_names["000858"] == "五粮液"


def test_notice_reports_complete_industry_membership():
    source = _source()
    assignment = source.fetch_industry_assignment(
        normalize_code("600519"), name="贵州茅台"
    )
    notice = peer_pool_notice(assignment)
    assert "食品饮料 / 白酒Ⅱ" in notice
    assert "完整成分股名单" in notice


def test_business_model_builds_objective_description():
    zyjs = pd.DataFrame(
        [
            {
                "股票代码": "600519",
                "主营业务": "茅台酒及系列酒的生产与销售。",
                "产品类型": "茅台酒、其他系列酒",
                "产品名称": "茅台酒",
                "经营范围": "生产销售。",
            }
        ]
    )
    zygc = pd.DataFrame(
        [
            {
                "股票代码": "600519",
                "报告日期": "2025-12-31",
                "分类类型": "按产品分类",
                "主营构成": "茅台酒",
                "主营收入": 1.5e11,
                "收入比例": 0.867695,
                "毛利率": 0.935258,
            },
            {
                "股票代码": "600519",
                "报告日期": "2026-06-30",
                "分类类型": "按产品分类",
                "主营构成": "更晚的中报",
                "主营收入": 1.0,
                "收入比例": 1.0,
                "毛利率": 1.0,
            },
        ]
    )
    source = _source(ak=FakeAk(zyjs=zyjs, zygc=zygc))
    profile = source.fetch_business_model(normalize_code("600519"))
    assert profile.main_business.startswith("茅台酒")
    assert len(profile.segments) == 1
    segment = profile.segments[0]
    assert segment["item"] == "茅台酒"
    # Eastmoney sends 0-1 fractions; they must be stored as percentages.
    assert segment["ratio_percent"] == 86.77
    assert segment["gross_margin_percent"] == 93.53
    assert segment["report_date"] == "2025-12-31"


def test_business_model_degrades_when_sources_fail():
    class Boom(FakeAk):
        def stock_zyjs_ths(self, symbol):
            raise RuntimeError("down")

        def stock_zygc_em(self, symbol):
            raise RuntimeError("down")

    source = _source(ak=Boom())
    profile = source.fetch_business_model(normalize_code("600519"))
    assert profile.has_content is False


def test_missing_industry_raises_user_facing_error():
    source = _source(concept={"ssbk": []})
    with pytest.raises(DataSourceError, match="行业分类"):
        source.fetch_industry_assignment(normalize_code("600519"), name="贵州茅台")


def test_board_failure_degrades_to_industry_only():
    source = _source(board={"success": False, "result": None})
    assignment = source.fetch_industry_assignment(
        normalize_code("600519"), name="贵州茅台"
    )
    assert assignment.industry == "白酒Ⅱ"
    assert assignment.peer_pool == ()
    assert assignment.candidate_pool_complete is False
    assert "未生成行业对比" in peer_pool_notice(assignment)


def test_f10_transport_error_raises_datasource_error():
    def get(url, **kwargs):
        raise ConnectionError("network down")

    source = IndustryDataSource(TTLCache(), akshare_module=FakeAk(), http_getter=get)
    with pytest.raises(DataSourceError):
        source.fetch_stock_boards(normalize_code("600519"))


def test_board_members_are_cached():
    calls = {"n": 0}

    def get(url, **kwargs):
        if "CoreConception" in url:
            return FakeResponse(CONCEPT_PAYLOAD)
        calls["n"] += 1
        return FakeResponse(BOARD_PAYLOAD)

    source = IndustryDataSource(TTLCache(), akshare_module=FakeAk(), http_getter=get)
    source.fetch_board_members("1277")
    source.fetch_board_members("1277")
    assert calls["n"] == 1


def test_latest_annual_revenue_picks_annual_row():
    income = pd.DataFrame(
        {
            "报告日": ["20260930", "20251231", "20241231"],
            "营业收入": [1.3e11, 1.7e11, 1.5e11],
        }
    )
    assert _latest_annual_revenue(income) == 1.7e11


def test_latest_annual_revenue_returns_none_without_annual_rows():
    income = pd.DataFrame({"报告日": ["20260930"], "营业收入": [1.3e11]})
    assert _latest_annual_revenue(income) is None


def test_to_float_handles_symbols_and_commas():
    assert _to_float("1,234.5") == 1234.5
    assert _to_float("--") is None
    assert _to_float(None) is None
    assert _to_float("12.5%") == 12.5
"""Tests for the v2 industry comparison logic."""

from __future__ import annotations

import pandas as pd

from stock_assistant.comparison import (
    MIN_VALID_COMPANIES,
    PEER_COUNT,
    STRUCTURALLY_EXCLUDED,
    build_comparison,
    build_comparison_frame,
    rank_peers_by_revenue,
)
from stock_assistant.indicators import compute_indicators


def make_indicators(
    *, revenue: float = 100.0, cost: float = 60.0, rd: float = 6.0, shares: float = 1e9
):
    years = list(range(2016, 2026))
    frame = pd.DataFrame(
        {
            "revenue": [revenue] * len(years),
            "operating_cost": [cost] * len(years),
            "selling_expense": [8.0] * len(years),
            "admin_expense": [4.0] * len(years),
            "rd_expense": [rd] * len(years),
            "net_profit_parent": [20.0] * len(years),
            "cash_and_equivalents": [5e9] * len(years),
            "inventory": [3e9] * len(years),
            "accounts_receivable": [2.5e9] * len(years),
            "fixed_assets": [2e10] * len(years),
            "short_term_borrowings": [1e9] * len(years),
            "long_term_borrowings": [4e9] * len(years),
            "capex": [5e8] * len(years),
            "basic_eps": [1.0] * len(years),
            "circulating_a_shares": [shares] * len(years),
        },
        index=pd.Index(years, name="year"),
    )
    return compute_indicators(frame).indicators


def test_rank_peers_picks_highest_revenue_and_skips_target():
    revenues = {
        "600519": 1700.0,
        "000858": 900.0,
        "000568": 800.0,
        "600809": 700.0,
        "002304": 600.0,
        "600779": 500.0,
        "000596": 400.0,
    }
    ranked = rank_peers_by_revenue(revenues, target_code="600519", limit=5)
    assert ranked == ("000858", "000568", "600809", "002304", "600779")
    assert "600519" not in ranked


def test_rank_peers_ignores_missing_revenue():
    revenues = {"600519": 1700.0, "000858": 900.0, "000568": None}
    ranked = rank_peers_by_revenue(revenues, target_code="600519", limit=5)
    assert ranked == ("000858",)


def test_rank_peers_respects_limit():
    revenues = {f"{index:06d}": float(index) for index in range(1, 20)}
    ranked = rank_peers_by_revenue(revenues, target_code="000000", limit=3)
    assert ranked == ("000019", "000018", "000017")


def build_default(**overrides):
    peers = {
        "000858": make_indicators(cost=62.0, rd=5.0),
        "000568": make_indicators(cost=55.0, rd=4.0),
        "600809": make_indicators(cost=58.0, rd=3.0),
    }
    revenues = {"000858": 900e8, "000568": 800e8, "600809": 700e8}
    kwargs = dict(
        industry="白酒",
        industry_code="881273",
        target_code="600519",
        target_name="贵州茅台",
        target_indicators=make_indicators(cost=50.0, rd=6.0),
        peer_indicators=peers,
        peer_names={"000858": "五粮液", "000568": "泸州老窖", "600809": "山西汾酒"},
        peer_revenues=revenues,
        candidate_pool_size=19,
        candidate_pool_complete=True,
    )
    kwargs.update(overrides)
    return build_comparison(**kwargs)


def test_comparison_excludes_repurchase_and_float_shares():
    comparison = build_default()
    keys = {column.key for column in comparison.columns}
    for key in STRUCTURALLY_EXCLUDED:
        assert key not in keys
    assert set(comparison.structurally_excluded) == set(STRUCTURALLY_EXCLUDED)


def test_comparison_includes_target_as_first_row():
    comparison = build_default()
    assert comparison.peers[0].is_target is True
    assert comparison.peers[0].code == "600519"
    assert len(comparison.peers) == 4


def test_target_revenue_is_shown_so_ranking_is_verifiable():
    comparison = build_default(
        peer_revenues={"000858": 900e8, "000568": 800e8, "600809": 700e8}
    )
    target = comparison.target_row
    assert target is not None
    # The target has no revenue entry in the fixture, so it must be None rather
    # than silently borrowed from a peer.
    assert target.revenue is None


def test_median_is_computed_across_target_and_peers():
    comparison = build_default()
    gross = next(c for c in comparison.columns if c.key == "gross_margin")
    # gross margins: target 50%, peers 38%, 45%, 42% -> median 43.5%
    assert gross.median == 43.5
    assert gross.valid_count == 4
    assert gross.above_median is True


def test_indicator_dropped_below_min_valid_companies():
    # Only two companies have long-term borrowings -> below threshold of 3.
    target = make_indicators()
    peers = {"000858": make_indicators()}
    comparison = build_comparison(
        industry="白酒",
        industry_code="881273",
        target_code="600519",
        target_name="贵州茅台",
        target_indicators=target,
        peer_indicators=peers,
        peer_names={"000858": "五粮液"},
        peer_revenues={"000858": 900e8},
        candidate_pool_size=3,
        candidate_pool_complete=True,
    )
    assert "long_term_borrowings" in comparison.excluded_indicators
    assert MIN_VALID_COMPANIES == 3
    assert "未纳入对比" in comparison.note


def test_comparison_frame_has_median_row_and_target_marker():
    comparison = build_default()
    frame = build_comparison_frame(comparison)
    assert len(frame) == len(comparison.peers) + 1
    assert "【本股】" in frame.iloc[0]["公司"]
    assert frame.iloc[-1]["公司"] == "行业中位数"


def test_peer_count_is_five():
    assert PEER_COUNT == 5


def test_incomplete_pool_is_stated_in_note():
    comparison = build_default(candidate_pool_complete=False)
    assert "不保证等同于全行业前" in comparison.note
    assert comparison.candidate_pool_complete is False
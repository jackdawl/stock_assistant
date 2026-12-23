"""Tests for the v2 industry module (Eastmoney boards + complete peer pool)."""

from __future__ import annotations

from stock_assistant.industry import (
    EM_SOURCE_NOTE,
    IndustryAssignment,
    build_assignment,
    build_board,
    is_a_share_code,
    normalize_board_members,
    normalize_ths_industry_names,
    normalize_ths_members,
    peer_pool_notice,
)


def test_industry_names_map_codes_to_names():
    rows = [{"name": "白酒", "code": "881273"}, {"name": "银行", "code": "881155"}]
    assert normalize_ths_industry_names(rows) == {
        "881273": "白酒",
        "881155": "银行",
    }


def test_industry_names_skip_incomplete_rows():
    rows = [
        {"name": "白酒", "code": "881273"},
        {"name": "", "code": "881155"},
        {"name": "无代码", "code": ""},
    ]
    assert normalize_ths_industry_names(rows) == {"881273": "白酒"}


def test_member_codes_are_zero_padded_and_deduplicated():
    rows = [
        {"代码": 995, "名称": "皇台酒业"},
        {"代码": "2304", "名称": "洋河股份"},
        {"代码": "600519", "名称": "贵州茅台"},
        {"代码": "600519", "名称": "贵州茅台"},
        {"代码": "--", "名称": "无效"},
    ]
    assert normalize_ths_members(rows) == ("000995", "002304", "600519")


def test_a_share_filter_rejects_b_shares():
    assert is_a_share_code("600519") is True
    assert is_a_share_code("300750") is True
    assert is_a_share_code("688981") is True
    # B shares listed alongside A shares in the same board payload
    assert is_a_share_code("200596") is False
    assert is_a_share_code("900901") is False
    assert is_a_share_code("abc") is False


def test_normalize_board_members_drops_b_shares():
    rows = [
        {"SECURITY_CODE": "600519", "SECURITY_NAME_ABBR": "贵州茅台"},
        {"SECURITY_CODE": "000858", "SECURITY_NAME_ABBR": "五粮液"},
        {"SECURITY_CODE": "200596", "SECURITY_NAME_ABBR": "古井贡B"},
        {"SECURITY_CODE": "600519", "SECURITY_NAME_ABBR": "贵州茅台"},
    ]
    members = normalize_board_members(rows)
    assert members == (("600519", "贵州茅台"), ("000858", "五粮液"))


def test_normalize_board_members_drops_malformed_codes():
    rows = [
        {"SECURITY_CODE": 5, "SECURITY_NAME_ABBR": "短码"},
        {"SECURITY_CODE": "60051", "SECURITY_NAME_ABBR": "五位"},
        {"SECURITY_CODE": "600519", "SECURITY_NAME_ABBR": "贵州茅台"},
    ]
    # A short code must NOT be zero-padded into a plausible-but-wrong A share.
    assert normalize_board_members(rows) == (("600519", "贵州茅台"),)


def test_full_board_is_reported_as_complete():
    members = tuple(f"{600000 + index:06d}" for index in range(42))
    board = build_board(
        industry_code="475", industry_name="银行Ⅱ", members=members
    )
    assert board.candidate_pool_complete is True


def test_assignment_excludes_target_and_reports_complete_pool():
    members = ("600519", "000858", "000568")
    board = build_board(
        industry_code="1277", industry_name="白酒Ⅱ", members=members
    )
    assignment = build_assignment(code="600519", name="贵州茅台", board=board)
    assert assignment.industry == "白酒Ⅱ"
    assert assignment.peer_pool == ("000858", "000568")
    assert assignment.candidate_pool_complete is True
    assert assignment.source == EM_SOURCE_NOTE


def test_notice_states_complete_industry_scope():
    assignment = IndustryAssignment(
        code="600519",
        name="贵州茅台",
        industry="白酒Ⅱ",
        industry_code="1277",
        industry_level1="食品饮料",
        peer_pool=("000858", "000568"),
    )
    notice = peer_pool_notice(assignment)
    assert "食品饮料 / 白酒Ⅱ" in notice
    assert "完整成分股名单" in notice
    assert "已剔除 B 股" in notice


def test_notice_explains_missing_member_list():
    assignment = build_assignment(
        code="600519",
        name="贵州茅台",
        board=build_board(
            industry_code="1277", industry_name="白酒Ⅱ", members=("600519",)
        ),
    )
    notice = peer_pool_notice(assignment)
    assert "未生成行业对比" in notice
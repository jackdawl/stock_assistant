from __future__ import annotations

import pytest

from stock_assistant.codes import (
    EXCHANGE_SH,
    EXCHANGE_SZ,
    InvalidStockCodeError,
    is_supported_code,
    normalize_code,
)


@pytest.mark.parametrize(
    ("raw", "exchange", "market", "prefixed"),
    [
        ("600519", EXCHANGE_SH, "sh", "sh600519"),
        ("601318", EXCHANGE_SH, "sh", "sh601318"),
        ("603259", EXCHANGE_SH, "sh", "sh603259"),
        ("605499", EXCHANGE_SH, "sh", "sh605499"),
        ("688981", EXCHANGE_SH, "sh", "sh688981"),
        ("000001", EXCHANGE_SZ, "sz", "sz000001"),
        ("001979", EXCHANGE_SZ, "sz", "sz001979"),
        ("002594", EXCHANGE_SZ, "sz", "sz002594"),
        ("003816", EXCHANGE_SZ, "sz", "sz003816"),
        ("300750", EXCHANGE_SZ, "sz", "sz300750"),
        ("301269", EXCHANGE_SZ, "sz", "sz301269"),
        (" 600519 ", EXCHANGE_SH, "sh", "sh600519"),
    ],
)
def test_supported_codes(raw, exchange, market, prefixed):
    result = normalize_code(raw)
    assert result.code == raw.strip()
    assert result.exchange == exchange
    assert result.market == market
    assert result.prefixed_symbol == prefixed
    assert is_supported_code(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        None,
        "60051",
        "6005190",
        "600519.SH",
        "sh600519",
        "６００５１９",
        "abcdef",
        "60051a",
        "920001",
        "830799",
        "430047",
        "870357",
        "689009",  # CDR，不属于第一版支持的 A 股范围
        "900901",
        "200002",
        "510300",
        "159915",
    ],
)
def test_invalid_codes_are_rejected(raw):
    with pytest.raises(InvalidStockCodeError):
        normalize_code(raw)
    assert not is_supported_code(raw)


def test_suffix_error_mentions_format():
    with pytest.raises(InvalidStockCodeError, match="6 位数字"):
        normalize_code("600519.SH")


def test_bse_error_mentions_market_scope():
    with pytest.raises(InvalidStockCodeError, match="北交所"):
        normalize_code("920001")

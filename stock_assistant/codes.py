"""Validation and exchange helpers for supported A-share codes."""

from __future__ import annotations

import re
from dataclasses import dataclass

_CODE_PATTERN = re.compile(r"^[0-9]{6}$")

# 沪市、深市 A 股代码前缀。第一版明确不包含北交所。
_SH_A_PREFIXES = ("600", "601", "603", "605", "688")
_SZ_A_PREFIXES = ("000", "001", "002", "003", "300", "301")

EXCHANGE_SH = "上交所"
EXCHANGE_SZ = "深交所"


class InvalidStockCodeError(ValueError):
    """Raised when the input is not a supported six-digit A-share code."""


@dataclass(frozen=True, slots=True)
class StockCode:
    code: str
    exchange: str
    market: str  # "sh" or "sz"
    prefixed_symbol: str


def normalize_code(raw: object) -> StockCode:
    """Validate a user-supplied code and return exchange metadata.

    Only six ASCII digits are accepted. Whitespace around the input is ignored.
    Shanghai/Shenzhen A-share prefixes are accepted; Beijing Stock Exchange and
    other securities are rejected.
    """

    if raw is None:
        raise InvalidStockCodeError("请输入 6 位股票代码，例如 600519。")

    text = str(raw).strip()
    if not text:
        raise InvalidStockCodeError("请输入 6 位股票代码，例如 600519。")
    if not _CODE_PATTERN.fullmatch(text):
        raise InvalidStockCodeError("股票代码必须是 6 位数字，例如 600519。")

    if text.startswith(_SH_A_PREFIXES):
        exchange, market = EXCHANGE_SH, "sh"
    elif text.startswith(_SZ_A_PREFIXES):
        exchange, market = EXCHANGE_SZ, "sz"
    else:
        raise InvalidStockCodeError(
            "第一版只支持沪市、深市 A 股，不支持北交所或其他证券代码。"
        )

    return StockCode(
        code=text,
        exchange=exchange,
        market=market,
        prefixed_symbol=f"{market}{text}",
    )


def is_supported_code(raw: object) -> bool:
    try:
        normalize_code(raw)
    except InvalidStockCodeError:
        return False
    return True

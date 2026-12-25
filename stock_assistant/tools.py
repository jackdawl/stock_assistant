"""Trading helper calculators, ported from the standalone ``position_cal`` tool.

Two tools, each a pure calculation with no network or persistence:

* **仓位计算** (``compute``): from the maximum loss you can accept, work back
  to the position size to open;
* **移动止盈** (``compute_targets`` / ``compute_retrace``): from the stop-loss
  risk, derive the breakeven price (1R), the trailing price (5R), and the price
  at a 36% retrace of the open -> harvest range.

The formulas, defaults and Chinese messages are kept exactly as in
``position_cal/position_calc.py``; only the HTTP/HTML shell around them is
dropped, because the Streamlit UI renders the forms directly.
"""

from __future__ import annotations

import math
from typing import Any

#: 短线止盈价 = 3 倍风险（3R）
SHORT_TRAIL_R = 3
#: 追踪价 = 5 倍风险（5R）对应的价位
TRAIL_R = 5
#: 收割价区间回撤比例
RETRACE_RATIO = 0.36


def _required_num(data: dict[str, Any], key: str, label: str) -> float:
    """从 payload 中取必填数字，缺失或非数字时抛出中文错误。"""

    value = data.get(key, None)
    if value is None or (isinstance(value, str) and value.strip() == ""):
        raise ValueError("请填写「%s」" % label)
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError("「%s」必须是数字" % label)


def _direction_of(data: dict[str, Any]) -> str:
    direction = str(data.get("direction", "") or "").strip().lower()
    if direction not in ("long", "short"):
        raise ValueError("请选择「多」或「空」方向")
    return direction


def compute(data: dict[str, Any]) -> dict[str, Any]:
    """根据参数计算仓位，返回字典。"""

    open_price = _required_num(data, "open_price", "开仓价")
    stop_price = _required_num(data, "stop_price", "止损价")
    unit_step = _required_num(data, "unit_step", "单位变动")
    unit_amount = _required_num(data, "unit_amount", "单位金额")
    risk_amount = _required_num(data, "risk_amount", "单笔亏损额")
    floor_result = bool(data.get("floor_result", True))

    if unit_step <= 0:
        raise ValueError("「单位变动」必须大于 0")
    if unit_amount <= 0:
        raise ValueError("「单位金额」必须大于 0")
    if risk_amount <= 0:
        raise ValueError("「单笔亏损额」必须大于 0")
    if open_price == stop_price:
        raise ValueError("开仓价与止损价不能相同（止损距离为 0）")

    # 1) 止损距离折算成多少个变动单位
    stop_points = abs(open_price - stop_price) / unit_step
    # 2) 每手（每张）风险金额
    risk_per_unit = stop_points * unit_amount
    # 3) 精确仓位
    raw_position = risk_amount / risk_per_unit

    if floor_result:
        position = math.floor(raw_position + 1e-9)
    else:
        position = round(raw_position, 4)

    warning = ""
    if raw_position < 1:
        warning = "当前参数下可开仓位不足 1 手，建议放弃该笔交易或调整参数。"

    return {
        "ok": True,
        "stop_points": round(stop_points, 4),
        "risk_per_unit": round(risk_per_unit, 4),
        "raw_position": round(raw_position, 4),
        "position": position,
        "unit": "手",
        "warning": warning,
    }


def compute_targets(data: dict[str, Any]) -> dict[str, Any]:
    """风控价位：由止损风险反推平保价（1R）、短线止盈价（3R）与追踪价（5R）。

    设 r = 开仓价 - 止损价（做多为正、做空为负），则：
      平保价 = 开仓价 + 1*r
      短线止盈价 = 开仓价 + 3*r
      追踪价 = 开仓价 + 5*r
    三式对多空通用，方向仅用于校验止损价所在侧是否正确。
    """

    direction = _direction_of(data)
    open_price = _required_num(data, "open_price", "开仓价")
    stop_price = _required_num(data, "stop_price", "止损价")
    position = _required_num(data, "position", "仓位")
    unit_step = _required_num(data, "unit_step", "单位变动")
    unit_amount = _required_num(data, "unit_amount", "单位金额")

    if unit_step <= 0:
        raise ValueError("「单位变动」必须大于 0")
    if unit_amount <= 0:
        raise ValueError("「单位金额」必须大于 0")
    if position <= 0:
        raise ValueError("「仓位」必须大于 0")
    if open_price == stop_price:
        raise ValueError("开仓价与止损价不能相同（止损距离为 0）")
    if direction == "long" and stop_price > open_price:
        raise ValueError("做多时止损价应低于开仓价")
    if direction == "short" and stop_price < open_price:
        raise ValueError("做空时止损价应高于开仓价")

    r_distance = open_price - stop_price          # 有符号：多为正，空为负
    stop_points = abs(r_distance) / unit_step
    risk_per_unit = stop_points * unit_amount     # 每手（每张）风险金额
    risk_amount = risk_per_unit * position        # 触损时的总亏损

    breakeven_price = open_price + r_distance
    short_term_price = open_price + SHORT_TRAIL_R * r_distance
    trail_price = open_price + TRAIL_R * r_distance

    return {
        "ok": True,
        "direction": direction,
        "stop_points": round(stop_points, 4),
        "risk_per_unit": round(risk_per_unit, 4),
        "risk_amount": round(risk_amount, 4),
        "breakeven_price": round(breakeven_price, 6),
        "breakeven_profit": round(risk_amount, 4),
        "short_term_price": round(short_term_price, 6),
        "short_term_profit": round(risk_amount * SHORT_TRAIL_R, 4),
        "trail_price": round(trail_price, 6),
        "trail_profit": round(risk_amount * TRAIL_R, 4),
        "unit": "手",
    }


def compute_retrace(data: dict[str, Any]) -> dict[str, Any]:
    """开仓价 → 收割价 的区间内，回撤 36% 对应的价位。

    回撤从收割价向开仓价方向计算：
      回撤价 = 开仓价 + (收割价 - 开仓价) * (1 - 回撤比例)
    """

    direction = _direction_of(data)
    open_price = _required_num(data, "open_price", "开仓价")
    harvest_price = _required_num(data, "harvest_price", "收割价")

    if harvest_price == open_price:
        raise ValueError("收割价不能等于开仓价（区间为 0）")
    if direction == "long" and harvest_price < open_price:
        raise ValueError("做多时收割价应高于开仓价")
    if direction == "short" and harvest_price > open_price:
        raise ValueError("做空时收割价应低于开仓价")

    move = harvest_price - open_price
    retrace_price = open_price + move * (1 - RETRACE_RATIO)

    return {
        "ok": True,
        "direction": direction,
        "open_price": round(open_price, 6),
        "harvest_price": round(harvest_price, 6),
        "retrace_ratio": RETRACE_RATIO,
        "retrace_price": round(retrace_price, 6),
        "retrace_move": round(abs(move) * RETRACE_RATIO, 6),
    }

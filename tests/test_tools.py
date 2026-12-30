from __future__ import annotations

import pytest

from stock_assistant import tools


def test_compute_position_basic():
    result = tools.compute(
        {
            "open_price": 100,
            "stop_price": 95,
            "unit_step": 1,
            "unit_amount": 10,
            "risk_amount": 1000,
            "floor_result": True,
        }
    )
    assert result["stop_points"] == 5.0
    assert result["risk_per_unit"] == 50.0
    assert result["raw_position"] == 20.0
    assert result["position"] == 20
    assert result["warning"] == ""


def test_compute_position_floors_fractional_result():
    result = tools.compute(
        {
            "open_price": 100,
            "stop_price": 95,
            "unit_step": 1,
            "unit_amount": 10,
            "risk_amount": 130,
            "floor_result": True,
        }
    )
    assert result["raw_position"] == 2.6
    assert result["position"] == 2


def test_compute_position_without_floor_keeps_fraction():
    result = tools.compute(
        {
            "open_price": 100,
            "stop_price": 95,
            "unit_step": 1,
            "unit_amount": 10,
            "risk_amount": 130,
            "floor_result": False,
        }
    )
    assert result["position"] == 2.6


def test_compute_position_warns_when_less_than_one_lot():
    result = tools.compute(
        {
            "open_price": 100,
            "stop_price": 95,
            "unit_step": 1,
            "unit_amount": 10,
            "risk_amount": 10,
            "floor_result": True,
        }
    )
    assert result["raw_position"] == 0.2
    assert result["position"] == 0
    assert "不足 1 手" in result["warning"]


def test_compute_rejects_equal_prices():
    with pytest.raises(ValueError, match="不能相同"):
        tools.compute(
            {
                "open_price": 100,
                "stop_price": 100,
                "unit_step": 1,
                "unit_amount": 10,
                "risk_amount": 1000,
            }
        )


def test_compute_rejects_nonpositive_inputs():
    base = {
        "open_price": 100,
        "stop_price": 95,
        "unit_step": 1,
        "unit_amount": 10,
        "risk_amount": 1000,
    }
    for key in ("unit_step", "unit_amount", "risk_amount"):
        bad = dict(base)
        bad[key] = 0
        with pytest.raises(ValueError, match="必须大于 0"):
            tools.compute(bad)


def test_compute_targets_long():
    result = tools.compute_targets(
        {
            "direction": "long",
            "open_price": 100,
            "stop_price": 95,
            "position": 3,
            "unit_step": 1,
            "unit_amount": 10,
        }
    )
    assert result["stop_points"] == 5.0
    assert result["risk_per_unit"] == 50.0
    assert result["risk_amount"] == 150.0
    assert result["breakeven_price"] == 105.0
    assert result["breakeven_profit"] == 150.0
    assert result["short_term_price"] == 115.0
    assert result["short_term_profit"] == 450.0
    assert result["trail_price"] == 125.0
    assert result["trail_profit"] == 750.0


def test_compute_targets_short():
    result = tools.compute_targets(
        {
            "direction": "short",
            "open_price": 100,
            "stop_price": 105,
            "position": 3,
            "unit_step": 1,
            "unit_amount": 10,
        }
    )
    assert result["breakeven_price"] == 95.0
    assert result["trail_price"] == 75.0


def test_compute_targets_rejects_wrong_stop_side():
    with pytest.raises(ValueError, match="做多时止损价应低于开仓价"):
        tools.compute_targets(
            {
                "direction": "long",
                "open_price": 100,
                "stop_price": 105,
                "position": 1,
                "unit_step": 1,
                "unit_amount": 10,
            }
        )
    with pytest.raises(ValueError, match="做空时止损价应高于开仓价"):
        tools.compute_targets(
            {
                "direction": "short",
                "open_price": 100,
                "stop_price": 95,
                "position": 1,
                "unit_step": 1,
                "unit_amount": 10,
            }
        )


def test_compute_retrace_long():
    result = tools.compute_retrace(
        {"direction": "long", "open_price": 100, "harvest_price": 120}
    )
    assert result["retrace_ratio"] == 0.36
    assert result["retrace_price"] == 112.8
    assert result["retrace_move"] == 7.2


def test_compute_retrace_short():
    result = tools.compute_retrace(
        {"direction": "short", "open_price": 100, "harvest_price": 80}
    )
    # move = -20 → 100 + (-20) * 0.64 = 87.2
    assert result["retrace_price"] == 87.2
    assert result["retrace_move"] == 7.2


def test_compute_retrace_rejects_equal_or_wrong_side():
    with pytest.raises(ValueError, match="不能等于开仓价"):
        tools.compute_retrace(
            {"direction": "long", "open_price": 100, "harvest_price": 100}
        )
    with pytest.raises(ValueError, match="做多时收割价应高于开仓价"):
        tools.compute_retrace(
            {"direction": "long", "open_price": 100, "harvest_price": 90}
        )

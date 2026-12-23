"""Tests for the LLM review and its numeric guardrail.

No network is used: ``http_post`` is always injected.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from stock_assistant.indicators import compute_indicators
from stock_assistant.models import (
    BusinessModelProfile,
    ComparisonColumn,
    IndustryComparison,
    PeerRow,
    StockProfile,
    StockReport,
)
from stock_assistant.review import (
    LLMConfig,
    SYSTEM_PROMPT,
    _collect_allowed_numbers,
    build_messages,
    build_payload,
    generate_review,
    load_env_file,
    resolve_config,
    verify_numbers,
)

import pandas as pd


def make_report() -> StockReport:
    years = list(range(2016, 2026))
    frame = pd.DataFrame(
        {
            "revenue": [1.7e11] * len(years),
            "operating_cost": [1.5e10] * len(years),
            "selling_expense": [4e9] * len(years),
            "admin_expense": [1e10] * len(years),
            "rd_expense": [2e8] * len(years),
            "net_profit_parent": [8e10] * len(years),
            "cash_and_equivalents": [1.2e11] * len(years),
            "inventory": [6e10] * len(years),
            "accounts_receivable": [3e6] * len(years),
            "fixed_assets": [2.2e10] * len(years),
            "short_term_borrowings": [float("nan")] * len(years),
            "long_term_borrowings": [float("nan")] * len(years),
            "capex": [6e9] * len(years),
            "basic_eps": [65.0] * len(years),
            "circulating_a_shares": [1.25e9] * len(years),
        },
        index=pd.Index(years, name="year"),
    )
    return StockReport(
        profile=StockProfile("600519", "贵州茅台", "上交所"),
        indicators=compute_indicators(frame).indicators,
        repurchases=(),
        fetched_at=datetime.now(ZoneInfo("Asia/Shanghai")),
        earliest_year=2016,
        latest_year=2025,
        listing_year=2001,
        industry="白酒",
        business_model=BusinessModelProfile(
            main_business="茅台酒及系列酒的生产与销售。",
            segments=(
                {"category": "按产品分类", "item": "茅台酒", "ratio_percent": 86.77},
            ),
        ),
    )


def make_comparison() -> IndustryComparison:
    return IndustryComparison(
        industry="白酒",
        peer_pool_size=5,
        candidate_pool_complete=True,
        peers=(
            PeerRow(
                code="600519",
                name="贵州茅台",
                is_target=True,
                revenue=1700.0,
                values={"gross_margin": 91.18},
                statuses={"gross_margin": ""},
            ),
            PeerRow(
                code="000858",
                name="五粮液",
                is_target=False,
                revenue=900.0,
                values={"gross_margin": 78.40},
                statuses={"gross_margin": ""},
            ),
        ),
        columns=(
            ComparisonColumn(
                key="gross_margin",
                label="毛利率",
                kind="percent",
                median=78.40,
                target_value=91.18,
                valid_count=2,
            ),
        ),
        note="同行按最新年度营业收入选取。",
    )


def config() -> LLMConfig:
    return LLMConfig(
        provider="deepseek",
        model="deepseek-flash",
        api_key="test-key",
        base_url="https://api.deepseek.com/v1",
    )


class FakeResponse:
    def __init__(self, content: str, status_code: int = 200) -> None:
        self.status_code = status_code
        self.text = content
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


# ----------------------------------------------------------------------
# Configuration / secrets
# ----------------------------------------------------------------------
def test_env_file_parsing(tmp_path: Path):
    env = tmp_path / ".env"
    env.write_text(
        "# comment\n"
        "DEEPSEEK_API_KEY=sk-abc\n"
        "DEEPSEEK_MODEL='deepseek-flash'\n"
        "\n"
        "LLM_PROVIDER=deepseek\n",
        encoding="utf-8",
    )
    values = load_env_file(env)
    assert values["DEEPSEEK_API_KEY"] == "sk-abc"
    assert values["DEEPSEEK_MODEL"] == "deepseek-flash"
    assert values["LLM_PROVIDER"] == "deepseek"


def test_resolve_config_reads_provider_specific_keys(tmp_path: Path):
    env = tmp_path / ".env"
    env.write_text(
        "DEEPSEEK_API_KEY=sk-deep\n"
        "DEEPSEEK_MODEL=deepseek-flash\n"
        "QWEN_API_KEY=sk-qwen\n"
        "QWEN_MODEL=qwen3.8-flash\n"
        "LLM_PROVIDER=deepseek\n",
        encoding="utf-8",
    )
    deepseek = resolve_config(env_path=env)
    assert deepseek.provider == "deepseek"
    assert deepseek.api_key == "sk-deep"
    assert deepseek.base_url.startswith("https://api.deepseek.com")

    qwen = resolve_config("qwen", env_path=env)
    assert qwen.provider == "qwen"
    assert qwen.api_key == "sk-qwen"
    assert "dashscope" in qwen.base_url


def test_missing_key_reports_actionable_error(tmp_path: Path):
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=deepseek\n", encoding="utf-8")
    cfg = resolve_config(env_path=env)
    result = generate_review(make_report(), None, config=cfg)
    assert result.error is not None
    assert "DEEPSEEK_API_KEY" in result.error
    assert result.text == ""


# ----------------------------------------------------------------------
# Payload / prompt
# ----------------------------------------------------------------------
def test_payload_contains_only_report_facts():
    payload = build_payload(make_report(), make_comparison())
    assert payload["company"] == "贵州茅台"
    assert payload["industry"] == "白酒"
    assert payload["comparison_rows"]
    assert "毛利率" in payload["indicators"]


def test_system_prompt_forbids_advice_and_markdown():
    assert "禁止给出任何买入/卖出/持有建议" in SYSTEM_PROMPT
    assert "禁止给出任何买卖建议" in SYSTEM_PROMPT.replace(
        "禁止给出任何买入/卖出/持有建议", "禁止给出任何买卖建议"
    )
    assert "纯文本段落" in SYSTEM_PROMPT
    assert "投资评估总结" in SYSTEM_PROMPT


def test_user_template_requires_investment_summary():
    """v2.1: the commentary must end with an 投资评估总结 paragraph."""

    from stock_assistant.review import _USER_TEMPLATE

    assert "投资评估总结" in _USER_TEMPLATE
    assert "主要优势" in _USER_TEMPLATE
    assert "主要风险" in _USER_TEMPLATE


def test_payload_includes_latest_period_rows():
    from datetime import date

    from stock_assistant.models import LatestPeriod

    report = make_report()
    report = type(report)(
        **{
            **{f: getattr(report, f) for f in report.__slots__},
            "latest_period": LatestPeriod(
                report_date=date(2026, 9, 30),
                period_label="三季报",
                year=2026,
                values={"gross_margin": 91.0},
                statuses={"gross_margin": ""},
            ),
        }
    )
    payload = build_payload(report, None)
    assert payload["latest_period_rows"]
    assert payload["latest_period_rows"][0]["报告期"].startswith("2026-09-30")


def test_messages_are_system_plus_user():
    messages = build_messages(build_payload(make_report(), make_comparison()))
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "贵州茅台" in messages[1]["content"]


# ----------------------------------------------------------------------
# Numeric guardrail
# ----------------------------------------------------------------------
def test_number_matching_accepts_rounding_and_percent_scaling():
    allowed = _collect_allowed_numbers({"value": 0.9118})
    assert verify_numbers("毛利率为 91.18%", allowed) == ()
    assert verify_numbers("毛利率为 91.2%", allowed) == ()


def test_fabricated_number_is_flagged():
    allowed = _collect_allowed_numbers({"value": 0.9118})
    assert verify_numbers("毛利率为 77.77%", allowed) == ("77.77",)


def test_years_and_stock_codes_are_not_treated_as_measurements():
    allowed = _collect_allowed_numbers({"value": 1.0})
    assert verify_numbers("2025 年度，股票代码 600519，行业代码 881273", allowed) == ()


def test_leading_zero_stock_code_is_not_a_measurement():
    """002304 must not be parsed as the number 23 and reported as fabricated."""

    allowed = _collect_allowed_numbers({"value": 1.0})
    assert verify_numbers("洋河股份（002304）营业收入 192.11 亿元", allowed) == ("192.11",)
    assert verify_numbers("对比公司 002304", allowed) == ()


def test_small_decimal_still_flagged_when_not_supplied():
    allowed = _collect_allowed_numbers({"value": 1.0})
    assert verify_numbers("数值为 12.5", allowed) == ("12.5",)


def test_magnitude_of_negative_value_is_traceable():
    """v2.1: '下降 1.88 个百分点' quotes |−1.88| from the quarterly YoY table."""

    allowed = _collect_allowed_numbers({"yoy": "-1.88%", "capex_yoy": "-36.33%"})
    assert verify_numbers("毛利率同比下降1.88个百分点", allowed) == ()
    assert verify_numbers("资本开支比例同比 -36.33%", allowed) == ()
    # A number that appears nowhere must still be caught.
    assert verify_numbers("增长55.55%", allowed) == ("55.55",)


def test_prompt_requires_using_latest_period_when_present():
    from stock_assistant.review import build_messages

    payload = {
        "company": "贵州茅台",
        "code": "600519",
        "industry": "白酒Ⅱ",
        "comparison_note": "口径",
        "comparison_rows": [],
        "indicators": {},
        "latest_period_rows": [
            {"报告期": "2026-09-30 三季报", "指标": "毛利率", "本期": "89.58%"}
        ],
        "business": "",
        "year_range": "2016–2025",
    }
    user = build_messages(payload)[1]["content"]

    assert "最新季报" in user
    assert "89.58%" in user
    assert "结合最新季报" in user


def test_latest_period_values_enter_allowed_numbers():
    """Numbers in the 最新季报 block must be verifiable, not flagged."""

    allowed = _collect_allowed_numbers(
        {"latest_period_rows": [{"指标": "毛利率", "本期": "89.58%", "同比": "-1.88%"}]}
    )
    assert verify_numbers("三季报毛利率89.58%", allowed) == ()
    assert verify_numbers("同比下降1.88个百分点", allowed) == ()


def test_duplicate_bad_numbers_reported_once(tmp_path: Path):
    allowed = _collect_allowed_numbers({"value": 1.0})
    assert verify_numbers("77.77% 与 77.77%", allowed) == ("77.77",)


def test_generate_review_marks_clean_text_as_verified():
    def fake_post(url, headers, json):
        return FakeResponse("贵州茅台毛利率为 91.18%，行业中位数为 78.40%。")

    result = generate_review(
        make_report(), make_comparison(), config=config(), http_post=fake_post
    )
    assert result.error is None
    assert result.verified is True
    assert result.unverified_numbers == ()
    assert "核对一致" in result.verification_note


def test_generate_review_flags_unverifiable_numbers():
    def fake_post(url, headers, json):
        return FakeResponse("贵州茅台毛利率为 99.99%，远超同行。")

    result = generate_review(
        make_report(), make_comparison(), config=config(), http_post=fake_post
    )
    assert result.verified is False
    assert "99.99" in result.unverified_numbers
    assert "谨慎参考" in result.verification_note


def test_empty_model_answer_is_retried_then_errors():
    calls = {"count": 0}

    def fake_post(url, headers, json):
        calls["count"] += 1
        return FakeResponse("")

    result = generate_review(
        make_report(), make_comparison(), config=config(), http_post=fake_post
    )
    assert calls["count"] == 3
    assert result.error is not None
    assert result.text == ""


def test_empty_then_valid_answer_succeeds():
    responses = iter([FakeResponse(""), FakeResponse("毛利率为 91.18%。")])

    def fake_post(url, headers, json):
        return next(responses)

    result = generate_review(
        make_report(), make_comparison(), config=config(), http_post=fake_post
    )
    assert result.error is None
    assert result.text == "毛利率为 91.18%。"


def test_auth_failure_gets_friendly_message():
    def fake_post(url, headers, json):
        return FakeResponse('{"error":"invalid_api_key"}', status_code=401)

    result = generate_review(
        make_report(), make_comparison(), config=config(), http_post=fake_post
    )
    assert result.error is not None
    assert "鉴权失败" in result.error


def test_request_uses_generous_token_budget():
    """deepseek-flash spends reasoning tokens from the same budget."""

    captured = {}

    def fake_post(url, headers, json):
        captured.update(json)
        return FakeResponse("毛利率为 91.18%。")

    generate_review(
        make_report(), make_comparison(), config=config(), http_post=fake_post
    )
    assert captured["max_tokens"] >= 4096
    assert captured["model"] == "deepseek-flash"
    assert captured["stream"] is False
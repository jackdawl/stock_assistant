"""LLM commentary with a numeric guardrail.

Design constraints confirmed by the user
----------------------------------------
* Default provider is DeepSeek (``deepseek-flash``); Qwen (DashScope, OpenAI
  compatible endpoint) is a switchable fallback. Keys live in ``.env`` only.
* The output is **plain prose paragraphs** — no markdown, no bullets.
* The model may only reason about numbers that were supplied to it. After
  generation every number it quoted is traced back to the payload; anything that
  cannot be traced is surfaced as ``unverified_numbers`` instead of being hidden.
* Commentary must stay descriptive: no buy/sell advice, no target price. The page
  adds "不构成投资建议".
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .models import (
    BusinessModelProfile,
    IndustryComparison,
    ReviewResult,
    StockReport,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_PROVIDER = "deepseek"
REQUEST_TIMEOUT_SECONDS = 90

SYSTEM_PROMPT = (
    "你是一名严谨的 A 股财务分析师助手。你只能使用用户提供的结构化数据作答，"
    "禁止引入任何外部数据、行业常识性数字或推测。禁止给出任何买入/卖出/持有建议、"
    "目标价或评级。"
    "输出必须是纯文本段落（不要使用 Markdown、标题、列表符号或表格），"
    "正文 2 到 4 个自然段，最后再加一段以“投资评估总结：”开头的综合评估。"
)

_USER_TEMPLATE = """以下是一家 A 股上市公司的结构化数据，请据此撰写评述。

【公司】{name}（{code}），所属行业：{industry}

【行业对比口径】
{comparison_note}

【行业对比数据】
{comparison_table}

【年度指标（最近年度）】
{indicator_table}

【最新季报（若当年年报未出）】
{latest_period_table}

【商业模式客观描述】
{business_text}

写作要求：
1. 只使用上面给出的数字，不要编造任何数值。
2. 正文依次说明：行业地位与规模、盈利能力与费用结构、资产与负债特征、现金流与资本开支；如数据中提供了最新季报，须结合最新季报的指标与同比变化进行说明。
3. 指出数据中值得注意的异常或反差（例如某项明显高于或低于行业中位数）。
4. 最后**必须**单独写一段，以“投资评估总结：”开头（后面紧跟内容，不要换行）：
   - 综合以上数据，用 2 到 4 句话概括公司的财务特征；
   - 明确指出至少 2 项主要优势与 1 到 2 项主要风险或短板，并引用具体数字或对比结论作为依据；
   - 用“从数据看”“数据显示”等客观措辞，不要给出买入/卖出/持有建议、目标价或评级。
5. 纯文字段落，不要使用列表、Markdown 标题或加粗。
6. 严禁出现"买入""卖出""增持""目标价""评级"等带有交易指令含义的表述。"""


@dataclass(frozen=True, slots=True)
class LLMConfig:
    provider: str
    model: str
    api_key: str
    base_url: str

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.model and self.base_url)


def load_env_file(path: Path | None = None) -> dict[str, str]:
    """Read ``KEY=VALUE`` pairs from .env without mutating ``os.environ``."""

    env_path = path or ENV_PATH
    values: dict[str, str] = {}
    try:
        text = env_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return values
    except OSError:
        logger.warning("Unable to read %s", env_path)
        return values
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def resolve_config(
    provider: str | None = None, *, env_path: Path | None = None
) -> LLMConfig:
    """Resolve the active provider, preferring the environment over .env."""

    file_values = load_env_file(env_path)

    def lookup(key: str, default: str = "") -> str:
        return os.environ.get(key) or file_values.get(key) or default

    active = (provider or lookup("LLM_PROVIDER", DEFAULT_PROVIDER)).strip().lower()
    if active not in {"deepseek", "qwen"}:
        active = DEFAULT_PROVIDER
    prefix = "DEEPSEEK" if active == "deepseek" else "QWEN"
    default_base = DEEPSEEK_BASE_URL if active == "deepseek" else QWEN_BASE_URL
    default_model = DEFAULT_MODEL if active == "deepseek" else "qwen3.8-flash"
    return LLMConfig(
        provider=active,
        model=lookup(f"{prefix}_MODEL", default_model),
        api_key=lookup(f"{prefix}_API_KEY"),
        base_url=lookup(f"{prefix}_BASE_URL", default_base).rstrip("/"),
    )


def build_payload(
    report: StockReport, comparison: IndustryComparison | None
) -> dict[str, Any]:
    """Assemble the only facts the model is allowed to use."""

    indicators = {
        indicator.label: _latest_text(indicator) for indicator in report.indicators
    }
    comparison_rows: list[dict[str, Any]] = []
    comparison_note = ""
    if comparison is not None:
        comparison_note = comparison.note
        for peer in comparison.peers:
            comparison_rows.append(
                {
                    "公司": peer.name,
                    "代码": peer.code,
                    "是否本股": peer.is_target,
                    "营业收入(亿元)": _round(peer.revenue),
                    **{
                        column.label: _peer_cell(peer, column.key, column.kind)
                        for column in comparison.columns
                    },
                }
            )
        comparison_rows.append(
            {
                "公司": "行业中位数",
                "代码": "",
                "是否本股": False,
                "营业收入(亿元)": "",
                **{
                    column.label: _round(column.median)
                    for column in comparison.columns
                },
            }
        )
    return {
        "company": report.profile.name,
        "code": report.profile.code,
        "industry": report.industry or "未获取到",
        "comparison_note": comparison_note or "无行业对比数据。",
        "comparison_rows": comparison_rows,
        "indicators": indicators,
        "latest_period_rows": _latest_period_rows(report),
        "business": _business_text(report.business_model),
        "year_range": (
            f"{report.earliest_year}–{report.latest_year}"
            if report.earliest_year and report.latest_year
            else "未知"
        ),
    }


def _latest_period_rows(report: StockReport) -> list[dict[str, str]]:
    """Latest interim report rows, so the model can comment on the current year."""

    period = report.latest_period
    if period is None:
        return []
    from .latest_period import latest_period_rows

    rows = latest_period_rows(period)
    return [
        {"报告期": f"{period.report_date.isoformat()} {period.period_label}", **row}
        for row in rows
    ]


def build_messages(payload: dict[str, Any]) -> list[dict[str, str]]:
    user = _USER_TEMPLATE.format(
        name=payload["company"],
        code=payload["code"],
        industry=payload["industry"],
        comparison_note=payload["comparison_note"],
        comparison_table=json.dumps(
            payload["comparison_rows"], ensure_ascii=False, indent=2
        )
        or "[]",
        indicator_table=json.dumps(payload["indicators"], ensure_ascii=False, indent=2),
        latest_period_table=json.dumps(
            payload.get("latest_period_rows") or [], ensure_ascii=False, indent=2
        ),
        business_text=payload["business"] or "无",
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def generate_review(
    report: StockReport,
    comparison: IndustryComparison | None,
    *,
    config: LLMConfig | None = None,
    timezone: str = "Asia/Shanghai",
    http_post: Any | None = None,
) -> ReviewResult:
    """Call the LLM and verify every quoted number against the payload."""

    cfg = config or resolve_config()
    now = datetime.now(ZoneInfo(timezone))
    if not cfg.configured:
        return ReviewResult(
            text="",
            provider=cfg.provider,
            model=cfg.model,
            generated_at=now,
            error=(
                "未配置大模型 API Key。请在项目根目录的 .env 中填写 "
                f"{'DEEPSEEK' if cfg.provider == 'deepseek' else 'QWEN'}_API_KEY 后重试。"
            ),
        )

    payload = build_payload(report, comparison)
    messages = build_messages(payload)
    try:
        text = _chat(cfg, messages, http_post=http_post)
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI
        logger.exception("LLM request failed")
        return ReviewResult(
            text="",
            provider=cfg.provider,
            model=cfg.model,
            generated_at=now,
            error=_friendly_error(exc),
        )

    allowed = _collect_allowed_numbers(payload)
    unverified = verify_numbers(text, allowed)
    return ReviewResult(
        text=text.strip(),
        provider=cfg.provider,
        model=cfg.model,
        generated_at=now,
        unverified_numbers=unverified,
        verified=not unverified,
        verification_note=(
            "点评中引用的数字均已与报告中数据核对一致。"
            if not unverified
            else "点评中以下数字未能在报告数据中找到对应值，请谨慎参考："
            + "、".join(unverified)
        ),
    )


def _chat(
    cfg: LLMConfig,
    messages: list[dict[str, str]],
    *,
    http_post: Any | None = None,
) -> str:
    body = {
        "model": cfg.model,
        "messages": messages,
        "temperature": 0.3,
        # deepseek-flash is a reasoning model: reasoning_tokens are billed against
        # the same budget, so a small cap can leave the visible answer empty.
        "max_tokens": 4096,
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
    }
    url = f"{cfg.base_url}/chat/completions"

    last_error: Exception | None = None
    for attempt in range(3):
        text = _post_once(url, headers, body, http_post)
        if text.strip():
            return text
        last_error = RuntimeError("模型返回了空内容")
        logger.warning("Empty LLM answer on attempt %s; retrying", attempt + 1)
    raise last_error or RuntimeError("模型未返回内容")


def _post_once(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    http_post: Any | None,
) -> str:
    if http_post is not None:
        response = http_post(url, headers=headers, json=body)
    else:
        import requests

        response = requests.post(
            url, headers=headers, json=body, timeout=REQUEST_TIMEOUT_SECONDS
        )
    status = getattr(response, "status_code", 200)
    if status >= 400:
        raise RuntimeError(f"HTTP {status}: {getattr(response, 'text', '')[:300]}")
    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("模型未返回内容")
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    return content if isinstance(content, str) else ""


def _friendly_error(exc: Exception) -> str:
    text = str(exc)
    if "401" in text or "invalid_api_key" in text.lower() or "api-key" in text.lower():
        return "大模型鉴权失败：API Key 无效或已过期，请检查 .env 中的配置。"
    if "429" in text:
        return "大模型请求过于频繁或额度不足，请稍后重试。"
    if "timeout" in text.lower() or "timed out" in text.lower():
        return "大模型响应超时，请稍后重试。"
    return f"生成点评失败：{text[:200]}"


# ----------------------------------------------------------------------
# Numeric guardrail
# ----------------------------------------------------------------------
_NUMBER_PATTERN = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _collect_allowed_numbers(payload: dict[str, Any]) -> set[float]:
    """Every numeric value the model was allowed to see.

    Raw float values are kept unrounded so that a number the model echoes exactly
    (for example ``881273``) can always be traced back.
    """

    allowed: set[float] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                walk(value)
        elif isinstance(node, bool):
            return
        elif isinstance(node, (int, float)):
            allowed.add(float(node))
            allowed.add(round(float(node), 2))
            allowed.add(round(float(node), 1))
            allowed.add(round(float(node)))
        elif isinstance(node, str):
            for match in _NUMBER_PATTERN.findall(node):
                text = match.replace(",", "")
                try:
                    number = float(text)
                except ValueError:
                    continue
                allowed.add(number)
                allowed.add(round(number, 2))

    walk(payload)
    return allowed


def verify_numbers(text: str, allowed: set[float]) -> tuple[str, ...]:
    """Return quoted numbers that cannot be traced to the supplied data.

    Two rules keep this from producing noise:

    * A number matches when it equals an allowed value, when rounding explains the
      difference, or when it is that value scaled by 100 (models commonly write
      ``18.5`` for ``0.185``).
    * Bare calendar years (1900-2099) and stock/industry codes are identifiers,
      not measurements, so they are not reported as unverified.

    ``allowed`` must contain the *raw* payload numbers (pre-rounding) so that a
    value such as ``881273`` is traceable if the model echoes it.
    """

    unmatched: list[str] = []
    for match in _NUMBER_PATTERN.findall(text):
        raw = match.replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        if _is_identifier(raw, value):
            continue
        if _is_traceable(value, allowed):
            continue
        unmatched.append(match)
    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for item in unmatched:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return tuple(unique)


def _is_identifier(raw: str, value: float) -> bool:
    """True for stock codes, board codes and bare years, which are not measurements.

    A leading zero is the giveaway for a stock code (``002304``); the model may
    echo it verbatim, and stripping the zero would otherwise look like the number
    ``23`` — a plausible but fabricated-looking measurement.
    """

    if "." in raw or "," in raw:
        return False
    if raw.startswith("0") and len(raw) >= 4 and raw.isdigit():
        return True
    if 1900 <= value <= 2099 and float(value).is_integer():
        return True
    # Six-digit stock codes (600519) and Eastmoney/THS board codes (881273).
    if len(raw) == 6 and raw.isdigit():
        return True
    return False


def _is_traceable(value: float, allowed: set[float]) -> bool:
    if not allowed:
        return False
    candidates = {
        round(value, 2),
        round(abs(value), 2),
        round(value * 100, 2),
        round(value / 100, 2),
    }
    # A model often quotes a magnitude ("下降 1.88 个百分点") for a supplied
    # negative value, so both signs of each allowed number are accepted.
    signed_allowed: set[float] = set()
    for permitted in allowed:
        signed_allowed.add(permitted)
        signed_allowed.add(-permitted)
    for candidate in candidates:
        if candidate in allowed or candidate in signed_allowed:
            return True
        # Allow rounding to the number of decimals the model chose.
        for permitted in signed_allowed:
            if abs(permitted) < 1e-12 and abs(candidate) < 1e-12:
                return True
            if permitted and abs((candidate - permitted) / permitted) < 5e-4:
                return True
    return False


# ----------------------------------------------------------------------
# Payload helpers
# ----------------------------------------------------------------------
def _latest_text(indicator: Any) -> str:
    latest = indicator.latest_point
    if latest is None:
        return "暂无数据"
    if latest.status.value != "ok" or latest.value is None:
        return "不适用" if latest.status.value == "not_applicable" else "暂无数据"
    from .formatting import format_indicator_value

    return format_indicator_value(latest.value, indicator.kind)


def _peer_cell(peer: Any, key: str, kind: str) -> Any:
    status = peer.statuses.get(key, "")
    if status:
        return status
    value = peer.values.get(key)
    return "" if value is None else _round(value)


def _round(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.2f}"


def _business_text(profile: BusinessModelProfile | None) -> str:
    if profile is None or not profile.has_content:
        return ""
    parts: list[str] = []
    if profile.main_business:
        parts.append(f"主营业务：{profile.main_business}")
    if profile.product_type:
        parts.append(f"产品类型：{profile.product_type}")
    if profile.segments:
        top: list[str] = []
        for segment in profile.segments[:6]:
            item = segment.get("item") or ""
            if not item:
                continue
            ratio = segment.get("ratio_percent")
            ratio_text = f"{ratio:.2f}%" if isinstance(ratio, (int, float)) else "—"
            top.append(f"{item}（{ratio_text}）")
        if top:
            parts.append("主营构成占比：" + "；".join(top))
    return "\n".join(parts)
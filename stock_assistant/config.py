"""Load project settings from the local TOML file."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"


@dataclass(frozen=True, slots=True)
class Settings:
    config_path: Path
    history_years: int
    timezone: str
    disclaimer: str
    show_data_source: bool
    show_data_timestamp: bool
    display_decimals: int
    business_model_enabled: bool
    request_timeout_seconds: int
    retry_count: int
    provider: str
    # ---- v2 ----
    industry_enabled: bool = True
    comparison_enabled: bool = True
    peer_count: int = 5
    min_valid_companies: int = 3
    llm_provider: str = "deepseek"
    review_enabled: bool = True


def load_settings(path: str | Path | None = None) -> Settings:
    config_path = Path(
        path
        or os.environ.get("STOCK_ASSISTANT_CONFIG")
        or DEFAULT_CONFIG_PATH
    )
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()

    try:
        data = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(f"找不到配置文件：{config_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise RuntimeError(f"配置文件格式错误：{config_path}") from exc

    report = _section(data, "report")
    data_source = _section(data, "data_source")
    network = _section(data, "network")
    business_model = _section(data, "business_model")
    industry = _section(data, "industry")
    comparison = _section(data, "comparison")
    review = _section(data, "review")

    return Settings(
        config_path=config_path,
        history_years=_positive_int(report.get("history_years"), 10),
        timezone=_string(data.get("project", {}).get("timezone"), "Asia/Shanghai"),
        disclaimer=_string(
            report.get("disclaimer"), "数据仅供参考，不构成投资建议。"
        ),
        show_data_source=_bool(report.get("show_data_source"), True),
        show_data_timestamp=_bool(report.get("show_data_timestamp"), True),
        display_decimals=_non_negative_int(report.get("display_decimals"), 2),
        business_model_enabled=_bool(business_model.get("enabled"), True),
        request_timeout_seconds=_positive_int(
            network.get("request_timeout_seconds"), 15
        ),
        retry_count=_non_negative_int(network.get("retry_count"), 2),
        provider=_string(data_source.get("provider"), "akshare"),
        industry_enabled=_bool(industry.get("enabled"), True),
        comparison_enabled=_bool(comparison.get("enabled"), True),
        peer_count=_positive_int(comparison.get("peer_count"), 5),
        min_valid_companies=_positive_int(comparison.get("min_valid_companies"), 3),
        llm_provider=_string(review.get("provider"), "deepseek"),
        review_enabled=_bool(review.get("enabled"), True),
    )


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    section = data.get(name, {})
    if not isinstance(section, dict):
        raise RuntimeError(f"配置节 [{name}] 格式不正确。")
    return section


def _positive_int(value: Any, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number > 0 else default


def _non_negative_int(value: Any, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number >= 0 else default


def _bool(value: Any, default: bool) -> bool:
    return value if isinstance(value, bool) else default


def _string(value: Any, default: str) -> str:
    return value if isinstance(value, str) and value.strip() else default

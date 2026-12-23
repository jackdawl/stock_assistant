from __future__ import annotations

from pathlib import Path

from stock_assistant.config import PROJECT_ROOT, load_settings


def test_project_config_loads_expected_values():
    settings = load_settings()
    assert settings.config_path == PROJECT_ROOT / "config.toml"
    assert settings.history_years == 10
    assert settings.display_decimals == 2
    assert settings.provider == "akshare"
    assert settings.disclaimer == "数据仅供参考，不构成投资建议。"
    # ---- v2 ----
    assert settings.business_model_enabled is True
    assert settings.industry_enabled is True
    assert settings.comparison_enabled is True
    assert settings.peer_count == 5
    assert settings.min_valid_companies == 3
    assert settings.llm_provider == "deepseek"
    assert settings.review_enabled is True


def test_v2_sections_default_when_missing(tmp_path: Path):
    """Configs written for v1 must keep loading with sane v2 defaults."""

    config_path = tmp_path / "v1.toml"
    config_path.write_text(
        """
[report]
history_years = 10
""",
        encoding="utf-8",
    )
    settings = load_settings(config_path)
    assert settings.peer_count == 5
    assert settings.min_valid_companies == 3
    assert settings.llm_provider == "deepseek"
    assert settings.industry_enabled is True


def test_config_can_be_loaded_from_explicit_path(tmp_path: Path):
    config_path = tmp_path / "custom.toml"
    config_path.write_text(
        """
[project]
timezone = "Asia/Shanghai"

[report]
history_years = 7
disclaimer = "test disclaimer"
show_data_source = false
show_data_timestamp = true
display_decimals = 3

[business_model]
enabled = true

[data_source]
provider = "akshare"

[network]
request_timeout_seconds = 9
retry_count = 0
""",
        encoding="utf-8",
    )
    settings = load_settings(config_path)
    assert settings.history_years == 7
    assert settings.display_decimals == 3
    assert settings.business_model_enabled is True
    assert settings.show_data_source is False
    assert settings.request_timeout_seconds == 9
    assert settings.retry_count == 0
    assert settings.disclaimer == "test disclaimer"

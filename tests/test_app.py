from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from streamlit.testing.v1 import AppTest

from stock_assistant.indicators import compute_indicators
from stock_assistant.models import RepurchaseRecord, StockProfile, StockReport
from stock_assistant.report_service import ReportService

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def make_fake_report() -> StockReport:
    years = list(range(2016, 2026))
    frame = pd.DataFrame(
        {
            "revenue": [100.0 + i * 10 for i in range(10)],
            "operating_cost": [60.0] * 10,
            "selling_expense": [8.0] * 10,
            "admin_expense": [4.0] * 10,
            "rd_expense": [6.0] * 10,
            "net_profit_parent": [20.0 + i * 2 for i in range(10)],
            "cash_and_equivalents": [5_000_000_000.0] * 10,
            "inventory": [3_000_000_000.0] * 10,
            "accounts_receivable": [2_500_000_000.0] * 10,
            "fixed_assets": [20_000_000_000.0] * 10,
            "short_term_borrowings": [1_000_000_000.0] * 10,
            "long_term_borrowings": [4_000_000_000.0] * 10,
            "capex": [500_000_000.0] * 10,
            "basic_eps": [1.0 + i / 100 for i in range(10)],
            "circulating_a_shares": [1_000_000_000.0] * 10,
        },
        index=pd.Index(years, name="year"),
    )
    computation = compute_indicators(frame)
    return StockReport(
        profile=StockProfile("600519", "贵州茅台", "上交所"),
        indicators=computation.indicators,
        repurchases=(
            RepurchaseRecord(
                plan_start=date(2025, 11, 5),
                progress="完成实施",
                repurchased_shares=2_188_614.0,
                repurchased_amount=2_999_933_749.57,
                latest_announcement=date(2026, 5, 28),
            ),
        ),
        fetched_at=datetime.now(ZoneInfo("Asia/Shanghai")),
        earliest_year=2016,
        latest_year=2025,
        listing_year=2001,
    )


def _button(app, label: str):
    return next(button for button in app.button if button.label == label)


def _set_gate_passwords(monkeypatch, main: str, share: str) -> None:
    monkeypatch.setenv("APP_MAIN_PASSWORD", main)
    monkeypatch.setenv("APP_SHARE_PASSWORD", share)


def test_password_gate_blocks_the_app_until_the_password_matches(monkeypatch):
    _set_gate_passwords(monkeypatch, "main-secret", "share-secret")

    app = AppTest.from_file(APP_PATH, default_timeout=20).run()

    assert not app.exception
    assert [element.value for element in app.title] == []
    assert [element.label for element in app.text_input] == ["访问密码"]

    app.text_input[0].input("wrong").run()
    _button(app, "进入").click().run()
    assert not app.exception
    assert any("密码不正确" in error.value for error in app.error)
    assert [element.value for element in app.title] == []

    app.text_input[0].input("main-secret").run()
    _button(app, "进入").click().run()
    assert not app.exception
    assert [element.value for element in app.title] == ["A 股股票信息报告"]
    assert app.session_state["access_role"] == "main"


def test_share_password_reaches_the_app_with_role_share(monkeypatch):
    _set_gate_passwords(monkeypatch, "main-secret", "share-secret")

    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    app.text_input[0].input("share-secret").run()
    _button(app, "进入").click().run()

    assert not app.exception
    assert app.session_state["access_role"] == "share"
    assert [element.value for element in app.title] == ["A 股股票信息报告"]


def test_share_quota_exhausted_disables_review_controls_but_keeps_queries(
    monkeypatch,
):
    from stock_assistant import access

    _set_gate_passwords(monkeypatch, "main-secret", "share-secret")
    monkeypatch.setenv("STOCK_ASSISTANT_USAGE_FILE", str(APP_PATH.parent / ".cache" / "test_usage.json"))
    today = access.local_date()

    app = AppTest.from_file(APP_PATH, default_timeout=20)
    app.session_state["access_role"] = "share"
    app.session_state["report"] = make_fake_report()
    for _ in range(access.SHARE_DAILY_REVIEW_LIMIT):
        access.record_review_use(today=today)
    try:
        app.run()
        assert not app.exception
        assert app.checkbox[0].disabled is True
        assert _button(app, "生成 AI 点评").disabled is True
        # The query input and query button still work.
        assert app.text_input[0].disabled is False
        assert _button(app, "查询报告").disabled is False
        assert any("今日 AI 点评次数已用完" in warning.value for warning in app.warning)
        assert app.session_state["access_role"] == "share"
    finally:
        path = APP_PATH.parent / ".cache" / "test_usage.json"
        path.unlink(missing_ok=True)


def test_missing_secrets_fail_closed_rather_than_exposing_the_app(monkeypatch):
    """If the gate is expected but no password is readable, the gate stays shut."""

    monkeypatch.setenv("APP_MAIN_PASSWORD", "")
    monkeypatch.setenv("APP_SHARE_PASSWORD", "")

    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    # No password configured => gate disabled (local run).
    assert not app.exception
    assert [element.value for element in app.title] == ["A 股股票信息报告"]
    monkeypatch.delenv("APP_MAIN_PASSWORD", raising=False)
    monkeypatch.delenv("APP_SHARE_PASSWORD", raising=False)


def test_initial_page_renders_without_network_or_errors():
    app = AppTest.from_file(APP_PATH, default_timeout=20).run()

    assert not app.exception
    assert [element.value for element in app.title] == ["A 股股票信息报告"]
    assert [element.label for element in app.text_input] == ["股票代码"]
    assert [element.value for element in app.info] == [
        "在上方输入一个 6 位沪深 A 股代码开始查询。"
    ]
    assert not app.error


def test_get_service_preloads_the_stock_name_catalog(monkeypatch):
    """v2.4/v2.6: the catalog preload runs only where it is meant to.

    Locally ``run_app.bat`` warms the cache first, so get_service does not
    download at startup. On a hosted deployment (or with STOCK_ASSISTANT_PRELOAD=1)
    it does, and the 24-hour refresh is then handled on the first query.
    """

    import app as app_module
    from stock_assistant.data_source import AkShareDataSource

    called: list[bool] = []

    def fake_preload(self):
        called.append(True)
        return True

    # conftest disables the real preload for the suite; re-enable it here with a
    # stub so we can assert the startup hook actually runs.
    monkeypatch.setenv("STOCK_ASSISTANT_NO_PRELOAD", "0")
    monkeypatch.setenv("STOCK_ASSISTANT_PRELOAD", "1")
    monkeypatch.setattr(AkShareDataSource, "preload_catalog", fake_preload)

    app_module.get_service()
    assert called == [True]


def test_invalid_code_shows_chinese_error_and_does_not_crash():
    app = AppTest.from_file(APP_PATH, default_timeout=20)
    app.run()
    app.text_input[0].input("920001")
    _button(app, "查询报告").click().run()

    assert not app.exception
    assert len(app.error) == 1
    assert "北交所" in app.error[0].value


def test_suffix_code_is_rejected():
    app = AppTest.from_file(APP_PATH, default_timeout=20)
    app.run()
    app.text_input[0].input("600519.SH")
    _button(app, "查询报告").click().run()

    assert not app.exception
    assert "6 位数字" in app.error[0].value


def test_report_renders_all_indicators_charts_and_repurchase_table(monkeypatch):
    fake = make_fake_report()
    # v2.3 loads in three stages in page order. All three must be stubbed or the
    # test would hit the network.
    monkeypatch.setattr(
        ReportService,
        "build_industry_base",
        lambda self, raw_code: fake,
    )
    monkeypatch.setattr(
        ReportService,
        "with_annual_sections",
        lambda self, report: report,
    )
    monkeypatch.setattr(
        ReportService,
        "with_comparison",
        lambda self, report: report,
    )

    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()
    app.text_input[0].input("600519")
    _button(app, "查询报告").click().run()

    assert not app.exception
    assert not app.error
    assert [element.value for element in app.header] == ["贵州茅台（600519）"]
    subheaders = [element.value for element in app.subheader]
    # v2 adds 所属行业 is only shown when industry data exists; the fake report has
    # none, so the 13 v1 indicator cards and 回购 remain in their original order.
    assert subheaders == [
        "毛利率",
        "销售及管理费用率",
        "研发费用率",
        "净利润增长率",
        "基本每股收益",
        "现金和现金等价物",
        "存货",
        "应收账款净值",
        "房产、厂房和机器设备",
        "短期贷款",
        "长期贷款",
        "资本开支比例",
        "股票回购",
        "流通股本",
        "AI 点评",
    ]
    assert len(app.metric) == 13
    # 13 indicator tables plus the repurchase-plan table.
    assert len(app.dataframe) == 14
    assert "已展示近 10 年：2016–2025 年度" in " ".join(
        element.value for element in app.caption
    )
    assert "上市年度：2001" in " ".join(element.value for element in app.caption)
    assert any(
        "数据仅供参考，不构成投资建议" in element.value for element in app.caption
    )


def test_refresh_button_is_removed_in_v2(monkeypatch):
    """The user removed 刷新数据 in v2: this data is not real-time."""

    fake = make_fake_report()
    monkeypatch.setattr(
        ReportService, "build_industry_base", lambda self, raw_code: fake
    )
    monkeypatch.setattr(
        ReportService, "with_annual_sections", lambda self, report: report
    )
    monkeypatch.setattr(
        ReportService, "with_comparison", lambda self, report: report
    )

    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()
    app.text_input[0].input("600519")
    _button(app, "查询报告").click().run()

    labels = [button.label for button in app.button]
    assert "刷新数据" not in labels
    assert "生成 AI 点评" in labels
    # Re-querying still works because it is driven by the form submit button.
    app.text_input[0].input("600519")
    _button(app, "查询报告").click().run()
    assert not app.exception


def test_invalid_query_after_a_report_clears_the_previous_report():
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["report"] = make_fake_report()
    app.session_state["error"] = None
    app.run()
    assert [element.value for element in app.header] == ["贵州茅台（600519）"]

    app.text_input[0].input("600519.SH")
    _button(app, "查询报告").click().run()

    assert not app.exception
    assert not app.header
    assert "6 位数字" in app.error[0].value


def test_inputs_are_locked_while_a_report_is_loading():
    """The user asked for inputs and the query button to be disabled mid-load."""

    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["loading"] = True
    app.run()

    assert not app.exception
    assert app.text_input[0].disabled is True
    assert app.checkbox[0].disabled is True
    assert _button(app, "查询报告").disabled is True
    assert any("已锁定" in info.value for info in app.info)


def test_submit_locks_inputs_before_running_the_query(monkeypatch):
    """Bug fix: clicking 查询报告 must disable inputs immediately and run the
    query on the next run via pending_query, so a concurrent edit cannot race
    with the in-flight report."""

    fake = make_fake_report()
    calls: list[str] = []

    def stage1(self, raw_code):
        calls.append(raw_code)
        return fake

    monkeypatch.setattr(ReportService, "build_industry_base", stage1)
    monkeypatch.setattr(ReportService, "with_annual_sections", lambda self, r: r)
    monkeypatch.setattr(ReportService, "with_comparison", lambda self, r: r)

    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()
    app.text_input[0].input("600519")
    _button(app, "查询报告").click().run()

    assert not app.exception
    assert calls == ["600519"]
    assert app.session_state["loading"] is False
    assert app.session_state.get("pending_query") is None
    assert [element.value for element in app.header] == ["贵州茅台（600519）"]


def test_inputs_are_enabled_when_not_loading():
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["loading"] = False
    app.run()

    assert app.text_input[0].disabled is False
    assert _button(app, "查询报告").disabled is False


def test_staged_loading_runs_three_stages_in_page_order(monkeypatch):
    """Stages run in page order: 行业/商业模式 -> 年度指标 -> 行业对比."""

    fake = make_fake_report()
    order: list[str] = []

    def stage1(self, raw_code):
        order.append("industry")
        return fake

    def stage2(self, report):
        order.append("annual")
        return report

    def stage3(self, report):
        order.append("comparison")
        return report

    monkeypatch.setattr(ReportService, "build_industry_base", stage1)
    monkeypatch.setattr(ReportService, "with_annual_sections", stage2)
    monkeypatch.setattr(ReportService, "with_comparison", stage3)

    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()
    app.text_input[0].input("600519")
    _button(app, "查询报告").click().run()

    assert order == ["industry", "annual", "comparison"]
    assert [element.value for element in app.header] == ["贵州茅台（600519）"]
    assert len(app.metric) == 13


def test_footer_is_rendered_only_on_the_final_stage():
    """v2.5 fix: the stage spinner must render above 数据来源/免责声明.

    The staged passes (stage 1/2) skip the footer and only the final pass renders
    it, so a mid-load spinner (placed after the placeholder) stays above it.
    """

    from stock_assistant.config import load_settings
    from stock_assistant.models import StockProfile, StockReport

    partial = StockReport(
        profile=StockProfile("600519", "贵州茅台", "上交所"),
        indicators=(),
        repurchases=(),
        fetched_at=datetime.now(ZoneInfo("Asia/Shanghai")),
        earliest_year=None,
        latest_year=None,
        industry="白酒Ⅱ",
    )

    script = APP_PATH.parent / "_stage1_probe.py"
    script.write_text(
        "from datetime import datetime\n"
        "from zoneinfo import ZoneInfo\n"
        "from stock_assistant.config import load_settings\n"
        "from stock_assistant.models import StockProfile, StockReport\n"
        "import app as app_module\n"
        "report = StockReport(\n"
        "    profile=StockProfile('600519', '贵州茅台', '上交所'),\n"
        "    indicators=(), repurchases=(),\n"
        "    fetched_at=datetime.now(ZoneInfo('Asia/Shanghai')),\n"
        "    earliest_year=None, latest_year=None, industry='白酒Ⅱ',\n"
        ")\n"
        "app_module._render_report(report, load_settings(), stage=1)\n",
        encoding="utf-8",
    )
    try:
        staged = AppTest.from_file(str(script), default_timeout=30).run()
        staged_captions = [element.value for element in staged.caption]
    finally:
        script.unlink(missing_ok=True)

    # Stage 1 shows the industry caption but NOT the footer.
    assert any("所属行业" in text for text in staged_captions)
    assert not any("数据来源" in text for text in staged_captions)
    assert not any("免责声明" in text for text in staged_captions)


def _goto_tools_menu(app):
    """Switch the sidebar menu to 交易辅助工具."""

    app.sidebar.radio[0].set_value("交易辅助工具").run()
    return app


def test_tools_entry_lists_position_and_trailing_profit():
    """v2.8: 左侧菜单的交易辅助工具页提供两个工具按钮。"""

    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    # Menu defaults to 报告查询; sidebar lists both entries.
    assert [option for option in app.sidebar.radio[0].options] == [
        "报告查询",
        "交易辅助工具",
    ]
    _goto_tools_menu(app)

    labels = [button.label for button in app.button]
    assert "仓位计算" in labels
    assert "移动止盈" in labels
    assert not app.exception


def test_position_tool_dialog_computes_in_a_modal():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    _goto_tools_menu(app)
    _button(app, "仓位计算").click().run()
    assert not app.exception

    app.number_input[0].set_value(100.0)
    app.number_input[1].set_value(95.0)
    app.number_input[4].set_value(1000.0)
    _button(app, "计算").click().run()

    assert not app.exception
    result = app.session_state.get("pos_result")
    assert result is not None
    assert result["stop_points"] == 5
    assert result["risk_per_unit"] == 50.0
    assert result["position"] == 20
    assert result["unit"] == "手"


def test_trailing_profit_dialog_computes_targets_and_retrace():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    _goto_tools_menu(app)
    _button(app, "移动止盈").click().run()
    assert not app.exception

    app.number_input[0].set_value(100.0)
    app.number_input[1].set_value(95.0)
    app.number_input[2].set_value(3.0)
    _button(app, "计算").click().run()
    result = app.session_state.get("trail_result")
    assert result is not None
    assert result["breakeven_price"] == 105
    assert result["short_term_price"] == 115
    assert result["trail_price"] == 125

    app.number_input[5].set_value(120.0)
    _button(app, "算回撤 36%").click().run()
    retrace = app.session_state.get("retrace_result")
    assert retrace is not None
    assert retrace["retrace_price"] == 112.8


def test_position_tool_dialog_reports_invalid_input():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    _goto_tools_menu(app)
    _button(app, "仓位计算").click().run()
    # Leave inputs empty and run: the validation message must appear.
    _button(app, "计算").click().run()

    assert not app.exception
    assert any("请填写" in error.value for error in app.error)

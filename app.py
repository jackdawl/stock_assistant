"""Streamlit page for the local A-share stock information report (v2)."""

from __future__ import annotations

import logging
import os

import streamlit as st

from stock_assistant import access, tools
from stock_assistant.charts import build_comparison_chart, build_indicator_chart
from stock_assistant.codes import InvalidStockCodeError
from stock_assistant.comparison import build_comparison_frame
from stock_assistant.config import Settings, load_settings
from stock_assistant.data_source import AkShareDataSource
from stock_assistant import disk_cache
from stock_assistant.errors import StockAssistantError
from stock_assistant.formatting import (
    format_date,
    format_indicator_value,
    format_optional_amount,
    format_optional_shares,
)
from stock_assistant.industry_metrics import IndustryDataSource
from stock_assistant.models import (
    Indicator,
    PointStatus,
    RepurchaseRecord,
    StockReport,
)
from stock_assistant.report_service import ReportService
from stock_assistant.review import generate_review, resolve_config

logger = logging.getLogger(__name__)

TITLE = "A 股股票信息报告"
QUERY_HINT = (
    "输入一个 6 位沪深 A 股代码，查看最近 10 个已披露年度指标、所属行业、"
    "商业模式与行业对比。第一版不包含北交所、港股和美股。"
)
SPINNER_TEXT = (
    "正在获取年度数据、行业分类与同行数据，首次查询可能需要 30–60 秒，请稍候……"
)
#: Stage 1: 所属行业 + 商业模式 (fast, ~2s).
STAGE1_TEXT = "第一步：正在获取所属行业与商业模式……"
#: Stage 2: 最新季报 + 年度指标 + 回购.
STAGE2_TEXT = "第二步：正在获取最新季报与年度财务数据……"
#: Stage 3: 行业对比 (slowest: concurrent peer revenue lookups).
STAGE3_TEXT = (
    "第三步：正在获取同行业公司数据并计算行业对比，这一步较慢，请稍候……"
)
REVIEW_SPINNER = "正在生成 AI 点评，通常需要 10–40 秒……"
DATA_SOURCE_NOTE = (
    "数据来源：AkShare（新浪财经、东方财富、同花顺等公开数据源）。"
    "行业分类为同花顺行业；股票回购为方案/进度数据，不做年度加总。"
)
INDUSTRY_DISCLAIMER = (
    "行业分类为同花顺行业分类，仅供参考；不同数据商的行业划分口径不同。"
)
#: The commentary's final paragraph must start with this prefix.
SUMMARY_PREFIX = "投资评估总结："


@st.cache_resource(show_spinner=False)
def get_service() -> tuple[ReportService, Settings]:
    """Build the service graph once per process and warm the shared caches.

    ``st.cache_resource`` runs this a single time for the whole app, which makes
    it the right place to preload the all-market stock-name list on a hosted
    deployment (v2.6): the catalog is then held in memory for the process's
    lifetime and refreshed on the first query once its disk file expires.

    Locally, ``run_app.bat`` runs the pre-start warmup script (v2.5) so the
    catalog is already on disk and no startup download is needed here. Tests set
    ``STOCK_ASSISTANT_NO_PRELOAD=1`` and never preload.
    """

    settings = load_settings()
    source = AkShareDataSource(settings)
    industry_source = IndustryDataSource(source.cache)
    # Local runs (run_app.bat -> warmup.py) already warmed the catalog before
    # Streamlit started, and use STOCK_ASSISTANT_NO_PRELOAD=1 in tests. On a
    # hosted deployment there is no warmup script, so preload here; the catalog
    # is then reused across the running process and refreshed on the first
    # query after its disk file has expired (see _ensure_catalog_fresh).
    # Failure is non-fatal: names are also resolvable per stock on demand.
    if access.catalog_refresh_enabled():
        source.preload_catalog()
    return ReportService(source, settings, industry_provider=industry_source), settings


def _ensure_catalog_fresh() -> None:
    """Refresh the catalog when the disk cache has gone stale while running.

    This is also the "first query" path on a hosted deployment, where
    ``warmup.py`` never runs: the first query after a (re)start sees a missing
    cache and downloads it, and every later query checks the same 24-hour rule.
    The check runs under a lock inside ``disk_cache.refresh_if_needed`` so two
    concurrent first queries cannot both download. Cheap (one stat + a JSON
    read) and only called when a query starts.
    """

    try:
        service, _settings = get_service()
        with st.spinner("正在加载，请稍候……"):
            disk_cache.refresh_if_needed(service.refresh_catalog_cache)
    except Exception:
        logger.warning("Catalog refresh failed; continuing with the existing cache")


def _check_access() -> bool:
    """Whole-app password gate; returns True once the session is admitted.

    Nothing below this point (library, query form, report) renders until a
    password matches. The matched role is kept in session state for the
    session's lifetime; the share role is what the daily AI-review quota
    applies to. Passwords come from Streamlit secrets (``st.secrets``) or the
    environment and are never written in the source.

    With no password configured at all the gate is left open, so local runs
    and the offline tests keep working unchanged.
    """

    role = st.session_state.get("access_role")
    if role is not None:
        return True

    try:
        config = access.load_access_config(st.secrets)
    except Exception:  # noqa: BLE001 - no secrets file at all
        config = access.load_access_config()
    if not config.gate_enabled:
        return True

    # ── persistent auth token in URL query params (5-hour expiry) ──
    token = st.query_params.get(access.AUTH_COOKIE)
    if token:
        key = access._derive_hmac_key(config)
        role = access.verify_auth_token(token, key)
        if role is not None:
            st.session_state["access_role"] = role
            st.rerun()

    st.subheader("访问验证", anchor=False)
    st.caption("请输入访问密码后进入报告工具。")
    with st.container(border=True):
        password = st.text_input(
            "访问密码", type="password", key="access_password_input"
        )
        submitted = st.button("进入", type="primary", width="stretch")
    if submitted:
        matched = access.identify_role(password, config)
        if matched is None:
            st.error("密码不正确，请重试。")
            return False
        st.session_state["access_role"] = matched
        key = access._derive_hmac_key(config)
        token = access.generate_auth_token(matched, key)
        st.query_params[access.AUTH_COOKIE] = token
        st.rerun()
    return False


def _open_tool(tool: str) -> None:
    """Select a tool (runs as a button on_click callback)."""

    st.session_state["active_tool"] = tool
    if tool == "position":
        st.session_state["pos_result"] = None
        st.session_state["pos_error"] = None
    else:
        st.session_state["trail_result"] = None
        st.session_state["trail_error"] = None
        st.session_state["retrace_result"] = None
        st.session_state["retrace_error"] = None


def _render_sidebar_menu() -> str:
    """左侧菜单：报告查询 / 交易辅助工具。返回当前选中的菜单项。"""

    with st.sidebar:
        st.markdown("### 功能菜单")
        menu = st.radio(
            "功能",
            ["报告查询", "交易辅助工具"],
            key="menu_choice",
            label_visibility="collapsed",
        )
    return menu


def _render_tools_page() -> None:
    """交易辅助工具页面：两个工具按钮，点击后弹出对应计算弹窗。"""

    st.markdown(
        '<h1 style="font-size:20px;margin:0 0 14px;color:#1f2937;'
        'font-family:-apple-system,\'Segoe UI\',\'Microsoft YaHei\',sans-serif;">'
        '交易辅助工具</h1>',
        unsafe_allow_html=True,
    )

    col_pos, col_trail = st.columns(2)
    with col_pos:
        st.markdown('<div class="tool-entry-btn">', unsafe_allow_html=True)
        st.button(
            "仓位计算",
            width="stretch",
            key="tool_position_button",
            on_click=_open_tool,
            args=("position",),
        )
        st.markdown('</div>', unsafe_allow_html=True)
    with col_trail:
        st.markdown('<div class="tool-entry-btn">', unsafe_allow_html=True)
        st.button(
            "移动止盈",
            width="stretch",
            key="tool_trailing_button",
            on_click=_open_tool,
            args=("trailing",),
        )
        st.markdown('</div>', unsafe_allow_html=True)

    # Keep the dialog open across reruns triggered from inside it (each
    # calculation calls st.rerun()); the dialog's own X / ESC clears it via
    # on_dismiss. Calling the dialog from a click sets active_tool first.
    active = st.session_state.get("active_tool")
    if active == "position":
        _position_dialog()
    elif active == "trailing":
        _trailing_dialog()


def _review_quota_exhausted() -> bool:
    """Whether the current session has used up today's AI review quota."""

    if st.session_state.get("access_role") != access.ROLE_SHARE:
        return False
    return access.quota_exhausted()


def _record_review_use() -> None:
    """Count one AI review generation for the share password."""

    if st.session_state.get("access_role") != access.ROLE_SHARE:
        return
    access.record_review_use()


def main() -> None:
    st.set_page_config(
        page_title=TITLE,
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1120px; }
        div[data-testid="stMetric"] { padding: 0.1rem 0; }
        div[data-testid="stMetricValue"] { font-size: 1.65rem; }
        .review-text { line-height: 1.9; font-size: 1rem; text-align: justify; }
        .review-text p { margin: 0 0 0.9rem 0; }
        .review-summary {
            line-height: 1.9; font-size: 1rem; text-align: justify;
            margin-top: 0.6rem; padding: 0.75rem 0.9rem;
            border-left: 4px solid #4C78A8; background: rgba(76,120,168,0.08);
            border-radius: 4px;
        }

        /* ---- 交易辅助工具 position_cal 风格 ---- */
        :root {
            --tool-bg: #f5f7fa;
            --tool-card: #ffffff;
            --tool-line: #e3e8ef;
            --tool-text: #1f2937;
            --tool-muted: #6b7280;
            --tool-pri: #2563eb;
        }

        /* 覆盖 Streamlit 对话框外观 */
        div[data-testid="stDialog"] > div:first-child {
            background: var(--tool-card) !important;
            border: 1px solid var(--tool-line) !important;
            border-radius: 12px !important;
            box-shadow: 0 4px 16px rgba(0,0,0,.05) !important;
        }
        div[data-testid="stDialog"] [data-testid="stDialogHeader"] {
            font-size: 20px;
            font-weight: 600;
            color: var(--tool-text);
        }

        /* 输入框 */
        div[data-testid="stDialog"] input[type="number"],
        div[data-testid="stDialog"] input[type="text"] {
            border: 1px solid var(--tool-line) !important;
            border-radius: 8px !important;
            padding: 10px 12px !important;
            font-size: 15px !important;
            font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif !important;
            outline: none !important;
        }
        div[data-testid="stDialog"] input[type="number"]:focus,
        div[data-testid="stDialog"] input[type="text"]:focus {
            border-color: var(--tool-pri) !important;
            box-shadow: 0 0 0 3px rgba(37,99,235,.15) !important;
        }

        /* radio 方向切换 → 分段按钮风格 */
        div[data-testid="stDialog"] [data-testid="stHorizontalRadio"] {
            gap: 6px;
            background: #f1f5f9;
            border-radius: 9px;
            padding: 4px;
        }
        div[data-testid="stDialog"] [data-testid="stHorizontalRadio"] label {
            flex: 1;
            margin: 0;
            cursor: pointer;
            position: relative;
        }
        div[data-testid="stDialog"] [data-testid="stHorizontalRadio"] label input {
            display: none !important;
        }
        div[data-testid="stDialog"] [data-testid="stHorizontalRadio"] label div {
            display: block;
            text-align: center;
            padding: 8px 0;
            font-size: 14px;
            border-radius: 6px;
            color: var(--tool-muted);
            font-weight: 400;
        }
        div[data-testid="stDialog"]
          [data-testid="stHorizontalRadio"]
          label:has(input:checked)
          div {
            background: #fff;
            color: var(--tool-pri);
            font-weight: 600;
            box-shadow: 0 1px 3px rgba(0,0,0,.08);
        }

        /* 按钮 */
        div[data-testid="stDialog"] button[kind="primary"] {
            background: var(--tool-pri) !important;
            border: none !important;
            border-radius: 8px !important;
            color: #fff !important;
            font-size: 16px !important;
            font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif !important;
        }
        div[data-testid="stDialog"] button[kind="primary"]:hover {
            background: #1d4ed8 !important;
        }

        /* checkbox */
        div[data-testid="stDialog"] [data-testid="stCheckbox"] {
            font-size: 14px;
        }

        /* ---- 工具结果 HTML 组件 ---- */
        .tool-result { margin-top: 20px; border-top: 1px dashed var(--tool-line); padding-top: 16px; }
        .tool-line { display: flex; justify-content: space-between; padding: 6px 0; font-size: 14px; }
        .tool-line span:first-child { color: var(--tool-muted); }
        .tool-line b { color: var(--tool-text); }
        .tool-big {
            margin-top: 12px;
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            border-radius: 8px;
            padding: 14px;
            text-align: center;
            font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
        }
        .tool-big .v { font-size: 28px; font-weight: 700; color: var(--tool-pri); }
        .tool-big .l { font-size: 13px; color: var(--tool-muted); }
        .tool-big.risk { background: #fef2f2; border-color: #fecaca; }
        .tool-big.risk .v { color: #dc2626; }
        .tool-big.gain { background: #ecfdf5; border-color: #a7f3d0; }
        .tool-big.gain .v { color: #047857; }
        .tool-tiles {
            display: flex; gap: 10px; margin-top: 10px;
            font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
        }
        .tool-tile {
            flex: 1;
            border: 1px solid var(--tool-line);
            border-radius: 8px;
            padding: 10px;
            text-align: center;
            background: #fafbfc;
        }
        .tool-tile .l { font-size: 12px; color: var(--tool-muted); }
        .tool-tile .v { font-size: 20px; font-weight: 700; margin-top: 4px; }
        .tool-tile .s { font-size: 12px; color: var(--tool-muted); margin-top: 3px; }
        .tool-tile.be .v { color: var(--tool-pri); }
        .tool-tile.short .v { color: #d97706; }
        .tool-tile.trail .v { color: #047857; }
        .tool-warn {
            margin-top: 12px; font-size: 14px; color: #b45309;
            font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
        }

        /* 工具页入口按钮 */
        .tool-entry-btn button {
            width: 100%;
            padding: 14px 0 !important;
            font-size: 16px !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
            font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif !important;
            border: 1px solid var(--tool-line) !important;
            background: var(--tool-card) !important;
            color: var(--tool-muted) !important;
            transition: all 0.15s;
        }
        .tool-entry-btn button:hover {
            color: var(--tool-pri) !important;
            border-color: var(--tool-pri) !important;
            background: #eff6ff !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    try:
        service, settings = get_service()
    except RuntimeError as exc:
        st.error(f"应用配置加载失败：{exc}")
        return

    _initialize_state()

    if not _check_access():
        return

    menu = _render_sidebar_menu()
    if menu == "交易辅助工具":
        _render_tools_page()
        return

    st.title(TITLE)
    st.caption(QUERY_HINT)

    # While a query is still being assembled the report is only partially done;
    # the user confirmed the inputs must be locked so another query cannot start
    # and race with the in-flight stages.
    busy = bool(st.session_state.get("loading"))
    review_quota_exhausted = _review_quota_exhausted()

    with st.form("stock_query_form", border=True):
        input_col, option_col, button_col = st.columns(
            [3, 1, 1], vertical_alignment="bottom"
        )
        with input_col:
            code_input = st.text_input(
                "股票代码",
                key="stock_code_input",
                placeholder="例如：600519",
                disabled=busy,
                help="只支持沪市、深市 A 股 6 位数字代码；不支持北交所、交易所后缀或其他证券代码。",
            )
        with option_col:
            ai_review = st.checkbox(
                "AI 点评",
                key="ai_review_checkbox",
                disabled=busy or review_quota_exhausted,
                help="勾选后，报告展示完成会自动调用大模型生成点评（需要 .env 中配置 API Key）。",
            )
        with button_col:
            submitted = st.form_submit_button(
                "查询报告",
                type="primary",
                width="stretch",
                disabled=busy,
            )

    st.caption(
        "只支持沪市、深市 A 股 6 位代码，不包含北交所。数据仅供参考，不构成投资建议。"
    )

    if review_quota_exhausted:
        st.warning(
            "今日 AI 点评次数已用完（共享密码每日 10 次），明日 0 点重置；其余报告功能不受影响。"
        )

    if busy:
        st.info("正在生成报告，报告完成前已锁定输入框和查询按钮，请稍候。")

    if submitted:
        # 提交后立即锁定输入并触发一次重跑：本次运行只负责渲染禁用态，
        # 真正耗时的查询在重跑后由 pending_query 接手。否则查询期间页面停留在
        # 旧状态（输入框/按钮未禁用），用户改代码再点查询会与在途查询竞争，
        # 正在查询的结果也会被覆盖、不再渲染。
        st.session_state.loading = True
        st.session_state.pending_query = {
            "code": code_input,
            # A disabled checkbox can keep its previous True value; never let a
            # stale tick dodge the daily quota.
            "auto_review": bool(ai_review) and not review_quota_exhausted,
        }
        st.rerun()

    pending = st.session_state.get("pending_query")
    if pending is not None:
        st.session_state.pending_query = None
        # A long-running service must keep the same 24-hour rule that the warmup
        # script applies at startup (v2.5).
        _ensure_catalog_fresh()
        # The staged loader renders the report itself (placeholder-based), so the
        # normal render path must be skipped for this run to avoid showing the
        # whole report twice.
        _start_query(
            service,
            settings,
            pending["code"],
            auto_review=pending["auto_review"],
        )
        return

    report: StockReport | None = st.session_state.get("report")
    error: str | None = st.session_state.get("error")

    if error:
        st.error(error)
    elif report is not None:
        _render_report(report, settings)
    else:
        st.info("在上方输入一个 6 位沪深 A 股代码开始查询。")


def _initialize_state() -> None:
    st.session_state.setdefault("report", None)
    st.session_state.setdefault("error", None)
    st.session_state.setdefault("review", None)
    st.session_state.setdefault("review_code", None)
    st.session_state.setdefault("loading", False)
    st.session_state.setdefault("pending_query", None)
    st.session_state.setdefault("pending_review", False)


def _start_query(
    service: ReportService,
    settings: Settings,
    raw_code: object,
    *,
    auto_review: bool = False,
) -> None:
    """Run the staged load in page order, rendering as each stage completes.

    Stage 1: 所属行业 + 商业模式 (fast)     -> rendered first
    Stage 2: 最新季报 + 年度指标 + 回购     -> appended
    Stage 3: 行业对比 (slowest)             -> appended

    The order matches the report layout, so the page fills top to bottom instead
    of appearing all at once.
    """

    st.session_state.loading = True
    st.session_state.report = None
    st.session_state.error = None
    st.session_state.review = None
    st.session_state.review_code = None
    st.session_state.pending_review = bool(auto_review)

    placeholder = st.empty()
    report: StockReport | None = None
    error: str | None = None

    try:
        with st.spinner(STAGE1_TEXT):
            report = service.build_industry_base(raw_code)
    except InvalidStockCodeError as exc:
        error = str(exc)
    except StockAssistantError as exc:
        error = str(exc)
    except Exception:
        logger.exception("Unexpected error while building a report")
        error = "查询失败：发生未预期的错误，请稍后重试。"

    if error is not None or report is None:
        st.session_state.loading = False
        st.session_state.error = error
        placeholder.empty()
        if error:
            st.error(error)
        return

    # Stage 1 ready: industry + business description only.
    st.session_state.report = report
    with placeholder.container():
        _render_report(report, settings, stage=1)

    # Stage 2: latest quarter + annual indicators + repurchases.
    try:
        with st.spinner(STAGE2_TEXT):
            report = service.with_annual_sections(report)
    except Exception:
        logger.exception("Failed to load annual sections")
    st.session_state.report = report
    with placeholder.container():
        _render_report(report, settings, stage=2)

    # Stage 3: the industry comparison.
    try:
        with st.spinner(STAGE3_TEXT):
            report = service.with_comparison(report)
    except Exception:
        logger.exception("Failed to load comparison")
    st.session_state.report = report

    st.session_state.loading = False

    if st.session_state.get("pending_review"):
        # The review is generated automatically as requested with the query;
        # count it against today's quota before the call so a failed call
        # still cannot be retried without limit. Skip when the quota is
        # already exhausted (the checkbox is disabled, but a rerun could still
        # carry a pending flag).
        if not _review_quota_exhausted():
            _record_review_use()
            _generate_review_into_state(report)
        st.session_state.pending_review = False

    # Hand over to the normal render pass on the next run. Rendering the full
    # report here as well would register the chart/table keys twice in one run
    # and raise StreamlitDuplicateElementKey.
    st.rerun()


def _generate_review_into_state(report: StockReport) -> None:
    try:
        with st.spinner(REVIEW_SPINNER):
            st.session_state.review = generate_review(
                report, report.comparison
            )
        st.session_state.review_code = report.profile.code
    except Exception:
        logger.exception("Review generation failed")
        st.session_state.review = None


def _render_report(
    report: StockReport, settings: Settings, *, stage: int = 3
) -> None:
    """Render a report up to the given stage.

    The stages follow the page layout, so each one appends the next block:

    * ``stage=1`` — header + 所属行业 + 商业模式
    * ``stage=2`` — plus 最新季报 + 13 项年度指标 + 股票回购
    * ``stage=3`` — plus 行业对比 + AI 点评 + 页脚
    """

    st.header(f"{report.profile.name}（{report.profile.code}）", anchor=False)

    years = []
    if report.earliest_year is not None and report.latest_year is not None:
        years = [report.earliest_year, report.latest_year]
    if years and len(years) == 2:
        period = f"{years[0]}–{years[1]} 年度" if years[0] != years[1] else f"{years[0]} 年度"
        year_count = len(report.indicators[0].points) if report.indicators else 0
        if year_count >= settings.history_years:
            range_note = f"已展示近 {settings.history_years} 年"
        elif report.listing_year is not None:
            range_note = f"已展示上市后全部可用年度（{year_count} 年）"
        else:
            range_note = f"已展示全部可用年度（{year_count} 年）"
        caption = f"{report.profile.exchange} A 股 · {range_note}：{period}"
    else:
        caption = f"{report.profile.exchange} A 股"
    if report.industry:
        caption += f" · 所属行业：{report.industry}"
    if report.listing_year is not None:
        caption += f" · 上市年度：{report.listing_year}"
    if settings.show_data_timestamp:
        caption += f" · 查询时间：{report.fetched_at:%Y-%m-%d %H:%M:%S}"
    st.caption(caption)

    for warning in report.warnings:
        st.warning(warning)

    _render_industry_section(report)
    _render_business_section(report)

    if stage >= 2:
        _render_latest_period_section(report, settings)

        if report.annual_error:
            st.warning(report.annual_error)

        for indicator in report.indicators:
            _render_indicator_card(indicator, settings, report)
            if indicator.key == "capex_ratio":
                _render_repurchase_card(report)

        if not any(indicator.key == "capex_ratio" for indicator in report.indicators):
            _render_repurchase_card(report)

    if stage >= 3:
        # 行业对比放在流通股本之后（用户确认的页面顺序变更）
        _render_comparison_section(report, settings)
        _render_review_section(report, settings)

    # The footer belongs at the very end. While stages are still loading the
    # spinner would otherwise appear *below* 数据来源/免责声明 (v2.5 fix), so the
    # staged passes skip it and only the final pass renders it.
    if stage >= 3:
        _render_footer(report, settings)


def _render_latest_period_section(report: StockReport, settings: Settings) -> None:
    """最新季报：当年年报未出时，单独展示最新一期季报（方案 A）。"""

    period = report.latest_period
    if period is None:
        if report.latest_period_error:
            st.warning(report.latest_period_error)
        return

    from stock_assistant.latest_period import latest_period_rows

    with st.container(border=True):
        st.subheader(
            f"最新季报（{period.report_date.isoformat()} {period.period_label}）",
            anchor=False,
        )
        st.caption(period.note)
        rows = latest_period_rows(period, settings.display_decimals)
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            "季报为年初至今累计口径，与上方年度趋势图的年度数据不可直接相加或比较；"
            "同比为与上年同期相比。"
        )


# ----------------------------------------------------------------------
# v2 sections
# ----------------------------------------------------------------------
def _render_industry_section(report: StockReport) -> None:
    if not report.industry and not report.comparison_error:
        return
    with st.container(border=True):
        st.subheader("所属行业", anchor=False)
        if report.industry:
            st.markdown(f"**{report.industry}**")
            st.caption(INDUSTRY_DISCLAIMER)
            if report.industry_notice:
                st.caption(report.industry_notice)
        else:
            st.info("暂未获取到该股票的行业归属。")


def _render_business_section(report: StockReport) -> None:
    profile = report.business_model
    if report.business_model_error and profile is None:
        st.warning(report.business_model_error)
        return
    if profile is None or not profile.has_content:
        return

    with st.container(border=True):
        st.subheader("商业模式", anchor=False)
        st.caption(
            "以下为公开披露的客观业务描述（主营业务与主营构成），"
            "不做主观分类判断。"
        )
        if profile.main_business:
            st.markdown(f"**主营业务**：{profile.main_business}")
        if profile.product_type:
            st.markdown(f"**产品类型**：{profile.product_type}")
        if profile.product_name:
            st.markdown(f"**主要产品**：{profile.product_name}")

        if profile.segments:
            report_date = ""
            for segment in profile.segments:
                if segment.get("report_date"):
                    report_date = str(segment["report_date"])
                    break
            rows = []
            for segment in profile.segments:
                ratio = segment.get("ratio_percent")
                margin = segment.get("gross_margin_percent")
                revenue = segment.get("revenue")
                rows.append(
                    {
                        "分类": segment.get("category", ""),
                        "构成": segment.get("item", ""),
                        "主营收入（亿元）": (
                            f"{revenue / 1e8:,.2f}"
                            if isinstance(revenue, (int, float))
                            else "暂无数据"
                        ),
                        "收入占比": (
                            f"{ratio:.2f}%" if isinstance(ratio, (int, float)) else "—"
                        ),
                        "毛利率": (
                            f"{margin:.2f}%"
                            if isinstance(margin, (int, float))
                            else "—"
                        ),
                    }
                )
            label = f"主营构成（{report_date}）" if report_date else "主营构成"
            with st.expander(label, expanded=False):
                st.dataframe(
                    rows,
                    hide_index=True,
                    width="stretch",
                    height=min(420, 38 + 35 * len(rows)),
                )
        if profile.business_scope:
            with st.expander("经营范围", expanded=False):
                st.write(profile.business_scope)


def _render_comparison_section(report: StockReport, settings: Settings) -> None:
    comparison = report.comparison
    if comparison is None:
        if report.comparison_error:
            st.warning(report.comparison_error)
        return

    with st.container(border=True):
        st.subheader("行业对比", anchor=False)
        st.caption(comparison.note)
        if not comparison.peers:
            st.info("暂无可用于对比的同行数据。")
            return

        frame = build_comparison_frame(comparison)
        st.dataframe(frame, hide_index=True, width="stretch")

        if not comparison.candidate_pool_complete:
            st.warning(
                "同行候选池为该行业首页可见的前 20 只成分股，可能不完整；"
                "“营收前 5 名”为本候选池内排名。"
            )

        if comparison.columns:
            st.markdown("**本股与行业中位数对比**")
            labels = [column.label for column in comparison.columns]
            chosen = st.selectbox(
                "选择指标查看对比柱状图",
                options=labels,
                index=0,
                key=f"comparison_metric_{report.profile.code}",
                label_visibility="collapsed",
            )
            column = next(
                (item for item in comparison.columns if item.label == chosen),
                comparison.columns[0],
            )
            figure = build_comparison_chart(
                comparison,
                column,
                target_name=report.profile.name,
                decimals=settings.display_decimals,
            )
            if figure is not None:
                st.plotly_chart(
                    figure,
                    key=f"comparison_chart_{report.profile.code}_{column.key}",
                    width="stretch",
                    config={"displayModeBar": False, "responsive": True},
                )
            if column.target_missing:
                st.info(f"本股的“{column.label}”暂无数据或不适用，无法与行业中位数比较。")


def _render_review_section(report: StockReport, settings: Settings) -> None:
    st.divider()
    with st.container(border=True):
        header_col, button_col = st.columns([4, 1], vertical_alignment="center")
        with header_col:
            st.subheader("AI 点评", anchor=False)
        with button_col:
            clicked = st.button(
                "生成 AI 点评",
                key="generate_review_button",
                width="stretch",
                type="primary",
                disabled=_review_quota_exhausted(),
            )
        if clicked and _review_quota_exhausted():
            st.warning(
                "今日 AI 点评次数已用完（共享密码每日 10 次），明日 0 点重置。"
            )
        elif clicked:
            _record_review_use()
            _generate_review_into_state(report)

        review = st.session_state.get("review")
        if review is None or st.session_state.get("review_code") != report.profile.code:
            config = resolve_config(settings.llm_provider)
            st.info(
                "尚未生成点评。可以点击上方按钮生成，或在查询时勾选“AI 点评”自动生成。"
            )
            return

        if review.error:
            st.error(review.error)
            return

        paragraphs = [p.strip() for p in review.text.split("\n") if p.strip()]
        summary_index = next(
            (
                index
                for index, paragraph in enumerate(paragraphs)
                if paragraph.startswith(SUMMARY_PREFIX)
            ),
            None,
        )
        if summary_index is None:
            body = "".join(f"<p>{p}</p>" for p in paragraphs)
            st.markdown(
                f'<div class="review-text">{body}</div>', unsafe_allow_html=True
            )
        else:
            body = "".join(
                f"<p>{p}</p>" for p in paragraphs[:summary_index]
            )
            if body:
                st.markdown(
                    f'<div class="review-text">{body}</div>',
                    unsafe_allow_html=True,
                )
            summary = paragraphs[summary_index]
            st.markdown(
                f'<div class="review-summary">{summary}</div>',
                unsafe_allow_html=True,
            )

        if review.verified:
            st.success(f"✓ {review.verification_note}")
        else:
            st.warning(f"⚠ {review.verification_note}")

        st.caption(
            f"点评由大模型（{review.provider} / {review.model}）依据本报告数据生成，"
            f"生成时间：{review.generated_at:%Y-%m-%d %H:%M:%S}。"
            "AI 生成内容可能存在偏差，请以原始财报数据为准。"
        )
        st.caption(
            "投资评估总结仅依据报告中数据归纳优势与风险，不构成投资建议；"
            "本点评不对数据做买卖判断。"
        )


# ----------------------------------------------------------------------
# v1 indicator sections (unchanged behaviour)
# ----------------------------------------------------------------------
def _render_indicator_card(
    indicator: Indicator, settings: Settings, report: StockReport
) -> None:
    decimals = settings.display_decimals
    latest = indicator.latest_point
    if latest is not None:
        latest_text = format_indicator_value(
            latest.value,
            indicator.kind,
            status=latest.status,
            decimals=decimals,
        )
    else:
        latest_text = "暂无数据"

    with st.container(border=True):
        name_col, value_col = st.columns([3, 2], vertical_alignment="center")
        with name_col:
            st.subheader(indicator.label, anchor=False)
        with value_col:
            label = f"最新值（{latest.year} 年）" if latest else "最新值"
            st.metric(label=label, value=latest_text)

        figure = build_indicator_chart(indicator, decimals=decimals)
        if figure is not None:
            st.plotly_chart(
                figure,
                key=f"chart_{report.profile.code}_{indicator.key}",
                width="stretch",
                config={"displayModeBar": False, "responsive": True},
            )
        elif _all_not_applicable(indicator):
            st.info("该指标对该股票不适用。")
        else:
            st.info("原始数据缺失或报表未列示，未按 0 填充，因此暂无可视化数值。")

        table_rows = [
            {
                "年度": str(point.year),
                "数值": format_indicator_value(
                    point.value,
                    indicator.kind,
                    status=point.status,
                    decimals=decimals,
                ),
            }
            for point in reversed(indicator.points)
        ]
        with st.expander(f"查看 {indicator.label} 年度数据", expanded=False):
            st.dataframe(
                table_rows,
                hide_index=True,
                width="stretch",
                height=min(420, 38 + 35 * len(table_rows)),
            )
        if indicator.note:
            st.caption(indicator.note)


def _all_not_applicable(indicator: Indicator) -> bool:
    return bool(indicator.points) and all(
        point.status is PointStatus.NOT_APPLICABLE for point in indicator.points
    )


def _render_repurchase_card(report: StockReport) -> None:
    with st.container(border=True):
        st.subheader("股票回购", anchor=False)
        st.caption("按回购方案/进度展示；不做年度加总，也不等同于经审计的年度回购金额。")

        if report.repurchase_error:
            st.warning(report.repurchase_error)
        elif not report.repurchases:
            st.info("暂未查询到该股票的股票回购方案记录。")
        else:
            rows = [_repurchase_row(record) for record in report.repurchases]
            st.dataframe(
                rows,
                hide_index=True,
                width="stretch",
                height=min(420, 38 + 35 * len(rows)),
            )


def _repurchase_row(record: RepurchaseRecord) -> dict[str, str]:
    return {
        "回购起始时间": format_date(record.plan_start),
        "实施进度": record.progress,
        "已回购股份数量（亿股）": format_optional_shares(record.repurchased_shares),
        "已回购金额（亿元）": format_optional_amount(record.repurchased_amount),
        "最新公告日期": format_date(record.latest_announcement),
    }


def _render_footer(report: StockReport, settings: Settings) -> None:
    st.divider()
    if settings.show_data_source:
        st.caption(DATA_SOURCE_NOTE)
    if settings.show_data_timestamp:
        st.caption(
            f"本次查询时间：{report.fetched_at:%Y-%m-%d %H:%M:%S}；"
            "财务数据为年度报表口径，不展示季度数据。"
        )
    st.caption(f"免责声明：{settings.disclaimer}")


# ----------------------------------------------------------------------
# 交易辅助工具（v2.7）：仓位计算 / 移动止盈，弹窗形式
# ----------------------------------------------------------------------
def _fmt_price(value: float) -> str:
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def _fmt_money(value: float) -> str:
    return f"{value:,.2f}"


def _clear_tool_flag() -> None:
    st.session_state.pop("active_tool", None)


@st.dialog("仓位计算", width="medium", on_dismiss=_clear_tool_flag)
def _position_dialog() -> None:
    st.caption("根据「单笔可承受亏损」反推应开仓位数")
    open_price = st.number_input("开仓价", value=None, step=None, format="%g",
                                 placeholder="例如 100", key="pos_open")
    stop_price = st.number_input("止损价", value=None, step=None, format="%g",
                                 placeholder="例如 95", key="pos_stop")
    col_step, col_amount = st.columns(2)
    with col_step:
        unit_step = st.number_input(
            "单位变动（最小变动/1个点）", value=1.0, min_value=0.0,
            step=None, format="%g", key="pos_step",
        )
    with col_amount:
        unit_amount = st.number_input(
            "单位金额（每变动1单位的价值）", value=10.0, min_value=0.0,
            step=None, format="%g", key="pos_amount",
        )
    risk_amount = st.number_input("单笔亏损额（可承受最大亏损）", value=None,
                                  step=None, format="%g",
                                  placeholder="例如 1000", key="pos_risk")
    floor_result = st.checkbox("仓位向下取整为整数（整数手/张）", value=True,
                               key="pos_floor")

    if st.button("计算", type="primary", width="stretch", key="pos_calc"):
        try:
            result = tools.compute(
                {
                    "open_price": open_price,
                    "stop_price": stop_price,
                    "unit_step": unit_step,
                    "unit_amount": unit_amount,
                    "risk_amount": risk_amount,
                    "floor_result": floor_result,
                }
            )
        except ValueError as exc:
            st.session_state["pos_result"] = None
            st.session_state["pos_error"] = str(exc)
        else:
            st.session_state["pos_result"] = result
            st.session_state["pos_error"] = None
        st.rerun()

    error = st.session_state.get("pos_error")
    result = st.session_state.get("pos_result")
    if error:
        st.error(error)
    elif result:
        pos_html = f"""
        <div class="tool-result">
          <div class="tool-line"><span>止损距离（变动单位数）</span><b>{result['stop_points']:g}</b></div>
          <div class="tool-line"><span>每手风险金额</span><b>{_fmt_money(result['risk_per_unit'])}</b></div>
          <div class="tool-line"><span>精确仓位</span><b>{result['raw_position']:g}</b></div>
          <div class="tool-big">
            <div class="l">建议仓位</div>
            <div class="v">{result['position']} {result['unit']}</div>
          </div>
        """
        if result["warning"]:
            pos_html += f'<div class="tool-warn">{result["warning"]}</div>'
        pos_html += "</div>"
        st.markdown(pos_html, unsafe_allow_html=True)


@st.dialog("移动止盈", width="medium", on_dismiss=_clear_tool_flag)
def _trailing_dialog() -> None:
    st.caption("由止损风险反推平保价（1R）、短线止盈价（3R）与追踪价（5R）")
    direction = st.radio(
        "方向", ["做多", "做空"], horizontal=True, key="trail_direction",
        index=0,
    )
    col_open, col_stop = st.columns(2)
    with col_open:
        open_price = st.number_input("开仓价", value=None, format="%g",
                                     placeholder="例如 100", key="trail_open")
    with col_stop:
        stop_price = st.number_input("止损价", value=None, format="%g",
                                     placeholder="例如 95", key="trail_stop")
    position = st.number_input("仓位（手 / 张）", value=None, format="%g",
                               placeholder="例如 3", key="trail_position")
    col_step, col_amount = st.columns(2)
    with col_step:
        unit_step = st.number_input("单位变动（最小变动/1个点）", value=1.0,
                                    min_value=0.0, format="%g",
                                    key="trail_step")
    with col_amount:
        unit_amount = st.number_input("单位金额（每变动1单位的价值）", value=10.0,
                                      min_value=0.0, format="%g",
                                      key="trail_amount")

    if st.button("计算", type="primary", width="stretch", key="trail_calc"):
        try:
            result = tools.compute_targets(
                {
                    "direction": "long" if direction == "做多" else "short",
                    "open_price": open_price,
                    "stop_price": stop_price,
                    "position": position,
                    "unit_step": unit_step,
                    "unit_amount": unit_amount,
                }
            )
        except ValueError as exc:
            st.session_state["trail_result"] = None
            st.session_state["trail_error"] = str(exc)
        else:
            st.session_state["trail_result"] = result
            st.session_state["trail_error"] = None
        st.rerun()

    error = st.session_state.get("trail_error")
    result = st.session_state.get("trail_result")
    if error:
        st.error(error)
    elif result:
        trail_html = f"""
        <div class="tool-result">
          <div class="tool-line"><span>止损距离（变动单位数）</span><b>{_fmt_price(result['stop_points'])}</b></div>
          <div class="tool-line"><span>每手风险金额</span><b>{_fmt_money(result['risk_per_unit'])}</b></div>
          <div class="tool-big risk">
            <div class="l">触发止损的风险金额</div>
            <div class="v">{_fmt_money(result['risk_amount'])}</div>
          </div>
          <div class="tool-tiles">
            <div class="tool-tile be">
              <div class="l">平保价（1R）</div>
              <div class="v">{_fmt_price(result['breakeven_price'])}</div>
              <div class="s">盈利 ≈ {_fmt_money(result['breakeven_profit'])}</div>
            </div>
            <div class="tool-tile short">
              <div class="l">短线止盈价（3R）</div>
              <div class="v">{_fmt_price(result['short_term_price'])}</div>
              <div class="s">盈利 ≈ {_fmt_money(result['short_term_profit'])}</div>
            </div>
            <div class="tool-tile trail">
              <div class="l">追踪价（5R）</div>
              <div class="v">{_fmt_price(result['trail_price'])}</div>
              <div class="s">盈利 ≈ {_fmt_money(result['trail_profit'])}</div>
            </div>
          </div>
          <div class="tool-line" style="margin-top:12px;">
            <span>当前区间</span><b>{_fmt_price(result['breakeven_price'])} → {_fmt_price(result['short_term_price'])} → {_fmt_price(result['trail_price'])}</b>
          </div>
        </div>
        """
        st.markdown(trail_html, unsafe_allow_html=True)

    st.markdown(
        '<div style="margin-top:22px;padding-top:18px;border-top:1px dashed var(--tool-line, #e3e8ef);">',
        unsafe_allow_html=True,
    )
    harvest_price = st.number_input(
        "趋势收割价（选填，用于测算回撤位）", value=None, format="%g",
        placeholder="例如 120", key="trail_harvest",
    )
    if st.button("算回撤 36%", width="stretch", key="trail_retrace"):
        try:
            retrace = tools.compute_retrace(
                {
                    "direction": "long" if direction == "做多" else "short",
                    "open_price": open_price,
                    "harvest_price": harvest_price,
                }
            )
        except ValueError as exc:
            st.session_state["retrace_result"] = None
            st.session_state["retrace_error"] = str(exc)
        else:
            st.session_state["retrace_result"] = retrace
            st.session_state["retrace_error"] = None
        st.rerun()

    retrace_error = st.session_state.get("retrace_error")
    retrace = st.session_state.get("retrace_result")
    if retrace_error:
        st.error(retrace_error)
    elif retrace:
        retrace_html = f"""
        <div class="tool-result">
          <div class="tool-big gain">
            <div class="l">回撤 36% 对应价位</div>
            <div class="v">{_fmt_price(retrace['retrace_price'])}</div>
          </div>
          <div class="tool-line"><span>区间（开仓价 → 趋势收割价）</span><b>{_fmt_price(retrace['open_price'])} → {_fmt_price(retrace['harvest_price'])}</b></div>
          <div class="tool-line"><span>回撤幅度（价格）</span><b>{_fmt_price(retrace['retrace_move'])}</b></div>
        </div>
        """
        st.markdown(retrace_html, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)  # 关闭趋势收割 box


if __name__ == "__main__":
    main()

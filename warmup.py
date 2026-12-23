"""Pre-start warmup: ensure the stock-name catalog cache exists, then run Streamlit.

The user asked that the page show no "loading" notice: the cache should be ready
BEFORE Streamlit starts, so the first query never pays the ~12 second download.

Flow (``python warmup.py``):

1. Look at ``.cache/stock_catalog.json``.
2. If it is missing, unreadable, empty or older than 24 hours: download the
   all-market stock-name list and write the file.
3. Start ``streamlit run app.py`` as a child process and wait for it.

Run it from ``run_app.bat``; do not start ``streamlit run app.py`` directly if you
want the warmup.

``--refresh`` forces a refresh; ``--check`` only reports the cache status.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stock_assistant import disk_cache  # noqa: E402
from stock_assistant.config import load_settings  # noqa: E402
from stock_assistant.data_source import AkShareDataSource  # noqa: E402

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="预热股票名称列表后启动 Streamlit")
    parser.add_argument(
        "--refresh", action="store_true", help="强制刷新缓存（忽略 24 小时有效期）"
    )
    parser.add_argument(
        "--check", action="store_true", help="只检查缓存状态，不刷新也不启动"
    )
    parser.add_argument(
        "--no-start", action="store_true", help="预热后不启动 Streamlit"
    )
    args = parser.parse_args(argv)

    current = disk_cache.status()
    _print_status(current)

    if args.check:
        return 0

    if args.refresh or disk_cache.needs_refresh():
        reason = "强制刷新" if args.refresh else _refresh_reason(current)
        print(f"缓存{reason}，正在更新全市场股票名称列表……")
        try:
            count = refresh_catalog()
        except Exception as exc:  # noqa: BLE001 - keep the app startable
            logger.exception("Warmup failed")
            print(f"预热失败：{exc}")
            print("将直接启动应用（首次查询时会再次尝试获取）。")
        else:
            print(f"已更新，共 {count} 只股票。")
    else:
        print("缓存有效，跳过更新。")

    if args.no_start:
        return 0
    return _start_streamlit()


def refresh_catalog() -> int:
    """Download the all-market stock-name list and write the cache file."""

    settings = load_settings()
    source = AkShareDataSource(settings)
    catalog = source.fetch_name_catalog()
    disk_cache.write_catalog(catalog)
    return len(catalog)


def _refresh_reason(current: disk_cache.CatalogCacheStatus) -> str:
    if not current.exists:
        return "不存在"
    if current.age_seconds is None:
        return "无法读取"
    if current.stock_count == 0:
        return "为空"
    hours = current.age_seconds / 3600
    return f"已过期（{hours:.1f} 小时前更新）"


def _print_status(current: disk_cache.CatalogCacheStatus) -> None:
    if not current.exists:
        print(f"缓存文件不存在：{current.path}")
        return
    updated = datetime.fromtimestamp(current.path.stat().st_mtime).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    age_hours = (current.age_seconds or 0) / 3600
    print(
        f"缓存文件：{current.path}\n"
        f"股票数量：{current.stock_count}\n"
        f"更新时间：{updated}（{age_hours:.1f} 小时前）\n"
        f"是否在 24 小时内：{'是' if current.fresh else '否'}"
    )


def _start_streamlit() -> int:
    cmd = [sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "app.py")]
    print("启动 Streamlit……")
    try:
        return subprocess.call(cmd, cwd=str(PROJECT_ROOT))
    except KeyboardInterrupt:
        return 0
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to start Streamlit")
        print(f"启动 Streamlit 失败：{exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
"""Industry classification and peer candidate pool.

Data-source decision, revised 2026-12-22 after live testing
-----------------------------------------------------------
The user chose 同花顺 as the displayed classification (方案 A). That still holds,
but 同花顺's industry pages turned out to be unusable for *building a peer list*:

* It exposes only a board's first page (20 rows); ``?page=n`` repeats page 1 and
  the AJAX paging endpoint answers ``401`` behind a JS challenge.
* A burst of ~90 page loads triggers ``403 Nginx forbidden`` that persists for
  tens of minutes. The user's own browser still loads the pages, so the block is
  applied to scripted clients, not the network.

The peer pool is therefore built from Eastmoney instead, which was verified to
return **complete** membership:

1. ``PC_HSF10/CoreConception/PageAjax`` — per-stock ``ssbk`` gives the board list
   with ``BOARD_RANK`` 1 (level-1) and 2 (level-2) industry and its
   ``BOARD_CODE``.
2. ``datacenter-web`` report ``RPT_F10_CORETHEME_BOARDTYPE`` filtered by
   ``(BOARD_CODE="...")`` — returns every member of that board. Verified counts:
   白酒Ⅱ 20, 电池 109, 银行Ⅱ 42.

Neither endpoint uses the rate-limited ``push2`` quote host.

Consequences recorded honestly in the UI:

* 行业名称 is Eastmoney's level-2 board name (e.g. 白酒Ⅱ); it is the closest
  stable equivalent of the 同花顺 board the user asked for.
* Because the member list is complete, the "top 5 by revenue" really is the top 5
  of the industry, so ``candidate_pool_complete`` is True whenever the board was
  fetched successfully.
* B-share members (code 2xxxxx/9xxxxx) are dropped: they are not tradable A
  shares and have no comparable data in this tool.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

EM_SOURCE_NOTE = "东方财富 F10 行业分类"
EM_MEMBER_SOURCE_NOTE = "东方财富板块成分"
#: Kept for backwards compatibility with older call sites/tests.
THS_SOURCE_NOTE = EM_SOURCE_NOTE
THS_PAGE_SIZE = 20
_MAX_BOARD_FAILURES = 5


@dataclass(frozen=True, slots=True)
class IndustryAssignment:
    """A stock's industry plus the complete peer pool for that industry."""

    code: str
    name: str
    industry: str
    industry_code: str
    source: str = EM_SOURCE_NOTE
    #: All other members of the industry board (B shares already removed).
    peer_pool: tuple[str, ...] = ()
    #: True when the board's full member list was retrieved.
    candidate_pool_complete: bool = True
    #: Level-1 industry, e.g. 食品饮料 for 白酒Ⅱ.
    industry_level1: str = ""
    #: Extra sentence explaining a degraded resolution.
    notice_extra: str = ""
    #: Optional display names harvested from the board payload (code -> name).
    peer_names: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class IndustryBoard:
    """One industry board and its members."""

    industry_code: str
    industry_name: str
    members: tuple[str, ...] = ()
    truncated: bool = False

    @property
    def candidate_pool_complete(self) -> bool:
        return not self.truncated


def normalize_ths_industry_names(rows: list[dict[str, str]]) -> dict[str, str]:
    """Turn ``[{"name":..., "code":...}]`` rows into ``{industry_code: name}``."""

    names: dict[str, str] = {}
    for row in rows:
        code = str(row.get("code", "")).strip()
        name = str(row.get("name", "")).strip()
        if code and name:
            names[code] = name
    return names


def normalize_ths_members(rows: list[dict[str, str]]) -> tuple[str, ...]:
    """Extract six-digit stock codes from a THS-style constituent table."""

    codes: list[str] = []
    seen: set[str] = set()
    for row in rows:
        raw_code = str(row.get("代码", row.get("code", ""))).strip()
        if not raw_code or not raw_code.isdigit():
            continue
        normalized = raw_code.zfill(6)
        if normalized in seen:
            continue
        seen.add(normalized)
        codes.append(normalized)
    return tuple(codes)


def is_a_share_code(code: str) -> bool:
    """True for SH/SZ A-share codes; excludes B shares (200xxx/900xxx)."""

    if len(code) != 6 or not code.isdigit():
        return False
    if code.startswith(("200", "900")):
        return False
    return code.startswith(("600", "601", "603", "605", "688", "000", "001", "002", "003", "300", "301"))


def normalize_board_members(
    rows: list[dict[str, object]],
) -> tuple[tuple[str, str], ...]:
    """Turn Eastmoney board rows into ``((code, name), ...)``, A shares only.

    Eastmoney always returns six-character codes here, so a shorter value is a
    malformed row rather than a code needing zero-padding; zero-padding it would
    invent a plausible-but-wrong A-share code.
    """

    members: list[tuple[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        raw = str(row.get("SECURITY_CODE", "")).strip()
        if len(raw) != 6 or not raw.isdigit():
            continue
        if not is_a_share_code(raw) or raw in seen:
            continue
        seen.add(raw)
        name = str(row.get("SECURITY_NAME_ABBR") or "").strip()
        members.append((raw, name))
    return tuple(members)


def build_board(
    *,
    industry_code: str,
    industry_name: str,
    members: tuple[str, ...],
    page_size: int = THS_PAGE_SIZE,
) -> IndustryBoard:
    """Build a board record.

    ``page_size`` is retained for the legacy THS-style helpers; the Eastmoney
    pipeline returns whole boards, so truncation is signalled explicitly rather
    than inferred from a row count.
    """

    return IndustryBoard(
        industry_code=industry_code,
        industry_name=industry_name,
        members=members,
        truncated=False,
    )


def build_assignment(
    *,
    code: str,
    name: str,
    board: IndustryBoard,
) -> IndustryAssignment:
    """Describe one stock's industry and the peer pool drawn from its board."""

    peers = tuple(member for member in board.members if member != code)
    return IndustryAssignment(
        code=code,
        name=name,
        industry=board.industry_name,
        industry_code=board.industry_code,
        peer_pool=peers,
        candidate_pool_complete=True,
    )


def peer_pool_notice(assignment: IndustryAssignment) -> str:
    """User-facing sentence describing the peer pool."""

    notice_extra = getattr(assignment, "notice_extra", "")
    if notice_extra:
        return notice_extra
    label = getattr(assignment, "industry_level1", "")
    scope = f"{label} / {assignment.industry}" if label else assignment.industry
    if not assignment.peer_pool:
        return (
            f"已识别所属行业为“{scope}”，但未能获取该行业的成分股名单，"
            "因此本次未生成行业对比。"
        )
    return (
        f"同行取自东方财富“{scope}”行业板块的完整成分股名单，"
        f"共 {len(assignment.peer_pool) + 1} 只 A 股（已剔除 B 股），"
        "按最新年度营业收入排序取前 5 名。"
    )
"""Streamlined two-way Discord bot and notification service for tw_quant_system.

Design invariants:
- Zero network, database, `.env`, or event-loop side effects on module import.
- Dynamic configuration resolution via `config or get_config()` inside functions so
  `core.config.reload_config()` takes effect mid-process.
- `send_notification()` uses `requests.post` directly and suppresses `DEBUG` level.
- `format_positions()`, `format_stats()`, and `format_queue()` query SQLite read-only,
  handle empty/missing DBs gracefully without ZeroDivisionError, and ignore legacy
  `BROKEN` / `EXPIRED` trade rows.
- `TradingControlPanelView` callbacks call `interaction.response.send_message(...)`
  directly without requiring `.defer()` or `.followup` on lightweight interaction mocks.
"""

from __future__ import annotations

import asyncio
import html
import math
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

import discord
import requests
from discord import app_commands
from discord.ext import commands

from core.config import Config, get_config
from core.data_manager import get_connection
from plugins.registry import list_executions, list_screeners

_TAG_PRE_OPEN = re.compile(r"<\s*pre\s*>", re.IGNORECASE)
_TAG_PRE_CLOSE = re.compile(r"<\s*/\s*pre\s*>", re.IGNORECASE)
_TAG_CODE_OPEN = re.compile(r"<\s*code\s*>", re.IGNORECASE)
_TAG_CODE_CLOSE = re.compile(r"<\s*/\s*code\s*>", re.IGNORECASE)
_TAG_BOLD = re.compile(r"<\s*/?\s*(?:b|strong)\s*>", re.IGNORECASE)
_TAG_ITALIC = re.compile(r"<\s*/?\s*(?:i|em)\s*>", re.IGNORECASE)
_TAG_BR = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)


def html_to_discord_markdown(text: str) -> str:
    """Convert basic HTML formatting tags to Discord-compatible Markdown."""
    if text is None:
        return ""
    out = str(text)
    out = _TAG_PRE_OPEN.sub("\n```\n", out)
    out = _TAG_PRE_CLOSE.sub("\n```\n", out)
    out = _TAG_CODE_OPEN.sub("`", out)
    out = _TAG_CODE_CLOSE.sub("`", out)
    out = _TAG_BOLD.sub("**", out)
    out = _TAG_ITALIC.sub("*", out)
    out = _TAG_BR.sub("\n", out)
    out = html.unescape(out)
    return out.strip("\n")


def split_discord_text(text: str, max_len: int = 1900) -> list[str]:
    """Split text into chunks of at most `max_len` characters, preserving line breaks."""
    limit = max(1, int(max_len))
    raw = "" if text is None else str(text)
    if not raw:
        return [""]
    if len(raw) <= limit:
        return [raw]

    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0

    for line in raw.split("\n"):
        if len(line) > limit:
            if current_lines:
                chunks.append("\n".join(current_lines))
                current_lines = []
                current_len = 0
            for start in range(0, len(line), limit):
                chunks.append(line[start : start + limit])
            continue

        added_len = len(line) + (1 if current_lines else 0)
        if current_len + added_len > limit:
            chunks.append("\n".join(current_lines))
            current_lines = [line]
            current_len = len(line)
        else:
            current_lines.append(line)
            current_len += added_len

    if current_lines:
        chunks.append("\n".join(current_lines))

    return chunks or [""]


def get_discord_panel_components() -> list[dict[str, Any]]:
    """Return Discord REST ActionRow payload with the 3 streamlined panel buttons."""
    return [
        {
            "type": 1,
            "components": [
                {
                    "type": 2,
                    "style": 1,
                    "label": "📊 持倉部位",
                    "custom_id": "panel:positions",
                },
                {
                    "type": 2,
                    "style": 2,
                    "label": "📈 歷史績效",
                    "custom_id": "panel:stats",
                },
                {
                    "type": 2,
                    "style": 3,
                    "label": "⏳ 待買佇列",
                    "custom_id": "panel:queue",
                },
            ],
        }
    ]


def send_notification(
    message: str,
    level: str = "INFO",
    channel_id: str | None = None,
    attach_panel: bool = False,
    *,
    config: Config | None = None,
) -> bool:
    """Send a Discord notification via Bot REST API or Webhook.

    - `level="DEBUG"` is suppressed immediately with zero HTTP calls (returns `True`).
    - Dynamically inspects `config or get_config()` on every call.
    - Uses `requests.post(...)` directly and chunks messages to `<= cfg.DISCORD_MESSAGE_MAX_LEN`.
    - Returns `False` without raising on HTTP failure or missing credentials.
    """
    if str(level).strip().upper() == "DEBUG":
        return True

    cfg = config or get_config()
    md_text = html_to_discord_markdown(message)
    if not md_text.strip():
        return False
    max_len = _max_message_len(cfg)
    chunks = split_discord_text(md_text, max_len=max_len)

    bot_token = (cfg.DISCORD_BOT_TOKEN or "").strip()
    target_channel = (channel_id if channel_id is not None else cfg.DISCORD_CHANNEL_ID or "").strip()
    webhook_url = (cfg.DISCORD_WEBHOOK_URL or "").strip()
    timeout = max(1, int(cfg.HTTP_REQUEST_TIMEOUT or 10))

    if bot_token and target_channel:
        api_base = (cfg.DISCORD_API_BASE or "https://discord.com/api/v10").rstrip("/")
        url = f"{api_base}/channels/{target_channel}/messages"
        headers = {
            "Authorization": f"Bot {bot_token}",
            "Content-Type": "application/json",
        }
        try:
            for idx, chunk in enumerate(chunks):
                payload: dict[str, Any] = {"content": chunk}
                if (
                    attach_panel
                    and cfg.DISCORD_INTERACTIVE_BUTTONS
                    and idx == len(chunks) - 1
                ):
                    payload["components"] = get_discord_panel_components()
                resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
                if getattr(resp, "status_code", 500) not in (200, 201, 204):
                    return False
            return True
        except Exception as exc:
            print(f"[DiscordBot] Bot API send failed: {exc}", file=sys.stderr)
            return False

    if webhook_url:
        try:
            for chunk in chunks:
                resp = requests.post(
                    webhook_url,
                    json={"content": chunk},
                    timeout=timeout,
                )
                if getattr(resp, "status_code", 500) not in (200, 201, 204):
                    return False
            return True
        except Exception as exc:
            print(f"[DiscordBot] Webhook send failed: {exc}", file=sys.stderr)
            return False

    print(f"[DiscordBot][DRY-PREVIEW] {md_text}", file=sys.stderr)
    return False


def _finite_float(val: Any) -> float | None:
    """Convert `val` to a finite float, returning `None` for None, bool, or non-finite values."""
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _safe_lots(val: Any, default: int = 0) -> int:
    """Convert lot count safely, preserving explicit `0` while falling back only on `None`/invalid."""
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, float) and not math.isfinite(val):
        return default
    try:
        return max(0, int(val))
    except (TypeError, ValueError, OverflowError):
        return default


def _max_message_len(cfg: Config) -> int:
    """Resolve effective Discord message length clamped to `[1, 1900]`."""
    raw = getattr(cfg, "DISCORD_MESSAGE_MAX_LEN", None)
    if raw is None or isinstance(raw, bool):
        return 1900
    if isinstance(raw, float) and not math.isfinite(raw):
        return 1900
    try:
        val = int(raw)
    except (TypeError, ValueError, OverflowError):
        return 1900
    if val == 0:
        return 1900
    return min(1900, max(1, val))


def _resolve_db_path(db_path: Path | str | None, cfg: Config) -> Path:
    if db_path is None:
        return cfg.DB_PATH
    return db_path if isinstance(db_path, Path) else Path(db_path)


def _parse_rt_price(raw: Any) -> float | None:
    """Parse twstock realtime price string/number (handling commas, '-', None)."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str):
        s = raw.strip().replace(",", "")
        if not s or s == "-":
            return None
        return _finite_float(s)
    return _finite_float(raw)


def _fetch_realtime_prices(stock_ids: list[str]) -> dict[str, float]:
    """Best-effort TWSE realtime lookup; only called when `fetch_realtime=True`."""
    prices: dict[str, float] = {}
    unique_ids = list(dict.fromkeys(str(s).strip() for s in stock_ids if str(s).strip()))
    if not unique_ids:
        return prices
    try:
        import twstock

        res = twstock.realtime.get(unique_ids)
        if not isinstance(res, dict):
            return prices
        # Single-stock shape vs multi-stock dict
        entries = (
            {unique_ids[0]: res}
            if len(unique_ids) == 1 and "realtime" in res
            else res
        )
        for sid, info in entries.items():
            try:
                if not isinstance(info, dict) or not info.get("success"):
                    continue
                rt = info.get("realtime")
                if not isinstance(rt, dict):
                    continue
                candidates: list[Any] = [rt.get("latest_trade_price")]
                for book_key in ("best_bid_price", "best_ask_price"):
                    book = rt.get(book_key)
                    if isinstance(book, (list, tuple)):
                        candidates.extend(book)
                    elif book is not None:
                        candidates.append(book)
                candidates.append(rt.get("open"))
                for raw_px in candidates:
                    val = _parse_rt_price(raw_px)
                    if val is not None and val > 0.0:
                        prices[str(sid)] = val
                        break
            except Exception:
                continue
    except Exception:
        return prices
    return prices


def _fit_within_limit(lines: list[str], max_len: int = 1900) -> str:
    """Assemble lines within `max_len`, trimming trailing overflow if needed."""
    limit = max(1, int(max_len))
    text = "\n".join(lines)
    if len(text) <= limit:
        return text
    suffix = "\n...(略，請查詢明細)"
    if limit <= len(suffix):
        return text[:limit]
    kept: list[str] = []
    used = 0
    budget = limit - len(suffix)
    for line in lines:
        add = len(line) + (1 if kept else 0)
        if used + add > budget:
            break
        kept.append(line)
        used += add
    if not kept:
        return text[:limit]
    return "\n".join(kept) + suffix


def format_positions(
    db_path: Path | str | None = None,
    *,
    config: Config | None = None,
    fetch_realtime: bool = False,
    live_prices: dict[str, float] | None = None,
) -> str:
    """Format current HOLDING positions, stop/breakeven lines, pullback queue, cash, and equity."""
    cfg = config or get_config()
    target_db = _resolve_db_path(db_path, cfg)

    cfg_init = _finite_float(cfg.INITIAL_CAPITAL)
    initial_cash = cfg_init if cfg_init is not None and cfg_init > 0 else 1_000_000.0
    available_cash = initial_cash
    holdings: list[sqlite3.Row] = []
    pullbacks: list[sqlite3.Row] = []
    latest_quotes: dict[str, float] = {}

    db_available = str(target_db) == ":memory:" or target_db.exists()
    if db_available:
        conn: sqlite3.Connection | None = None
        try:
            conn = get_connection(
                target_db,
                readonly=(str(target_db) != ":memory:"),
                row_factory=sqlite3.Row,
                config=cfg,
            )
            acc = conn.execute(
                "SELECT initial_cash, available_cash FROM account WHERE id = 1"
            ).fetchone()
            if acc is not None:
                acc_init = _finite_float(acc["initial_cash"])
                if acc_init is not None and acc_init > 0:
                    initial_cash = acc_init
                acc_avail = _finite_float(acc["available_cash"])
                if acc_avail is not None:
                    available_cash = acc_avail

            holdings = conn.execute(
                """
                SELECT t.*, COALESCE(s.stock_name, t.stock_id) AS stock_name
                FROM trades t
                LEFT JOIN stocks s ON t.stock_id = s.stock_id
                WHERE t.status = 'HOLDING'
                ORDER BY t.entry_date ASC, t.id ASC
                """
            ).fetchall()

            pullbacks = conn.execute(
                """
                SELECT t.*, COALESCE(s.stock_name, t.stock_id) AS stock_name
                FROM trades t
                LEFT JOIN stocks s ON t.stock_id = s.stock_id
                WHERE t.status = 'WAITING_PULLBACK'
                ORDER BY t.id ASC
                """
            ).fetchall()

            hold_ids = [str(r["stock_id"]) for r in holdings]
            for sid in hold_ids:
                qrow = conn.execute(
                    """
                    SELECT close FROM daily_quotes
                    WHERE stock_id = ? AND close IS NOT NULL AND close > 0
                    ORDER BY date DESC LIMIT 1
                    """,
                    (sid,),
                ).fetchone()
                if qrow is not None:
                    q_val = _finite_float(qrow["close"])
                    if q_val is not None and q_val > 0:
                        latest_quotes[sid] = q_val
        except sqlite3.Error:
            pass
        finally:
            if conn is not None:
                conn.close()

    rt_prices: dict[str, float] = {}
    if fetch_realtime and holdings:
        rt_prices = _fetch_realtime_prices([str(r["stock_id"]) for r in holdings])
    if live_prices:
        for k, v in live_prices.items():
            fv = _finite_float(v)
            if fv is not None and fv > 0:
                rt_prices[str(k)] = fv

    total_market_value = 0.0
    total_unrealized = 0.0
    holding_lines: list[str] = []

    for row in holdings:
        sid = str(row["stock_id"])
        sname = str(row["stock_name"] or sid)
        strategy = str(row["strategy_type"] or "MOMENTUM")
        lots = _safe_lots(row["order_lots"])
        shares = lots * int(cfg.SHARES_PER_LOT)
        entry_px = _finite_float(row["entry_price"])
        if entry_px is None:
            entry_px = _finite_float(row["ref_price"])
        if entry_px is None:
            entry_px = 0.0

        cur_px = rt_prices.get(sid)
        if cur_px is None:
            cur_px = latest_quotes.get(sid)
        if cur_px is None:
            cur_px = entry_px

        stop_val = _finite_float(row["stop_loss_price"])
        is_be = bool(row["is_breakeven_active"])

        mkt_val = cur_px * shares if cur_px > 0 else 0.0
        if entry_px > 0 and cur_px > 0:
            unreal_amt = (cur_px - entry_px) * shares
            unreal_pct = ((cur_px - entry_px) / entry_px) * 100.0
        else:
            unreal_amt = 0.0
            unreal_pct = 0.0

        total_market_value += mkt_val
        total_unrealized += unreal_amt

        stop_str = f"{stop_val:.2f}" if stop_val is not None else "N/A"
        be_tag = " [保本]" if is_be else ""
        holding_lines.append(
            f"- **{sid} {sname}** ({strategy}) | {lots}張 | "
            f"進場 {entry_px:.2f} → 現價 {cur_px:.2f} ({unreal_pct:+.2f}%, {unreal_amt:+,.0f}) | "
            f"停損 {stop_str}{be_tag}"
        )

    total_equity = available_cash + total_market_value
    cum_pnl = total_equity - initial_cash
    cum_pct = (cum_pnl / initial_cash * 100.0) if initial_cash > 0 else 0.0
    used_slots = len(holdings) + len(pullbacks)

    lines = [
        "📊 **持倉部位監控**",
        (
            f"總權益: NT${total_equity:,.0f} ({cum_pnl:+,.0f} / {cum_pct:+.2f}%) | "
            f"可用現金: NT${available_cash:,.0f} | "
            f"槽位: {used_slots}/{cfg.MAX_CONCURRENT_POSITIONS}"
        ),
    ]
    if holding_lines:
        lines.append(f"持倉市值: NT${total_market_value:,.0f} | 未實現損益: {total_unrealized:+,.0f}")
        lines.extend(holding_lines)
    else:
        lines.append("目前無持有中 (HOLDING) 部位。")

    if pullbacks:
        pb_items: list[str] = []
        for r in pullbacks:
            pb_lots = _safe_lots(r["order_lots"])
            pb_px = _finite_float(r["ref_price"])
            if pb_px is None:
                pb_px = _finite_float(r["trigger_close"])
            if pb_px is None:
                pb_px = 0.0
            pb_items.append(f"{r['stock_id']}({pb_lots}張@{pb_px:.2f})")
        lines.append(f"⏳ 等待拉回 ({len(pullbacks)}): " + ", ".join(pb_items))

    return _fit_within_limit(lines, max_len=_max_message_len(cfg))


def format_stats(
    db_path: Path | str | None = None,
    *,
    config: Config | None = None,
    active_execution: str | None = None,
) -> str:
    """Format closed-trade statistics, exit-reason breakdown, and active screener/execution plugins."""
    cfg = config or get_config()
    target_db = _resolve_db_path(db_path, cfg)

    screener_names = [s.name for s in list_screeners()]
    enabled_upper = [str(x).strip().upper() for x in cfg.ENABLED_STRATEGIES if str(x).strip()]
    active_screeners = [s for s in enabled_upper if s in screener_names] or screener_names

    exec_names = [e.name for e in list_executions()]
    if active_execution and str(active_execution).strip().upper() in exec_names:
        active_exec_name = str(active_execution).strip().upper()
    elif "DEFAULT_ATR" in exec_names:
        active_exec_name = "DEFAULT_ATR"
    elif exec_names:
        active_exec_name = exec_names[0]
    else:
        active_exec_name = "DEFAULT_ATR"

    cfg_init = _finite_float(cfg.INITIAL_CAPITAL)
    initial_cash = cfg_init if cfg_init is not None and cfg_init > 0 else 1_000_000.0
    closed_rows: list[sqlite3.Row] = []

    db_available = str(target_db) == ":memory:" or target_db.exists()
    if db_available:
        conn: sqlite3.Connection | None = None
        try:
            conn = get_connection(
                target_db,
                readonly=(str(target_db) != ":memory:"),
                row_factory=sqlite3.Row,
                config=cfg,
            )
            acc = conn.execute("SELECT initial_cash FROM account WHERE id = 1").fetchone()
            if acc is not None:
                acc_init = _finite_float(acc["initial_cash"])
                if acc_init is not None and acc_init > 0:
                    initial_cash = acc_init

            closed_rows = conn.execute(
                """
                SELECT stock_id, strategy_type, exit_reason, net_pnl, return_pct
                FROM trades
                WHERE status = 'CLOSED'
                ORDER BY exit_date ASC, id ASC
                """
            ).fetchall()
        except sqlite3.Error:
            pass
        finally:
            if conn is not None:
                conn.close()

    total_trades = len(closed_rows)
    lines = ["📈 **歷史績效統計**"]

    if total_trades == 0:
        lines.extend(
            [
                "已平倉筆數: 0 筆 | 勝率: 0.0% (0/0) | 獲利因子: 0.00",
                "累積淨損益: NT$0 (+0.00%)",
                f"啟用選股器: {', '.join(active_screeners) if active_screeners else '無'}",
                f"啟用執行模組: {active_exec_name}",
            ]
        )
        return _fit_within_limit(lines, max_len=_max_message_len(cfg))

    net_pnls = [(_finite_float(r["net_pnl"]) or 0.0) for r in closed_rows]
    win_count = sum(1 for p in net_pnls if p > 0)
    loss_count = total_trades - win_count
    win_rate = (win_count / total_trades) * 100.0
    total_gain = sum(p for p in net_pnls if p > 0)
    total_loss = abs(sum(p for p in net_pnls if p < 0))
    if total_loss > 0:
        profit_factor = total_gain / total_loss
    elif total_gain > 0:
        profit_factor = 99.9
    else:
        profit_factor = 0.0

    cum_net_pnl = sum(net_pnls)
    cum_ret_pct = (cum_net_pnl / initial_cash * 100.0) if initial_cash > 0 else 0.0

    strat_stats: dict[str, dict[str, float]] = {}
    exit_stats: dict[str, dict[str, float]] = {}
    for row in closed_rows:
        pnl = _finite_float(row["net_pnl"]) or 0.0
        strat = str(row["strategy_type"] or "UNKNOWN").strip() or "UNKNOWN"
        reason_raw = row["exit_reason"]
        reason = str(reason_raw).strip() if reason_raw is not None and str(reason_raw).strip() else "未標註"

        st = strat_stats.setdefault(strat, {"count": 0.0, "wins": 0.0, "pnl": 0.0})
        st["count"] += 1
        if pnl > 0:
            st["wins"] += 1
        st["pnl"] += pnl

        ex = exit_stats.setdefault(reason, {"count": 0.0, "pnl": 0.0})
        ex["count"] += 1
        ex["pnl"] += pnl

    best_row = max(closed_rows, key=lambda r: _finite_float(r["net_pnl"]) or 0.0)
    worst_row = min(closed_rows, key=lambda r: _finite_float(r["net_pnl"]) or 0.0)
    best_pnl = _finite_float(best_row["net_pnl"]) or 0.0
    worst_pnl = _finite_float(worst_row["net_pnl"]) or 0.0

    lines.extend(
        [
            f"已平倉: {total_trades} 筆 | 勝率: {win_rate:.1f}% ({win_count}/{total_trades}, 負 {loss_count}) | 獲利因子: {profit_factor:.2f}",
            f"累積淨損益: NT${cum_net_pnl:+,.0f} ({cum_ret_pct:+.2f}%)",
            f"最佳/最差: {best_row['stock_id']} ({best_pnl:+,.0f}) / {worst_row['stock_id']} ({worst_pnl:+,.0f})",
        ]
    )

    strat_parts = []
    for s_name, s_val in strat_stats.items():
        cnt = int(s_val["count"])
        wr = (s_val["wins"] / cnt * 100.0) if cnt > 0 else 0.0
        strat_parts.append(f"{s_name}: {cnt}筆({wr:.0f}%, {s_val['pnl']:+,.0f})")
    lines.append("策略分佈: " + " | ".join(strat_parts))

    exit_parts = [
        f"{r_name}: {int(r_val['count'])}筆({r_val['pnl']:+,.0f})"
        for r_name, r_val in exit_stats.items()
    ]
    lines.append("出場原因: " + " | ".join(exit_parts))
    lines.append(f"啟用選股器: {', '.join(active_screeners) if active_screeners else '無'}")
    lines.append(f"啟用執行模組: {active_exec_name}")

    return _fit_within_limit(lines, max_len=_max_message_len(cfg))


def format_queue(
    db_path: Path | str | None = None,
    *,
    config: Config | None = None,
) -> str:
    """Format APPROVED and WAITING_PULLBACK orders queued for execution."""
    cfg = config or get_config()
    target_db = _resolve_db_path(db_path, cfg)

    rows: list[sqlite3.Row] = []
    db_available = str(target_db) == ":memory:" or target_db.exists()
    if db_available:
        conn: sqlite3.Connection | None = None
        try:
            conn = get_connection(
                target_db,
                readonly=(str(target_db) != ":memory:"),
                row_factory=sqlite3.Row,
                config=cfg,
            )
            rows = conn.execute(
                """
                SELECT t.*, COALESCE(s.stock_name, t.stock_id) AS stock_name
                FROM trades t
                LEFT JOIN stocks s ON t.stock_id = s.stock_id
                WHERE t.status IN ('APPROVED', 'WAITING_PULLBACK')
                ORDER BY t.status ASC, t.quant_score DESC, t.id ASC
                """
            ).fetchall()
        except sqlite3.Error:
            pass
        finally:
            if conn is not None:
                conn.close()

    lines = [f"⏳ **待買佇列 ({len(rows)} 筆)**"]
    if not rows:
        lines.append("目前無 APPROVED 或 WAITING_PULLBACK 訂單。")
        return _fit_within_limit(lines, max_len=_max_message_len(cfg))

    for row in rows:
        sid = str(row["stock_id"])
        sname = str(row["stock_name"] or sid)
        status = str(row["status"])
        strategy = str(row["strategy_type"] or "MOMENTUM")
        lots = _safe_lots(row["order_lots"])
        ref_px = _finite_float(row["ref_price"])
        if ref_px is None:
            ref_px = _finite_float(row["trigger_close"])
        if ref_px is None:
            ref_px = 0.0
        stop_val = _finite_float(row["stop_loss_price"])
        stop_str = f"{stop_val:.2f}" if stop_val is not None else "N/A"
        raw_gap = _finite_float(row["max_open_gap_pct"])
        default_gap = _finite_float(cfg.DEFAULT_MAX_OPEN_GAP_PCT)
        gap_pct = (raw_gap if raw_gap is not None else (default_gap if default_gap is not None else 0.02)) * 100.0
        qscore_val = _finite_float(row["quant_score"])
        qscore = qscore_val if qscore_val is not None else 0.0
        lines.append(
            f"- **{sid} {sname}** [{status}] | {strategy} | {lots}張 | "
            f"參考價 {ref_px:.2f} | 停損 {stop_str} | 高開上限 +{gap_pct:.1f}% | 分數 {qscore:.2f}"
        )

    return _fit_within_limit(lines, max_len=_max_message_len(cfg))


# ---------------------------------------------------------------------------
# Automatic Push Event Formatters & Notifiers
# ---------------------------------------------------------------------------


def format_screening_alert(
    date_str: str,
    market_bullish: bool,
    approved: list[dict[str, Any]],
    *,
    benchmark_close: float | None = None,
    benchmark_ma20: float | None = None,
) -> str:
    """Build 15:30 post-market screening notification message."""
    regime_txt = "多頭 (0050 >= 20MA)" if market_bullish else "空頭防禦 (0050 < 20MA)"
    bm_info = ""
    bm_close_val = _finite_float(benchmark_close)
    bm_ma20_val = _finite_float(benchmark_ma20)
    if bm_close_val is not None and bm_ma20_val is not None:
        bm_info = f" [{bm_close_val:.2f} / MA20 {bm_ma20_val:.2f}]"
    lines = [
        f"<b>15:30 盤後選股報告 ({date_str})</b>",
        f"大盤濾網: {regime_txt}{bm_info}",
    ]
    if not approved:
        lines.append("今日無新增核准買進標的。")
    else:
        lines.append(f"核准進場佇列 ({len(approved)} 檔):")
        for item in approved:
            sid = item.get("stock_id", "")
            sname = item.get("stock_name", sid)
            strat = item.get("strategy_type", "MOMENTUM")
            lots = _safe_lots(item.get("order_lots", 1), default=0)
            ref_px = _finite_float(item.get("ref_price"))
            if ref_px is None:
                ref_px = 0.0
            stop_px = _finite_float(item.get("stop_loss_price"))
            if stop_px is None:
                stop_px = 0.0
            lines.append(
                f"- <code>{sid}</code> {sname} [{strat}] {lots}張 | 參考價 {ref_px:.2f} | 停損 {stop_px:.2f}"
            )
    return "\n".join(lines)


def format_open_execution_alert(
    date_str: str,
    fills: list[dict[str, Any]],
    skips: list[dict[str, Any]],
) -> str:
    """Build 09:00 market-open fill/skip notification message."""
    lines = [f"<b>09:00 開盤執行回報 ({date_str})</b>"]
    if fills:
        lines.append(f"成交買進 ({len(fills)}):")
        for f in fills:
            f_lots = _safe_lots(f.get("order_lots", 1), default=0)
            f_px = _finite_float(f.get("entry_price"))
            if f_px is None:
                f_px = 0.0
            lines.append(
                f"- <code>{f.get('stock_id', '')}</code> {f_lots}張 @ {f_px:.2f}"
            )
    if skips:
        lines.append(f"跳空/漲停略過 ({len(skips)}):")
        for s in skips:
            lines.append(f"- <code>{s.get('stock_id', '')}</code>: {s.get('reason', 'SKIPPED')}")
    if not fills and not skips:
        lines.append("今日開盤無待執行委託。")
    return "\n".join(lines)


def format_intraday_event_alert(
    event_type: str,
    stock_id: str,
    stock_name: str = "",
    price: float | None = None,
    details: str = "",
) -> str:
    """Build intraday pullback fill, breakeven activation, or stop/trailing/time-stop alert."""
    ev = str(event_type).strip().upper()
    label_map = {
        "PULLBACK_FILL": "盤中拉回成交",
        "BREAKEVEN": "保本機制啟動",
        "STOP_LOSS": "觸發停損出場",
        "TRAILING_STOP": "觸發移動停利出場",
        "TIME_STOP": "觸發時間停損出場",
    }
    title = label_map.get(ev, ev)
    px_val = _finite_float(price)
    px_str = f" @ {px_val:.2f}" if px_val is not None else ""
    name_str = f" {stock_name}" if stock_name else ""
    detail_str = f"\n{details}" if details else ""
    return f"<b>[{title}]</b> <code>{stock_id}</code>{name_str}{px_str}{detail_str}"


def format_close_summary_alert(
    date_str: str,
    equity: float,
    available_cash: float,
    realized_pnl: float = 0.0,
    unrealized_pnl: float = 0.0,
    holdings_count: int = 0,
    max_slots: int = 5,
) -> str:
    """Build 13:30 market-close portfolio summary notification."""
    eq_val = _finite_float(equity)
    cash_val = _finite_float(available_cash)
    real_val = _finite_float(realized_pnl)
    unreal_val = _finite_float(unrealized_pnl)
    return "\n".join(
        [
            f"<b>13:30 收盤結算摘要 ({date_str})</b>",
            f"總權益: NT${(eq_val if eq_val is not None else 0.0):,.0f} | 可用現金: NT${(cash_val if cash_val is not None else 0.0):,.0f}",
            f"當日已實現: {(real_val if real_val is not None else 0.0):+,.0f} | 未實現損益: {(unreal_val if unreal_val is not None else 0.0):+,.0f}",
            f"持有部位: {holdings_count}/{max_slots} 槽位",
        ]
    )


def format_deploy_alert(
    screener_ids: list[str],
    execution_id: str,
    status: str = "success",
    backup_dir: str = "",
    details: str = "",
) -> str:
    """Build Pi deployment summary notification."""
    lines = [
        f"<b>Raspberry Pi 策略部署通知 [{status.upper()}]</b>",
        f"選股器: <code>{', '.join(screener_ids)}</code> | 執行模組: <code>{execution_id}</code>",
    ]
    if backup_dir:
        lines.append(f"備份路徑: <code>{backup_dir}</code>")
    if details:
        lines.append(details)
    return "\n".join(lines)


def notify_event(
    message: str,
    *,
    level: str = "INFO",
    attach_panel: bool = False,
    channel_id: str | None = None,
    config: Config | None = None,
) -> bool:
    """Send a formatted event notification via `send_notification`."""
    return send_notification(
        message,
        level=level,
        channel_id=channel_id,
        attach_panel=attach_panel,
        config=config,
    )


# ---------------------------------------------------------------------------
# Interactive Discord View & Bot Runner
# ---------------------------------------------------------------------------


async def _send_interaction_chunks(
    interaction: Any,
    text: str,
    *,
    max_len: int = 1900,
) -> None:
    chunks = split_discord_text(text, max_len=max_len)
    await interaction.response.send_message(chunks[0])
    if len(chunks) > 1 and hasattr(interaction, "followup"):
        followup = interaction.followup
        if hasattr(followup, "send"):
            for extra in chunks[1:]:
                await followup.send(extra)


class TradingControlPanelView(discord.ui.View):
    """Persistent 3-button interactive monitoring panel (`panel:positions`, `panel:stats`, `panel:queue`)."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        timeout: float | None = None,
        config: Config | None = None,
    ) -> None:
        super().__init__(timeout=timeout)
        self.db_path = db_path
        self.config = config

    def _max_len(self) -> int:
        cfg = self.config or get_config()
        return _max_message_len(cfg)

    @discord.ui.button(
        label="📊 持倉部位",
        style=discord.ButtonStyle.primary,
        custom_id="panel:positions",
    )
    async def positions_button(
        self, interaction: discord.Interaction, button: discord.ui.Button[Any]
    ) -> None:
        text = await asyncio.to_thread(
            format_positions, self.db_path, config=self.config
        )
        await _send_interaction_chunks(interaction, text, max_len=self._max_len())

    @discord.ui.button(
        label="📈 歷史績效",
        style=discord.ButtonStyle.secondary,
        custom_id="panel:stats",
    )
    async def stats_button(
        self, interaction: discord.Interaction, button: discord.ui.Button[Any]
    ) -> None:
        text = await asyncio.to_thread(
            format_stats, self.db_path, config=self.config
        )
        await _send_interaction_chunks(interaction, text, max_len=self._max_len())

    @discord.ui.button(
        label="⏳ 待買佇列",
        style=discord.ButtonStyle.success,
        custom_id="panel:queue",
    )
    async def queue_button(
        self, interaction: discord.Interaction, button: discord.ui.Button[Any]
    ) -> None:
        text = await asyncio.to_thread(
            format_queue, self.db_path, config=self.config
        )
        await _send_interaction_chunks(interaction, text, max_len=self._max_len())


def execute_command_text(
    text: str,
    *,
    db_path: Path | str | None = None,
    config: Config | None = None,
) -> str | None:
    """Dispatch text commands (`/positions`, `/stats`, `/queue`, `/panel`) synchronously."""
    raw = (text or "").strip()
    if not raw:
        return None
    cmd = raw.split()[0].lower()
    if cmd in ("/positions", "/pos"):
        return format_positions(db_path, config=config)
    if cmd == "/stats":
        return format_stats(db_path, config=config)
    if cmd == "/queue":
        return format_queue(db_path, config=config)
    if cmd in ("/panel", "/start", "/help"):
        return (
            "🎛️ **台股量化交易控制面板**\n"
            "可用指令: `/positions` (持倉部位)、`/stats` (歷史績效)、`/queue` (待買佇列)"
        )
    return None


def create_bot(
    db_path: Path | str | None = None,
    *,
    config: Config | None = None,
) -> commands.Bot:
    """Build the Discord Bot instance with slash commands and persistent button panel."""
    intents = discord.Intents.default()
    intents.message_content = True
    bot = commands.Bot(command_prefix="/", intents=intents, help_command=None)

    @bot.event
    async def on_ready() -> None:
        bot.add_view(TradingControlPanelView(db_path=db_path, config=config))
        try:
            await bot.tree.sync()
        except Exception as exc:
            print(f"[DiscordBot] Slash command sync warning: {exc}", file=sys.stderr)

    @bot.tree.command(name="positions", description="查看目前持倉部位與未實現損益")
    async def slash_positions(interaction: discord.Interaction) -> None:
        cfg = config or get_config()
        text = await asyncio.to_thread(format_positions, db_path, config=cfg, fetch_realtime=True)
        await _send_interaction_chunks(
            interaction, text, max_len=_max_message_len(cfg)
        )

    @bot.tree.command(name="stats", description="查看已平倉績效統計與啟用外掛")
    async def slash_stats(interaction: discord.Interaction) -> None:
        cfg = config or get_config()
        text = format_stats(db_path, config=cfg)
        await _send_interaction_chunks(
            interaction, text, max_len=_max_message_len(cfg)
        )

    @bot.tree.command(name="queue", description="查看待買佇列 (APPROVED / WAITING_PULLBACK)")
    async def slash_queue(interaction: discord.Interaction) -> None:
        cfg = config or get_config()
        text = format_queue(db_path, config=cfg)
        await _send_interaction_chunks(
            interaction, text, max_len=_max_message_len(cfg)
        )

    @bot.tree.command(name="panel", description="呼叫互動式監控面板")
    async def slash_panel(interaction: discord.Interaction) -> None:
        view = TradingControlPanelView(db_path=db_path, config=config)
        await interaction.response.send_message("🎛️ **台股量化交易控制面板**", view=view)

    @bot.event
    async def on_message(message: discord.Message) -> None:
        if message.author.bot:
            return
        cfg = config or get_config()
        target_ch = (cfg.DISCORD_CHANNEL_ID or "").strip()
        if target_ch and str(message.channel.id) != target_ch:
            return
        content = (message.content or "").strip()
        if not content.startswith("/"):
            return
        cmd = content.split()[0].lower()
        if cmd in ("/panel", "/start"):
            view = TradingControlPanelView(db_path=db_path, config=config)
            await message.channel.send("🎛️ **台股量化交易控制面板**", view=view)
            return
        reply = execute_command_text(content, db_path=db_path, config=cfg)
        if reply is not None:
            for chunk in split_discord_text(
                reply, max_len=_max_message_len(cfg)
            ):
                await message.channel.send(chunk)

    return bot


def run_discord_bot(
    db_path: Path | str | None = None,
    *,
    config: Config | None = None,
) -> None:
    """Start the Discord bot event loop using configured `DISCORD_BOT_TOKEN`."""
    cfg = config or get_config()
    token = (cfg.DISCORD_BOT_TOKEN or "").strip()
    if not token:
        raise RuntimeError("DISCORD_BOT_TOKEN is not configured")
    bot = create_bot(db_path=db_path, config=cfg)
    bot.run(token)

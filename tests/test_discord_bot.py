"""Unit and integration tests for `bot/__init__.py` and `bot/discord_bot.py`."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from bot import (
    TradingControlPanelView,
    execute_command_text,
    format_close_summary_alert,
    format_deploy_alert,
    format_intraday_event_alert,
    format_open_execution_alert,
    format_positions,
    format_queue,
    format_screening_alert,
    format_stats,
    get_discord_panel_components,
    html_to_discord_markdown,
    notify_event,
    send_notification,
    split_discord_text,
)
from core.config import Config, reload_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_bot_import_safe_from_tmp_without_env(tmp_path: Path) -> None:
    """Importing bot and bot.discord_bot from an empty directory without .env must succeed."""
    env = os.environ.copy()
    env.pop("DISCORD_BOT_TOKEN", None)
    env.pop("DISCORD_CHANNEL_ID", None)
    env.pop("DISCORD_WEBHOOK_URL", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); import bot, bot.discord_bot; print('OK')",
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_html_to_discord_markdown_preserves_comparisons() -> None:
    raw = "<b>Fill</b> <i>2330</i> <code>100.5</code> <pre>x &lt; y &amp; z > 0</pre>"
    md = html_to_discord_markdown(raw)
    assert "**Fill**" in md
    assert "*2330*" in md
    assert "`100.5`" in md
    assert "```" in md
    assert "x < y & z > 0" in md


def test_split_discord_text_chunks_lines_and_long_single_line() -> None:
    assert split_discord_text("", max_len=1900) == [""]
    lines = "\n".join(f"Line {i}: 2330 holding status ok" for i in range(160))
    chunks = split_discord_text(lines, max_len=1900)
    assert len(chunks) >= 2
    assert all(len(c) <= 1900 for c in chunks)

    huge_line = "X" * 4200
    hard_chunks = split_discord_text(huge_line, max_len=1900)
    assert [len(c) for c in hard_chunks] == [1900, 1900, 400]


def test_get_discord_panel_components_has_three_streamlined_buttons() -> None:
    components = get_discord_panel_components()
    assert len(components) == 1
    buttons = components[0]["components"]
    assert [b["custom_id"] for b in buttons] == [
        "panel:positions",
        "panel:stats",
        "panel:queue",
    ]


def test_send_notification_debug_suppressed_and_dynamic_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    next_status = 200

    class _Resp:
        def __init__(self, status: int) -> None:
            self.status_code = status

    def _fake_post(url: str, **kwargs: Any) -> _Resp:
        calls.append({"url": url, "kwargs": kwargs})
        return _Resp(next_status)

    import requests

    monkeypatch.setattr(requests, "post", _fake_post)
    monkeypatch.setenv("DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "bot-tok")
    monkeypatch.setenv("DISCORD_CHANNEL_ID", "123456")
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.com/api/webhooks/fallback")
    reload_config(env_path=tmp_path / ".noenv")

    # 1. DEBUG level makes zero HTTP calls
    assert send_notification("debug trace", level="DEBUG") is True
    assert calls == []

    # 2. Long message with attach_panel=True attaches panel only on last chunk
    long_msg = "<b>Header</b>\n" + ("2330 signal line\n" * 200)
    assert send_notification(long_msg, level="INFO", attach_panel=True) is True
    assert len(calls) >= 2
    assert all(len(c["kwargs"]["json"]["content"]) <= 1900 for c in calls)
    assert "components" not in calls[0]["kwargs"]["json"]
    assert "components" in calls[-1]["kwargs"]["json"]
    assert calls[0]["kwargs"]["headers"]["Authorization"] == "Bot bot-tok"

    # 3. HTTP 500 error returns False and does NOT fall back to webhook
    calls.clear()
    next_status = 500
    assert send_notification("alert fail", level="WARNING") is False
    assert len(calls) == 1
    assert "webhooks/fallback" not in calls[0]["url"]

    # 4. Webhook used when Bot token/channel absent
    calls.clear()
    next_status = 204
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "")
    monkeypatch.setenv("DISCORD_CHANNEL_ID", "")
    reload_config(env_path=tmp_path / ".noenv")
    assert send_notification("webhook ok", level="INFO") is True
    assert len(calls) == 1
    assert calls[0]["url"] == "https://discord.com/api/webhooks/fallback"

    # 5. Missing all credentials returns False with 0 HTTP calls
    calls.clear()
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "")
    reload_config(env_path=tmp_path / ".noenv")
    assert send_notification("no creds", level="INFO") is False
    assert calls == []


def test_formatters_on_empty_and_missing_db(tmp_db_path: Path, tmp_path: Path, isolated_config: Config) -> None:
    p_empty = format_positions(tmp_db_path, config=isolated_config)
    s_empty = format_stats(tmp_db_path, config=isolated_config)
    q_empty = format_queue(tmp_db_path, config=isolated_config)

    assert "1,000,000" in p_empty
    assert "0 筆" in s_empty
    assert "MOMENTUM" in s_empty
    assert "DEFAULT_ATR" in s_empty
    assert "0 筆" in q_empty

    missing = tmp_path / "does_not_exist.db"
    assert isinstance(format_positions(missing, config=isolated_config), str)
    assert isinstance(format_stats(missing, config=isolated_config), str)
    assert isinstance(format_queue(missing, config=isolated_config), str)
    assert not missing.exists()


def test_formatters_with_holdings_legacy_rows_chinese_exit_reasons_and_queue(
    tmp_db_path: Path, isolated_config: Config
) -> None:
    conn = sqlite3.connect(str(tmp_db_path))
    with conn:
        conn.execute("UPDATE account SET initial_cash = 1000000.0, available_cash = 780000.0 WHERE id = 1")
        conn.execute(
            "INSERT OR IGNORE INTO stocks (stock_id, stock_name) VALUES ('2330', '台積電'), ('2317', '鴻海'), ('2603', '長榮'), ('2454', '聯發科')"
        )
        # Legacy ignored rows
        conn.execute(
            "INSERT INTO trades (stock_id, status, trigger_date, ref_price, stop_loss_price, order_lots, strategy_type, exit_reason) "
            "VALUES ('2317', 'BROKEN', '2026-10-01', 150.0, 140.0, 1, 'MOMENTUM', '系統中斷')"
        )
        conn.execute(
            "INSERT INTO trades (stock_id, status, trigger_date, ref_price, stop_loss_price, order_lots, strategy_type, exit_reason) "
            "VALUES ('2454', 'EXPIRED', '2026-10-02', 900.0, 840.0, 1, 'MOMENTUM', '逾期')"
        )
        # Closed trades (zero loss -> PF = 99.9, Chinese + None exit reasons)
        conn.execute(
            "INSERT INTO trades (stock_id, status, trigger_date, entry_date, entry_price, exit_date, exit_price, exit_reason, order_lots, strategy_type, gross_pnl, fee_and_tax, net_pnl, return_pct) "
            "VALUES ('2603', 'CLOSED', '2026-10-05', '2026-10-06', 100.0, '2026-10-12', 110.0, '移動停利(10MA)', 1, 'MOMENTUM', 10000.0, 500.0, 9500.0, 9.5)"
        )
        conn.execute(
            "INSERT INTO trades (stock_id, status, trigger_date, entry_date, entry_price, exit_date, exit_price, exit_reason, order_lots, strategy_type, gross_pnl, fee_and_tax, net_pnl, return_pct) "
            "VALUES ('2317', 'CLOSED', '2026-10-15', '2026-10-16', 60.0, '2026-10-20', 63.0, NULL, 1, 'VCP_BREAKOUT', 3000.0, 300.0, 2700.0, 4.5)"
        )
        # Holding trade
        conn.execute(
            "INSERT INTO trades (stock_id, status, trigger_date, entry_date, entry_price, peak_price, stop_loss_price, order_lots, strategy_type, is_breakeven_active) "
            "VALUES ('2330', 'HOLDING', '2026-11-18', '2026-11-19', 100.0, 106.0, 93.0, 2, 'MOMENTUM', 1)"
        )
        conn.execute(
            "INSERT INTO daily_quotes (date, stock_id, open, high, low, close, volume, value) "
            "VALUES ('2026-11-20', '2330', 104.0, 107.0, 103.5, 106.0, 3000000, 318000000)"
        )
        # Queue orders
        conn.execute(
            "INSERT INTO trades (stock_id, status, ref_price, stop_loss_price, order_lots, strategy_type, quant_score) "
            "VALUES ('2454', 'APPROVED', 900.0, 840.0, 1, 'TRUST_BREAKOUT', 1.85)"
        )
        conn.execute(
            "INSERT INTO trades (stock_id, status, ref_price, stop_loss_price, order_lots, strategy_type, quant_score) "
            "VALUES ('2317', 'WAITING_PULLBACK', 65.0, 60.0, 2, 'PULLBACK_20MA', 1.12)"
        )
    conn.close()

    pos = format_positions(tmp_db_path, config=isolated_config)
    assert "2330" in pos and "台積電" in pos
    assert "106.00" in pos  # resolved from daily_quotes
    assert "93.00" in pos
    assert "[保本]" in pos
    assert "780,000" in pos
    assert "992,000" in pos  # 780k + 2*1000*106
    assert "BROKEN" not in pos and "EXPIRED" not in pos
    assert len(pos) <= 1900

    # live_prices override takes precedence over daily_quotes without network
    pos_live = format_positions(tmp_db_path, config=isolated_config, live_prices={"2330": 110.0})
    assert "110.00" in pos_live

    stats = format_stats(tmp_db_path, config=isolated_config, active_execution="TIGHT_TRAIL")
    assert "2 筆" in stats
    assert "100.0%" in stats
    assert "99.90" in stats
    assert "12,200" in stats
    assert "移動停利(10MA)" in stats
    assert "未標註" in stats
    assert "TIGHT_TRAIL" in stats
    assert "MOMENTUM" in stats
    assert "BROKEN" not in stats and "EXPIRED" not in stats
    assert len(stats) <= 1900

    queue = format_queue(tmp_db_path, config=isolated_config)
    assert "2454" in queue and "TRUST_BREAKOUT" in queue and "APPROVED" in queue
    assert "2317" in queue and "PULLBACK_20MA" in queue and "WAITING_PULLBACK" in queue
    assert len(queue) <= 1900


def test_control_panel_view_callbacks_and_text_command_router(
    tmp_db_path: Path, isolated_config: Config
) -> None:
    async def _exercise() -> list[str]:
        view = TradingControlPanelView(db_path=tmp_db_path, config=isolated_config)
        ids = {getattr(c, "custom_id", None) for c in view.children}
        assert ids == {"panel:positions", "panel:stats", "panel:queue"}

        sent: list[str] = []

        class _FakeResp:
            async def send_message(self, content: Any = None, **kwargs: Any) -> None:
                sent.append(str(content))

        # Minimal FakeInt with ONLY .response.send_message (no .defer, no .followup)
        fake_int = type("FakeInt", (), {"response": _FakeResp()})()
        for child in view.children:
            await child.callback(fake_int)
        return sent

    replies = asyncio.run(_exercise())
    assert len(replies) == 3
    assert "持倉部位" in replies[0]
    assert "歷史績效" in replies[1]
    assert "待買佇列" in replies[2]

    assert "持倉部位" in (execute_command_text("/positions", db_path=tmp_db_path, config=isolated_config) or "")
    assert "持倉部位" in (execute_command_text("/pos", db_path=tmp_db_path, config=isolated_config) or "")
    assert "歷史績效" in (execute_command_text("/stats", db_path=tmp_db_path, config=isolated_config) or "")
    assert "待買佇列" in (execute_command_text("/queue", db_path=tmp_db_path, config=isolated_config) or "")
    assert "控制面板" in (execute_command_text("/panel", db_path=tmp_db_path, config=isolated_config) or "")
    assert execute_command_text("hello", db_path=tmp_db_path, config=isolated_config) is None


def test_automatic_push_event_formatters_and_notify_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    posted: list[str] = []

    class _OkResp:
        status_code = 200

    import requests

    monkeypatch.setattr(
        requests,
        "post",
        lambda url, **kw: (posted.append(kw["json"]["content"]), _OkResp())[1],
    )
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
    monkeypatch.setenv("DISCORD_CHANNEL_ID", "chan")
    reload_config(env_path=tmp_path / ".noenv")

    m1 = format_screening_alert(
        "2026-11-20",
        True,
        [{"stock_id": "2330", "stock_name": "台積電", "strategy_type": "MOMENTUM", "order_lots": 2, "ref_price": 103.0, "stop_loss_price": 94.5}],
        benchmark_close=90.0,
        benchmark_ma20=88.0,
    )
    m2 = format_open_execution_alert(
        "2026-11-21",
        fills=[{"stock_id": "2330", "order_lots": 2, "entry_price": 103.5}],
        skips=[{"stock_id": "2317", "reason": "LIMIT_UP"}],
    )
    m3 = format_intraday_event_alert("BREAKEVEN", "2330", "台積電", price=108.5, details="停損上移至保本價")
    m4 = format_close_summary_alert("2026-11-21", equity=1_015_000, available_cash=800_000, realized_pnl=5_000, unrealized_pnl=10_000, holdings_count=1)
    m5 = format_deploy_alert(["MOMENTUM"], "DEFAULT_ATR", status="success", backup_dir=".backups/20261124_090000")

    for msg in (m1, m2, m3, m4, m5):
        assert notify_event(msg, attach_panel=(msg is m1)) is True

    assert len(posted) == 5
    assert "**15:30 盤後選股報告" in posted[0] and "`2330`" in posted[0]
    assert "09:00 開盤執行回報" in posted[1] and "LIMIT_UP" in posted[1]
    assert "保本機制啟動" in posted[2]
    assert "13:30 收盤結算摘要" in posted[3]
    assert "Raspberry Pi 策略部署通知" in posted[4]


def test_zero_order_lots_and_explicit_zero_entry_price_preserved(
    tmp_db_path: Path, isolated_config: Config
) -> None:
    """Explicit order_lots=0 and entry_price=0.0 must not be coerced via truthy fallback."""
    conn = sqlite3.connect(str(tmp_db_path))
    with conn:
        conn.execute("UPDATE account SET initial_cash = 1000000.0, available_cash = 1000000.0 WHERE id = 1")
        conn.execute(
            "INSERT OR IGNORE INTO stocks (stock_id, stock_name) VALUES ('2330', '台積電'), ('2317', '鴻海'), ('2454', '聯發科')"
        )
        # Zero lots with quote=100.0 must yield 0張 and 0 market value (no +100,000 inflation)
        conn.execute(
            "INSERT INTO trades (stock_id, status, trigger_date, entry_date, entry_price, ref_price, order_lots, strategy_type) "
            "VALUES ('2330', 'HOLDING', '2026-11-18', '2026-11-19', 0.0, 50.0, 0, 'MOMENTUM')"
        )
        conn.execute(
            "INSERT INTO daily_quotes (date, stock_id, open, high, low, close, volume, value) "
            "VALUES ('2026-11-20', '2330', 99.0, 101.0, 98.0, 100.0, 1000000, 100000000)"
        )
        # Explicit entry_price=0.0 with ref_price=50.0 and 1 lot -> must render 進場 0.00 (not 50.00)
        conn.execute(
            "INSERT INTO trades (stock_id, status, trigger_date, entry_date, entry_price, ref_price, order_lots, strategy_type) "
            "VALUES ('2317', 'HOLDING', '2026-11-18', '2026-11-19', 0.0, 50.0, 1, 'MOMENTUM')"
        )
        # Zero-lot pullback and approved orders in queue
        conn.execute(
            "INSERT INTO trades (stock_id, status, ref_price, stop_loss_price, order_lots, strategy_type) "
            "VALUES ('2454', 'WAITING_PULLBACK', 0.0, 0.0, 0, 'VCP_BREAKOUT')"
        )
    conn.close()

    pos = format_positions(tmp_db_path, config=isolated_config)
    assert "2330 台積電** (MOMENTUM) | 0張" in pos
    assert "進場 0.00 → 現價 100.00" in pos
    assert "2317 台積電" not in pos
    assert "2317 鴻海** (MOMENTUM) | 1張 | 進場 0.00 → 現價 0.00" in pos
    assert "總權益: NT$1,000,000 (+0 / +0.00%)" in pos
    assert "持倉市值: NT$0 | 未實現損益: +0" in pos
    assert "2454(0張@0.00)" in pos

    queue = format_queue(tmp_db_path, config=isolated_config)
    assert "2454 聯發科** [WAITING_PULLBACK] | VCP_BREAKOUT | 0張 | 參考價 0.00" in queue


def test_negative_and_tiny_discord_message_max_len_clamped(
    tmp_db_path: Path, isolated_config: Config
) -> None:
    """Negative or sub-suffix DISCORD_MESSAGE_MAX_LEN must clamp cleanly without negative slicing."""
    from dataclasses import replace

    from bot.discord_bot import _fit_within_limit

    conn = sqlite3.connect(str(tmp_db_path))
    with conn:
        conn.execute(
            "INSERT INTO trades (stock_id, status, trigger_date, entry_date, entry_price, exit_date, exit_price, exit_reason, order_lots, strategy_type, net_pnl) "
            "VALUES ('2330', 'CLOSED', '2026-10-05', '2026-10-06', 100.0, '2026-10-12', 110.0, '停利', 1, 'MOMENTUM', 9500.0)"
        )
        conn.execute(
            "INSERT INTO trades (stock_id, status, trigger_date, entry_date, entry_price, order_lots, strategy_type) "
            "VALUES ('2317', 'HOLDING', '2026-11-18', '2026-11-19', 60.0, 1, 'MOMENTUM')"
        )
        conn.execute(
            "INSERT INTO trades (stock_id, status, ref_price, order_lots, strategy_type) "
            "VALUES ('2454', 'APPROVED', 900.0, 1, 'TRUST_BREAKOUT')"
        )
    conn.close()

    neg_cfg = replace(isolated_config, DISCORD_MESSAGE_MAX_LEN=-10)
    assert len(format_positions(tmp_db_path, config=neg_cfg)) <= 1
    assert len(format_stats(tmp_db_path, config=neg_cfg)) <= 1
    assert len(format_queue(tmp_db_path, config=neg_cfg)) <= 1

    tiny_cfg = replace(isolated_config, DISCORD_MESSAGE_MAX_LEN=5)
    assert len(format_positions(tmp_db_path, config=tiny_cfg)) <= 5
    assert len(format_stats(tmp_db_path, config=tiny_cfg)) <= 5
    assert len(format_queue(tmp_db_path, config=tiny_cfg)) <= 5

    # Direct helper checks for negative and sub-suffix limits
    assert len(_fit_within_limit(["a", "very long second line"], max_len=-10)) <= 1
    assert len(_fit_within_limit(["a", "very long second line"], max_len=5)) <= 5


def test_non_finite_prices_ignored_across_formatters(
    tmp_db_path: Path, isolated_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-finite prices (inf/nan) from live_prices, twstock, or DB must never leak into output."""
    conn = sqlite3.connect(str(tmp_db_path))
    with conn:
        conn.execute("INSERT OR IGNORE INTO stocks (stock_id, stock_name) VALUES ('2330', '台積電')")
        conn.execute(
            "INSERT INTO trades (stock_id, status, trigger_date, entry_date, entry_price, stop_loss_price, order_lots, strategy_type) "
            "VALUES ('2330', 'HOLDING', '2026-11-18', '2026-11-19', 100.0, 92.0, 1, 'MOMENTUM')"
        )
        conn.execute(
            "INSERT INTO daily_quotes (date, stock_id, open, high, low, close, volume, value) "
            "VALUES ('2026-11-20', '2330', 100.0, 102.0, 99.0, 105.0, 1000000, 105000000)"
        )
    conn.close()

    pos_inf = format_positions(tmp_db_path, config=isolated_config, live_prices={"2330": float("inf")})
    pos_nan = format_positions(tmp_db_path, config=isolated_config, live_prices={"2330": float("nan")})
    for out in (pos_inf, pos_nan):
        assert "inf" not in out.lower()
        assert "nan" not in out.lower()
        assert "105.00" in out  # falls back cleanly to daily_quotes.close
        assert "1,105,000" in out

    # Also verify _fetch_realtime_prices rejects inf/nan payloads
    import types

    fake_twstock = types.SimpleNamespace(
        realtime=types.SimpleNamespace(
            get=lambda ids: {
                "2330": {"success": True, "realtime": {"latest_trade_price": "inf"}},
                "2317": {"success": True, "realtime": {"latest_trade_price": "nan"}},
            }
        )
    )
    monkeypatch.setitem(sys.modules, "twstock", fake_twstock)
    pos_rt = format_positions(tmp_db_path, config=isolated_config, fetch_realtime=True)
    assert "inf" not in pos_rt.lower()
    assert "nan" not in pos_rt.lower()
    assert "105.00" in pos_rt


def test_slash_positions_uses_asyncio_to_thread(
    tmp_db_path: Path, isolated_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """slash_positions must offload blocking fetch_realtime=True work via asyncio.to_thread."""
    import bot.discord_bot as db_mod

    to_thread_calls: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []
    orig_to_thread = asyncio.to_thread

    async def _spy_to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
        to_thread_calls.append((func, args, kwargs))
        return await orig_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(db_mod.asyncio, "to_thread", _spy_to_thread)
    monkeypatch.setattr(db_mod, "_fetch_realtime_prices", lambda ids: {})

    discord_bot = db_mod.create_bot(db_path=tmp_db_path, config=isolated_config)
    pos_cmd = discord_bot.tree.get_command("positions")
    assert pos_cmd is not None

    sent: list[str] = []

    class _Resp:
        async def send_message(self, content: Any = None, **kwargs: Any) -> None:
            sent.append(str(content))

    fake_int = type("FakeInt", (), {"response": _Resp()})()
    asyncio.run(pos_cmd.callback(fake_int))

    assert len(to_thread_calls) == 1
    assert to_thread_calls[0][0] is db_mod.format_positions
    assert to_thread_calls[0][2].get("fetch_realtime") is True
    assert len(sent) == 1
    assert "持倉部位監控" in sent[0]

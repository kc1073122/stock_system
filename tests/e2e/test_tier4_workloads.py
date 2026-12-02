"""Tier 4: Real-World Application Workload E2E Tests (10 workloads: T4-01..T4-10).

Exercises full multi-stage user workflows across Core Pipeline, Plugins, Backtest Engine,
FastAPI Dashboard, Next.js Build, Discord Operations, and tw-quant-mcp Stdio Sessions.
"""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tests.e2e.conftest import (
    MCP_CONFIG_PATH,
    REPO_ROOT,
    load_symbol,
    parse_mcp_tool_json,
)


def test_t4_01_multi_month_portfolio_regime_switch_workload(
    e2e_db: dict[str, Any], market_factory, monkeypatch: pytest.MonkeyPatch
):
    """T4-01: 55-day universe with 0050 Bull->Bear->Bull switch under FORCE_ALL_STRATEGIES False vs True."""
    dates = market_factory.trading_dates("2026-08-03", 55)

    def _pad_follow(base_df: pd.DataFrame, follow_dates: list[str], close_mult: float = 1.01) -> pd.DataFrame:
        sid = str(base_df["stock_id"].iloc[-1])
        ref_c = float(base_df["close"].iloc[-1])
        extra = [
            {
                "date": dt,
                "stock_id": sid,
                "open": round(ref_c * 1.005, 2),
                "high": round(ref_c * (close_mult + 0.005), 2),
                "low": round(ref_c * 1.00, 2),
                "close": round(ref_c * close_mult, 2),
                "volume": 2_500_000,
                "value": int(round(ref_c * close_mult * 2_500_000)),
                "foreign_buy_shares": 100_000,
                "trust_buy_shares": 80_000,
                "dealer_buy_shares": 10_000,
                "margin_balance": 900,
                "margin_change": -5,
            }
            for dt in follow_dates
        ]
        return pd.concat([base_df, pd.DataFrame(extra)], ignore_index=True)

    frames = [
        market_factory.make_0050_series(dates, "bull_bear_bull"),
        market_factory.make_momentum_stock("2330", dates, "strong"),
        market_factory.make_momentum_stock("2317", dates, "mid"),
        market_factory.make_trust_breakout_stock("2603", dates),
        _pad_follow(market_factory.make_pullback_20ma_stock("2412", dates[:25]), dates[25:], close_mult=1.01),
        market_factory.make_vcp_breakout_stock("6782", dates),
        _pad_follow(market_factory.make_reversal_stock("2489", dates[:36]), dates[36:], close_mult=1.02),
        market_factory.make_zscore_edge_pool(dates),
    ]
    market_factory.insert_quotes_df(e2e_db["trading_db"], pd.concat(frames, ignore_index=True))

    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    monkeypatch.setenv("FORCE_ALL_STRATEGIES", "false")
    load_symbol("core.config", "reload_config")()
    res_gated = run_backtest(
        symbol="ALL",
        screener_id="MOMENTUM,TRUST_BREAKOUT,PULLBACK_20MA,VCP_BREAKOUT,REVERSAL",
        execution_id="DEFAULT_ATR",
        db_path=e2e_db["trading_db"],
    )
    assert res_gated["status"] == "success"
    assert res_gated["mode"] == "portfolio"
    assert res_gated["simulation_assumption"] == "daily_bar_conservative_approximation"
    assert len(res_gated["benchmark_bars"]) > 0
    for eq in res_gated["equity_curve"]:
        assert eq["equity"] > 0

    # Concurrent holdings never exceed 5
    entered = [t for t in res_gated["trades"] if t.get("entry_date")]
    assert len(entered) >= 2
    assert len(res_gated["strategy_breakdown"]) >= 1
    for d in dates:
        cnt = sum(1 for t in entered if t["entry_date"] <= d and (not t.get("exit_date") or t["exit_date"] > d))
        assert cnt <= 5

    monkeypatch.setenv("FORCE_ALL_STRATEGIES", "true")
    load_symbol("core.config", "reload_config")()
    res_forced = run_backtest(
        symbol="ALL",
        screener_id="MOMENTUM,REVERSAL",
        execution_id="DEFAULT_ATR",
        db_path=e2e_db["trading_db"],
    )
    assert res_forced["status"] == "success"
    assert res_forced["metrics"]["total_trades"] >= 1
    assert len(res_forced["strategy_breakdown"]) >= 1


def test_t4_02_full_execution_lifecycle_default_atr_vs_tight_trail(
    e2e_db: dict[str, Any], market_factory
):
    """T4-02: Multi-stock deterministic scenarios exercise skips, pullback, BE, trails, time stop, and stop priority."""
    all_dates = market_factory.trading_dates("2026-09-01", 40)

    def _pad_black_k(ext_df: pd.DataFrame, pad_dates: list[str]) -> pd.DataFrame:
        if not pad_dates:
            return ext_df
        sid = str(ext_df["stock_id"].iloc[-1])
        last_c = float(ext_df["close"].iloc[-1])
        extra = [
            {
                "date": dt,
                "stock_id": sid,
                "open": round(last_c * 1.01, 2),
                "high": round(last_c * 1.012, 2),
                "low": round(last_c * 0.99, 2),
                "close": round(last_c * 0.995, 2),
                "volume": 1_500_000,
                "value": int(round(last_c * 0.995 * 1_500_000)),
                "foreign_buy_shares": 0,
                "trust_buy_shares": 0,
                "dealer_buy_shares": 0,
                "margin_balance": 800,
                "margin_change": 0,
            }
            for dt in pad_dates
        ]
        return pd.concat([ext_df, pd.DataFrame(extra)], ignore_index=True)

    frames = [market_factory.make_0050_series(all_dates, "bull")]
    wave1 = [
        ("2330", "breakeven_exit"),
        ("2454", "pullback_fill"),
        ("2603", "limit_up_skip"),
        ("2308", "gap_down_skip"),
    ]
    for sid, scen in wave1:
        base = market_factory.make_pretrigger_momentum_stock(sid, all_dates[:25], base_price=70.0)
        ref_close = float(base["close"].iloc[-1])
        ext = market_factory.append_execution_bars(base, scen, ref_close, round(ref_close * 0.915, 2))
        frames.append(_pad_black_k(ext, all_dates[35:40]))

    wave2 = [
        ("2317", "trailing_10ma"),
        ("2382", "limit_down_trap"),
        ("3008", "same_day_stop_and_be"),
    ]
    for sid, scen in wave2:
        base = market_factory.make_pretrigger_momentum_stock(sid, all_dates[:30], base_price=70.0)
        ref_close = float(base["close"].iloc[-1])
        ext = market_factory.append_execution_bars(base, scen, ref_close, round(ref_close * 0.915, 2))
        frames.append(ext)

    market_factory.insert_quotes_df(e2e_db["trading_db"], pd.concat(frames, ignore_index=True))

    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res_def = run_backtest(symbol="ALL", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])
    res_tight = run_backtest(symbol="ALL", screener_id="MOMENTUM", execution_id="TIGHT_TRAIL", db_path=e2e_db["trading_db"])

    assert res_def["status"] == "success" and res_tight["status"] == "success"
    assert res_def["simulation_assumption"] == "daily_bar_conservative_approximation"
    assert len(res_def["trades"]) >= 7
    assert len(res_tight["trades"]) >= 7
    def_reasons = {str(k).upper(): v for k, v in res_def["exit_reason_breakdown"].items()}
    assert def_reasons
    assert any("STOP_LOSS" in k for k in def_reasons), f"Missing STOP_LOSS in {def_reasons}"
    assert any("BREAKEVEN" in k for k in def_reasons), f"Missing BREAKEVEN in {def_reasons}"
    assert any("TRAILING" in k for k in def_reasons), f"Missing TRAILING_STOP in {def_reasons}"
    assert any(str(t.get("status", "")).upper() == "SKIPPED" for t in res_def["trades"])
    trap_trades = [t for t in res_def["trades"] if t.get("stock_id") == "2382" and t.get("exit_date")]
    assert len(trap_trades) >= 1 and trap_trades[0]["exit_date"] >= all_dates[32]
    pb_trades = [t for t in res_def["trades"] if t.get("stock_id") == "2454" and t.get("entry_date")]
    assert len(pb_trades) >= 1 and pb_trades[0]["entry_date"] == all_dates[25]
    assert len(res_tight["exit_reason_breakdown"]) >= 1


def test_t4_03_single_symbol_2330_itemized_cost_reconciliation(
    e2e_db: dict[str, Any], market_factory
):
    """T4-03: 45-day 2330 single-symbol backtest reconciles commission, tax, slippage_cost, and equity."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    base = market_factory.make_pretrigger_momentum_stock("2330", dates, base_price=70.0)
    ref_close = float(base["close"].iloc[-1])
    ext = market_factory.append_execution_bars(base, "breakeven_exit", ref_close, round(ref_close * 0.915, 2))
    all_dates = sorted(ext["date"].unique())
    market_factory.insert_quotes_df(
        e2e_db["trading_db"],
        pd.concat([market_factory.make_0050_series(all_dates, "bull"), ext], ignore_index=True),
    )

    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res = run_backtest(
        symbol="2330",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        initial_capital=1_000_000.0,
        min_broker_fee=20.0,
        db_path=e2e_db["trading_db"],
    )
    assert res["mode"] == "single"
    m = res["metrics"]
    trades = res["trades"]
    assert len(trades) >= 1
    assert m["total_commission"] > 0 and m["total_tax"] > 0 and m["total_slippage"] > 0
    assert m["total_commission"] == pytest.approx(sum(t["commission"] for t in trades), rel=1e-4)
    assert m["total_tax"] == pytest.approx(sum(t["tax"] for t in trades), rel=1e-4)
    assert m["total_slippage"] == pytest.approx(sum(t["slippage_cost"] for t in trades), rel=1e-4)
    closed = [t for t in trades if t.get("status") == "CLOSED"]
    assert len(closed) >= 1
    assert len(closed) == len(trades), f"Expected all trades closed, got {trades}"
    assert 1_000_000.0 + sum(t["net_pnl"] for t in closed) == pytest.approx(m["final_equity"], abs=5.0)


def test_t4_04_wal_pi_sync_backfill_features_and_5_screeners_pipeline(
    e2e_db: dict[str, Any], mock_pi_env, mock_twse_http, market_factory
):
    """T4-04: sync_from_pi -> backfill_twse -> compute_features -> all 5 screeners while isolating research_cache.db."""
    dates = market_factory.trading_dates("2026-10-01", 28)
    # 1. WAL-safe sync from mock Pi
    load_symbol("core.data_manager", "sync_from_pi")(
        db_path=e2e_db["trading_db"], host="127.0.0.1", remote_path=str(mock_pi_env.pi_db)
    )
    # Verify research_cache.db untouched
    c_res = sqlite3.connect(str(e2e_db["research_cache_db"]))
    assert c_res.execute("SELECT cache_key FROM backtest_cache").fetchone()[0] == e2e_db["research_marker"]
    c_res.close()

    # 2. Seed historical universe & backfill latest day via mocked TWSE HTTP
    hist = pd.concat(
        [
            market_factory.make_0050_series(dates[:-1], "bull"),
            market_factory.make_momentum_stock("2330", dates[:-1], "strong"),
            market_factory.make_trust_breakout_stock("2603", dates),
            market_factory.make_pullback_20ma_stock("2412", dates),
            market_factory.make_vcp_breakout_stock("6782", dates),
            market_factory.make_reversal_stock("2489", dates),
            market_factory.make_zscore_edge_pool(dates),
        ],
        ignore_index=True,
    )
    market_factory.insert_quotes_df(e2e_db["trading_db"], hist)
    mock_twse_http.omit_margin_for = {"0050"}
    load_symbol("core.data_manager", "backfill_twse")(dates[-1], dates[-1], db_path=e2e_db["trading_db"])

    # 3. Compute features & evaluate all 5 screeners
    uni = load_symbol("core.data_manager", "get_universe_quotes")(db_path=e2e_db["trading_db"])
    snaps = load_symbol("core.feature_engine", "compute_features")(uni)[dates[-1]]
    assert snaps["9902"].margin_data_available is False
    assert snaps["9903"].margin_data_available is True

    reg = load_symbol("plugins.registry")
    for scr_id in ("MOMENTUM", "TRUST_BREAKOUT", "PULLBACK_20MA", "VCP_BREAKOUT", "REVERSAL"):
        scr = reg.get_screener(scr_id)
        for sid, snap in snaps.items():
            res = scr.evaluate(snap)
            assert isinstance(res.passed, bool)
    expected_pass = {"TRUST_BREAKOUT": "2603", "PULLBACK_20MA": "2412", "VCP_BREAKOUT": "6782", "REVERSAL": "2489"}
    for scr_id, target_sid in expected_pass.items():
        assert reg.get_screener(scr_id).evaluate(snaps[target_sid]).passed is True, f"{scr_id} failed on {target_sid}"


def test_t4_05_end_to_end_web_dashboard_lifecycle(
    api_client, e2e_db: dict[str, Any], market_factory, mock_gemini, mock_pi_env, mock_discord, monkeypatch: pytest.MonkeyPatch
):
    """T4-05: Capabilities -> Symbols -> AI Generate (1x repair) -> Save -> Reload -> Async Backtest -> Diagnose -> Deploy -> Live Overview."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    market_factory.insert_quotes_df(
        e2e_db["trading_db"],
        pd.concat([market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates)], ignore_index=True),
    )

    assert api_client.get("/api/capabilities").status_code == 200
    assert "2330" in api_client.get("/api/symbols").json()

    mock_gemini.mode = "bad_then_repaired"
    gen = api_client.post("/api/ai/generate", json={"prompt": "Create institutional momentum plugin", "layer": "screener"})
    assert gen.status_code == 200
    gen_body = gen.json()
    assert gen_body["validation"]["passed"] is True
    assert gen_body["validation"]["attempts"] == 2

    save = api_client.post(
        "/api/strategies/save",
        json={"filename": "screeners/t4_ai_screener.py", "content": gen_body["code"]},
    )
    assert save.status_code == 200
    assert api_client.post("/api/plugins/reload").status_code == 200

    bt = api_client.poll_backtest({"symbol": "2330", "screener_id": "AI_TEST_SCREENER", "execution_id": "DEFAULT_ATR"})
    assert bt["status"] == "completed"

    mock_gemini.mode = "diagnose"
    diag = api_client.post(
        "/api/ai/diagnose",
        json={"backtest_result": bt["result"], "strategy_code": gen_body["code"], "screener_id": "AI_TEST_SCREENER"},
    )
    assert diag.status_code == 200 and diag.json()["diagnosis"]

    dry = api_client.post("/api/deploy", json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": True})
    assert dry.status_code == 200 and mock_pi_env.copied_files == []

    server_mod = load_symbol("web.server")
    patched = False
    for fn_name in ("is_twse_trading_hours", "_is_twse_trading_hours"):
        if hasattr(server_mod, fn_name):
            monkeypatch.setattr(server_mod, fn_name, lambda *a, **k: False)
            patched = True
    assert patched, "web.server must expose is_twse_trading_hours / _is_twse_trading_hours"

    live_dep = api_client.post("/api/deploy", json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False})
    assert live_dep.status_code == 200
    assert len(list((mock_pi_env.pi_dir / ".backups").glob("*"))) >= 1
    assert len(mock_discord.sent_messages) >= 1
    assert api_client.get("/api/live/overview").status_code == 200


def test_t4_06_discord_trading_day_operations_workflow(e2e_db: dict[str, Any], market_factory, mock_discord):
    """T4-06: Full trading-day Discord notifications (15:30/09:00/intraday/13:30) + interactive panel views."""
    market_factory.seed_legacy_pi_rows(e2e_db["trading_db"])
    bot_mod = load_symbol("bot.discord_bot")

    bot_mod.send_notification("<b>15:30 Screening</b>: <code>2330</code> APPROVED", level="INFO", attach_panel=True)
    bot_mod.send_notification("<b>09:00 Open Fill</b>: 2330 @ 100.5", level="INFO", attach_panel=False)
    bot_mod.send_notification("<b>13:30 Close Summary</b>: Equity NT$1,007,500", level="INFO", attach_panel=False)
    assert len(mock_discord.sent_messages) >= 3
    for msg in mock_discord.sent_messages:
        assert len(msg["payload"].get("content", "")) <= 1900

    pos = bot_mod.format_positions(e2e_db["trading_db"])
    stats = bot_mod.format_stats(e2e_db["trading_db"])
    queue = bot_mod.format_queue(e2e_db["trading_db"])
    assert "2330" in pos and "MOMENTUM" in stats and isinstance(queue, str)

    async def _panel_roundtrip():
        view = bot_mod.TradingControlPanelView(db_path=e2e_db["trading_db"])
        replies: list[str] = []

        class _R:
            async def send_message(self, content=None, **kwargs):
                replies.append(str(content or kwargs))

        inter = type("Int", (), {"response": _R()})()
        for child in view.children:
            if getattr(child, "custom_id", "") in ("panel:positions", "panel:stats", "panel:queue"):
                await child.callback(inter)
        return replies

    assert len(asyncio.run(_panel_roundtrip())) == 3


def test_t4_07_tw_quant_mcp_live_stdio_session_workload(
    mcp_stdio_client, e2e_db: dict[str, Any], market_factory, mock_pi_env
):
    """T4-07: Full live MCP stdio session: handshake, discovery, DB query, backtest, dry-run deploy, clean EOF."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    market_factory.insert_quotes_df(
        e2e_db["trading_db"],
        pd.concat([market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates)], ignore_index=True),
    )

    with mcp_stdio_client() as client:
        tools = {t["name"] for t in client.call("tools/list")["result"]["tools"]}
        assert tools == {"run_backtest", "list_plugins", "get_plugin_details", "query_local_db", "deploy_to_pi"}
        assert "result" in client.call("resources/list")
        assert "result" in client.call("prompts/list")
        assert "MOMENTUM" in json.dumps(client.call("tools/call", {"name": "list_plugins", "arguments": {}})["result"])
        assert "DEFAULT_ATR" in json.dumps(client.call("tools/call", {"name": "get_plugin_details", "arguments": {"plugin_id": "DEFAULT_ATR"}})["result"])
        assert "2330" in json.dumps(client.call("tools/call", {"name": "query_local_db", "arguments": {"sql": "SELECT stock_id FROM stocks"}})["result"])
        bt = client.call("tools/call", {"name": "run_backtest", "arguments": {"symbol": "ALL", "screener_id": "MOMENTUM", "execution_id": "DEFAULT_ATR"}})
        assert "simulation_assumption" in json.dumps(bt["result"])
        dep = client.call("tools/call", {"name": "deploy_to_pi", "arguments": {"screener_ids": ["MOMENTUM"]}})
        assert dep["result"].get("isError") is not True
        dep_payload = parse_mcp_tool_json(dep["result"])
        assert dep_payload.get("dry_run") is True
        assert dep_payload.get("deployed") is not True
        assert mock_pi_env.copied_files == []
        assert not (mock_pi_env.pi_dir / ".backups").exists()
        assert not (mock_pi_env.pi_dir / "plugins").exists()
        assert mock_pi_env.unrelated_pi_file.exists()

    if not MCP_CONFIG_PATH.exists():
        pytest.skip(f"MCP config not found at {MCP_CONFIG_PATH} (expected in Docker/CI)")


def test_t4_08_capital_constrained_pending_expiry_and_slot_recycling(
    e2e_db: dict[str, Any], market_factory
):
    """T4-08: Tight capital (NT$210,000) with day 1-2 limit-up/gap-down/pullback-timeout recycles cash/slots for days 3-4."""
    all_dates = market_factory.trading_dates("2026-09-01", 38)

    def _pad_black_k(ext_df: pd.DataFrame, pad_dates: list[str]) -> pd.DataFrame:
        if not pad_dates:
            return ext_df
        sid = str(ext_df["stock_id"].iloc[-1])
        last_c = float(ext_df["close"].iloc[-1])
        extra = [
            {
                "date": dt,
                "stock_id": sid,
                "open": round(last_c * 1.01, 2),
                "high": round(last_c * 1.012, 2),
                "low": round(last_c * 0.99, 2),
                "close": round(last_c * 0.995, 2),
                "volume": 1_500_000,
                "value": int(round(last_c * 0.995 * 1_500_000)),
                "foreign_buy_shares": 0,
                "trust_buy_shares": 0,
                "dealer_buy_shares": 0,
                "margin_balance": 800,
                "margin_change": 0,
            }
            for dt in pad_dates
        ]
        return pd.concat([ext_df, pd.DataFrame(extra)], ignore_index=True)

    frames = [market_factory.make_0050_series(all_dates, "bull")]
    for sid, scen in (
        ("2330", "limit_up_skip"),
        ("2317", "gap_down_skip"),
        ("2454", "pullback_timeout"),
    ):
        base = market_factory.make_pretrigger_momentum_stock(sid, all_dates[:25], base_price=34.0)
        ref_close = float(base["close"].iloc[-1])
        ext = market_factory.append_execution_bars(base, scen, ref_close, round(ref_close * 0.915, 2))
        frames.append(_pad_black_k(ext, all_dates[35:38]))

    for sid, scen in (
        ("2603", "normal_fill"),
        ("2308", "normal_fill"),
        ("2382", "normal_fill"),
    ):
        base = market_factory.make_pretrigger_momentum_stock(sid, all_dates[:27], base_price=34.0)
        ref_close = float(base["close"].iloc[-1])
        ext = market_factory.append_execution_bars(base, scen, ref_close, round(ref_close * 0.915, 2))
        frames.append(_pad_black_k(ext, all_dates[37:38]))

    market_factory.insert_quotes_df(e2e_db["trading_db"], pd.concat(frames, ignore_index=True))

    res = load_symbol("core.backtest_engine", "run_backtest")(
        symbol="ALL",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        initial_capital=210_000.0,
        db_path=e2e_db["trading_db"],
    )
    assert res["status"] == "success"
    skipped = [t for t in res["trades"] if t.get("status") == "SKIPPED"]
    filled = [t for t in res["trades"] if t.get("entry_date")]
    batch2_filled = [t for t in res["trades"] if t.get("entry_date") == all_dates[27]]
    assert len(skipped) >= 3, f"Expected >=3 SKIPPED orders releasing committed_cash, got {res['trades']}"
    assert len(filled) >= 3, f"Expected >=3 filled orders on recycled cash/slots, got {res['trades']}"
    assert len(batch2_filled) == 3, (
        f"Expected all 3 Batch 2 orders filled on {all_dates[27]} via recycled committed_cash, got {res['trades']}"
    )
    assert all((t.get("order_lots") or 0) == 1 for t in res["trades"])
    assert len(res["equity_curve"]) > 0
    for eq in res["equity_curve"]:
        assert eq["equity"] > 0
        assert eq.get("free_cash", eq.get("cash", 0.0)) >= -1.0
        if eq["date"] in (all_dates[25], all_dates[27], all_dates[28]):
            assert eq.get("committed_cash", 0.0) == pytest.approx(0.0)


def test_t4_09_legacy_pi_db_compatibility_across_all_subsystems(
    api_client, mcp_stdio_client, e2e_db: dict[str, Any], mock_pi_env, market_factory
):
    """T4-09: Legacy BROKEN/EXPIRED rows, Chinese exit_reason, and 0-chip day work cleanly across Core/Web/Discord/MCP."""
    market_factory.seed_legacy_pi_rows(mock_pi_env.pi_db)
    market_factory.seed_legacy_pi_rows(e2e_db["trading_db"])

    Broker = load_symbol("core.broker", "Broker")
    broker = Broker.from_db(e2e_db["trading_db"]) if hasattr(Broker, "from_db") else Broker(db_path=e2e_db["trading_db"])
    assert broker.available_slots() == 4

    assert api_client.get("/api/live/overview").status_code == 200
    assert "2330" in api_client.get("/api/symbols").json()

    bot_mod = load_symbol("bot.discord_bot")
    assert "2330" in bot_mod.format_positions(e2e_db["trading_db"])
    assert "MOMENTUM" in bot_mod.format_stats(e2e_db["trading_db"])

    with mcp_stdio_client() as client:
        q = client.call("tools/call", {"name": "query_local_db", "arguments": {"sql": "SELECT status FROM trades ORDER BY id"}})
        assert "HOLDING" in json.dumps(q["result"])


def test_t4_10_nextjs_production_build_and_rest_contract_alignment(api_client):
    """T4-10: Next.js production build passes and frontend API client/types align with FastAPI /openapi.json."""
    fe_dir = REPO_ROOT / "web" / "frontend"
    assert (fe_dir / "package.json").exists()
    if not (fe_dir / "node_modules").exists():
        pytest.fail(f"Missing node_modules under {fe_dir} (M4 must run npm install)")

    build = subprocess.run(["npm", "run", "build"], cwd=str(fe_dir), capture_output=True, text=True)
    assert build.returncode == 0, f"Next.js production build failed:\n{build.stdout}\n{build.stderr}"

    openapi = api_client.get("/openapi.json").json()
    paths = set(openapi.get("paths", {}).keys())
    for required in ("/api/capabilities", "/api/symbols", "/api/backtest", "/api/tasks/progress", "/api/ai/generate", "/api/ai/diagnose", "/api/deploy", "/api/live/overview"):
        assert required in paths

    types_src = "\n".join(p.read_text(encoding="utf-8") for p in (fe_dir / "types").glob("*.ts"))
    for field in ("cash", "equity", "symbol", "reason"):
        assert field in types_src

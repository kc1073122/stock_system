"""Tier 3: Cross-Feature Pairwise Combination E2E Tests (20 tests: T3-01..T3-20).

Verifies cross-module contracts across Core Pipeline, Plugins, Backtest Engine,
FastAPI, Next.js OpenAPI alignment, Discord Bot, and tw-quant-mcp.
"""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tests.e2e.conftest import (
    REPO_ROOT,
    create_reference_schema,
    load_symbol,
    parse_mcp_tool_json,
)


def test_t3_01_twse_backfill_into_feature_engine_margin_nan_vs_zero(
    e2e_db: dict[str, Any], mock_twse_http, market_factory
):
    """T3-01: TWSE backfill -> compute_features preserves margin_data_available=True (0.0) vs False (NaN)."""
    dates = market_factory.trading_dates("2026-10-01", 25)
    # Seed 24 earlier days via factory, then backfill last day with 0050 omitted from MI_MARGN and 2317 explicit 0
    s_0050 = market_factory.make_0050_series(dates[:-1], "bull")
    s_2330 = market_factory.make_momentum_stock("2330", dates[:-1], "strong")
    s_2317 = market_factory.make_momentum_stock("2317", dates[:-1], "mid")
    s_2317["margin_change"] = 0
    s_2317["margin_balance"] = 500
    market_factory.insert_quotes_df(e2e_db["trading_db"], pd.concat([s_0050, s_2330, s_2317], ignore_index=True))

    mock_twse_http.omit_margin_for = {"0050"}
    backfill_twse = load_symbol("core.data_manager", "backfill_twse")
    backfill_twse(dates[-1], dates[-1], db_path=e2e_db["trading_db"])

    uni = load_symbol("core.data_manager", "get_universe_quotes")(db_path=e2e_db["trading_db"])
    snaps = load_symbol("core.feature_engine", "compute_features")(uni)[dates[-1]]
    assert snaps["2317"].margin_data_available is True
    assert snaps["2317"].margin_change == pytest.approx(0.0)
    assert snaps["0050"].margin_data_available is False
    assert snaps["0050"].margin_change is None or math.isnan(snaps["0050"].margin_change)


def test_t3_02_pi_wal_sync_schema_isolation_and_broker_legacy_handling(
    e2e_db: dict[str, Any], mock_pi_env, market_factory
):
    """T3-02: WAL-safe sync_from_pi preserves research_cache.db while Broker blacklists active rows & ignores BROKEN/EXPIRED."""
    market_factory.seed_legacy_pi_rows(mock_pi_env.pi_db)
    load_symbol("core.data_manager", "sync_from_pi")(
        db_path=e2e_db["trading_db"], host="127.0.0.1", remote_path=str(mock_pi_env.pi_db)
    )

    # research_cache.db untouched
    c_res = sqlite3.connect(str(e2e_db["research_cache_db"]))
    assert c_res.execute("SELECT cache_key FROM backtest_cache").fetchone()[0] == e2e_db["research_marker"]
    c_res.close()

    Broker = load_symbol("core.broker", "Broker")
    broker = Broker.from_db(e2e_db["trading_db"]) if hasattr(Broker, "from_db") else Broker(db_path=e2e_db["trading_db"])
    bl = broker.get_active_blacklist()
    assert "2330" in bl
    assert "2317" not in bl and "2454" not in bl  # BROKEN / EXPIRED ignored
    # mock_pi_env seeds 1 HOLDING + seed_legacy_pi_rows seeds 1 HOLDING (plus 2 BROKEN/EXPIRED ignored) -> 3 free slots
    assert broker.available_slots() == 3


def test_t3_03_feature_engine_valid_pool_winsorize_into_momentum_screener(market_factory):
    """T3-03: Feature Engine excludes edge-pool suspended/NaN tickers from Z-score pool; MOMENTUM matches formula."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    valid = [
        market_factory.make_0050_series(dates, "bull"),
        market_factory.make_momentum_stock("2330", dates, "strong"),
        market_factory.make_momentum_stock("2317", dates, "mid"),
        market_factory.make_momentum_stock("2454", dates, "weak"),
        market_factory.make_momentum_stock("2603", dates, "strong"),
        market_factory.make_momentum_stock("2308", dates, "mid"),
        market_factory.make_momentum_stock("2382", dates, "strong"),
        market_factory.make_momentum_stock("3008", dates, "mid"),
        market_factory.make_momentum_stock("2398", dates, outlier=True),
    ]
    edge = market_factory.make_zscore_edge_pool(dates)
    df = pd.concat(valid + [edge], ignore_index=True)

    snaps = load_symbol("core.feature_engine", "compute_features")(df)[dates[-1]]
    mom = load_symbol("plugins.registry", "get_screener")("MOMENTUM")
    r_strong = mom.evaluate(snaps["2330"])
    assert r_strong.passed is True
    assert r_strong.score == pytest.approx(round(0.45 * snaps["2330"].z_A + 0.35 * snaps["2330"].z_B + 0.20 * snaps["2330"].z_C, 4), abs=1e-3)
    assert mom.evaluate(snaps["9901"]).passed is False  # suspended vol=0


def test_t3_04_0050_regime_gating_across_all_5_screeners(
    e2e_db: dict[str, Any], market_factory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """T3-04: 0050 bear regime + holiday dedup gates Bull vs Bear screeners when FORCE_ALL_STRATEGIES=False vs True."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    rev_base = market_factory.make_reversal_stock("2489", dates[:-1])
    rev_follow = pd.DataFrame(
        [
            {
                "date": dates[-1],
                "stock_id": "2489",
                "open": 50.8,
                "high": 52.5,
                "low": 50.5,
                "close": 52.0,
                "volume": 2_500_000,
                "value": int(52.0 * 2_500_000),
                "foreign_buy_shares": 200_000,
                "trust_buy_shares": 100_000,
                "dealer_buy_shares": 10_000,
                "margin_balance": 900,
                "margin_change": -10,
            }
        ]
    )
    bear_df = pd.concat(
        [
            market_factory.make_0050_series(dates, "bear"),
            market_factory.make_momentum_stock("2330", dates, "strong"),
            rev_base,
            rev_follow,
        ],
        ignore_index=True,
    )
    market_factory.insert_quotes_df(e2e_db["trading_db"], bear_df)

    monkeypatch.setenv("FORCE_ALL_STRATEGIES", "false")
    load_symbol("core.config", "reload_config")()
    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res_bull_in_bear = run_backtest(symbol="ALL", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])
    assert res_bull_in_bear["metrics"]["total_trades"] == 0

    res_rev_in_bear = run_backtest(symbol="ALL", screener_id="REVERSAL", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])
    assert res_rev_in_bear["status"] == "success"
    assert res_rev_in_bear["metrics"]["total_trades"] >= 1

    # Holiday dedup still computes valid bullish regime
    dedup_df = pd.concat([market_factory.make_0050_series(dates, "holiday_dedup"), market_factory.make_momentum_stock("2330", dates)], ignore_index=True)
    snaps = load_symbol("core.feature_engine", "compute_features")(dedup_df)[dates[-1]]
    assert snaps["2330"].market_bullish is True


def test_t3_05_broker_sizing_default_atr_vs_tight_trail(isolated_config, market_factory):
    """T3-05: Identical snapshot (close=100, atr=6.0) yields -8.5% stop in DEFAULT_ATR vs -4.5% in TIGHT_TRAIL."""
    FeatureSnapshot = load_symbol("core.feature_engine", "FeatureSnapshot")
    dates = market_factory.trading_dates("2026-09-01", 25)
    snap = load_symbol("core.feature_engine", "compute_features")(
        pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True)
    )[dates[-1]]["2330"]
    # Clone with exact close=100, atr_14=6.0
    d = snap.to_dict()
    d["close"] = 100.0
    d["atr_14"] = 6.0
    test_snap = FeatureSnapshot(**d)

    reg = load_symbol("plugins.registry")
    p_def = reg.get_execution("DEFAULT_ATR").on_sizing(test_snap, 1_000_000.0, 1_000_000.0, isolated_config)
    p_tight = reg.get_execution("TIGHT_TRAIL").on_sizing(test_snap, 1_000_000.0, 1_000_000.0, isolated_config)

    assert p_def["stop_loss_price"] == pytest.approx(91.5, abs=0.05)
    assert p_tight["stop_loss_price"] == pytest.approx(95.5, abs=0.05)
    assert p_def["order_lots"] * 1000 * 100.0 <= 1_000_000.0 * 0.20 + 100_000.0
    assert p_def["order_lots"] >= 1 and p_tight["order_lots"] >= 1


def test_t3_06_broker_pending_expiry_with_execution_skips_and_timeout(isolated_config):
    """T3-06: 5 APPROVED orders lock cash; 2 gap skips + 1 pullback timeout expire to SKIPPED releasing cash & 3 slots."""
    Broker = load_symbol("core.broker", "Broker")
    plugin = load_symbol("plugins.registry", "get_execution")("DEFAULT_ATR")
    broker = Broker(initial_capital=1_000_000.0)
    orders = [
        broker.approve_order(f"23{30+i}", 1, 100.0, 92.0, valid_date="2026-11-20")
        for i in range(5)
    ]
    assert broker.available_slots() == 0

    # 2 fills, 2 skips (limit-up / gap-down), 1 WAIT_PULLBACK -> timeout
    broker.transition_trade(orders[0]["id"], "HOLDING", entry_date="2026-11-20", entry_price=100.5)
    broker.transition_trade(orders[1]["id"], "HOLDING", entry_date="2026-11-20", entry_price=100.5)

    r_lim = plugin.on_entry_quote(orders[2], {"open": 109.8, "price": 109.8, "high": 109.8, "low": 109.8}, isolated_config)
    r_gap = plugin.on_entry_quote(orders[3], {"open": 96.0, "price": 96.0, "high": 96.5, "low": 95.5}, isolated_config)
    r_pb = plugin.on_entry_quote(orders[4], {"open": 102.8, "price": 102.8, "high": 103.5, "low": 102.2}, isolated_config)
    assert r_lim["action"] == "SKIP" and r_gap["action"] == "SKIP" and r_pb["action"] == "WAIT_PULLBACK"

    broker.transition_trade(orders[2]["id"], "SKIPPED", exit_reason=r_lim["reason"])
    broker.transition_trade(orders[3]["id"], "SKIPPED", exit_reason=r_gap["reason"])
    broker.transition_trade(orders[4]["id"], "WAITING_PULLBACK")
    broker.expire_pending_orders("2026-11-20")

    assert broker.available_slots() == 3
    assert broker.committed_cash == pytest.approx(0.0)


def test_t3_07_min_broker_fee_20_vs_0_itemized_backtest_reconciliation(
    e2e_db: dict[str, Any], market_factory
):
    """T3-07: Single-lot low-price trade applies MIN_BROKER_FEE=20 per side vs raw fee at 0.0."""
    dates = market_factory.trading_dates("2026-09-01", 32)
    low_px = market_factory.make_momentum_stock("2344", dates, "strong")
    low_px["close"] = [round(26.0 + i * 0.15, 2) for i in range(len(dates))]
    low_px["open"] = [round(c * 0.995, 2) for c in low_px["close"]]
    low_px["high"] = [round(c * 1.004, 2) for c in low_px["close"]]
    low_px["low"] = [round(o * 0.996, 2) for o in low_px["open"]]
    low_px["volume"] = 8_000_000
    low_px["value"] = (low_px["close"] * low_px["volume"]).astype(int)
    market_factory.insert_quotes_df(
        e2e_db["trading_db"], pd.concat([market_factory.make_0050_series(dates, "bull"), low_px], ignore_index=True)
    )

    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    r20 = run_backtest(
        symbol="2344",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        initial_capital=200_000.0,
        min_broker_fee=20.0,
        db_path=e2e_db["trading_db"],
    )
    r0 = run_backtest(
        symbol="2344",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        initial_capital=200_000.0,
        min_broker_fee=0.0,
        db_path=e2e_db["trading_db"],
    )
    r50 = run_backtest(
        symbol="2344",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        initial_capital=200_000.0,
        min_broker_fee=50.0,
        db_path=e2e_db["trading_db"],
    )

    assert len(r20["trades"]) >= 1
    assert len(r0["trades"]) >= 1
    assert r20["metrics"]["total_commission"] > 0
    assert r20["metrics"]["total_commission"] >= r0["metrics"]["total_commission"]
    assert r50["metrics"]["total_commission"] > r0["metrics"]["total_commission"]
    assert sum(t["commission"] for t in r20["trades"]) == pytest.approx(r20["metrics"]["total_commission"], rel=1e-4)
    assert sum(t["tax"] for t in r20["trades"]) == pytest.approx(r20["metrics"]["total_tax"], rel=1e-4)
    assert sum(t["slippage_cost"] for t in r20["trades"]) == pytest.approx(r20["metrics"]["total_slippage"], rel=1e-4)


def test_t3_08_t_plus_1_anti_lookahead_across_screener_execution_and_engine(
    tmp_path: Path, market_factory
):
    """T3-08: Changing t+2 future bars produces zero change on day t signal or t+1 fill/sizing."""
    dates = market_factory.trading_dates("2026-09-01", 32)
    df_a = pd.concat([market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates, "strong")], ignore_index=True)
    df_b = df_a.copy()
    mask = (df_b["stock_id"] == "2330") & (df_b["date"] == dates[-1])
    df_b.loc[mask, ["open", "high", "low", "close"]] *= 1.4

    db_a = create_reference_schema(tmp_path / "a.db")
    db_b = create_reference_schema(tmp_path / "b.db")
    market_factory.insert_quotes_df(db_a, df_a)
    market_factory.insert_quotes_df(db_b, df_b)

    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    ra = run_backtest(symbol="2330", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=db_a)
    rb = run_backtest(symbol="2330", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=db_b)

    early_a = [(t.get("trigger_date"), t.get("entry_date"), t.get("entry_price"), t.get("order_lots")) for t in ra["trades"] if t.get("entry_date") and t["entry_date"] < dates[-1]]
    early_b = [(t.get("trigger_date"), t.get("entry_date"), t.get("entry_price"), t.get("order_lots")) for t in rb["trades"] if t.get("entry_date") and t["entry_date"] < dates[-1]]
    assert len(early_a) >= 1
    assert early_a == early_b


def test_t3_09_portfolio_round_robin_and_rank_hold_buffer(e2e_db: dict[str, Any], market_factory):
    """T3-09: Multi-screener portfolio mode runs Round-Robin allocation and respects RANK_HOLD_BUFFER."""
    dates = market_factory.trading_dates("2026-09-01", 45)

    def _with_follow(base_df: pd.DataFrame, follow_dates: list[str]) -> pd.DataFrame:
        sid = str(base_df["stock_id"].iloc[-1])
        ref_c = float(base_df["close"].iloc[-1])
        extra = [
            {
                "date": dt,
                "stock_id": sid,
                "open": round(ref_c * (1.005 + idx * 0.004), 2),
                "high": round(ref_c * (1.018 + idx * 0.005), 2),
                "low": round(ref_c * (1.002 + idx * 0.004), 2),
                "close": round(ref_c * (1.012 + idx * 0.005), 2),
                "volume": 2_200_000,
                "value": int(round(ref_c * (1.012 + idx * 0.005) * 2_200_000)),
                "foreign_buy_shares": 150_000,
                "trust_buy_shares": 100_000,
                "dealer_buy_shares": 10_000,
                "margin_balance": 900 - idx * 5,
                "margin_change": -5,
            }
            for idx, dt in enumerate(follow_dates)
        ]
        return pd.concat([base_df, pd.DataFrame(extra)], ignore_index=True)

    # Ensure 2603 (TRUST_BREAKOUT) and 6782 (VCP_BREAKOUT) fail MOMENTUM on all dates[:35]
    # (black-K prior bars + negative ma20_slope on signal bar dates[34]) so they are exclusively
    # picked by TRUST_BREAKOUT / VCP_BREAKOUT via Round-Robin alongside 5 MOMENTUM candidates.
    tb = market_factory.make_trust_breakout_stock("2603", dates[:35]).copy()
    tb.loc[tb.index[:-1], "open"] = tb.loc[tb.index[:-1], "close"] + 0.4
    tb.loc[tb.index[:-1], "high"] = tb.loc[tb.index[:-1], "open"] + 0.3
    tb.loc[tb.index[14], "close"] = 85.0
    tb.loc[tb.index[14], "open"] = 85.4
    tb.loc[tb.index[14], "high"] = 85.6
    tb.loc[tb.index[-1], "high"] = 84.5

    vcp = market_factory.make_vcp_breakout_stock("6782", dates[:35]).copy()
    vcp.loc[vcp.index[:-1], "open"] = vcp.loc[vcp.index[:-1], "close"] + 0.4
    vcp.loc[vcp.index[:-1], "high"] = vcp.loc[vcp.index[:-1], "open"] + 0.3
    vcp.loc[vcp.index[14], "close"] = 109.0
    vcp.loc[vcp.index[14], "open"] = 109.4
    vcp.loc[vcp.index[14], "high"] = 109.6

    frames = [
        market_factory.make_0050_series(dates, "bull"),
        _with_follow(market_factory.make_pretrigger_momentum_stock("2330", dates[:35], base_price=70.0, inst_scale=2.0), dates[35:]),
        _with_follow(market_factory.make_pretrigger_momentum_stock("2317", dates[:35], base_price=65.0, inst_scale=1.8), dates[35:]),
        _with_follow(market_factory.make_pretrigger_momentum_stock("2454", dates[:35], base_price=60.0, inst_scale=1.6), dates[35:]),
        _with_follow(market_factory.make_pretrigger_momentum_stock("2308", dates[:35], base_price=55.0, inst_scale=1.4), dates[35:]),
        _with_follow(market_factory.make_pretrigger_momentum_stock("2382", dates[:35], base_price=50.0, inst_scale=1.2), dates[35:]),
        _with_follow(tb, dates[35:]),
        _with_follow(vcp, dates[35:]),
    ]
    market_factory.insert_quotes_df(e2e_db["trading_db"], pd.concat(frames, ignore_index=True))

    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res = run_backtest(
        symbol="ALL",
        screener_id="MOMENTUM,TRUST_BREAKOUT,VCP_BREAKOUT",
        execution_id="DEFAULT_ATR",
        db_path=e2e_db["trading_db"],
    )
    assert res["status"] == "success"
    assert res["metrics"]["total_trades"] >= 3
    assert len(res["trades"]) >= 3
    assert len(res["strategy_breakdown"]) >= 2, (
        f"Expected >=2 distinct strategies via Round-Robin, got {res['strategy_breakdown']}"
    )
    entered = [t for t in res["trades"] if t.get("entry_date")]
    assert len(entered) >= 3
    entered_strategies = {str(t.get("strategy_type", "")).upper() for t in entered if t.get("strategy_type")}
    assert len(entered_strategies) >= 2, (
        f"Expected >=2 distinct strategy_type values among entered trades, got {entered_strategies}"
    )
    assert any(
        t.get("trigger_date") == dates[34]
        and (t.get("exit_date") is None or t["exit_date"] > dates[40])
        for t in entered
    )


def test_t3_10_conservative_daily_bar_priority_in_engine(e2e_db: dict[str, Any], market_factory):
    """T3-10: Same-day bar hitting both stop_loss and +6% target resolves to STOP_LOSS with daily-bar flag."""
    dates = market_factory.trading_dates("2026-09-01", 28)
    base = market_factory.make_pretrigger_momentum_stock("2330", dates, base_price=70.0)
    ref_close = float(base["close"].iloc[-1])
    stop_est = round(ref_close * 0.915, 2)
    ext = market_factory.append_execution_bars(base, "same_day_stop_and_be", ref_close, stop_est)
    all_dates = list(ext["date"].unique())
    market_factory.insert_quotes_df(e2e_db["trading_db"], pd.concat([market_factory.make_0050_series(all_dates, "bull"), ext], ignore_index=True))

    res = load_symbol("core.backtest_engine", "run_backtest")(
        symbol="2330", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"]
    )
    assert res["simulation_assumption"] == "daily_bar_conservative_approximation"
    late_exits = [t.get("exit_reason", "") for t in res["trades"] if (t.get("entry_date") or "") > dates[-1]]
    assert len(late_exits) >= 1, f"Expected filled trade from dates[-1] signal, got {res['trades']}"
    assert any("STOP_LOSS" in str(r).upper() for r in late_exits)


def test_t3_11_strategy_save_auto_reload_executes_in_backtest(
    api_client, e2e_db: dict[str, Any], market_factory
):
    """T3-11: Saving new @register_screener via Web API updates capabilities and runs in /api/backtest."""
    dates = market_factory.trading_dates("2026-09-01", 32)
    market_factory.insert_quotes_df(
        e2e_db["trading_db"],
        pd.concat([market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates)], ignore_index=True),
    )
    code = '''from plugins.registry import register_screener, ScreenResult

@register_screener(name="T3_SAVED_SCR", display_name="T3 Saved", regime="ANY", max_slots=3)
def evaluate(f, params=None):
    return ScreenResult(passed=f.close > 40.0, score=round(f.close, 2), reason="t3_saved")
'''
    r_save = api_client.post("/api/strategies/save", json={"filename": "screeners/t3_saved_scr.py", "content": code})
    assert r_save.status_code == 200
    final = api_client.poll_backtest({"symbol": "2330", "screener_id": "T3_SAVED_SCR", "execution_id": "DEFAULT_ATR"})
    assert final["status"] == "completed"


def test_t3_12_fastapi_async_portfolio_backtest_full_contract(
    api_client, e2e_db: dict[str, Any], market_factory
):
    """T3-12: Async POST /api/backtest (ALL + TIGHT_TRAIL) produces full frontend-aligned contract payload."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    market_factory.insert_quotes_df(
        e2e_db["trading_db"],
        pd.concat([market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates)], ignore_index=True),
    )
    final = api_client.poll_backtest({"symbol": "ALL", "screener_id": "MOMENTUM", "execution_id": "TIGHT_TRAIL"})
    res = final["result"]
    assert res["simulation_assumption"] == "daily_bar_conservative_approximation"
    for key in ("bars", "benchmark_bars", "trades", "equity_curve", "metrics", "strategy_breakdown", "exit_reason_breakdown"):
        assert key in res


def test_t3_13_ai_generate_self_repair_and_smoke_backtest(
    api_client, e2e_db: dict[str, Any], market_factory, mock_gemini
):
    """T3-13: bad_then_repaired Gemini output auto-repairs once and passes AST + mini-backtest smoke check."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    market_factory.insert_quotes_df(
        e2e_db["trading_db"],
        pd.concat([market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates)], ignore_index=True),
    )
    mock_gemini.mode = "bad_then_repaired"
    r = api_client.post("/api/ai/generate", json={"prompt": "Build an institutional trend screener", "layer": "screener"})
    assert r.status_code == 200
    body = r.json()
    assert body["validation"]["passed"] is True
    assert body["validation"]["attempts"] == 2
    assert body["validation"].get("smoke_test_summary") is not None


def test_t3_14_backtest_plus_strategy_content_into_ai_diagnose(
    api_client, e2e_db: dict[str, Any], market_factory, mock_gemini
):
    """T3-14: Real backtest result + strategy source feed cleanly into POST /api/ai/diagnose."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    market_factory.insert_quotes_df(
        e2e_db["trading_db"],
        pd.concat([market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates)], ignore_index=True),
    )
    bt = api_client.poll_backtest({"symbol": "2330", "screener_id": "MOMENTUM", "execution_id": "DEFAULT_ATR"})["result"]
    src = api_client.get("/api/strategies/content", params={"filename": "screeners/momentum.py"}).json()["content"]
    mock_gemini.mode = "diagnose"
    diag = api_client.post(
        "/api/ai/diagnose",
        json={"backtest_result": bt, "strategy_code": src, "screener_id": "MOMENTUM", "execution_id": "DEFAULT_ATR"},
    )
    assert diag.status_code == 200
    assert diag.json()["diagnosis"]
    assert len(diag.json()["recommendations"]) >= 1


def test_t3_15_scoped_deploy_creates_backup_and_sends_discord_alert(
    api_client, mock_pi_env, mock_discord, monkeypatch: pytest.MonkeyPatch
):
    """T3-15: Live deploy backs up Pi, copies only selected plugins, preserves unrelated Pi files, alerts Discord."""
    server_mod = load_symbol("web.server")
    patched = False
    for fn_name in ("is_twse_trading_hours", "_is_twse_trading_hours"):
        if hasattr(server_mod, fn_name):
            monkeypatch.setattr(server_mod, fn_name, lambda *a, **k: False)
            patched = True
    assert patched, "web.server must expose is_twse_trading_hours / _is_twse_trading_hours"

    resp = api_client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False},
    )
    assert resp.status_code == 200
    assert mock_pi_env.unrelated_pi_file.exists()
    assert len(list((mock_pi_env.pi_dir / ".backups").glob("*"))) >= 1
    assert len(mock_pi_env.copied_files) >= 2
    assert len(mock_discord.sent_messages) >= 1


def test_t3_16_deploy_trading_hours_guard_and_health_rollback(
    api_client, mock_pi_env, mock_discord, monkeypatch: pytest.MonkeyPatch
):
    """T3-16: Deploy enforces 08:50-13:35 CST guard and rolls back from .backups on failed health check."""
    server_mod = load_symbol("web.server")
    patched = False
    for fn_name in ("is_twse_trading_hours", "_is_twse_trading_hours"):
        if hasattr(server_mod, fn_name):
            monkeypatch.setattr(server_mod, fn_name, lambda *a, **k: True)
            patched = True
    assert patched, "web.server must expose is_twse_trading_hours / _is_twse_trading_hours"

    r_blocked = api_client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False, "force_restart": False},
    )
    assert r_blocked.status_code in (400, 409, 423) or r_blocked.json().get("status") in ("blocked", "warning", "error")
    assert mock_pi_env.copied_files == []

    # Now allow via force_restart=True, fail health check -> rollback
    pi_mom = mock_pi_env.pi_dir / "plugins" / "screeners" / "momentum.py"
    pi_mom.parent.mkdir(parents=True, exist_ok=True)
    pi_mom.write_text("# BEFORE_DEPLOY\n", encoding="utf-8")
    mock_pi_env.health_ok = False
    r_rb = api_client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False, "force_restart": True},
    )
    assert "rollback" in json.dumps(r_rb.json()).lower() or r_rb.json().get("rolled_back") is True
    assert pi_mom.read_text(encoding="utf-8") == "# BEFORE_DEPLOY\n"


def test_t3_17_broker_db_into_discord_commands_and_buttons(e2e_db: dict[str, Any], market_factory):
    """T3-17: Discord formatters & buttons match active DB state while ignoring BROKEN/EXPIRED."""
    market_factory.seed_legacy_pi_rows(e2e_db["trading_db"])
    bot_mod = load_symbol("bot.discord_bot")
    pos = bot_mod.format_positions(e2e_db["trading_db"])
    stats = bot_mod.format_stats(e2e_db["trading_db"])
    assert "2330" in pos
    assert "2603" in stats or "100" in stats
    assert "BROKEN" not in pos and "EXPIRED" not in stats
    assert len(pos) <= 1900 and len(stats) <= 1900


def test_t3_18_mcp_tools_parity_with_direct_python_engine(
    mcp_stdio_client, e2e_db: dict[str, Any], market_factory
):
    """T3-18: MCP list_plugins & run_backtest outputs match direct Python engine metrics."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    market_factory.insert_quotes_df(
        e2e_db["trading_db"],
        pd.concat([market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates)], ignore_index=True),
    )
    direct = load_symbol("core.backtest_engine", "run_backtest")(
        symbol="2330", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"]
    )
    with mcp_stdio_client() as client:
        lp = client.call("tools/call", {"name": "list_plugins", "arguments": {}})
        assert lp["result"].get("isError") is not True
        lp_payload = parse_mcp_tool_json(lp["result"])
        lp_dump = json.dumps(lp_payload)
        assert "MOMENTUM" in lp_dump and "DEFAULT_ATR" in lp_dump

        mcp_bt = client.call(
            "tools/call",
            {"name": "run_backtest", "arguments": {"symbol": "2330", "screener_id": "MOMENTUM", "execution_id": "DEFAULT_ATR"}},
        )
        assert mcp_bt["result"].get("isError") is not True
        parsed = parse_mcp_tool_json(mcp_bt["result"])
        assert parsed.get("status", "success") == "success"
        assert direct["metrics"]["total_trades"] >= 1
        assert parsed["metrics"]["total_trades"] == direct["metrics"]["total_trades"]
        assert parsed["metrics"]["final_equity"] == pytest.approx(direct["metrics"]["final_equity"], rel=1e-4)


def test_t3_19_mcp_query_local_db_and_tool_boundary(mcp_stdio_client, e2e_db: dict[str, Any]):
    """T3-19: query_local_db runs SELECT cleanly, blocks DELETE, and tw-quant-mcp exposes exact 5 tools."""
    with mcp_stdio_client() as client:
        tools = {t["name"] for t in client.call("tools/list")["result"]["tools"]}
        assert tools == {"run_backtest", "list_plugins", "get_plugin_details", "query_local_db", "deploy_to_pi"}
        sel = client.call("tools/call", {"name": "query_local_db", "arguments": {"sql": "SELECT available_cash FROM account WHERE id=1"}})
        assert "1000000" in json.dumps(sel["result"])
        mut = client.call("tools/call", {"name": "query_local_db", "arguments": {"sql": "DELETE FROM account"}})
        assert "error" in json.dumps(mut).lower() or mut["result"].get("isError") is True


def test_t3_20_fastapi_openapi_and_nextjs_frontend_contract_alignment(api_client):
    """T3-20: FastAPI /openapi.json paths align with web/frontend/services/api.ts & types/*.ts."""
    schema = api_client.get("/openapi.json").json()
    paths = set(schema.get("paths", {}).keys())
    expected_routes = {
        "/api/capabilities",
        "/api/symbols",
        "/api/backtest",
        "/api/tasks/progress",
        "/api/plugins/reload",
        "/api/data/sync",
        "/api/strategies/content",
        "/api/strategies/save",
        "/api/ai/generate",
        "/api/ai/diagnose",
        "/api/deploy",
        "/api/live/overview",
    }
    assert expected_routes.issubset(paths), f"Missing FastAPI routes: {expected_routes - paths}"

    fe_dir = REPO_ROOT / "web" / "frontend"
    api_ts = (fe_dir / "services" / "api.ts").read_text(encoding="utf-8")
    for route in ("/capabilities", "/symbols", "/backtest", "/tasks/progress", "/strategies/content", "/strategies/save", "/ai/generate", "/ai/diagnose", "/deploy", "/live/overview"):
        assert route in api_ts, f"Frontend services/api.ts missing route '{route}'"

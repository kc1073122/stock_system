"""Tier 5 White-Box Adversarial Regression & Edge-Case Hardening Suite (`FINAL_T5`).

100% offline-safe: no live Pi SSH/SCP, no TWSE HTTP, no Gemini API, no Discord API,
and zero leftover files in `plugins/` or `data/`.
"""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import sqlite3
import subprocess
import sys
import threading
import types
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import bot.discord_bot as discord_bot
import core.backtest_engine as backtest_engine
import core.config as core_config
import core.data_manager as data_manager
import core.feature_engine as feature_engine
import mcp_server
import plugins.registry as plugins_registry
import web
import web.server as ws
from core.broker import Broker


def _make_trading_dates(n: int, start: date = date(2026, 9, 1)) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def _seed_db_from_df(db_path: Path, df: pd.DataFrame, cfg: core_config.Config) -> None:
    data_manager.init_db(db_path, config=cfg)
    conn = data_manager.get_connection(db_path, config=cfg)
    try:
        with conn:
            for sid in df["stock_id"].unique():
                conn.execute(
                    "INSERT OR IGNORE INTO stocks (stock_id, stock_name, market, is_active) VALUES (?, ?, '上市', 1)",
                    (str(sid), f"Stock_{sid}"),
                )
            for row in df.to_dict("records"):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO daily_quotes (
                        date, stock_id, open, high, low, close, volume, value,
                        foreign_buy_shares, trust_buy_shares, dealer_buy_shares,
                        margin_balance, margin_change
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["date"],
                        row["stock_id"],
                        None if pd.isna(row["open"]) else float(row["open"]),
                        None if pd.isna(row["high"]) else float(row["high"]),
                        None if pd.isna(row["low"]) else float(row["low"]),
                        None if pd.isna(row["close"]) else float(row["close"]),
                        0 if pd.isna(row["volume"]) else int(row["volume"]),
                        0 if pd.isna(row["value"]) else int(row["value"]),
                        0 if pd.isna(row["foreign_buy_shares"]) or not math.isfinite(float(row["foreign_buy_shares"])) else int(row["foreign_buy_shares"]),
                        0 if pd.isna(row["trust_buy_shares"]) or not math.isfinite(float(row["trust_buy_shares"])) else int(row["trust_buy_shares"]),
                        0 if pd.isna(row["dealer_buy_shares"]) or not math.isfinite(float(row["dealer_buy_shares"])) else int(row["dealer_buy_shares"]),
                        None if pd.isna(row["margin_balance"]) else float(row["margin_balance"]),
                        None if pd.isna(row["margin_change"]) else float(row["margin_change"]),
                    ),
                )
    finally:
        conn.close()


@pytest.fixture()
def web_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated FastAPI TestClient & sandboxed plugins/db inside tmp_path."""
    db_path = tmp_path / "trading.db"
    research_db = tmp_path / "research_cache.db"
    sandbox_plugins = tmp_path / "plugins_sandbox"
    shutil.copytree(ws._DEFAULT_PLUGINS_DIR, sandbox_plugins)

    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("RESEARCH_CACHE_DB_PATH", str(research_db))
    monkeypatch.setenv("PLUGINS_DIR", str(sandbox_plugins))
    monkeypatch.setenv("PI_HOST", "127.0.0.1")
    monkeypatch.setenv("PI_USER", "testbot")
    monkeypatch.setenv("PI_STOCK_DIR", str(tmp_path / "pi_stock_system"))
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "")
    monkeypatch.setenv("DISCORD_CHANNEL_ID", "")
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "")
    monkeypatch.setattr(ws, "PLUGINS_DIR", sandbox_plugins)

    cfg = core_config.reload_config(env_path=tmp_path / ".noenv")
    plugins_registry.reload_plugins(plugins_dir=sandbox_plugins)
    ws._LAST_PLUGINS_DIR = sandbox_plugins.resolve()

    return types.SimpleNamespace(
        client=TestClient(web.app),
        tmp_path=tmp_path,
        db_path=db_path,
        plugins_dir=sandbox_plugins,
        cfg=cfg,
    )


# ---------------------------------------------------------------------------
# 1. Core Feature Engine (M8, L1)
# ---------------------------------------------------------------------------


def test_t5_winsorize_and_zscore_isolates_nonfinite() -> None:
    res = feature_engine.winsorize_and_zscore(
        [1.0, float("nan"), 3.0, float("inf"), float("-inf")]
    )
    assert len(res) == 5
    assert res[0] == pytest.approx(-1.0)
    assert math.isnan(res[1])
    assert res[2] == pytest.approx(1.0)
    assert math.isnan(res[3])
    assert math.isnan(res[4])

    # All-nonfinite input returns all-nan without raising
    all_bad = feature_engine.winsorize_and_zscore([float("nan"), float("inf")])
    assert len(all_bad) == 2 and all(math.isnan(x) for x in all_bad)

    # All-finite parity preserved
    assert feature_engine.winsorize_and_zscore([10.0, 10.0, 10.0]) == [0.0, 0.0, 0.0]


def test_t5_compute_features_inf_chips_and_dirty_ohlcv(
    sample_quotes_df: pd.DataFrame, isolated_config: core_config.Config
) -> None:
    df = sample_quotes_df.copy()
    for col in ("foreign_buy_shares", "trust_buy_shares", "dealer_buy_shares"):
        df[col] = df[col].astype("float64")
    last_date = sorted(df["date"].astype(str).unique())[-1]

    # Inject Inf/-Inf into chip columns on 2330 and dirty 0/NaN OHLCV on a suspended row
    mask_2330 = (df["stock_id"] == "2330") & (df["date"] == last_date)
    df.loc[mask_2330, "foreign_buy_shares"] = float("inf")
    df.loc[mask_2330, "trust_buy_shares"] = float("-inf")
    df.loc[mask_2330, "dealer_buy_shares"] = float("nan")

    mask_9998 = (df["stock_id"] == "9998") & (df["date"] == last_date)
    df.loc[mask_9998, "open"] = 0.0
    df.loc[mask_9998, "close"] = 0.0
    df.loc[mask_9998, "volume"] = 0

    features = feature_engine.compute_features(df, benchmark_id="0050", config=isolated_config)
    day_snaps = features[last_date]

    snap_2330 = day_snaps["2330"]
    assert isinstance(snap_2330.inst_today_lots, int)
    assert isinstance(snap_2330.trust_net_lots_5d, int)
    assert math.isfinite(snap_2330.z_A)
    assert snap_2330.margin_data_available is True

    # Dirty 0-close/0-volume stock excluded from Z-score cohort
    snap_9998 = day_snaps["9998"]
    assert math.isnan(snap_9998.z_A)

    # 9999 (NaN margin) stays distinct from 2317 (0 margin change)
    assert day_snaps["9999"].margin_data_available is False
    assert day_snaps["2317"].margin_data_available is True
    assert day_snaps["2317"].margin_change == 0.0


# ---------------------------------------------------------------------------
# 2. Data Manager (M6)
# ---------------------------------------------------------------------------


def test_t5_sync_from_pi_rejects_memory_and_empty_args(
    tmp_path: Path, isolated_config: core_config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = False

    def _forbid_run(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("subprocess.run must not be called on invalid sync_from_pi args")

    monkeypatch.setattr(subprocess, "run", _forbid_run)

    with pytest.raises(ValueError, match=":memory:"):
        data_manager.sync_from_pi(db_path=":memory:", config=isolated_config)

    with pytest.raises(ValueError, match="host"):
        data_manager.sync_from_pi(db_path=tmp_path / "x.db", host="", config=isolated_config)

    with pytest.raises(ValueError, match="remote_path"):
        data_manager.sync_from_pi(
            db_path=tmp_path / "x.db", remote_path="   ", config=isolated_config
        )

    assert not called
    assert not (Path.cwd() / ":memory:").exists()


def test_t5_twse_parsers_survive_malformed_json_shapes(
    isolated_config: core_config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # _select_twse_table with None fields, None row[0], dict row[0], non-dict table
    assert (
        data_manager._select_twse_table(
            [
                "not_a_dict",  # type: ignore[list-item]
                {"fields": None, "data": [["BAD", "x"]]},
                {"fields": ["證券代號", "收盤價"], "data": [None]},
                {"fields": ["other"], "data": [{"a": 1, "b": 2, "c": 3}]},
            ],
            field_hints=("證券代號", "收盤價"),
            min_cols=2,
        )
        == []
    )
    # fields=None with valid stock code row still safely falls back to 3rd pass without TypeError
    assert data_manager._select_twse_table(
        [{"fields": None, "data": [["2330", "台積電"]]}],
        field_hints=("證券代號", "收盤價"),
        min_cols=2,
    ) == [["2330", "台積電"]]

    for bad_payload in ([None], ["bad"], None, {"unexpected": True}):
        monkeypatch.setattr(data_manager, "_http_get_json", lambda *a, **kw: bad_payload)
        assert data_manager._fetch_stock_day_all_quotes("2026-11-20", isolated_config, None) == []


# ---------------------------------------------------------------------------
# 3. Broker & Backtest Engine (H3)
# ---------------------------------------------------------------------------


def test_t5_broker_rejects_nan_negative_overrides_and_bad_stop(
    isolated_config: core_config.Config,
) -> None:
    bad_kwargs_list: list[dict[str, Any]] = [
        {"min_broker_fee": float("nan")},
        {"min_broker_fee": float("inf")},
        {"min_broker_fee": -1.0},
        {"min_broker_fee": True},
        {"initial_capital": 0.0},
        {"initial_capital": -1000.0},
        {"initial_capital": float("nan")},
        {"initial_capital": True},
        {"broker_fee_rate": -0.01},
        {"broker_fee_rate": 0.5},
        {"broker_fee_rate": float("nan")},
        {"tax_rate": -0.01},
        {"slippage_rate": 0.25},
        {"max_positions": 0},
        {"max_positions": True},
        {"shares_per_lot": 0},
        {"shares_per_lot": False},
    ]
    for kwargs in bad_kwargs_list:
        with pytest.raises(ValueError):
            Broker(config=isolated_config, db_path=None, **kwargs)

    b = Broker(config=isolated_config, db_path=None)
    for bad_stop in (float("nan"), float("inf"), -1.0, True):
        with pytest.raises(ValueError):
            b.submit_order("2330", "2026-11-19", 100.0, 1, bad_stop)  # type: ignore[arg-type]


def test_t5_broker_holding_market_value_ignores_nonfinite_price_map(
    isolated_config: core_config.Config,
) -> None:
    b = Broker(config=isolated_config, db_path=None, min_broker_fee=20.0)
    order = b.submit_order("2330", "2026-11-18", 100.0, 1, 92.0, valid_date="2026-11-19")
    b.transition_trade(order["id"], "HOLDING", date="2026-11-19", price=100.0, apply_slippage=False)

    for bad_pmap in (
        {"2330": float("nan")},
        {"2330": float("inf")},
        {"2330": -5.0},
        {"2330": 0.0},
        {"2330": True},
    ):
        snap = b.record_equity("2026-11-20", bad_pmap)  # type: ignore[arg-type]
        assert math.isfinite(snap["holding_market_value"])
        assert math.isfinite(snap["total_equity"])
        assert snap["holding_market_value"] == pytest.approx(100_000.0)


def test_t5_backtest_engine_rejects_invalid_min_fee_and_handles_dirty_zero_bar(
    tmp_db_path: Path, sample_quotes_df: pd.DataFrame, isolated_config: core_config.Config
) -> None:
    _seed_db_from_df(tmp_db_path, sample_quotes_df, isolated_config)

    for bad_fee in (float("nan"), float("-inf"), -5.0, True):
        with pytest.raises(ValueError):
            backtest_engine.run_backtest(
                symbol="2330",
                screener_id="MOMENTUM",
                execution_id="DEFAULT_ATR",
                min_broker_fee=bad_fee,  # type: ignore[arg-type]
                db_path=tmp_db_path,
                config=isolated_config,
            )

    # Inject a dirty zero-bar mid-series for 0050 and run single-symbol 0050
    conn = data_manager.get_connection(tmp_db_path, config=isolated_config)
    dates = sorted(sample_quotes_df["date"].astype(str).unique())
    mid_d = dates[15]
    with conn:
        conn.execute(
            "UPDATE daily_quotes SET open = 0, high = 0, low = 0, close = 0, volume = 0, value = 0 "
            "WHERE date = ? AND stock_id = '0050'",
            (mid_d,),
        )
    conn.close()

    res = backtest_engine.run_backtest(
        symbol="0050",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        db_path=tmp_db_path,
        config=isolated_config,
    )
    assert res["status"] == "success"
    assert math.isfinite(res["metrics"]["final_equity"])
    assert math.isfinite(res["metrics"]["total_commission"])
    assert math.isfinite(res["metrics"]["total_tax"])
    assert math.isfinite(res["metrics"]["total_slippage"])


def test_t5_backtest_same_day_fill_stop_priority_and_multi_screener_round_robin(
    tmp_db_path: Path, isolated_config: core_config.Config
) -> None:
    dates = _make_trading_dates(30)
    rows: list[dict[str, Any]] = []
    # Build 6 liquid stocks + 0050 so multi-screener exceeds 5 slots and tests Round-Robin & cap
    stock_ids = ["2330", "2317", "2454", "2303", "2881", "2882"]
    for i, d in enumerate(dates):
        bm_c = 100.0 + i * 0.5
        rows.append(
            {
                "date": d,
                "stock_id": "0050",
                "open": bm_c - 0.2,
                "high": bm_c + 0.3,
                "low": bm_c - 0.3,
                "close": bm_c,
                "volume": 10_000_000,
                "value": int(bm_c * 10_000_000),
                "foreign_buy_shares": 100_000,
                "trust_buy_shares": 50_000,
                "dealer_buy_shares": 0,
                "margin_balance": 1000,
                "margin_change": 0,
            }
        )
        for idx_s, sid in enumerate(stock_ids):
            base = 80.0 + idx_s * 10.0
            c = base + i * 0.9
            # Black K (open > close) on days < 25 so MOMENTUM/TRUST only trigger from day 25
            o = (c + 0.4) if (sid == "2330" and i < 25) else (c - 0.4)
            h = max(o, c) + 0.3
            l = min(o, c) - 0.3
            vol = 4_000_000
            if i == 25:
                # Breakout bar for TRUST_BREAKOUT (vol_ratio ~ 2.0x) and MOMENTUM
                vol = 8_000_000
                h = c + 0.5
            if i == 26 and sid == "2330":
                # Same-day OPEN_FILL at ~o (<=+2% gap), then wide bar hitting BOTH stop_loss (<60) and +10% breakeven
                o = c * 1.005
                l = c * 0.80
                h = c * 1.15
                c = c * 1.10
            rows.append(
                {
                    "date": d,
                    "stock_id": sid,
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": vol,
                    "value": int(c * vol),
                    "foreign_buy_shares": 600_000,
                    "trust_buy_shares": 400_000,
                    "dealer_buy_shares": 50_000,
                    "margin_balance": 10_000 - i * 20,
                    "margin_change": -20,
                }
            )

    df = pd.DataFrame(rows)
    _seed_db_from_df(tmp_db_path, df, isolated_config)

    # 1. Single-symbol same-day conflict on 2330 must exit STOP_LOSS (not BREAKEVEN/HOLD)
    single = backtest_engine.run_backtest(
        symbol="2330",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        db_path=tmp_db_path,
        config=isolated_config,
    )
    stop_trades = [t for t in single["trades"] if t.get("exit_reason") == "STOP_LOSS"]
    assert len(stop_trades) >= 1
    # Verify same-day exit (entry_date == exit_date on day index 26)
    assert any(t["entry_date"] == t["exit_date"] == dates[26] for t in stop_trades)

    # 2. Multi-screener Round-Robin respects 5-slot cap & deduplicates stock_id per entry cycle
    port = backtest_engine.run_backtest(
        symbol="ALL",
        screener_id="MOMENTUM,TRUST_BREAKOUT",
        execution_id="DEFAULT_ATR",
        db_path=tmp_db_path,
        config=isolated_config,
    )
    assert port["status"] == "success"
    assert port["metrics"]["total_trades"] >= 1
    # Never hold > 5 simultaneous positions on any date
    for d in dates:
        active_on_d = [
            t
            for t in port["trades"]
            if t.get("entry_date")
            and t["entry_date"] <= d
            and (t.get("exit_date") is None or t["exit_date"] > d)
        ]
        assert len(active_on_d) <= 5


# ---------------------------------------------------------------------------
# 4. Plugins (M7)
# ---------------------------------------------------------------------------


def test_t5_plugins_handle_none_param_values_without_typeerror(
    sample_quotes_df: pd.DataFrame, isolated_config: core_config.Config
) -> None:
    features = feature_engine.compute_features(
        sample_quotes_df, benchmark_id="0050", config=isolated_config
    )
    last_date = sorted(features.keys())[-1]
    snap = features[last_date]["2330"]

    for scr in plugins_registry.list_screeners():
        res = scr.evaluate(
            snap,
            {
                "price_min": None,
                "price_max": None,
                "min_turnover": None,
                "max_bias_ma20": None,
                "max_upper_shadow_pct": None,
                "weight_a": None,
                "weight_b": None,
                "weight_c": None,
                "bias_min": None,
                "bias_max": None,
                "vol_ratio_min": None,
                "vol_ratio_max": None,
                "candle_rule": None,
                "max_bias_ma5": None,
                "min_trust_buy_days_5d": None,
                "max_range_10d_pct": None,
                "min_k_body_pct": None,
            },
        )
        assert isinstance(res.passed, bool)

    # Valid non-None invalid candle_rule must still raise ValueError
    pb = plugins_registry.get_screener("PULLBACK_20MA")
    with pytest.raises(ValueError, match="Unsupported candle_rule"):
        pb.evaluate(snap, {"candle_rule": "invalid_rule"})

    for ex in plugins_registry.list_executions():
        sizing = ex.on_sizing(
            snap,
            1_000_000.0,
            1_000_000.0,
            isolated_config,
            {
                "atr_multiplier": None,
                "max_risk_distance_pct": None,
                "breakeven_threshold": None,
                "max_open_gap_pct": None,
                "time_stop_days": None,
            },
        )
        assert isinstance(sizing["order_lots"], int)
        pos_res = ex.on_position_quote(
            {
                "entry_price": 100.0,
                "stop_loss_price": 92.0,
                "peak_price": 103.0,
                "trough_price": 99.0,
                "holding_days": 2,
                "is_breakeven_active": False,
            },
            {"open": 101.0, "high": 103.0, "low": 100.0, "close": 102.0},
            {"ma5": 100.0, "ma10": 98.0},
            isolated_config,
            {
                "breakeven_threshold": None,
                "breakeven_buffer_pct": None,
                "trailing_profit_pct": None,
                "time_stop_days": None,
                "time_stop_extend_days": None,
            },
        )
        assert pos_res["action"] in ("HOLD", "EXIT", "ACTIVATE_BREAKEVEN", "EXTEND_TIME_STOP")


# ---------------------------------------------------------------------------
# 5. Web Server (H2, M1, M4, M5, TaskManager, T4-05)
# ---------------------------------------------------------------------------


def test_t5_live_overview_normalizes_profit_factor_and_zero_close(
    web_sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    pi_db = web_sandbox.tmp_path / "pi_live.db"
    data_manager.init_db(pi_db, config=web_sandbox.cfg)
    conn = sqlite3.connect(str(pi_db))
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO stocks (stock_id, stock_name) VALUES ('2330', '台積電'), ('2317', '鴻海')"
        )
        # 1 closed win (+7500) and 0 losses -> profit_factor must be 99.9 (not 7500.0)
        conn.execute(
            "INSERT INTO trades (stock_id, status, entry_date, entry_price, exit_date, exit_price, exit_reason, order_lots, strategy_type, net_pnl) "
            "VALUES ('2317', 'CLOSED', '2026-10-01', 100.0, '2026-10-05', 108.0, 'TRAILING_STOP', 1, 'MOMENTUM', 7500.0)"
        )
        # 1 HOLDING stock whose latest daily_quotes close is 0.0 -> must fall back to entry_price 100.0
        conn.execute(
            "INSERT INTO trades (stock_id, status, entry_date, entry_price, stop_loss_price, order_lots, strategy_type) "
            "VALUES ('2330', 'HOLDING', '2026-11-18', 100.0, 92.0, 1, 'MOMENTUM')"
        )
        conn.execute(
            "INSERT INTO daily_quotes (date, stock_id, open, high, low, close, volume, value) "
            "VALUES ('2026-11-19', '2330', 0.0, 0.0, 0.0, 0.0, 0, 0)"
        )
    conn.close()

    monkeypatch.setenv("PI_DB_PATH", str(pi_db))
    monkeypatch.setenv("PI_PYTHON_BIN", sys.executable)
    core_config.reload_config(env_path=web_sandbox.tmp_path / ".noenv")

    orig_run = subprocess.run

    def _mock_ssh(cmd: Any, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        if Path(str(cmd_list[0])).name == "ssh":
            return orig_run(["bash", "-lc", str(cmd_list[-1])], capture_output=True, text=True)
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _mock_ssh)
    resp = web_sandbox.client.get("/api/live/overview")
    assert resp.status_code == 200
    body = resp.json()
    assert body["stats"]["profit_factor"] == pytest.approx(99.9)
    assert len(body["positions"]) == 1
    assert body["positions"][0]["live_price"] == pytest.approx(100.0)
    assert body["positions"][0]["unrealized_pnl"] == pytest.approx(0.0)


def test_t5_deploy_rollback_continues_on_partial_failure_and_rejects_empty_file_path(
    web_sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Partial rollback failure on file 1 does NOT skip restoring file 2 or deleting deploy_config.json
    pi_dir = web_sandbox.tmp_path / "pi_partial"
    bak_dir = pi_dir / ".backups" / "20261130_010000"
    (pi_dir / "plugins" / "screeners").mkdir(parents=True)
    (pi_dir / "plugins" / "executions").mkdir(parents=True)
    (bak_dir / "plugins" / "screeners").mkdir(parents=True)
    (bak_dir / "plugins" / "executions").mkdir(parents=True)

    f1 = pi_dir / "plugins" / "screeners" / "a.py"
    f2 = pi_dir / "plugins" / "executions" / "b.py"
    cfg_f = pi_dir / "deploy_config.json"
    f1.write_text("# NEW_A\n", encoding="utf-8")
    f2.write_text("# NEW_B\n", encoding="utf-8")
    cfg_f.write_text('{"new": true}\n', encoding="utf-8")
    (bak_dir / "plugins" / "screeners" / "a.py").write_text("# OLD_A\n", encoding="utf-8")
    (bak_dir / "plugins" / "executions" / "b.py").write_text("# OLD_B\n", encoding="utf-8")

    # Make f1 and its parent dir read-only to force file-1 restore failure
    f1.chmod(0o444)
    f1.parent.chmod(0o555)
    orig_run = subprocess.run

    def _bash_ssh(cmd: Any, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        if Path(str(cmd_list[0])).name == "ssh":
            return orig_run(["bash", "-lc", str(cmd_list[-1])], capture_output=True, text=True)
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _bash_ssh)
    try:
        rb_ok = ws._rollback_pi_deploy(
            ["ssh", "bot@127.0.0.1"],
            str(pi_dir),
            str(bak_dir),
            ["plugins/screeners/a.py", "plugins/executions/b.py", "deploy_config.json"],
        )
        assert rb_ok is False
        assert f2.read_text(encoding="utf-8") == "# OLD_B\n"
        assert not cfg_f.exists()
    finally:
        f1.parent.chmod(0o755)
        f1.chmod(0o644)

    # 2. T4-05 prior deploy_config.json vs newly created deploy_config.json
    pi_t4 = web_sandbox.tmp_path / "pi_t405"
    (pi_t4 / "plugins" / "screeners").mkdir(parents=True)
    (pi_t4 / "plugins" / "executions").mkdir(parents=True)
    prior_cfg = pi_t4 / "deploy_config.json"
    prior_cfg.write_text('{"prior": 1}\n', encoding="utf-8")

    monkeypatch.setenv("PI_STOCK_DIR", str(pi_t4))
    core_config.reload_config(env_path=web_sandbox.tmp_path / ".noenv")
    monkeypatch.setattr(ws, "is_twse_trading_hours", lambda *a, **kw: False)

    def _mock_deploy_proc(cmd: Any, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        exe = Path(str(cmd_list[0])).name
        if len(cmd_list) >= 3 and cmd_list[1] == "-m" and cmd_list[2] == "pytest":
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if exe == "scp":
            src = Path(cmd_list[-2])
            dst = Path(str(cmd_list[-1]).split(":", 1)[1])
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if exe == "ssh":
            remote_cmd = str(cmd_list[-1])
            if "systemctl" in remote_cmd:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="inactive")
            return orig_run(["bash", "-lc", remote_cmd], capture_output=True, text=True)
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _mock_deploy_proc)

    # Prior deploy_config.json exists -> rollback restores prior content
    r_prior = web_sandbox.client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False, "force_restart": True},
    )
    assert r_prior.status_code == 502
    assert r_prior.json()["rolled_back"] is True
    assert prior_cfg.read_text(encoding="utf-8") == '{"prior": 1}\n'

    # No prior deploy_config.json (separate Pi dir to avoid same-second backup_dir reuse) -> rollback removes newly copied deploy_config.json
    pi_t4_new = web_sandbox.tmp_path / "pi_t405_new"
    (pi_t4_new / "plugins" / "screeners").mkdir(parents=True)
    (pi_t4_new / "plugins" / "executions").mkdir(parents=True)
    monkeypatch.setenv("PI_STOCK_DIR", str(pi_t4_new))
    core_config.reload_config(env_path=web_sandbox.tmp_path / ".noenv")

    r_new = web_sandbox.client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False, "force_restart": True},
    )
    assert r_new.status_code == 502
    assert r_new.json()["rolled_back"] is True
    assert not (pi_t4_new / "deploy_config.json").exists()

    # 3. Dynamically registered in-memory plugin (file_path="") rejected with 422 before pytest/SSH
    proc_calls: list[Any] = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: proc_calls.append(a))
    with plugins_registry._REGISTRY_LOCK:
        plugins_registry._SCREENER_REGISTRY["IN_MEM_SCR"] = plugins_registry.ScreenerSpec(
            name="IN_MEM_SCR",
            display_name="InMem",
            regime="ANY",
            max_slots=1,
            fn=lambda f, p=None: plugins_registry.ScreenResult(False, 0.0, ""),
            description="",
            file_path="",
        )
    try:
        r_mem = web_sandbox.client.post(
            "/api/deploy",
            json={"screener_ids": ["IN_MEM_SCR"], "execution_id": "DEFAULT_ATR", "dry_run": False},
        )
        assert r_mem.status_code == 422
        assert proc_calls == []
    finally:
        with plugins_registry._REGISTRY_LOCK:
            plugins_registry._SCREENER_REGISTRY.pop("IN_MEM_SCR", None)


def test_t5_backtest_endpoint_rejects_overflow_epoch_and_bad_dates_with_422(
    web_sandbox,
) -> None:
    for payload in (
        {"symbol": "2330", "screener_id": "MOMENTUM", "start_time": 1e20},
        {"symbol": "2330", "screener_id": "MOMENTUM", "start_time": -1e20},
        {"symbol": "2330", "screener_id": "MOMENTUM", "start_date": "2026-99-99"},
        {"symbol": "2330", "screener_id": "MOMENTUM", "end_date": "not-a-date"},
    ):
        r = web_sandbox.client.post("/api/backtest", json=payload)
        assert r.status_code == 422

    # Direct NaN timestamp check (JSON disallows NaN literals, so also probe _epoch_to_date_str)
    from fastapi import HTTPException

    for bad_ts in (float("nan"), float("inf"), True):
        with pytest.raises(HTTPException) as ei:
            ws._epoch_to_date_str(bad_ts)  # type: ignore[arg-type]
        assert ei.value.status_code == 422


def test_t5_ai_generate_execution_fake_trade_has_is_breakeven_active(
    web_sandbox,
) -> None:
    exec_code = '''
from plugins.registry import register_execution, ExecutionPlugin

@register_execution(name="T5_EXEC_CHECK", display_name="T5", description="checks is_breakeven_active")
class T5Exec(ExecutionPlugin):
    def on_sizing(self, snapshot, equity, free_cash, config, params=None):
        return {"order_lots": 1, "stop_loss_price": round(snapshot.close * 0.94, 2)}
    def on_entry_quote(self, trade, quote, config, params=None):
        _ = trade["trigger_close"]
        _ = trade["valid_date"]
        _ = trade["max_open_gap_pct"]
        return {"action": "FILL", "raw_price": quote["open"]}
    def on_position_quote(self, trade, quote, indicators, config, params=None):
        _ = trade["is_breakeven_active"]
        return {"action": "HOLD"}
'''
    before_execs = set(plugins_registry._EXECUTION_REGISTRY.keys())
    ok, errs, summary, _ = ws._validate_generated_plugin(exec_code, "execution", web_sandbox.cfg)
    assert ok is True, f"errs={errs}, summary={summary}"
    assert "T5_EXEC_CHECK" not in plugins_registry._EXECUTION_REGISTRY
    assert set(plugins_registry._EXECUTION_REGISTRY.keys()) == before_execs


def test_t5_task_manager_prunes_oldest_completed_under_concurrency() -> None:
    tm = ws.TaskManager(max_workers=4, max_tasks=10)
    running_ids = [tm.create_task() for _ in range(3)]
    completed_ids: list[str] = []
    lock = threading.Lock()

    def _worker(idx: int) -> None:
        tid = tm.create_task()
        if idx % 2 == 0:
            tm.complete(tid, {"idx": idx})
        else:
            tm.fail(tid, f"err-{idx}")
        with lock:
            completed_ids.append(tid)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(25)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    # All 3 still-running tasks must be preserved; completed/error pruned down to max_tasks
    for rid in running_ids:
        state = tm.get(rid)
        assert state is not None and state["status"] == "running"
    assert len(tm._tasks) <= 10


# ---------------------------------------------------------------------------
# 6. Discord Bot (M2, L2, L3)
# ---------------------------------------------------------------------------


def test_t5_twstock_realtime_malformed_partial_zero_comma_and_timeout(
    tmp_db_path: Path, isolated_config: core_config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeRT:
        @staticmethod
        def get(stock_ids: list[str]) -> dict[str, Any]:
            # Must receive deduplicated list
            assert len(stock_ids) == len(set(stock_ids))
            return {
                "2330": {"success": True, "realtime": ["malformed_list"]},
                "2317": {
                    "success": True,
                    "realtime": {
                        "latest_trade_price": "0.00",
                        "best_bid_price": ["-", "150.50"],
                        "best_ask_price": ["151.00"],
                    },
                },
                "2454": {
                    "success": True,
                    "realtime": {
                        "latest_trade_price": "1,050.00",
                    },
                },
                "2303": {
                    "success": True,
                    "realtime": {
                        "latest_trade_price": "-",
                        "best_bid_price": ["-"],
                        "best_ask_price": ["42.50"],
                    },
                },
            }

    fake_twstock = types.SimpleNamespace(realtime=_FakeRT())
    monkeypatch.setitem(sys.modules, "twstock", fake_twstock)

    prices = discord_bot._fetch_realtime_prices(["2330", "2317", "2454", "2303", "2330"])
    assert "2330" not in prices
    assert prices["2317"] == pytest.approx(150.50)
    assert prices["2454"] == pytest.approx(1050.0)
    assert prices["2303"] == pytest.approx(42.50)

    # Timeout/exception in twstock.realtime.get falls back cleanly to SQLite close / entry_price
    conn = sqlite3.connect(str(tmp_db_path))
    with conn:
        conn.execute("INSERT OR IGNORE INTO stocks (stock_id, stock_name) VALUES ('2330', '台積電')")
        conn.execute(
            "INSERT INTO trades (stock_id, status, entry_date, entry_price, stop_loss_price, order_lots, strategy_type) "
            "VALUES ('2330', 'HOLDING', '2026-11-18', 100.0, 92.0, 1, 'MOMENTUM')"
        )
        conn.execute(
            "INSERT INTO daily_quotes (date, stock_id, open, high, low, close, volume, value) "
            "VALUES ('2026-11-19', '2330', 104.0, 106.0, 103.0, 105.0, 1000000, 105000000)"
        )
    conn.close()

    def _boom(_sids: list[str]) -> Any:
        raise TimeoutError("simulated twstock timeout")

    monkeypatch.setitem(
        sys.modules, "twstock", types.SimpleNamespace(realtime=types.SimpleNamespace(get=_boom))
    )
    pos_txt = discord_bot.format_positions(tmp_db_path, config=isolated_config, fetch_realtime=True)
    assert "2330" in pos_txt and "105.00" in pos_txt

    # L2: TradingControlPanelView.positions_button offloads via asyncio.to_thread
    async def _run_btn() -> list[str]:
        view = discord_bot.TradingControlPanelView(db_path=tmp_db_path, config=isolated_config)
        replies: list[str] = []

        class _Resp:
            async def send_message(self, content: Any = None, **kw: Any) -> None:
                replies.append(str(content))

        fake_int = type("FakeInt", (), {"response": _Resp()})()
        for child in view.children:
            await child.callback(fake_int)
        return replies

    replies = asyncio.run(_run_btn())
    assert len(replies) == 3 and "105.00" in replies[0]

    # L3: Empty/tag-only HTML does not POST blank message, while split_discord_text("", ...) stays [""]
    assert discord_bot.split_discord_text("", max_len=1900) == [""]
    posted: list[Any] = []
    import requests

    monkeypatch.setattr(requests, "post", lambda *a, **kw: posted.append(kw))
    assert discord_bot.send_notification("<b></b>", level="INFO", config=isolated_config) is False
    assert posted == []


# ---------------------------------------------------------------------------
# 7. MCP Server (H1, M3, SQL Adversarial Bypasses)
# ---------------------------------------------------------------------------


def test_t5_mcp_deploy_rollback_checks_ssh_failure_and_partial_file_errors(
    tmp_path: Path, isolated_config: core_config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    pi_dir = tmp_path / "pi_mcp"
    (pi_dir / "plugins" / "screeners").mkdir(parents=True)
    mom_file = pi_dir / "plugins" / "screeners" / "momentum.py"
    mom_file.write_text("# ORIG_MCP\n", encoding="utf-8")

    monkeypatch.setenv("PI_HOST", "127.0.0.1")
    monkeypatch.setenv("PI_USER", "bot")
    monkeypatch.setenv("PI_STOCK_DIR", str(pi_dir))
    core_config.reload_config(env_path=tmp_path / ".noenv")
    monkeypatch.setattr(mcp_server, "is_twse_trading_hours", lambda *a, **kw: False)

    orig_run = subprocess.run

    def _mock_ssh_fail_rb(cmd: Any, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        exe = Path(str(cmd_list[0])).name
        if len(cmd_list) >= 3 and cmd_list[1] == "-m" and cmd_list[2] == "pytest":
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if exe == "scp":
            src = Path(cmd_list[-2])
            dst = Path(str(cmd_list[-1]).split(":", 1)[1])
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if exe == "ssh":
            rcmd = str(cmd_list[-1])
            if "systemctl" in rcmd:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="inactive")
            if "rb_ok=" in rcmd:
                # Simulate SSH connection dropped during rollback
                return subprocess.CompletedProcess(cmd, 255, stdout="", stderr="Connection lost")
            return orig_run(["bash", "-lc", rcmd], capture_output=True, text=True)
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _mock_ssh_fail_rb)
    res_ssh_255 = json.loads(
        mcp_server.deploy_to_pi(
            screener_ids=["MOMENTUM"], execution_id="DEFAULT_ATR", dry_run=False, force_restart=True
        )
    )
    assert res_ssh_255["status"] == "error"
    assert res_ssh_255["deployed"] is False
    assert res_ssh_255["rolled_back"] is False

    # Partial per-file rollback failure (file 1 fails, file 2 must still be restored, rolled_back=False)
    bak_dir = tmp_path / "bak_partial"
    (bak_dir / "plugins" / "screeners").mkdir(parents=True)
    (bak_dir / "plugins" / "executions").mkdir(parents=True)
    (pi_dir / "plugins" / "executions").mkdir(parents=True, exist_ok=True)
    f1 = pi_dir / "plugins" / "screeners" / "a.py"
    f2 = pi_dir / "plugins" / "executions" / "b.py"
    f1.write_text("# NEW_A\n", encoding="utf-8")
    f2.write_text("# NEW_B\n", encoding="utf-8")
    (bak_dir / "plugins" / "screeners" / "a.py").write_text("# OLD_A\n", encoding="utf-8")
    (bak_dir / "plugins" / "executions" / "b.py").write_text("# OLD_B\n", encoding="utf-8")

    monkeypatch.setattr(
        mcp_server,
        "_run_ssh",
        lambda _target, remote_cmd, timeout=30: orig_run(
            ["bash", "-lc", remote_cmd], capture_output=True, text=True
        ),
    )
    f1.chmod(0o444)
    f1.parent.chmod(0o555)
    try:
        rb = mcp_server._rollback_from_backup(
            "bot@127.0.0.1",
            str(pi_dir),
            str(bak_dir),
            ["plugins/screeners/a.py", "plugins/executions/b.py"],
        )
        assert rb is False
        assert f2.read_text(encoding="utf-8") == "# OLD_B\n"
    finally:
        f1.parent.chmod(0o755)
        f1.chmod(0o644)


def test_t5_mcp_run_backtest_sanitizes_nan_to_strict_rfc8259_json(
    tmp_db_path: Path, isolated_config: core_config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        mcp_server,
        "_core_run_backtest",
        lambda **kw: {
            "status": "success",
            "metrics": {"sharpe": float("nan"), "pf": float("inf")},
            "nested": [float("-inf"), 1.5],
        },
    )
    raw = mcp_server.run_backtest(symbol="2330")

    def _forbid_constant(const: str) -> Any:
        raise ValueError(f"Non-RFC-8259 JSON constant: {const}")

    parsed = json.loads(raw, parse_constant=_forbid_constant)
    assert parsed["metrics"]["sharpe"] is None
    assert parsed["metrics"]["pf"] is None
    assert parsed["nested"] == [None, 1.5]


def test_t5_mcp_sql_validator_adversarial_bypasses() -> None:
    for bad_sql in (
        "WITH d AS (DELETE FROM trades RETURNING *) SELECT * FROM d",
        "WITH u AS (UPDATE account SET available_cash = 0) SELECT 1",
        "SELECT 1; -- trailing\nDELETE FROM trades",
        "SELECT 1 /* c */; DROP TABLE stocks",
        "PRAGMA writable_schema = ON",
        "PRAGMA query_only = OFF",
        "PRAGMA wal_checkpoint(TRUNCATE)",
        "SELECT 'unterminated",
        "/* unclosed comment SELECT 1",
    ):
        with pytest.raises(ValueError):
            mcp_server._validate_readonly_sql(bad_sql)

    # Allowed: quoted 'DELETE' literal and allowlisted inspection PRAGMA
    assert "SELECT" in mcp_server._validate_readonly_sql("SELECT 'DELETE' AS op, 1;")
    assert "PRAGMA" in mcp_server._validate_readonly_sql("PRAGMA table_info(trades)")


# ---------------------------------------------------------------------------
# 8. Iteration 2 Remediation Regressions (Dirty Holding OHLC, MCP Empty Path, T86/Broker)
# ---------------------------------------------------------------------------


def test_t5_backtest_dirty_partial_ohlc_holding_and_invalid_raw_price(
    tmp_db_path: Path, isolated_config: core_config.Config
) -> None:
    dates = _make_trading_dates(30)
    rows: list[dict[str, Any]] = []
    for i, d in enumerate(dates):
        bm_c = 100.0 + i * 0.5
        rows.append(
            {
                "date": d,
                "stock_id": "0050",
                "open": bm_c - 0.2,
                "high": bm_c + 0.3,
                "low": bm_c - 0.3,
                "close": bm_c,
                "volume": 10_000_000,
                "value": int(bm_c * 10_000_000),
                "foreign_buy_shares": 100_000,
                "trust_buy_shares": 50_000,
                "dealer_buy_shares": 0,
                "margin_balance": 1000,
                "margin_change": 0,
            }
        )
        c = 90.0 + i * 0.8
        # Keep open > close prior to day 22 so MOMENTUM first triggers on day 22
        o = (c + 0.4) if i < 22 else (c - 0.4)
        h = max(o, c) + 0.3
        l = min(o, c) - 0.3
        vol = 4_000_000
        # Inject dirty partial OHLC bars while HOLDING (day 24 all-0 except high, day 25 open=0/low=0)
        if i == 24:
            o, h, l, c, vol = 0.0, 112.0, 0.0, 0.0, 0
        elif i == 25:
            o, h, l, c, vol = 0.0, 112.0, 0.0, 112.0, 0
        rows.append(
            {
                "date": d,
                "stock_id": "2330",
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": vol,
                "value": int(c * vol),
                "foreign_buy_shares": 600_000,
                "trust_buy_shares": 400_000,
                "dealer_buy_shares": 50_000,
                "margin_balance": 10_000 - i * 20,
                "margin_change": -20,
            }
        )

    _seed_db_from_df(tmp_db_path, pd.DataFrame(rows), isolated_config)
    res = backtest_engine.run_backtest(
        symbol="2330",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        db_path=tmp_db_path,
        config=isolated_config,
    )
    assert res["status"] == "success"
    entered = [t for t in res["trades"] if t.get("entry_date") == dates[23]]
    assert len(entered) == 1
    tr = entered[0]
    assert tr.get("exit_date") not in (dates[24], dates[25])
    assert tr.get("exit_price") != 0.0
    assert int(tr.get("holding_days") or 0) >= 3

    # Phase 1 dirty partial bar (open>0, low=0, close=0) must NOT enter HOLDING
    db_p1 = tmp_db_path.with_name("phase1_dirty.db")
    df_p1 = pd.DataFrame(rows).copy()
    mask_23 = (df_p1["stock_id"] == "2330") & (df_p1["date"] == dates[23])
    df_p1.loc[mask_23, ["open", "high", "low", "close"]] = [108.0, 108.0, 0.0, 0.0]
    _seed_db_from_df(db_p1, df_p1, isolated_config)
    res_p1 = backtest_engine.run_backtest(
        symbol="2330",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        db_path=db_p1,
        config=isolated_config,
    )
    assert res_p1["status"] == "success"
    assert not any(t.get("entry_date") == dates[23] for t in res_p1["trades"])

    # _parse_exec_raw_price & EXIT raw_price=0.0 must never silently mask 0.0 via `or snap.close`
    assert backtest_engine._parse_exec_raw_price(None, 105.0) == pytest.approx(105.0)
    for bad_raw in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="raw_price"):
            backtest_engine._parse_exec_raw_price(bad_raw, 105.0)

    class _ZeroExitExec(plugins_registry.ExecutionPlugin):
        name = "T5_ZERO_EXIT"
        display_name = "ZeroExit"
        description = "Returns raw_price=0.0 on EXIT"
        param_schema: list[dict[str, Any]] = []

        def on_sizing(self, snapshot: Any, equity: float, free_cash: float, config: Any, params: Any = None) -> dict[str, Any]:
            return {"order_lots": 1, "stop_loss_price": round(float(snapshot.close) * 0.9, 2)}

        def on_entry_quote(self, trade: dict[str, Any], quote: dict[str, Any], config: Any, params: Any = None) -> dict[str, Any]:
            return {"action": "FILL", "raw_price": quote["open"]}

        def on_position_quote(self, trade: dict[str, Any], quote: dict[str, Any], indicators: dict[str, Any], config: Any, params: Any = None) -> dict[str, Any]:
            return {"action": "EXIT", "reason": "BAD_ZERO", "raw_price": 0.0}

    with plugins_registry._REGISTRY_LOCK:
        plugins_registry._EXECUTION_REGISTRY["T5_ZERO_EXIT"] = plugins_registry.ExecutionSpec(
            name="T5_ZERO_EXIT",
            display_name="ZeroExit",
            plugin_cls=_ZeroExitExec,
            instance=_ZeroExitExec(),
            description="",
            param_schema=[],
            file_path="",
        )
    try:
        db_valid = tmp_db_path.with_name("valid_zero_exit.db")
        df_valid = pd.DataFrame(rows).copy()
        for idx_fix in (24, 25):
            m = (df_valid["stock_id"] == "2330") & (df_valid["date"] == dates[idx_fix])
            c_ok = 90.0 + idx_fix * 0.8
            df_valid.loc[m, ["open", "high", "low", "close", "volume"]] = [
                c_ok - 0.4,
                c_ok + 0.3,
                c_ok - 0.7,
                c_ok,
                4_000_000,
            ]
        _seed_db_from_df(db_valid, df_valid, isolated_config)
        with pytest.raises(ValueError, match="raw_price"):
            backtest_engine.run_backtest(
                symbol="2330",
                screener_id="MOMENTUM",
                execution_id="T5_ZERO_EXIT",
                db_path=db_valid,
                config=isolated_config,
            )
    finally:
        with plugins_registry._REGISTRY_LOCK:
            plugins_registry._EXECUTION_REGISTRY.pop("T5_ZERO_EXIT", None)


def test_t5_mcp_deploy_rejects_empty_and_missing_plugin_file_path(
    tmp_path: Path, isolated_config: core_config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc_calls: list[Any] = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: proc_calls.append(a))
    monkeypatch.setattr(mcp_server, "is_twse_trading_hours", lambda *a, **kw: False)

    missing_scr_path = tmp_path / "does_not_exist_scr.py"
    missing_exec_path = tmp_path / "does_not_exist_exec.py"

    with plugins_registry._REGISTRY_LOCK:
        plugins_registry._SCREENER_REGISTRY["IN_MEM_MCP"] = plugins_registry.ScreenerSpec(
            name="IN_MEM_MCP",
            display_name="InMemMCP",
            regime="ANY",
            max_slots=1,
            fn=lambda f, p=None: plugins_registry.ScreenResult(False, 0.0, ""),
            description="",
            file_path="",
        )
        plugins_registry._SCREENER_REGISTRY["MISSING_SCR_MCP"] = plugins_registry.ScreenerSpec(
            name="MISSING_SCR_MCP",
            display_name="MissingScrMCP",
            regime="ANY",
            max_slots=1,
            fn=lambda f, p=None: plugins_registry.ScreenResult(False, 0.0, ""),
            description="",
            file_path=str(missing_scr_path),
        )
        plugins_registry._EXECUTION_REGISTRY["MISSING_EXEC_MCP"] = plugins_registry.ExecutionSpec(
            name="MISSING_EXEC_MCP",
            display_name="MissingExecMCP",
            plugin_cls=plugins_registry.ExecutionPlugin,
            instance=plugins_registry.ExecutionPlugin(),
            description="",
            param_schema=[],
            file_path=str(missing_exec_path),
        )
    try:
        for dry_flag in (True, False):
            r_mem = json.loads(
                mcp_server.deploy_to_pi(
                    screener_ids=["IN_MEM_MCP"],
                    execution_id="DEFAULT_ATR",
                    dry_run=dry_flag,
                    force_restart=True,
                )
            )
            assert r_mem["status"] == "error"
            assert r_mem["deployed"] is False

            r_missing_scr = json.loads(
                mcp_server.deploy_to_pi(
                    screener_ids=["MISSING_SCR_MCP"],
                    execution_id="DEFAULT_ATR",
                    dry_run=dry_flag,
                    force_restart=True,
                )
            )
            assert r_missing_scr["status"] == "error"
            assert r_missing_scr["deployed"] is False

            r_missing_exec = json.loads(
                mcp_server.deploy_to_pi(
                    screener_ids=["MOMENTUM"],
                    execution_id="MISSING_EXEC_MCP",
                    dry_run=dry_flag,
                    force_restart=True,
                )
            )
            assert r_missing_exec["status"] == "error"
            assert r_missing_exec["deployed"] is False

        assert proc_calls == []
    finally:
        with plugins_registry._REGISTRY_LOCK:
            plugins_registry._SCREENER_REGISTRY.pop("IN_MEM_MCP", None)
            plugins_registry._SCREENER_REGISTRY.pop("MISSING_SCR_MCP", None)
            plugins_registry._EXECUTION_REGISTRY.pop("MISSING_EXEC_MCP", None)


def test_t5_t86_non_list_data_and_broker_nan_committed_cash(
    tmp_db_path: Path, isolated_config: core_config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    for bad_data in (12345, {"unexpected": "dict"}, "bad_string", None):
        monkeypatch.setattr(
            data_manager,
            "_http_get_json",
            lambda *a, bad=bad_data, **kw: {"stat": "OK", "data": bad},
        )
        assert data_manager._fetch_t86_chips("2026-11-20", isolated_config, None) == []

    b = Broker(config=isolated_config, db_path=tmp_db_path, initial_capital=1_000_000.0)
    t1 = b.submit_order("2330", "2026-11-18", 100.0, 1, 92.0, valid_date="2026-11-19")
    t2 = b.submit_order("2317", "2026-11-18", 150.0, 1, 138.0, valid_date="2026-11-19")

    conn = data_manager.get_connection(tmp_db_path, config=isolated_config)
    with conn:
        conn.execute("UPDATE trades SET ref_price = 'NaN' WHERE id = ?", (t1["id"],))
        conn.execute(
            "UPDATE trades SET ref_price = 'NaN', trigger_close = 'NaN', entry_price = -5.0 WHERE id = ?",
            (t2["id"],),
        )
    conn.close()

    committed = b.committed_cash
    free = b.free_cash
    assert math.isfinite(committed) and committed > 0.0
    assert math.isfinite(free) and free > 0.0
    assert free == pytest.approx(1_000_000.0 - committed)

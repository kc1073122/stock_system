"""Unit and integration tests for core.backtest_engine."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from core.backtest_engine import run_backtest
from core.config import Config, reload_config
from core.data_manager import get_connection, init_db


def _dates(n: int, start: date = date(2026, 9, 1)) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def _insert_df(db_path: Path, df: pd.DataFrame, cfg: Config) -> None:
    conn = get_connection(db_path, config=cfg)
    try:
        with conn:
            for sid in df["stock_id"].unique():
                conn.execute(
                    "INSERT OR IGNORE INTO stocks (stock_id, stock_name, is_active) VALUES (?, ?, 1)",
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
                        row["open"],
                        row["high"],
                        row["low"],
                        row["close"],
                        int(row["volume"]),
                        int(row["value"]),
                        int(row["foreign_buy_shares"]),
                        int(row["trust_buy_shares"]),
                        int(row["dealer_buy_shares"]),
                        row["margin_balance"],
                        row["margin_change"],
                    ),
                )
    finally:
        conn.close()


def _make_series(
    stock_id: str,
    dates: list[str],
    *,
    base: float = 70.0,
    step: float = 0.45,
    black_k_until: int | None = None,
    trust_shares: int = 250_000,
    foreign_shares: int = 350_000,
    margin_chg: int = -20,
    volume: int = 6_500_000,
) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(dates):
        c = round(base + i * step, 2)
        if black_k_until is not None and i < black_k_until:
            o = round(c * 1.01, 2)
            h = round(o * 1.005, 2)
            l = round(c * 0.99, 2)
        else:
            o = round(c * 0.992, 2)
            h = round(c * 1.004, 2)
            l = round(o * 0.996, 2)
        vol = volume
        rows.append(
            {
                "date": d,
                "stock_id": stock_id,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": vol,
                "value": int(round(c * vol)),
                "foreign_buy_shares": foreign_shares,
                "trust_buy_shares": trust_shares,
                "dealer_buy_shares": 15_000,
                "margin_balance": 1000 - i * 10,
                "margin_change": margin_chg,
            }
        )
    return pd.DataFrame(rows)


def _make_0050(dates: list[str], *, bull: bool = True) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(dates):
        c = round((80.0 + i * 0.4) if bull else (110.0 - i * 0.6), 2)
        rows.append(
            {
                "date": d,
                "stock_id": "0050",
                "open": round(c * 0.998, 2),
                "high": round(c * 1.003, 2),
                "low": round(c * 0.995, 2),
                "close": c,
                "volume": 10_000_000,
                "value": int(round(c * 10_000_000)),
                "foreign_buy_shares": 0,
                "trust_buy_shares": 0,
                "dealer_buy_shares": 0,
                "margin_balance": None,
                "margin_change": None,
            }
        )
    return pd.DataFrame(rows)


def test_validation_and_empty_symbol_handling(tmp_db_path: Path):
    with pytest.raises(ValueError):
        run_backtest(symbol="", screener_id="MOMENTUM", db_path=tmp_db_path)
    with pytest.raises(ValueError):
        run_backtest(symbol="2330", screener_id="MOMENTUM", initial_capital=0.0, db_path=tmp_db_path)
    with pytest.raises(KeyError):
        run_backtest(symbol="2330", screener_id="NO_SUCH_SCR", db_path=tmp_db_path)
    with pytest.raises(KeyError):
        run_backtest(symbol="2330", screener_id="MOMENTUM", execution_id="NO_SUCH_EXEC", db_path=tmp_db_path)

    res = run_backtest(symbol="9999", screener_id="MOMENTUM", db_path=tmp_db_path)
    assert res["status"] == "success"
    assert res["metrics"]["total_trades"] == 0
    assert res["trades"] == []


def test_single_symbol_strict_t_plus_1_and_cost_reconciliation(
    isolated_config: Config, tmp_db_path: Path
):
    dates = _dates(35)
    df_2330 = _make_series("2330", dates, base=70.0, step=0.4, black_k_until=25)
    # Day 25 signal -> day 26 normal open fill -> day 27 BE spike (+6%) -> day 28 fade to BE
    ref_c = float(df_2330.iloc[25]["close"])
    df_2330.loc[26, ["open", "high", "low", "close"]] = [
        round(ref_c * 1.005, 2),
        round(ref_c * 1.01, 2),
        round(ref_c * 0.998, 2),
        round(ref_c * 1.006, 2),
    ]
    df_2330.loc[27, ["open", "high", "low", "close"]] = [
        round(ref_c * 1.01, 2),
        round(ref_c * 1.062, 2),
        round(ref_c * 1.008, 2),
        round(ref_c * 1.05, 2),
    ]
    df_2330.loc[28, ["open", "high", "low", "close"]] = [
        round(ref_c * 1.03, 2),
        round(ref_c * 1.035, 2),
        round(ref_c * 1.001, 2),
        round(ref_c * 1.002, 2),
    ]
    for idx in range(29, 35):
        c = round(ref_c * 0.98, 2)
        df_2330.loc[idx, ["open", "high", "low", "close"]] = [c + 0.5, c + 0.6, c - 0.5, c]

    df = pd.concat([_make_0050(dates, bull=True), df_2330], ignore_index=True)
    _insert_df(tmp_db_path, df, isolated_config)

    progress_msgs: list[str] = []
    res = run_backtest(
        symbol="2330",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        initial_capital=1_000_000.0,
        min_broker_fee=20.0,
        db_path=tmp_db_path,
        progress_cb=progress_msgs.append,
        config=isolated_config,
    )

    assert res["mode"] == "single"
    assert res["simulation_assumption"] == "daily_bar_conservative_approximation"
    assert len(res["bars"]) == 35
    assert len(res["benchmark_bars"]) == 35
    assert len(progress_msgs) >= 2

    entered = [t for t in res["trades"] if t.get("entry_date")]
    assert len(entered) == 1
    tr = entered[0]
    assert tr["trigger_date"] == dates[25]
    assert tr["entry_date"] == dates[26]
    # Verify single slippage (not doubled 1.001^2)
    expected_entry = round(round(ref_c * 1.005, 2) * (1.0 + isolated_config.SLIPPAGE_RATE), 2)
    assert tr["entry_price"] == pytest.approx(expected_entry, abs=1e-6)
    assert tr["exit_reason"] == "BREAKEVEN"

    m = res["metrics"]
    assert m["total_commission"] == pytest.approx(sum(t["commission"] for t in res["trades"]), rel=1e-6)
    assert m["total_tax"] == pytest.approx(sum(t["tax"] for t in res["trades"]), rel=1e-6)
    assert m["total_slippage"] == pytest.approx(sum(t["slippage_cost"] for t in res["trades"]), rel=1e-6)
    assert 1_000_000.0 + tr["net_pnl"] == pytest.approx(m["final_equity"], abs=1e-4)


def test_no_lookahead_future_mutation_preserves_prior_signals(
    isolated_config: Config, tmp_path: Path
):
    dates = _dates(32)
    df1 = pd.concat(
        [_make_0050(dates, bull=True), _make_series("2330", dates, base=70.0, step=0.4)],
        ignore_index=True,
    )
    df2 = df1.copy()
    mask = (df2["stock_id"] == "2330") & (df2["date"].isin(dates[-2:]))
    df2.loc[mask, ["open", "high", "low", "close"]] *= 0.4

    db1 = init_db(tmp_path / "db1.db", config=isolated_config)
    db2 = init_db(tmp_path / "db2.db", config=isolated_config)
    _insert_df(db1, df1, isolated_config)
    _insert_df(db2, df2, isolated_config)

    r1 = run_backtest("2330", "MOMENTUM", db_path=db1, config=isolated_config)
    r2 = run_backtest("2330", "MOMENTUM", db_path=db2, config=isolated_config)

    early1 = [
        (t["trigger_date"], t["entry_date"], t["entry_price"], t["order_lots"])
        for t in r1["trades"]
        if t.get("entry_date") and t["entry_date"] < dates[-2]
    ]
    early2 = [
        (t["trigger_date"], t["entry_date"], t["entry_price"], t["order_lots"])
        for t in r2["trades"]
        if t.get("entry_date") and t["entry_date"] < dates[-2]
    ]
    assert len(early1) >= 1
    assert early1 == early2


def test_pending_order_expiry_releases_committed_cash_and_slots(
    isolated_config: Config, tmp_db_path: Path
):
    dates = _dates(30)
    s_2330 = _make_series("2330", dates, base=40.0, step=0.25, black_k_until=24)
    ref_c = float(s_2330.iloc[24]["close"])
    # Day 25: gap up > 2% and never pulls back into [+0.5%, +1.5%] -> WAITING_PULLBACK -> SKIPPED
    s_2330.loc[25, ["open", "high", "low", "close"]] = [
        round(ref_c * 1.04, 2),
        round(ref_c * 1.05, 2),
        round(ref_c * 1.025, 2),
        round(ref_c * 1.03, 2),
    ]
    # Day 26: another normal momentum signal -> Day 27 normal fill on recycled cash
    s_2317 = _make_series("2317", dates, base=40.0, step=0.25, black_k_until=26)
    _insert_df(
        tmp_db_path,
        pd.concat([_make_0050(dates, bull=True), s_2330, s_2317], ignore_index=True),
        isolated_config,
    )

    res = run_backtest(
        symbol="ALL",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        initial_capital=150_000.0,
        db_path=tmp_db_path,
        config=isolated_config,
    )
    skipped = [t for t in res["trades"] if t["status"] == "SKIPPED"]
    entered = [t for t in res["trades"] if t.get("entry_date")]
    assert len(skipped) >= 1
    assert len(entered) >= 1
    eq_day25 = next(pt for pt in res["equity_curve"] if pt["date"] == dates[25])
    assert eq_day25["committed_cash"] == pytest.approx(0.0)


def test_portfolio_round_robin_regime_filter_and_conservative_stop(
    isolated_config: Config, tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dates = _dates(36)
    # 6 momentum stocks + bearish 0050
    frames = [_make_0050(dates, bull=False)]
    for i in range(6):
        frames.append(_make_series(f"23{30+i}", dates, base=60.0 + i, step=0.35))
    _insert_df(tmp_db_path, pd.concat(frames, ignore_index=True), isolated_config)

    monkeypatch.setenv("FORCE_ALL_STRATEGIES", "false")
    cfg_gated = reload_config()
    res_gated = run_backtest("PORTFOLIO", "MOMENTUM", db_path=tmp_db_path, config=cfg_gated)
    assert res_gated["mode"] == "portfolio"
    assert res_gated["metrics"]["total_trades"] == 0

    monkeypatch.setenv("FORCE_ALL_STRATEGIES", "true")
    cfg_forced = reload_config()
    res_forced = run_backtest("ALL", "MOMENTUM", db_path=tmp_db_path, config=cfg_forced)
    assert res_forced["metrics"]["total_trades"] >= 5
    # Concurrent slots never exceed 5
    entered = [t for t in res_forced["trades"] if t.get("entry_date")]
    for d in dates:
        cnt = sum(1 for t in entered if t["entry_date"] <= d and (not t.get("exit_date") or t["exit_date"] > d))
        assert cnt <= 5


def test_min_broker_fee_conservative_stop_and_rank_hold_buffer(
    isolated_config: Config, tmp_db_path: Path
):
    dates = _dates(36)
    s_2330 = _make_series("2330", dates, base=28.0, step=0.15, black_k_until=24)
    ref_c = float(s_2330.iloc[24]["close"])
    # Day 25: normal fill; Day 26: hits BOTH +6.5% high AND <= stop_loss (conservative STOP_LOSS wins)
    s_2330.loc[25, ["open", "high", "low", "close"]] = [
        round(ref_c * 1.003, 2),
        round(ref_c * 1.01, 2),
        round(ref_c * 0.998, 2),
        round(ref_c * 1.005, 2),
    ]
    stop_est = round(ref_c * 0.915, 2)
    s_2330.loc[26, ["open", "high", "low", "close"]] = [
        round(ref_c * 1.01, 2),
        round(ref_c * 1.065, 2),
        round(stop_est * 0.98, 2),
        round(stop_est * 0.99, 2),
    ]
    for idx in range(27, 36):
        s_2330.loc[idx, ["open", "high", "low", "close"]] = [
            round(stop_est * 0.99, 2),
            round(stop_est * 0.995, 2),
            round(stop_est * 0.98, 2),
            round(stop_est * 0.985, 2),
        ]

    # 2317: steadily ranks top-15 in MOMENTUM and stays flat/profitable above stop for > 5 days (RANK_HOLD_BUFFER)
    s_2317 = _make_series("2317", dates, base=35.0, step=0.20, black_k_until=24)

    _insert_df(
        tmp_db_path,
        pd.concat([_make_0050(dates, bull=True), s_2330, s_2317], ignore_index=True),
        isolated_config,
    )

    r_0 = run_backtest(
        symbol="2330",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        initial_capital=200_000.0,
        min_broker_fee=0.0,
        db_path=tmp_db_path,
        config=isolated_config,
    )
    r_50 = run_backtest(
        symbol="2330",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        initial_capital=200_000.0,
        min_broker_fee=50.0,
        db_path=tmp_db_path,
        config=isolated_config,
    )
    assert r_50["metrics"]["total_commission"] > r_0["metrics"]["total_commission"]
    assert any(t.get("exit_reason") == "STOP_LOSS" for t in r_50["trades"])

    # Portfolio mode with comma-separated multi-screener & RANK_HOLD_BUFFER extension on 2317
    r_port = run_backtest(
        symbol="ALL",
        screener_id="MOMENTUM,TRUST_BREAKOUT",
        execution_id="DEFAULT_ATR",
        initial_capital=500_000.0,
        db_path=tmp_db_path,
        config=isolated_config,
    )
    t_2317 = [t for t in r_port["trades"] if t["stock_id"] == "2317" and t.get("entry_date")]
    assert len(t_2317) >= 1
    assert int(t_2317[0]["time_stop_days"]) > 5


def test_time_stop_exits_on_exact_day_5_and_extends_on_profit_day_5(
    isolated_config: Config, tmp_path: Path
):
    dates = _dates(36)

    # Case A: flat/slightly underwater after Day 26 fill -> TIME_STOP on exact Day 5 (dates[30])
    s_exit = _make_series("2330", dates, base=70.0, step=0.4, black_k_until=25)
    ref_c = float(s_exit.iloc[25]["close"])
    entry_open = round(ref_c * 1.005, 2)
    s_exit.loc[26, ["open", "high", "low", "close"]] = [
        entry_open,
        round(entry_open * 1.004, 2),
        round(entry_open * 0.996, 2),
        round(entry_open * 0.999, 2),
    ]
    for idx in range(27, 36):
        c = round(entry_open * 0.99, 2)
        s_exit.loc[idx, ["open", "high", "low", "close"]] = [
            round(c * 1.01, 2),
            round(c * 1.012, 2),
            round(c * 0.992, 2),
            c,
        ]

    db_exit = init_db(tmp_path / "tstop_exit.db", config=isolated_config)
    _insert_df(db_exit, pd.concat([_make_0050(dates, bull=True), s_exit], ignore_index=True), isolated_config)
    r_exit = run_backtest(
        symbol="2330",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        db_path=db_exit,
        config=isolated_config,
    )
    entered_a = [t for t in r_exit["trades"] if t.get("entry_date")]
    assert len(entered_a) == 1
    tr_a = entered_a[0]
    assert tr_a["entry_date"] == dates[26]
    assert tr_a["exit_reason"] == "TIME_STOP"
    assert tr_a["time_stop_days"] == 5
    assert tr_a["holding_days"] == 5
    assert tr_a["exit_date"] == dates[30]

    # Case B: profitable & >= MA5 on Day 5 (dates[30]) -> EXTEND_TIME_STOP (+3 => 8), then dip -> TIME_STOP on Day 8 (dates[33])
    s_ext = _make_series("2330", dates, base=70.0, step=0.4, black_k_until=25)
    s_ext.loc[26, ["open", "high", "low", "close"]] = [
        entry_open,
        round(entry_open * 1.004, 2),
        round(entry_open * 0.996, 2),
        round(entry_open * 1.003, 2),
    ]
    for offset, idx in enumerate(range(27, 31), start=1):
        c = round(entry_open * (1.005 + offset * 0.004), 2)
        s_ext.loc[idx, ["open", "high", "low", "close"]] = [
            round(c * 0.999, 2),
            round(c * 1.003, 2),
            round(c * 0.997, 2),
            c,
        ]
    for idx in range(31, 36):
        c = round(entry_open * 0.99, 2)
        s_ext.loc[idx, ["open", "high", "low", "close"]] = [
            round(c * 1.01, 2),
            round(c * 1.012, 2),
            round(c * 0.992, 2),
            c,
        ]

    db_ext = init_db(tmp_path / "tstop_ext.db", config=isolated_config)
    _insert_df(db_ext, pd.concat([_make_0050(dates, bull=True), s_ext], ignore_index=True), isolated_config)
    r_ext = run_backtest(
        symbol="2330",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        db_path=db_ext,
        config=isolated_config,
    )
    entered_b = [t for t in r_ext["trades"] if t.get("entry_date")]
    assert len(entered_b) == 1
    tr_b = entered_b[0]
    assert tr_b["entry_date"] == dates[26]
    assert tr_b["exit_reason"] == "TIME_STOP"
    assert tr_b["time_stop_days"] == 8
    assert tr_b["holding_days"] == 8
    assert tr_b["exit_date"] == dates[33]


def test_real_db_time_stop_holding_days_match_time_stop_days(isolated_config: Config):
    real_db = Path(__file__).resolve().parent.parent / "data" / "trading.db"
    if not real_db.exists():
        pytest.skip("Local data/trading.db not present")

    res = run_backtest(
        symbol="ALL",
        screener_id="MOMENTUM,TRUST_BREAKOUT,PULLBACK_20MA,VCP_BREAKOUT,REVERSAL",
        execution_id="DEFAULT_ATR",
        db_path=real_db,
        config=isolated_config,
    )
    ts_trades = [t for t in res["trades"] if t.get("exit_reason") == "TIME_STOP"]
    assert len(ts_trades) >= 1
    for t in ts_trades:
        assert int(t["holding_days"]) == int(t["time_stop_days"])


def test_execution_only_mode_single_symbol_and_portfolio_rejection(
    isolated_config: Config, tmp_db_path: Path
):
    dates = _dates(32)
    # Build a flat/choppy stock that would NOT pass MOMENTUM, but execution-only should still trade it
    s_flat = _make_series("2330", dates, base=100.0, step=0.0, black_k_until=32)
    _insert_df(
        tmp_db_path,
        pd.concat([_make_0050(dates, bull=False), s_flat], ignore_index=True),
        isolated_config,
    )

    with pytest.raises(ValueError, match="Execution-only"):
        run_backtest(
            symbol="ALL",
            screener_id="NONE",
            execution_id="DEFAULT_ATR",
            db_path=tmp_db_path,
            config=isolated_config,
        )

    res = run_backtest(
        symbol="2330",
        screener_id="NONE",
        execution_id="DEFAULT_ATR",
        db_path=tmp_db_path,
        config=isolated_config,
    )
    assert res["mode"] == "single"
    assert res["metrics"]["total_trades"] >= 1
    assert any(
        str(t.get("strategy_type", "")).startswith("EXEC_ONLY:DEFAULT_ATR")
        for t in res["trades"]
    )


def test_portfolio_calendar_ignores_rogue_weekend_ticker_dates(
    isolated_config: Config, tmp_db_path: Path
):
    dates = _dates(36)
    # 2330 qualifies on dates[25] (2026-10-06), enters on dates[26] (2026-10-07),
    # and should TIME_STOP on exact Day 5 = dates[30] (2026-10-13) even when a rogue
    # ticker injects weekend dates (2026-10-10 Sat, 2026-10-11 Sun) inside the hold.
    s_2330 = _make_series("2330", dates, base=70.0, step=0.4, black_k_until=25)
    ref_c = float(s_2330.iloc[25]["close"])
    entry_open = round(ref_c * 1.005, 2)
    s_2330.loc[26, ["open", "high", "low", "close"]] = [
        entry_open,
        round(entry_open * 1.004, 2),
        round(entry_open * 0.996, 2),
        round(entry_open * 0.999, 2),
    ]
    for idx in range(27, 36):
        c = round(entry_open * 0.99, 2)
        s_2330.loc[idx, ["open", "high", "low", "close"]] = [
            round(c * 1.01, 2),
            round(c * 1.012, 2),
            round(c * 0.992, 2),
            c,
        ]

    s_flat = _make_series("2317", dates, base=100.0, step=0.0, black_k_until=36)
    weekend_dates = ["2026-10-10", "2026-10-11"]
    s_rogue = _make_series("7777", weekend_dates, base=100.0, step=0.0, black_k_until=2)

    _insert_df(
        tmp_db_path,
        pd.concat([_make_0050(dates, bull=True), s_2330, s_flat, s_rogue], ignore_index=True),
        isolated_config,
    )

    res = run_backtest(
        symbol="ALL",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        db_path=tmp_db_path,
        config=isolated_config,
    )
    sim_dates = [pt["date"] for pt in res["equity_curve"]]
    assert "2026-10-10" not in sim_dates
    assert "2026-10-11" not in sim_dates
    assert sim_dates == sorted(pt["date"] for pt in res["bars"])

    entered = [t for t in res["trades"] if t.get("entry_date")]
    assert len(entered) == 1
    tr = entered[0]
    assert tr["stock_id"] == "2330"
    assert tr["entry_date"] == dates[26]
    assert tr["exit_reason"] == "TIME_STOP"
    assert tr["time_stop_days"] == 5
    assert tr["holding_days"] == 5
    assert tr["exit_date"] == dates[30]





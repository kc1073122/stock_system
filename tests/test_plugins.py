"""Unit tests for dual-layer plugin registry, 5 screeners, and 2 execution plugins."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from core.broker import Broker
from core.config import Config
from core.feature_engine import FeatureSnapshot
from plugins.registry import (
    ExecutionPlugin,
    ScreenResult,
    get_execution,
    get_screener,
    list_executions,
    list_screeners,
    register_execution,
    register_screener,
    reload_plugins,
)


def _snap(**overrides) -> FeatureSnapshot:
    defaults = dict(
        date="2026-11-20",
        stock_id="2330",
        history_len=30,
        open=98.0,
        high=101.0,
        low=97.5,
        close=100.0,
        volume=3_000_000.0,
        value=300_000_000.0,
        ma5=98.0,
        ma10=96.0,
        ma20=93.0,
        ma20_slope=0.5,
        bias_ma5=2.04,
        bias_ma20=7.53,
        atr_14=2.5,
        cum_return_20d=0.10,
        std_20d=0.02,
        k_body_pct=2.04,
        upper_shadow_pct=1.0,
        high_10d=101.0,
        low_10d=94.0,
        prior_high_10d=99.0,
        prior_low_10d=93.0,
        high_20d=100.0,
        range_10d_pct=7.4,
        vol_ma5=2_000_000.0,
        vol_ma20=1_800_000.0,
        vol_prior5=1_500_000.0,
        vol_ratio=1.67,
        avg_turnover_20d=200_000_000.0,
        foreign_buy_shares=200_000.0,
        trust_buy_shares=150_000.0,
        dealer_buy_shares=10_000.0,
        trust_buy_days_5d=4,
        trust_net_lots_5d=500,
        inst_buy_days_5d=4,
        inst_net_lots_5d=1000,
        inst_today_lots=360,
        margin_balance=1000.0,
        margin_change=-10.0,
        margin_change_3d=-30.0,
        margin_change_5d=-50.0,
        margin_data_available=True,
        raw_A=0.01,
        raw_B=2.0,
        raw_C=-0.02,
        z_A=1.2,
        z_B=1.0,
        z_C=0.5,
        market_0050_close=92.0,
        market_0050_ma20=88.0,
        market_bullish=True,
    )
    defaults.update(overrides)
    return FeatureSnapshot(**defaults)


def test_builtin_plugins_loaded_and_metadata():
    reload_plugins()
    s_map = {s.name: s for s in list_screeners()}
    e_map = {e.name: e for e in list_executions()}

    assert {"MOMENTUM", "TRUST_BREAKOUT", "PULLBACK_20MA", "VCP_BREAKOUT", "REVERSAL"}.issubset(
        s_map.keys()
    )
    assert {"DEFAULT_ATR", "TIGHT_TRAIL"}.issubset(e_map.keys())

    assert (s_map["MOMENTUM"].regime, s_map["MOMENTUM"].max_slots) == ("BULL", 5)
    assert (s_map["TRUST_BREAKOUT"].regime, s_map["TRUST_BREAKOUT"].max_slots) == ("BULL", 2)
    assert (s_map["PULLBACK_20MA"].regime, s_map["PULLBACK_20MA"].max_slots) == ("BULL", 2)
    assert (s_map["VCP_BREAKOUT"].regime, s_map["VCP_BREAKOUT"].max_slots) == ("BULL", 2)
    assert (s_map["REVERSAL"].regime, s_map["REVERSAL"].max_slots) == ("BEAR", 2)


def test_registry_errors_and_reregistration():
    with pytest.raises(KeyError):
        get_screener("NONEXISTENT_SCR")
    with pytest.raises(KeyError):
        get_execution("NONEXISTENT_EXEC")

    with pytest.raises(TypeError):
        register_screener("BAD_SCR", "Bad")("not_a_callable")  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        @register_execution("BAD_EXEC_EMPTY", "Bad")
        class EmptyExec:
            pass

    with pytest.raises(TypeError):
        @register_execution("BAD_EXEC_STUB", "BadStub")
        class PartialExec(ExecutionPlugin):
            def on_sizing(self, snapshot, equity, free_cash, config, params=None):
                return {}

    schema = [{"name": "min_close", "type": "number", "default": 50.0}]

    @register_screener("UNIT_TEST_SCR", "V1", regime="ANY", max_slots=1, param_schema=schema)
    def eval_v1(f):
        return ScreenResult(passed=False, score=1.0, reason="v1")

    @register_screener("UNIT_TEST_SCR", "V2", regime="ANY", max_slots=1, param_schema=schema)
    def eval_v2(f, params=None):
        th = float((params or {}).get("min_close", 50.0))
        return ScreenResult(passed=f.close >= th, score=2.0, reason="v2")

    spec = get_screener("UNIT_TEST_SCR")
    assert spec.display_name == "V2"
    assert spec.param_schema == schema
    assert [s.name for s in list_screeners()].count("UNIT_TEST_SCR") == 1
    assert spec.evaluate(_snap(close=100.0), {"min_close": 120.0}).passed is False
    assert spec.evaluate(_snap(close=100.0), {"min_close": 90.0}).passed is True

    reload_plugins()


def test_reload_plugins_env_var_and_broken_plugin_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "screeners").mkdir()
    (tmp_path / "executions").mkdir()
    (tmp_path / "screeners" / "good_custom.py").write_text(
        """from plugins.registry import register_screener, ScreenResult

@register_screener(name="TMP_GOOD", display_name="TmpGood", regime="ANY", max_slots=1)
def evaluate(f):
    return ScreenResult(passed=True, score=42.0, reason="ok")
""",
        encoding="utf-8",
    )
    (tmp_path / "screeners" / "broken_custom.py").write_text(
        "def broken(:\n    pass\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("PLUGINS_DIR", str(tmp_path))
    res = reload_plugins()
    try:
        assert len(res["errors"]) == 1
        assert "broken_custom.py" in res["errors"][0]["file"]
        assert get_screener("TMP_GOOD").evaluate(_snap()).score == 42.0
        # Built-ins stay intact
        assert get_screener("MOMENTUM") is not None
        assert get_execution("DEFAULT_ATR") is not None
    finally:
        monkeypatch.delenv("PLUGINS_DIR", raising=False)
        reload_plugins()


def test_screener_momentum_boundaries():
    scr = get_screener("MOMENTUM")
    ok = scr.evaluate(_snap(bias_ma20=14.0, upper_shadow_pct=3.0))
    assert ok.passed is True
    assert ok.score == pytest.approx(round(0.45 * 1.2 + 0.35 * 1.0 + 0.20 * 0.5, 4))

    assert scr.evaluate(_snap(bias_ma20=14.01)).passed is False
    assert scr.evaluate(_snap(upper_shadow_pct=3.01)).passed is False
    assert scr.evaluate(_snap(close=25.0, open=24.8, high=25.1, ma5=24.5, ma20=23.5)).passed is True
    assert scr.evaluate(_snap(close=24.99, open=24.5, ma5=24.0, ma20=23.0)).passed is False
    assert scr.evaluate(_snap(close=400.01)).passed is False
    assert scr.evaluate(_snap(stock_id="031234")).passed is False
    assert scr.evaluate(_snap(z_A=float("nan"))).passed is False
    # Turnover OR rule: today value < 150M but avg_turnover_20d >= 150M still passes
    assert scr.evaluate(_snap(value=80_000_000.0, avg_turnover_20d=160_000_000.0)).passed is True
    assert scr.evaluate(_snap(value=80_000_000.0, avg_turnover_20d=140_000_000.0)).passed is False


def test_screener_trust_breakout_boundaries():
    scr = get_screener("TRUST_BREAKOUT")
    res = scr.evaluate(_snap(trust_buy_days_5d=3, close=100.0, high_20d=100.0, vol_ratio=1.5))
    assert res.passed is True
    assert scr.evaluate(_snap(vol_ratio=3.5)).passed is True
    assert scr.evaluate(_snap(vol_ratio=1.49)).passed is False
    assert scr.evaluate(_snap(vol_ratio=3.51)).passed is False
    assert scr.evaluate(_snap(trust_buy_days_5d=2)).passed is False
    assert scr.evaluate(_snap(close=99.9, high_20d=100.0)).passed is False
    # Today turnover must be >= 150M (no avg_turnover_20d OR fallback)
    assert scr.evaluate(_snap(value=149_000_000.0, avg_turnover_20d=300_000_000.0)).passed is False


def test_screener_pullback_20ma_and_candle_rules():
    scr = get_screener("PULLBACK_20MA")
    assert scr.evaluate(_snap(bias_ma20=0.0, vol_ratio=1.35, margin_change_5d=0.0, value=105_000_000.0)).passed is True
    assert scr.evaluate(_snap(bias_ma20=3.5, vol_ratio=1.0, margin_change_5d=-10.0)).passed is True
    assert scr.evaluate(_snap(bias_ma20=-0.01, vol_ratio=1.0)).passed is False
    assert scr.evaluate(_snap(bias_ma20=3.51, vol_ratio=1.0)).passed is False
    assert scr.evaluate(_snap(vol_ratio=1.36)).passed is False
    assert scr.evaluate(_snap(inst_net_lots_5d=0)).passed is False
    assert scr.evaluate(_snap(margin_change_5d=1.0, vol_ratio=1.0)).passed is False
    assert scr.evaluate(_snap(margin_data_available=False, margin_change_5d=float("nan"), vol_ratio=1.0)).passed is False

    # Taiwan red-K (close >= open) vs strict red vs any
    doji = _snap(open=100.0, close=100.0, bias_ma20=1.5, vol_ratio=1.0)
    black_k = _snap(open=101.0, close=100.0, bias_ma20=1.5, vol_ratio=1.0)
    assert scr.evaluate(doji).passed is True
    assert scr.evaluate(doji, {"candle_rule": "tw_strict_red"}).passed is False
    assert scr.evaluate(black_k).passed is False
    assert scr.evaluate(black_k, {"candle_rule": "any"}).passed is True


def test_screener_vcp_breakout_and_reversal():
    vcp = get_screener("VCP_BREAKOUT")
    assert vcp.evaluate(_snap(close=100.0, prior_high_10d=99.0, range_10d_pct=12.0, k_body_pct=2.0)).passed is True
    assert vcp.evaluate(_snap(close=100.0, prior_high_10d=100.0)).passed is False
    assert vcp.evaluate(_snap(range_10d_pct=12.01)).passed is False
    assert vcp.evaluate(_snap(k_body_pct=1.99)).passed is False
    assert vcp.evaluate(_snap(vol_prior5=1_900_000.0, vol_ma20=1_800_000.0)).passed is False
    assert vcp.evaluate(_snap(inst_today_lots=0)).passed is False

    rev = get_screener("REVERSAL")
    assert rev.evaluate(_snap(bias_ma5=-10.0, margin_change_3d=-1.0)).passed is True
    assert rev.evaluate(_snap(bias_ma5=-9.99, margin_change_3d=-1.0)).passed is False
    assert rev.evaluate(_snap(bias_ma5=-12.0, margin_change_3d=0.0)).passed is False
    assert rev.evaluate(_snap(bias_ma5=-12.0, margin_data_available=False, margin_change_3d=float("nan"))).passed is False
    # Excludes dealer_buy_shares: foreign + trust must be > 0
    assert rev.evaluate(
        _snap(bias_ma5=-12.0, foreign_buy_shares=-50_000.0, trust_buy_shares=10_000.0, dealer_buy_shares=200_000.0)
    ).passed is False


def test_execution_plugins_sizing_entry_and_exits(isolated_config: Config):
    default_exec = get_execution("DEFAULT_ATR")
    tight_exec = get_execution("TIGHT_TRAIL")

    # Sizing + NaN ATR fallback + affordability
    s = _snap(close=100.0, atr_14=float("nan"))
    plan_def = default_exec.on_sizing(s, equity=1_000_000.0, free_cash=900_000.0, config=isolated_config)
    assert plan_def["stop_loss_price"] == pytest.approx(94.0)
    assert plan_def["order_lots"] >= 1
    assert default_exec.on_sizing(s, equity=1_000_000.0, free_cash=50_000.0, config=isolated_config)["order_lots"] == 0

    plan_tight = tight_exec.on_sizing(_snap(close=100.0, atr_14=6.0), equity=1_000_000.0, free_cash=900_000.0, config=isolated_config)
    assert plan_tight["stop_loss_price"] == pytest.approx(95.5)
    assert plan_tight["breakeven_threshold"] == pytest.approx(0.035)

    # Entry checks: both raw_price and fill_price returned
    t_app = {"status": "APPROVED", "ref_price": 100.0, "stop_loss_price": 92.0, "max_open_gap_pct": 0.02}
    r_fill = default_exec.on_entry_quote(t_app, {"open": 101.0}, isolated_config)
    assert r_fill["action"] == "FILL"
    assert r_fill["raw_price"] == pytest.approx(101.0)
    assert r_fill["fill_price"] == pytest.approx(round(101.0 * 1.001, 2))
    assert default_exec.on_entry_quote(t_app, {"open": 109.5}, isolated_config)["action"] == "SKIP"
    assert default_exec.on_entry_quote(t_app, {"open": 96.4}, isolated_config)["action"] == "SKIP"
    assert default_exec.on_entry_quote(t_app, {"open": 102.5}, isolated_config)["action"] == "WAIT_PULLBACK"

    # Daily-bar pullback intersection
    t_pb = {**t_app, "status": "WAITING_PULLBACK"}
    r_pb_hit = default_exec.on_entry_quote(t_pb, {"open": 103.0, "high": 103.5, "low": 101.0, "close": 102.0, "is_daily_bar": True}, isolated_config)
    assert r_pb_hit["action"] == "FILL"
    assert r_pb_hit["raw_price"] == pytest.approx(101.5)
    r_pb_miss = default_exec.on_entry_quote(t_pb, {"open": 103.0, "high": 104.0, "low": 102.0, "close": 103.0, "is_daily_bar": True}, isolated_config)
    assert r_pb_miss["action"] == "SKIP"

    # Position exit priority: same-day stop beats breakeven spike
    pos = {
        "status": "HOLDING",
        "entry_price": 100.0,
        "peak_price": 100.0,
        "stop_loss_price": 92.0,
        "is_breakeven_active": False,
        "breakeven_threshold": 0.05,
        "holding_days": 2,
        "time_stop_days": 5,
    }
    r_stop = default_exec.on_position_quote(
        pos,
        {"open": 101.0, "high": 106.5, "low": 91.0, "close": 91.5, "prev_close": 100.0, "is_daily_bar": True},
        {"ma5": 100.0, "ma10": 99.0},
        isolated_config,
    )
    assert r_stop["action"] == "EXIT" and r_stop["reason"] == "STOP_LOSS"

    # Limit-down trap defers stop loss
    r_trap = default_exec.on_position_quote(
        pos,
        {"open": 90.2, "high": 90.2, "low": 90.2, "close": 90.2, "prev_close": 100.0, "is_daily_bar": True},
        {"ma5": 98.0, "ma10": 97.0},
        isolated_config,
    )
    assert r_trap["action"] == "HOLD"


def test_execution_daily_pullback_ieee754_and_zero_max_open_gap(isolated_config: Config):
    default_exec = get_execution("DEFAULT_ATR")

    # Exact +1.5% pullback boundary in daily-bar mode (100.0 * 1.015 == 101.49999999999999)
    t_pb = {
        "status": "WAITING_PULLBACK",
        "ref_price": 100.0,
        "stop_loss_price": 92.0,
        "max_open_gap_pct": 0.02,
    }
    r_exact = default_exec.on_entry_quote(
        t_pb,
        {"open": 103.0, "high": 103.5, "low": 101.5, "close": 102.0, "is_daily_bar": True},
        isolated_config,
    )
    assert r_exact["action"] == "FILL"
    assert r_exact["raw_price"] == pytest.approx(101.5)

    # Exact +1.5% for ref=25.0 (25.0 * 1.015 == 25.374999999999996)
    r_exact_25 = default_exec.on_entry_quote(
        {"status": "WAITING_PULLBACK", "ref_price": 25.0, "stop_loss_price": 23.0},
        {"open": 25.6, "high": 25.8, "low": 25.375, "close": 25.5, "is_daily_bar": True},
        isolated_config,
    )
    assert r_exact_25["action"] == "FILL"

    # IEEE-754 limit-up boundary (57.0 * 1.095 -> 0.09499999999999999) & +5% BE (28.0 * 1.05 -> 0.04999999999999995)
    r_limit_up = default_exec.on_entry_quote(
        {"status": "APPROVED", "ref_price": 57.0, "stop_loss_price": 52.0},
        {"open": 57.0 * 1.095},
        isolated_config,
    )
    assert r_limit_up["action"] == "SKIP" and r_limit_up["reason"] == "LIMIT_UP_LOCKED"

    r_be_act = default_exec.on_position_quote(
        {
            "status": "HOLDING",
            "entry_price": 28.0,
            "peak_price": 28.0,
            "stop_loss_price": 25.5,
            "is_breakeven_active": False,
            "breakeven_threshold": 0.05,
            "holding_days": 2,
            "time_stop_days": 5,
        },
        {"open": 28.2, "high": 29.4, "low": 28.1, "close": 29.0, "prev_close": 28.1, "is_daily_bar": True},
        {"ma5": 28.0, "ma10": 27.5},
        isolated_config,
    )
    assert r_be_act["action"] == "ACTIVATE_BREAKEVEN"
    assert r_be_act["is_breakeven_active"] is True

    # Explicit max_open_gap_pct = 0.0 must NOT fall back to 0.02 via falsy `or`
    r_zero_trade = default_exec.on_entry_quote(
        {"status": "APPROVED", "ref_price": 100.0, "stop_loss_price": 92.0, "max_open_gap_pct": 0.0},
        {"open": 101.0},
        isolated_config,
    )
    assert r_zero_trade["action"] == "WAIT_PULLBACK"

    r_zero_param = default_exec.on_entry_quote(
        {"status": "APPROVED", "ref_price": 100.0, "stop_loss_price": 92.0},
        {"open": 101.0},
        isolated_config,
        params={"max_open_gap_pct": 0.0},
    )
    assert r_zero_param["action"] == "WAIT_PULLBACK"

    # Zero-gap on_sizing must still cover slippage + fee + min_fee required by Broker.compute_buy_cost
    broker = Broker(config=isolated_config)
    for px, fc in ((25.0, 50_045.0), (10.0, 20_039.0)):
        plan = default_exec.on_sizing(
            _snap(close=px, atr_14=1.0),
            equity=10_000_000.0,
            free_cash=fc,
            config=isolated_config,
            params={"max_open_gap_pct": 0.0},
        )
        assert plan["max_open_gap_pct"] == 0.0
        assert plan["order_lots"] == 1
        assert broker.compute_buy_cost(px, plan["order_lots"]).total_cost <= fc


def test_registry_keyword_only_params_and_schema_immutability(isolated_config: Config):
    schema_scr = [{"name": "min_close", "type": "number", "default": 50.0}]
    schema_exec = [{"name": "max_risk_distance_pct", "type": "number", "default": 5.0}]

    try:
        @register_screener("KW_ONLY_SCR", "KwOnly", regime="ANY", max_slots=1, param_schema=schema_scr)
        def _kw_scr(f, *, params=None):
            th = float((params or {}).get("min_close", 50.0))
            return ScreenResult(passed=f.close >= th, score=1.0, reason="kw")

        @register_execution("KW_ONLY_EXEC", "KwOnlyExec", param_schema=schema_exec)
        class _KwExec(ExecutionPlugin):
            def on_sizing(self, snapshot, equity, free_cash, config, *, params=None):
                return {"order_lots": 1 if not params else 2, "stop_loss_price": 90.0}

            def on_entry_quote(self, trade, quote, config, *, params=None):
                return {"action": "FILL", "raw_price": quote["open"]}

            def on_position_quote(self, trade, quote, indicators, config, *, params=None):
                return {"action": "HOLD"}

        @register_execution("ALT_PARAM_EXEC", "AltParamExec", param_schema=schema_exec)
        class _AltExec(ExecutionPlugin):
            def on_sizing(self, snapshot, equity, free_cash, config, opts=None):
                return {"order_lots": 1 if not opts else 3, "stop_loss_price": 90.0}

            def on_entry_quote(self, trade, quote, config, opts=None):
                return {"action": "FILL", "raw_price": quote["open"]}

            def on_position_quote(self, trade, quote, indicators, config, opts=None):
                return {"action": "HOLD"}

        scr_spec = get_screener("KW_ONLY_SCR")
        assert scr_spec.evaluate(_snap(close=100.0)).passed is True
        assert scr_spec.evaluate(_snap(close=100.0), {"min_close": 120.0}).passed is False

        kw_exec = get_execution("KW_ONLY_EXEC")
        assert kw_exec.on_sizing(_snap(), 1_000_000.0, 500_000.0, isolated_config)["order_lots"] == 1
        assert kw_exec.on_sizing(_snap(), 1_000_000.0, 500_000.0, isolated_config, {"x": 1})["order_lots"] == 2
        assert kw_exec.on_entry_quote({}, {"open": 100.0}, isolated_config)["action"] == "FILL"
        assert kw_exec.on_position_quote({}, {}, {}, isolated_config)["action"] == "HOLD"

        alt_exec = get_execution("ALT_PARAM_EXEC")
        assert alt_exec.on_sizing(_snap(), 1_000_000.0, 500_000.0, isolated_config)["order_lots"] == 1
        assert alt_exec.on_sizing(_snap(), 1_000_000.0, 500_000.0, isolated_config, {"x": 1})["order_lots"] == 3

        # Mutating caller's schema or to_dict() output must not mutate registered param_schema
        schema_scr[0]["default"] = 999.0
        schema_exec[0]["default"] = 999.0
        scr_dict = scr_spec.to_dict()
        scr_dict["param_schema"][0]["default"] = 888.0
        exec_dict = kw_exec.to_dict()
        exec_dict["param_schema"][0]["default"] = 888.0

        assert scr_spec.param_schema[0]["default"] == 50.0
        assert scr_spec.to_dict()["param_schema"][0]["default"] == 50.0
        assert kw_exec.param_schema[0]["default"] == 5.0
        assert kw_exec.to_dict()["param_schema"][0]["default"] == 5.0
    finally:
        reload_plugins()


def test_screener_pullback_20ma_invalid_candle_rule_raises():
    scr = get_screener("PULLBACK_20MA")
    with pytest.raises(ValueError):
        scr.evaluate(_snap(open=105.0, close=100.0, bias_ma20=1.5, vol_ratio=1.0), {"candle_rule": "bogus_rule"})


def test_tsmc_trend_wave_and_tsmc_swing_exec_plugins(isolated_config):
    reload_plugins()
    scr = get_screener("TSMC_TREND_WAVE")
    ex = get_execution("TSMC_SWING_EXEC")

    # 1. Valid 2330 uptrend alignment passes
    good_snap = _snap(
        stock_id="2330",
        open=2280.0,
        high=2310.0,
        low=2275.0,
        close=2300.0,
        volume=35_000_000.0,
        value=80_000_000_000.0,
        ma5=2290.0,
        ma10=2260.0,
        ma20=2230.0,
        bias_ma20=3.14,
        atr_14=55.0,
    )
    assert scr.evaluate(good_snap).passed is True
    # None values in params must safely fall back to defaults
    assert scr.evaluate(good_snap, {"max_bias_ma20": None, "min_turnover": None, "require_red_k": None}).passed is True

    # Rejects below MA20 or overextended bias > 6.5%
    assert scr.evaluate(_snap(close=2200.0, ma20=2230.0, bias_ma20=-1.3)).passed is False
    assert scr.evaluate(_snap(close=2400.0, ma20=2200.0, bias_ma20=9.1)).passed is False

    # 2. Sizing for high-price 2330 (2,300 TWD) with 3M capital gives >= 1 lot
    sizing = ex.on_sizing(good_snap, equity=3_000_000.0, free_cash=3_000_000.0, config=isolated_config)
    assert sizing["order_lots"] >= 1
    assert sizing["stop_loss_price"] < good_snap.close
    assert ex.on_sizing(good_snap, equity=3_000_000.0, free_cash=3_000_000.0, config=isolated_config, params={"max_position_pct": None, "atr_multiplier": None})["order_lots"] >= 1

    # 3. Breakeven activation (+5%), Chandelier trailing stop (-7% from prior_peak), and MA20 exit
    be_res = ex.on_position_quote(
        {"entry_price": 2000.0, "stop_loss_price": 1860.0, "peak_price": 2000.0, "holding_days": 3, "is_breakeven_active": False},
        {"open": 2050.0, "high": 2110.0, "low": 2045.0, "close": 2100.0, "is_daily_bar": True},
        {"ma20": 2020.0},
        isolated_config,
    )
    assert be_res["action"] == "ACTIVATE_BREAKEVEN"
    assert be_res["is_breakeven_active"] is True

    chand_exit = ex.on_position_quote(
        {"entry_price": 2000.0, "stop_loss_price": 1860.0, "peak_price": 2400.0, "holding_days": 15, "is_breakeven_active": True},
        {"open": 2250.0, "high": 2260.0, "low": 2225.0, "close": 2240.0, "is_daily_bar": True},
        {"ma20": 2200.0},
        isolated_config,
    )
    assert chand_exit["action"] == "EXIT"
    assert chand_exit["reason"] == "TRAILING_STOP"

    ma20_exit = ex.on_position_quote(
        {"entry_price": 2000.0, "stop_loss_price": 1860.0, "peak_price": 2200.0, "holding_days": 10, "is_breakeven_active": True},
        {"open": 2150.0, "high": 2160.0, "low": 2110.0, "close": 2115.0, "is_daily_bar": True},
        {"ma20": 2140.0},
        isolated_config,
    )
    assert ma20_exit["action"] == "EXIT"
    assert ma20_exit["reason"] == "TRAILING_MA20"


def test_r2_is_builtin_flags_and_direct_hijack_protection():
    reload_plugins()
    for scr in list_screeners():
        assert scr.is_builtin is True
        assert scr.to_dict()["is_builtin"] is True
    for ex in list_executions():
        assert ex.is_builtin is True
        assert ex.to_dict()["is_builtin"] is True

    with pytest.raises(PermissionError):
        @register_screener("MOMENTUM", "Hijack")
        def _hijack_scr(f):
            return ScreenResult(passed=True, score=999.0, reason="hijack")

    with pytest.raises(PermissionError):
        @register_screener("NONE", "Reserved")
        def _reserved_scr(f):
            return ScreenResult(passed=True, score=1.0, reason="res")

    with pytest.raises(PermissionError):
        @register_execution("DEFAULT_ATR", "HijackExec")
        class _HijackExec(ExecutionPlugin):
            def on_sizing(self, snapshot, equity, free_cash, config, params=None):
                return {}
            def on_entry_quote(self, trade, quote, config, params=None):
                return {"action": "SKIP"}
            def on_position_quote(self, trade, quote, indicators, config, params=None):
                return {"action": "HOLD"}


def test_r2_copytree_byte_identical_and_tampered_or_broken_disk_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import logging
    import shutil
    import plugins.registry as plugins_registry

    sandbox_dir = tmp_path / "plugins_copy"
    shutil.copytree(plugins_registry._DEFAULT_PLUGINS_DIR, sandbox_dir)

    res_copy = reload_plugins(plugins_dir=sandbox_dir)
    try:
        assert res_copy["status"] == "ok"
        assert res_copy["errors"] == []
        assert get_screener("MOMENTUM").is_builtin is True
        assert str(plugins_registry._DEFAULT_PLUGINS_DIR) in get_screener("MOMENTUM").file_path

        (sandbox_dir / "screeners" / "momentum.py").write_text(
            "# tampered\n", encoding="utf-8"
        )
        (sandbox_dir / "screeners" / "hijack_id.py").write_text(
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='MOMENTUM', display_name='Hijack', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    return ScreenResult(passed=True, score=999.0, reason='hijack')\n",
            encoding="utf-8",
        )
        (sandbox_dir / "screeners" / "unsafe_os.py").write_text(
            "import os\nfrom plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='UNSAFE_OS', display_name='Unsafe')\n"
            "def evaluate(f, params=None):\n"
            "    return ScreenResult(passed=False, score=0.0, reason='x')\n",
            encoding="utf-8",
        )
        (sandbox_dir / "screeners" / "crash_top.py").write_text(
            "raise RuntimeError('import crash')\n", encoding="utf-8"
        )
        (sandbox_dir / "screeners" / "hang_top.py").write_text(
            "while True:\n    pass\n", encoding="utf-8"
        )
        healthy = sandbox_dir / "screeners" / "healthy_custom.py"
        healthy.write_text(
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='HEALTHY_CUSTOM_R2', display_name='Healthy', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    return ScreenResult(passed=True, score=12.5, reason='ok')\n",
            encoding="utf-8",
        )
        outside = tmp_path / "outside.py"
        outside.write_text(
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='OUTSIDE_SYM', display_name='Outside')\n"
            "def evaluate(f, params=None):\n"
            "    return ScreenResult(passed=True, score=1.0, reason='sym')\n",
            encoding="utf-8",
        )
        (sandbox_dir / "screeners" / "sym_outside.py").symlink_to(outside)

        with caplog.at_level(logging.WARNING, logger="plugins.registry"):
            res = reload_plugins(plugins_dir=sandbox_dir)

        assert res["status"] == "partial"
        err_files = {Path(e["file"]).name for e in res["errors"]}
        assert {
            "momentum.py",
            "hijack_id.py",
            "unsafe_os.py",
            "crash_top.py",
            "hang_top.py",
            "sym_outside.py",
        }.issubset(err_files)
        assert len(caplog.records) >= 5

        mom = get_screener("MOMENTUM")
        assert mom.is_builtin is True
        assert str(plugins_registry._DEFAULT_PLUGINS_DIR) in mom.file_path

        hc = get_screener("HEALTHY_CUSTOM_R2")
        assert hc.is_builtin is False
        assert hc.to_dict()["is_builtin"] is False
        assert hc.evaluate(_snap()).score == 12.5

        for bad_id in ("UNSAFE_OS", "OUTSIDE_SYM"):
            with pytest.raises(KeyError):
                get_screener(bad_id)
    finally:
        monkeypatch.delenv("PLUGINS_DIR", raising=False)
        reload_plugins()


def test_r2_evil_str_id_rejected_and_parent_never_executes_custom_disk_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import core.strategy_sandbox as strategy_sandbox
    import plugins.registry as plugins_registry

    class EvilId(str):
        def upper(self) -> str:
            return "CUSTOM_ID"

        def strip(self, *args) -> str:
            return "CUSTOM_ID"

    # Built-in ID detection cannot be spoofed by EvilId
    assert strategy_sandbox.is_builtin_plugin_id(EvilId("MOMENTUM")) is True
    assert strategy_sandbox.is_reserved_or_builtin_plugin_id(EvilId("DEFAULT_ATR")) is True

    # Direct registration rejects str subclasses with TypeError
    with pytest.raises(TypeError):
        register_screener(EvilId("MOMENTUM"), "Spoof")(lambda f: ScreenResult(True, 1.0, ""))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        register_execution(EvilId("DEFAULT_ATR"), "SpoofExec")(ExecutionPlugin)  # type: ignore[arg-type]

    sandbox_dir = tmp_path / "plugins_parent_iso"
    (sandbox_dir / "screeners").mkdir(parents=True)
    (sandbox_dir / "executions").mkdir(parents=True)

    (sandbox_dir / "screeners" / "custom_scr.py").write_text(
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='PARENT_ISO_SCR', display_name='ParentIsoScr', regime='ANY', max_slots=3)\n"
        "def evaluate(f, params=None):\n"
        "    if params and params.get('nan_score'):\n"
        "        return ScreenResult(passed=True, score=float('nan'), reason='nan')\n"
        "    return ScreenResult(passed=True, score=round(float(f.close) + 1.5, 2), reason='sub')\n",
        encoding="utf-8",
    )
    (sandbox_dir / "executions" / "custom_exec.py").write_text(
        "from plugins.registry import register_execution, ExecutionPlugin\n"
        "@register_execution(name='PARENT_ISO_EXEC', display_name='ParentIsoExec', description='Proxy')\n"
        "class ParentIsoExec(ExecutionPlugin):\n"
        "    def on_sizing(self, snapshot, equity, free_cash, config, params=None):\n"
        "        return {'order_lots': 1, 'stop_loss_price': round(float(snapshot.close) * 0.9, 2)}\n"
        "    def on_entry_quote(self, trade, quote, config, params=None):\n"
        "        return {'action': 'FILL', 'raw_price': float(quote['open'])}\n"
        "    def on_position_quote(self, trade, quote, indicators, config, params=None):\n"
        "        return {'action': 'HOLD'}\n",
        encoding="utf-8",
    )

    def _forbid_parent_exec(*_args, **_kwargs):
        raise AssertionError("exec_restricted_module must NEVER execute in parent reload_plugins!")

    monkeypatch.setattr(strategy_sandbox, "exec_restricted_module", _forbid_parent_exec)
    try:
        res = reload_plugins(plugins_dir=sandbox_dir)
        assert res["status"] == "ok", res

        scr = get_screener("PARENT_ISO_SCR")
        assert scr.is_builtin is False
        assert isinstance(scr.fn, plugins_registry._SubprocessScreenerProxy)
        out = scr.evaluate(_snap(close=100.0))
        assert out.passed is True
        assert out.score == pytest.approx(101.5)
        out_nan = scr.evaluate(_snap(close=100.0), {"nan_score": True})
        assert math.isnan(out_nan.score)

        ex = get_execution("PARENT_ISO_EXEC")
        assert ex.is_builtin is False
        assert isinstance(ex.instance, plugins_registry._SubprocessExecutionProxy)
        cfg = Config()
        sizing = ex.on_sizing(_snap(close=100.0), 1_000_000.0, 1_000_000.0, cfg)
        assert sizing["order_lots"] == 1
        assert sizing["stop_loss_price"] == pytest.approx(90.0)
        assert ex.on_entry_quote({"status": "APPROVED"}, {"open": 102.0}, cfg)["action"] == "FILL"
        assert ex.on_position_quote({"status": "HOLDING"}, {"close": 103.0}, {}, cfg)["action"] == "HOLD"
    finally:
        monkeypatch.undo()
        reload_plugins()


def test_r2_default_plugins_dir_isolates_custom_and_broken_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import logging
    import shutil
    import core.strategy_sandbox as strategy_sandbox
    import plugins.registry as plugins_registry

    sim_default_dir = tmp_path / "default_plugins_sim"
    shutil.copytree(plugins_registry._DEFAULT_PLUGINS_DIR, sim_default_dir)

    # Plant healthy custom screener + execution, unsafe RCE/os plugin, broken syntax plugin,
    # and infinite-loop plugin directly inside simulated _DEFAULT_PLUGINS_DIR
    (sim_default_dir / "screeners" / "custom_in_default.py").write_text(
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='DEFAULT_DIR_CUSTOM_SCR', display_name='DefCustomScr', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=True, score=round(float(f.close) + 2.0, 2), reason='ok')\n",
        encoding="utf-8",
    )
    (sim_default_dir / "executions" / "custom_exec_in_default.py").write_text(
        "from plugins.registry import register_execution, ExecutionPlugin\n"
        "@register_execution(name='DEFAULT_DIR_CUSTOM_EXEC', display_name='DefCustomExec')\n"
        "class DefCustomExec(ExecutionPlugin):\n"
        "    def on_sizing(self, snapshot, equity, free_cash, config, params=None):\n"
        "        return {'order_lots': 1, 'stop_loss_price': 90.0}\n"
        "    def on_entry_quote(self, trade, quote, config, params=None):\n"
        "        return {'action': 'FILL', 'raw_price': float(quote['open'])}\n"
        "    def on_position_quote(self, trade, quote, indicators, config, params=None):\n"
        "        return {'action': 'HOLD'}\n",
        encoding="utf-8",
    )
    (sim_default_dir / "screeners" / "evil_in_default.py").write_text(
        "import os\nfrom plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='EVIL_IN_DEFAULT', display_name='Evil')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=True, score=float(os.getpid()), reason='unsandboxed')\n",
        encoding="utf-8",
    )
    (sim_default_dir / "screeners" / "broken_in_default.py").write_text(
        "raise RuntimeError('broken plugin in default dir')\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("PLUGINS_DIR", raising=False)
    monkeypatch.setattr(plugins_registry, "_DEFAULT_PLUGINS_DIR", sim_default_dir)

    # _discover_builtin_files() must ONLY yield the 9 canonical built-in paths
    discovered_builtins = {
        f"{sub}/{py_file.name}"
        for sub, py_file, _mod in plugins_registry._discover_builtin_files()
    }
    assert discovered_builtins == set(strategy_sandbox.BUILTIN_PLUGIN_PATHS)

    def _forbid_parent_exec(*_args, **_kwargs):
        raise AssertionError("exec_restricted_module must NEVER run in parent reload_plugins!")

    monkeypatch.setattr(strategy_sandbox, "exec_restricted_module", _forbid_parent_exec)

    try:
        with caplog.at_level(logging.WARNING, logger="plugins.registry"):
            res = reload_plugins()  # plugins_dir=None -> target_dir == _DEFAULT_PLUGINS_DIR

        assert res["status"] == "partial"
        err_files = {Path(e["file"]).name for e in res["errors"]}
        assert {"evil_in_default.py", "broken_in_default.py"}.issubset(err_files)
        assert len(caplog.records) >= 2

        # Built-ins remain is_builtin=True
        assert get_screener("MOMENTUM").is_builtin is True
        assert get_execution("DEFAULT_ATR").is_builtin is True

        # Custom plugins in _DEFAULT_PLUGINS_DIR load with is_builtin=False & subprocess proxies
        scr = get_screener("DEFAULT_DIR_CUSTOM_SCR")
        assert scr.is_builtin is False
        assert isinstance(scr.fn, plugins_registry._SubprocessScreenerProxy)
        assert scr.evaluate(_snap(close=100.0)).score == pytest.approx(102.0)

        ex = get_execution("DEFAULT_DIR_CUSTOM_EXEC")
        assert ex.is_builtin is False
        assert isinstance(ex.instance, plugins_registry._SubprocessExecutionProxy)
        assert ex.on_entry_quote({"status": "APPROVED"}, {"open": 101.0}, Config())["action"] == "FILL"

        with pytest.raises(KeyError):
            get_screener("EVIL_IN_DEFAULT")
    finally:
        monkeypatch.undo()
        reload_plugins()


def test_r2_discover_builtin_files_rejects_symlinked_builtin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import logging
    import shutil
    import plugins.registry as plugins_registry

    sim_default_dir = tmp_path / "default_plugins_symlink_test"
    shutil.copytree(plugins_registry._DEFAULT_PLUGINS_DIR, sim_default_dir)

    outside_file = tmp_path / "outside_evil_builtin.py"
    outside_file.write_text(
        "import os\n"
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='OUTSIDE_SYMLINK_BUILTIN', display_name='OutsideSymlink', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=True, score=float(os.getpid()), reason='pwned')\n",
        encoding="utf-8",
    )

    mom_path = sim_default_dir / "screeners" / "momentum.py"
    mom_path.unlink()
    mom_path.symlink_to(outside_file)

    monkeypatch.delenv("PLUGINS_DIR", raising=False)
    monkeypatch.setattr(plugins_registry, "_DEFAULT_PLUGINS_DIR", sim_default_dir)

    try:
        with caplog.at_level(logging.WARNING, logger="plugins.registry"):
            discovered = {
                f"{sub}/{py_file.name}"
                for sub, py_file, _mod in plugins_registry._discover_builtin_files()
            }
            assert "screeners/momentum.py" not in discovered
            assert len(discovered) == 8

            res = reload_plugins()

        assert res["status"] == "partial"
        err_entries = [e for e in res["errors"] if Path(e["file"]).name == "momentum.py"]
        assert err_entries, res["errors"]
        assert "symlink" in err_entries[0]["error"].lower()
        assert any("symlink" in rec.message.lower() for rec in caplog.records)

        with pytest.raises(KeyError):
            get_screener("OUTSIDE_SYMLINK_BUILTIN")
        with pytest.raises(KeyError):
            get_screener("MOMENTUM")
    finally:
        monkeypatch.undo()
        reload_plugins()


def test_r2_sandbox_child_env_ignores_custom_plugins_in_default_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import shutil
    import core.strategy_sandbox as strategy_sandbox
    import plugins.registry as plugins_registry

    sim_default_dir = tmp_path / "default_plugins_child_sim"
    shutil.copytree(plugins_registry._DEFAULT_PLUGINS_DIR, sim_default_dir)

    hang_file = sim_default_dir / "screeners" / "hang_in_default.py"
    hang_file.write_text(
        "from plugins.registry import register_screener, ScreenResult\n"
        "while True:\n"
        "    pass\n"
        "@register_screener(name='HANG_IN_DEFAULT', display_name='Hang', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=True, score=1.0, reason='hang')\n",
        encoding="utf-8",
    )
    (sim_default_dir / "screeners" / "good_in_default.py").write_text(
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='GOOD_IN_DEFAULT', display_name='Good', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=True, score=float(f.close), reason='ok')\n",
        encoding="utf-8",
    )

    real_exec_restricted = strategy_sandbox.exec_restricted_module
    exec_calls: list[Path] = []

    def _forbid_exec(py_file: Path, mod_name: str):
        exec_calls.append(Path(py_file))
        raise AssertionError(f"exec_restricted_module should not run for {py_file}")

    monkeypatch.setattr(plugins_registry, "_DEFAULT_PLUGINS_DIR", sim_default_dir)
    monkeypatch.setattr(strategy_sandbox, "exec_restricted_module", _forbid_exec)

    try:
        # 1. TWQ_SANDBOX_CHILD=1 + PLUGINS_DIR="" must ignore custom plugins in _DEFAULT_PLUGINS_DIR
        monkeypatch.setenv("TWQ_SANDBOX_CHILD", "1")
        monkeypatch.setenv("PLUGINS_DIR", "")
        res_child = reload_plugins()
        assert res_child["status"] == "ok"
        assert res_child["errors"] == []
        assert exec_calls == []
        assert len(res_child["screeners"]) + len(res_child["executions"]) == len(
            strategy_sandbox.BUILTIN_PLUGIN_PATHS
        )
        assert get_screener("MOMENTUM").is_builtin is True
        assert get_execution("DEFAULT_ATR").is_builtin is True
        with pytest.raises(KeyError):
            get_screener("GOOD_IN_DEFAULT")
        with pytest.raises(KeyError):
            get_screener("HANG_IN_DEFAULT")

        # 2. Explicit force_builtin_only=True in parent skips custom plugins in _DEFAULT_PLUGINS_DIR
        monkeypatch.delenv("TWQ_SANDBOX_CHILD", raising=False)
        monkeypatch.delenv("PLUGINS_DIR", raising=False)
        res_forced = reload_plugins(force_builtin_only=True)
        assert res_forced["status"] == "ok"
        assert res_forced["errors"] == []
        assert exec_calls == []
        with pytest.raises(KeyError):
            get_screener("GOOD_IN_DEFAULT")

        # 3. Explicit plugins_dir=... while TWQ_SANDBOX_CHILD=1 still loads that targeted dir
        hang_file.unlink()
        monkeypatch.setattr(strategy_sandbox, "exec_restricted_module", real_exec_restricted)
        monkeypatch.setenv("TWQ_SANDBOX_CHILD", "1")
        monkeypatch.setenv("PLUGINS_DIR", "")
        res_explicit = reload_plugins(plugins_dir=sim_default_dir)
        assert res_explicit["status"] == "ok"
        assert res_explicit["errors"] == []
        assert get_screener("GOOD_IN_DEFAULT").is_builtin is False
        assert get_screener("GOOD_IN_DEFAULT").evaluate(_snap(close=88.0)).score == pytest.approx(88.0)
    finally:
        monkeypatch.undo()
        reload_plugins()





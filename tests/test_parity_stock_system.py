"""Parity tests verifying tw_quant_system M2 plugins & formulas against stock_system fixtures."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from core.config import Config
from core.data_manager import get_universe_quotes
from core.feature_engine import compute_features, score_momentum_cohort
from plugins.registry import get_execution, get_screener

REAL_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "trading.db"


@pytest.mark.skipif(not REAL_DB_PATH.exists(), reason="Local data/trading.db not present")
def test_real_db_momentum_parity_bullish_and_bearish_dates(isolated_config: Config):
    df = get_universe_quotes(
        start_date="2026-08-25",
        end_date="2026-11-23",
        db_path=REAL_DB_PATH,
        config=isolated_config,
    )
    feats = compute_features(df, benchmark_id="0050", config=isolated_config, zscore_cohort="active")

    # 2026-10-14 bullish cohort (90 stocks): 9904 top-1 at +1.9161
    snaps_1014 = feats["2026-10-14"]
    assert next(iter(snaps_1014.values())).market_bullish is True
    ranked_1014 = score_momentum_cohort(snaps_1014.values(), config=isolated_config)
    assert len(ranked_1014) == 90
    top_ids_and_scores = [(s.stock_id, sc) for s, _, _, _, sc in ranked_1014[:5]]
    assert top_ids_and_scores[0][0] == "9904"
    assert top_ids_and_scores[0][1] == pytest.approx(1.9161, abs=1e-3)
    assert top_ids_and_scores[1][0] == "1102"
    assert top_ids_and_scores[1][1] == pytest.approx(1.4192, abs=1e-3)

    # 2026-11-23 bearish date with HOLDING 2254 kept in cohort: 6782 (+0.4030), 2254 (-0.0421), 2412 (-0.3608)
    snaps_1123 = feats["2026-11-23"]
    assert next(iter(snaps_1123.values())).market_bullish is False
    ranked_1123 = score_momentum_cohort(snaps_1123.values(), config=isolated_config)
    by_sid = {s.stock_id: (s, sc) for s, _, _, _, sc in ranked_1123}
    assert set(by_sid.keys()) == {"6782", "2254", "2412"}
    assert by_sid["6782"][1] == pytest.approx(0.4030, abs=1e-3)
    assert by_sid["2254"][1] == pytest.approx(-0.0421, abs=1e-3)
    assert by_sid["2412"][1] == pytest.approx(-0.3608, abs=1e-3)

    # DEFAULT_ATR stop loss for 6782 (trades.id=240: stop_loss=258.94)
    exec_p = get_execution("DEFAULT_ATR")
    plan_6782 = exec_p.on_sizing(by_sid["6782"][0], equity=1_000_000.0, free_cash=900_000.0, config=isolated_config)
    assert plan_6782["stop_loss_price"] == pytest.approx(258.94, abs=0.05)


@pytest.mark.skipif(not REAL_DB_PATH.exists(), reason="Local data/trading.db not present")
def test_real_db_four_subscreeners_parity_against_pi_trades(isolated_config: Config):
    df = get_universe_quotes(
        start_date="2026-08-25",
        end_date="2026-11-23",
        db_path=REAL_DB_PATH,
        config=isolated_config,
    )
    feats = compute_features(df, benchmark_id="0050", config=isolated_config, zscore_cohort="active")

    tb = get_screener("TRUST_BREAKOUT")
    pb = get_screener("PULLBACK_20MA")
    vcp = get_screener("VCP_BREAKOUT")
    rev = get_screener("REVERSAL")
    exec_p = get_execution("DEFAULT_ATR")

    # TRUST_BREAKOUT: 2026-11-16 -> 9904 (trades.id=218) & 2026-11-13 -> 1477, 1802, 2480
    assert tb.evaluate(feats["2026-11-16"]["9904"]).passed is True
    for sid in ("1477", "1802", "2480"):
        assert tb.evaluate(feats["2026-11-13"][sid]).passed is True

    # PULLBACK_20MA: 2026-11-23 -> 1477 (base score 3.1997, stop=205.79) & 2026-11-13 -> 2882
    r_1477 = pb.evaluate(feats["2026-11-23"]["1477"])
    assert r_1477.passed is True
    assert r_1477.score == pytest.approx(3.1997, abs=1e-3)
    plan_1477 = exec_p.on_sizing(feats["2026-11-23"]["1477"], 1_000_000.0, 900_000.0, isolated_config)
    assert plan_1477["stop_loss_price"] == pytest.approx(205.79, abs=0.05)
    assert pb.evaluate(feats["2026-11-13"]["2882"]).passed is True

    # VCP_BREAKOUT: 2026-11-06 -> 1476 (trades.id=197)
    assert vcp.evaluate(feats["2026-11-06"]["1476"]).passed is True

    # REVERSAL: 2026-11-23 -> 4722 (stop=82.35), 9958 & 2026-11-20 -> 6715, 2478
    assert rev.evaluate(feats["2026-11-23"]["4722"]).passed is True
    assert rev.evaluate(feats["2026-11-23"]["9958"]).passed is True
    plan_4722 = exec_p.on_sizing(feats["2026-11-23"]["4722"], 1_000_000.0, 900_000.0, isolated_config)
    assert plan_4722["stop_loss_price"] == pytest.approx(82.35, abs=0.05)
    assert rev.evaluate(feats["2026-11-20"]["6715"]).passed is True
    assert rev.evaluate(feats["2026-11-20"]["2478"]).passed is True


def test_default_atr_sizing_and_exit_parity_formulas(isolated_config: Config):
    exec_p = get_execution("DEFAULT_ATR")

    # Exact 1_screener.py sizing formula: risk_budget = equity * 0.015, buffer = 1 + 0.02 + 0.000855
    class _DummySnap:
        close = 100.0
        atr_14 = 3.0

    plan = exec_p.on_sizing(_DummySnap(), equity=1_000_000.0, free_cash=1_000_000.0, config=isolated_config)
    # stop = max(100 - 6, 100 * 0.915) = 94.0 -> risk_per_lot = 6,000 -> 15,000/6,000 = 2.5 -> 2 lots
    # max_by_position = 200,000 / 100,000 = 2 lots
    assert plan["stop_loss_price"] == pytest.approx(94.0)
    assert plan["order_lots"] == 2

    # Cash buffer boundary: 100 * 1000 * 1.020855 = 102,085.5
    assert exec_p.on_sizing(_DummySnap(), equity=1_000_000.0, free_cash=102_085.0, config=isolated_config)["order_lots"] == 0
    assert exec_p.on_sizing(_DummySnap(), equity=1_000_000.0, free_cash=102_086.0, config=isolated_config)["order_lots"] == 1

"""Unit tests for core.feature_engine."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from core.config import Config
from core.feature_engine import (
    FeatureSnapshot,
    compute_features,
    compute_snapshot_for_date,
    score_momentum_cohort,
    winsorize_and_zscore,
)


def _make_dates(n: int, start: date = date(2026, 9, 1)) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def test_hand_computed_indicators_and_snapshot_accessors(isolated_config: Config) -> None:
    dates = _make_dates(25)
    closes = [100.0 + i * 1.0 for i in range(25)]
    opens = [c - 1.0 for c in closes]
    highs = [c + 1.5 for c in closes]
    lows = [o - 0.5 for o in opens]
    vols = [2_000_000.0 + i * 10_000.0 for i in range(25)]
    vals = [c * v for c, v in zip(closes, vols)]

    rows = []
    for i, d in enumerate(dates):
        rows.append(
            {
                "date": d,
                "stock_id": "2330",
                "open": opens[i],
                "high": highs[i],
                "low": lows[i],
                "close": closes[i],
                "volume": vols[i],
                "value": vals[i],
                "foreign_buy_shares": 100_000.0,
                "trust_buy_shares": 50_000.0,
                "dealer_buy_shares": -10_000.0,
                "margin_balance": 10_000.0 - i * 10.0,
                "margin_change": -10.0,
            }
        )
    df = pd.DataFrame(rows)
    features = compute_features(df, config=isolated_config)
    last_date = dates[-1]
    snap = features[last_date]["2330"]

    assert isinstance(snap, FeatureSnapshot)
    assert snap.history_len == 25
    assert snap.ma5 == pytest.approx(sum(closes[-5:]) / 5.0, abs=1e-9)
    assert snap.ma10 == pytest.approx(sum(closes[-10:]) / 10.0, abs=1e-9)
    expected_ma20 = sum(closes[-20:]) / 20.0
    expected_ma20_prev = sum(closes[-21:-1]) / 20.0
    assert snap.ma20 == pytest.approx(expected_ma20, abs=1e-9)
    assert snap.ma20_slope == pytest.approx(expected_ma20 - expected_ma20_prev, abs=1e-9)
    assert snap.bias_ma5 == pytest.approx(((closes[-1] - snap.ma5) / snap.ma5) * 100.0, abs=1e-9)
    assert snap.bias_ma20 == pytest.approx(((closes[-1] - expected_ma20) / expected_ma20) * 100.0, abs=1e-9)

    # Candlestick formulas: k_body_pct / open vs upper_shadow_pct / close
    assert snap.k_body_pct == pytest.approx(((closes[-1] - opens[-1]) / opens[-1]) * 100.0, abs=1e-9)
    assert snap.upper_shadow_pct == pytest.approx(
        ((highs[-1] - max(opens[-1], closes[-1])) / closes[-1]) * 100.0, abs=1e-9
    )

    # 10d prior vs inclusive, and 20d closing high
    assert snap.high_10d == pytest.approx(max(highs[-10:]), abs=1e-9)
    assert snap.low_10d == pytest.approx(min(lows[-10:]), abs=1e-9)
    assert snap.prior_high_10d == pytest.approx(max(highs[-11:-1]), abs=1e-9)
    assert snap.prior_low_10d == pytest.approx(min(lows[-11:-1]), abs=1e-9)
    assert snap.high_20d == pytest.approx(max(closes[-20:]), abs=1e-9)
    assert snap.high_20d != pytest.approx(max(highs[-20:]), abs=1e-9)
    expected_range = ((snap.prior_high_10d - snap.prior_low_10d) / snap.prior_low_10d) * 100.0
    assert snap.range_10d_pct == pytest.approx(expected_range, abs=1e-9)

    # cum_return_20d and ddof=0 std_20d (explicitly distinct from ddof=1)
    expected_cum20 = (closes[-1] - closes[-20]) / closes[-20]
    assert snap.cum_return_20d == pytest.approx(expected_cum20, abs=1e-9)
    rets = [(closes[k] - closes[k - 1]) / closes[k - 1] for k in range(5, 25)]
    mean_r = sum(rets) / len(rets)
    std_ddof0 = (sum((r - mean_r) ** 2 for r in rets) / len(rets)) ** 0.5
    std_ddof1 = (sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)) ** 0.5
    assert snap.std_20d == pytest.approx(std_ddof0, abs=1e-9)
    assert snap.std_20d != pytest.approx(std_ddof1, abs=1e-6)

    # ATR-14
    trs = [
        max(highs[k] - lows[k], abs(highs[k] - closes[k - 1]), abs(lows[k] - closes[k - 1]))
        for k in range(11, 25)
    ]
    assert snap.atr_14 == pytest.approx(sum(trs) / 14.0, abs=1e-9)

    # Dict-like accessors
    assert snap.get("stock_id") == "2330"
    assert snap.get("missing_field", "fallback") == "fallback"
    assert snap["close"] == snap.close
    as_dict = snap.to_dict()
    assert len(as_dict) == 53


def test_atr_fallbacks_and_negative_floor_division_lots(isolated_config: Config) -> None:
    dates = _make_dates(5)
    # Stock A: flat price -> ATR falls back to close * 0.03; negative net shares -> // 1000 = -1
    rows = []
    for i, d in enumerate(dates):
        rows.append(
            {
                "date": d,
                "stock_id": "1101",
                "open": 50.0,
                "high": 50.0,
                "low": 50.0,
                "close": 50.0,
                "volume": 100_000,
                "value": 5_000_000,
                "foreign_buy_shares": -100,
                "trust_buy_shares": 0,
                "dealer_buy_shares": 0,
            }
        )
        # Stock B: non-flat 5 bars -> len=1 uses close*0.03, len=5 averages 4 TRs
        rows.append(
            {
                "date": d,
                "stock_id": "1102",
                "open": 40.0 + i,
                "high": 42.0 + i,
                "low": 39.0 + i,
                "close": 41.0 + i,
                "volume": 100_000,
                "value": 4_000_000,
                "foreign_buy_shares": 0,
                "trust_buy_shares": -100,
                "dealer_buy_shares": 0,
            }
        )
    df = pd.DataFrame(rows)
    feats = compute_features(df, config=isolated_config)

    # len=1 fallback
    assert feats[dates[0]]["1102"].atr_14 == pytest.approx(41.0 * 0.03, abs=1e-9)
    # len=5 averages 4 TRs (each TR = 3.0 here: H-L=3, |H-prevC|=2, |L-prevC|=2)
    assert feats[dates[4]]["1102"].atr_14 == pytest.approx(3.0, abs=1e-9)
    # Flat ATR fallback
    assert feats[dates[4]]["1101"].atr_14 == pytest.approx(50.0 * 0.03, abs=1e-9)
    # Python floor division // 1000 on negative sums (-500 // 1000 == -1)
    assert feats[dates[4]]["1101"].inst_net_lots_5d == -1
    assert feats[dates[4]]["1101"].inst_today_lots == -1
    assert feats[dates[4]]["1102"].trust_net_lots_5d == -1


def test_0050_regime_holiday_dedup_and_bullish_boundary(isolated_config: Config) -> None:
    dates = _make_dates(22)
    rows = []
    # First 20 unique days at 100.0, plus duplicate carry-over row on index 5, then drop to 99.0 on final day
    for i, d in enumerate(dates):
        if i == 5:
            # Exact carry-over duplicate of i=4 (close=100, vol=1004) -> must be deduplicated
            c, v = 100.0, 1004
        elif i == 21:
            c, v = 99.0, 1500
        else:
            c, v = 100.0 + (0.0 if i < 20 else 0.0), 1000 + i
        rows.append(
            {
                "date": d,
                "stock_id": "0050",
                "open": c,
                "high": c,
                "low": c,
                "close": c,
                "volume": v,
                "value": c * v,
            }
        )
        rows.append(
            {
                "date": d,
                "stock_id": "2330",
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "volume": 1_000_000,
                "value": 100_000_000,
            }
        )

    feats = compute_features(pd.DataFrame(rows), config=isolated_config)
    # Index 19 has only 19 deduplicated bars -> fallback bullish=True, ma20=nan
    assert feats[dates[19]]["2330"].market_bullish is True
    assert math.isnan(feats[dates[19]]["2330"].market_0050_ma20)
    # Index 20 reaches 20 deduplicated bars (all 100.0) -> close == ma20 -> bullish=True
    assert feats[dates[20]]["2330"].market_0050_ma20 == pytest.approx(100.0)
    assert feats[dates[20]]["2330"].market_bullish is True
    # Index 21 drops to 99.0 < ma20 (99.95) -> bearish
    assert feats[dates[21]]["2330"].market_bullish is False


def test_no_lookahead_invariance_t_vs_t_plus_1(
    sample_quotes_df: pd.DataFrame, isolated_config: Config
) -> None:
    dates = sorted(sample_quotes_df["date"].unique())
    t_date = dates[25]

    feats_full = compute_features(sample_quotes_df, config=isolated_config)
    snap_t_only = compute_snapshot_for_date(sample_quotes_df, t_date, config=isolated_config)

    # Mutate all future rows > t_date drastically
    mutated = sample_quotes_df.copy()
    mask_future = mutated["date"] > t_date
    mutated.loc[mask_future, "close"] = 9999.0
    mutated.loc[mask_future, "volume"] = 999_999_999
    mutated.loc[mask_future, "margin_change"] = -99_999
    feats_mutated = compute_features(mutated, config=isolated_config)

    for sid, snap_full in feats_full[t_date].items():
        d1 = snap_full.to_dict()
        d2 = feats_mutated[t_date][sid].to_dict()
        d3 = snap_t_only[sid].to_dict()
        for k in d1:
            v1, v2, v3 = d1[k], d2[k], d3[k]
            if isinstance(v1, float) and math.isnan(v1):
                assert math.isnan(v2) and math.isnan(v3)
            else:
                assert v1 == v2 == v3, f"Look-ahead leak on {sid}.{k}"


def test_cross_sectional_pool_and_nan_vs_zero_margin(
    sample_quotes_df: pd.DataFrame, isolated_config: Config
) -> None:
    feats = compute_features(sample_quotes_df, config=isolated_config)
    final_date = sorted(feats.keys())[-1]
    day_snaps = feats[final_date]

    # 9998 (volume=0 on final day) and 9999 (NaN margin) must be excluded from Z-score pool
    assert math.isnan(day_snaps["9998"].z_A)
    assert math.isnan(day_snaps["9999"].z_A)
    assert day_snaps["9999"].margin_data_available is False
    assert math.isnan(day_snaps["9999"].margin_change_3d)
    assert math.isnan(day_snaps["9999"].margin_change_5d)
    assert math.isnan(day_snaps["9999"].raw_C)

    # 2317 has verified margin_change = 0.0 -> margin_data_available is True
    assert day_snaps["2317"].margin_data_available is True
    assert day_snaps["2317"].margin_change == 0.0
    assert day_snaps["2317"].margin_change_5d == 0.0

    # Removing 9998 and 9999 from input leaves valid stocks' z_A/z_B/z_C untouched
    filtered_df = sample_quotes_df[~sample_quotes_df["stock_id"].isin(["9998", "9999"])]
    feats_clean = compute_features(filtered_df, config=isolated_config)
    for sid in ("2330", "2317", "2454"):
        assert day_snaps[sid].z_A == pytest.approx(feats_clean[final_date][sid].z_A, abs=1e-12)
        assert day_snaps[sid].z_B == pytest.approx(feats_clean[final_date][sid].z_B, abs=1e-12)
        assert day_snaps[sid].z_C == pytest.approx(feats_clean[final_date][sid].z_C, abs=1e-12)


def test_winsorize_and_score_momentum_cohort(
    sample_quotes_df: pd.DataFrame, isolated_config: Config
) -> None:
    assert winsorize_and_zscore([]) == []
    assert winsorize_and_zscore([5.0, 5.0, 5.0]) == [0.0, 0.0, 0.0]

    # Outlier winsorized at 5%-95%
    zs = winsorize_and_zscore([1.0, 2.0, 3.0, 4.0, 1000.0])
    assert len(zs) == 5
    assert abs(sum(zs)) < 1e-9

    feats = compute_features(sample_quotes_df, config=isolated_config)
    final_date = sorted(feats.keys())[-1]
    scored = score_momentum_cohort(feats[final_date].values(), config=isolated_config)
    assert len(scored) >= 1
    assert scored[0][0].stock_id == "2330"
    assert scored[0][4] == round(
        0.45 * scored[0][1] + 0.35 * scored[0][2] + 0.20 * scored[0][3], 4
    )


def test_sparse_is_suspended_and_is_active_nan_and_string_falsy(
    sample_quotes_df: pd.DataFrame, isolated_config: Config
) -> None:
    """Sparse is_suspended=NaN / is_active=NaN must keep normal rows in the Z-score pool."""
    clean_df = sample_quotes_df[
        sample_quotes_df["stock_id"].isin(["0050", "2330", "2317", "2454"])
    ].copy()
    feats_baseline = compute_features(clean_df, config=isolated_config)
    final_date = sorted(feats_baseline.keys())[-1]

    # Case 1a: Numeric sparse is_suspended (NaN on normal rows from concat, 1 on suspended row)
    df_susp = clean_df.copy()
    susp_extra = clean_df[clean_df["stock_id"] == "2330"].copy()
    susp_extra["stock_id"] = "9904"
    susp_extra["is_suspended"] = 1

    feats_susp = compute_features(
        pd.concat([df_susp, susp_extra], ignore_index=True),
        config=isolated_config,
    )
    day_susp = feats_susp[final_date]
    assert math.isnan(day_susp["9904"].z_A)
    for sid in ("2330", "2317", "2454"):
        assert math.isfinite(day_susp[sid].z_A)
        assert day_susp[sid].z_A == pytest.approx(feats_baseline[final_date][sid].z_A, abs=1e-12)
        assert day_susp[sid].z_B == pytest.approx(feats_baseline[final_date][sid].z_B, abs=1e-12)
        assert day_susp[sid].z_C == pytest.approx(feats_baseline[final_date][sid].z_C, abs=1e-12)

    # Case 1b: Object-dtype mixed NaN / falsy strings ("0", "false", "no", "") vs "true"
    df_mixed = clean_df.copy()
    df_mixed["is_suspended"] = pd.Series([np.nan] * len(df_mixed), index=df_mixed.index, dtype=object)
    df_mixed.loc[df_mixed["stock_id"] == "2317", "is_suspended"] = "false"
    df_mixed.loc[df_mixed["stock_id"] == "2454", "is_suspended"] = "0"
    susp_str = clean_df[clean_df["stock_id"] == "2330"].copy()
    susp_str["stock_id"] = "9905"
    susp_str["is_suspended"] = "true"
    feats_mixed = compute_features(
        pd.concat([df_mixed, susp_str], ignore_index=True),
        config=isolated_config,
    )
    assert math.isnan(feats_mixed[final_date]["9905"].z_A)
    for sid in ("2330", "2317", "2454"):
        assert feats_mixed[final_date][sid].z_A == pytest.approx(
            feats_baseline[final_date][sid].z_A, abs=1e-12
        )

    # Verify "" and "no" in is_suspended also parse cleanly as False (not suspended)
    df_falsy_susp = clean_df.copy()
    df_falsy_susp["is_suspended"] = ""
    df_falsy_susp.loc[df_falsy_susp["stock_id"] == "2317", "is_suspended"] = "no"
    feats_falsy = compute_features(df_falsy_susp, config=isolated_config)
    for sid in ("2330", "2317", "2454"):
        assert feats_falsy[final_date][sid].z_A == pytest.approx(
            feats_baseline[final_date][sid].z_A, abs=1e-12
        )

    # Case 2: is_active=NaN defaults to True; is_active=0 / "0" / "false" / "no" / "" excludes row
    df_act = clean_df.copy()
    df_act["is_active"] = pd.Series([np.nan] * len(df_act), index=df_act.index, dtype=object)
    for idx_sid, bad_val in enumerate(["0", "false", "no", "", 0]):
        inact = clean_df[clean_df["stock_id"] == "2330"].copy()
        inact["stock_id"] = f"880{idx_sid}"
        inact["is_active"] = bad_val
        df_act = pd.concat([df_act, inact], ignore_index=True)

    feats_act = compute_features(df_act, config=isolated_config)
    day_act = feats_act[final_date]
    for idx_sid in range(5):
        assert math.isnan(day_act[f"880{idx_sid}"].z_A)
    for sid in ("2330", "2317", "2454"):
        assert day_act[sid].z_A == pytest.approx(feats_baseline[final_date][sid].z_A, abs=1e-12)


def test_feature_snapshot_history_len_default_and_compatibility() -> None:
    # Keyword construction omitting history_len defaults to 0
    snap_kw = FeatureSnapshot(date="2026-11-20", stock_id="2330", close=100.0)
    assert snap_kw.history_len == 0
    assert snap_kw.close == 100.0
    assert snap_kw.get("history_len") == 0

    # Round-trip via to_dict() preserves all 53 fields and default
    reconstructed = FeatureSnapshot(**snap_kw.to_dict())
    assert reconstructed == snap_kw

    # Positional construction preserving field order (date, stock_id, history_len, ...)
    snap_pos = FeatureSnapshot("2026-11-20", "2330", 25, 99.0, 101.0, 98.5, 100.0)
    assert snap_pos.history_len == 25
    assert snap_pos.open == 99.0
    assert snap_pos.close == 100.0


def test_compute_features_rejects_empty_and_missing_required_columns(
    isolated_config: Config,
) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        compute_features(pd.DataFrame(), config=isolated_config)

    with pytest.raises(ValueError, match="non-empty"):
        compute_features(
            pd.DataFrame(columns=["date", "stock_id", "close"]),
            config=isolated_config,
        )

    with pytest.raises(ValueError, match="non-empty"):
        compute_features(None, config=isolated_config)  # type: ignore[arg-type]

    # Missing each required column individually
    for bad_df in (
        pd.DataFrame({"stock_id": ["2330"], "close": [100.0]}),
        pd.DataFrame({"date": ["2026-11-20"], "close": [100.0]}),
        pd.DataFrame({"date": ["2026-11-20"], "stock_id": ["2330"], "open": [100.0]}),
    ):
        with pytest.raises((ValueError, KeyError)):
            compute_features(bad_df, config=isolated_config)

    # compute_snapshot_for_date continues to return {} safely on empty DataFrame
    assert compute_snapshot_for_date(pd.DataFrame(), "2026-11-20", config=isolated_config) == {}

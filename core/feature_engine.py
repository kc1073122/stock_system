"""Vectorized causal feature engine producing FeatureSnapshot objects for screening & backtesting."""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from core.config import Config, get_config


@dataclass
class FeatureSnapshot:
    """Standardized point-in-time feature vector for (date, stock_id) computed strictly <= date."""

    # Identity
    date: str
    stock_id: str
    history_len: int = 0

    # Price & MAs
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0
    volume: float = 0.0
    value: float = 0.0
    ma5: float = 0.0
    ma10: float = 0.0
    ma20: float = 0.0
    ma20_slope: float = 0.0
    bias_ma5: float = 0.0
    bias_ma20: float = 0.0

    # Volatility & Candlestick
    atr_14: float = 0.0
    cum_return_20d: float = 0.0
    std_20d: float = 0.0
    k_body_pct: float = 0.0
    upper_shadow_pct: float = 0.0
    high_10d: float = 0.0
    low_10d: float = 0.0
    prior_high_10d: float = 0.0
    prior_low_10d: float = 0.0
    high_20d: float = 0.0
    range_10d_pct: float = 0.0

    # Volume & Chips
    vol_ma5: float = 0.0
    vol_ma20: float = 0.0
    vol_prior5: float = 0.0
    vol_ratio: float = 0.0
    avg_turnover_20d: float = 0.0
    foreign_buy_shares: float = 0.0
    trust_buy_shares: float = 0.0
    dealer_buy_shares: float = 0.0
    trust_buy_days_5d: int = 0
    trust_net_lots_5d: int = 0
    inst_buy_days_5d: int = 0
    inst_net_lots_5d: int = 0
    inst_today_lots: int = 0
    margin_balance: float = 0.0
    margin_change: float = 0.0
    margin_change_3d: float = 0.0
    margin_change_5d: float = 0.0
    margin_data_available: bool = False

    # Cross-Sectional Factors
    raw_A: float = 0.0
    raw_B: float = 0.0
    raw_C: float = 0.0
    z_A: float = 0.0
    z_B: float = 0.0
    z_C: float = 0.0

    # Market Regime
    market_0050_close: float = 0.0
    market_0050_ma20: float = 0.0
    market_bullish: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)


def winsorize_and_zscore(values: Sequence[float] | pd.Series) -> list[float]:
    """Winsorize finite values at 5th/95th percentiles and standardize (ddof=0), isolating non-finite inputs."""
    vals = [float(v) for v in values]
    if not vals:
        return []
    finite_vals = [v for v in vals if math.isfinite(v)]
    if not finite_vals:
        return [float("nan")] * len(vals)
    s = pd.Series(finite_vals, dtype="float64")
    q05 = float(s.quantile(0.05))
    q95 = float(s.quantile(0.95))
    clipped_finite = [min(max(v, q05), q95) for v in finite_vals]
    n_fin = len(clipped_finite)
    mean_v = sum(clipped_finite) / n_fin
    var_v = sum((x - mean_v) ** 2 for x in clipped_finite) / n_fin
    sd_v = var_v ** 0.5

    out: list[float] = []
    fin_idx = 0
    for v in vals:
        if math.isfinite(v):
            if sd_v <= 1e-8:
                out.append(0.0)
            else:
                out.append((clipped_finite[fin_idx] - mean_v) / sd_v)
            fin_idx += 1
        else:
            out.append(float("nan"))
    return out


def compute_benchmark_regime_map(
    quotes_df: pd.DataFrame,
    benchmark_id: str = "0050",
    ma_days: int = 20,
) -> tuple[list[str], list[tuple[float, float, bool]]]:
    """Build causal benchmark date -> (close, ma20, bullish) series with holiday carry-over dedup."""
    if quotes_df.empty or "stock_id" not in quotes_df.columns:
        return [], []

    bm_df = quotes_df[quotes_df["stock_id"].astype(str) == str(benchmark_id)].copy()
    if bm_df.empty:
        return [], []

    bm_df["date"] = bm_df["date"].astype(str)
    bm_df = bm_df.drop_duplicates(subset=["date"], keep="last").sort_values("date")

    dates_out: list[str] = []
    states_out: list[tuple[float, float, bool]] = []
    dedup_closes: list[float] = []

    prev_close: float | None = None
    prev_vol: float | None = None

    for row in bm_df.itertuples(index=False):
        d_str = str(row.date)
        c_val = float(row.close) if pd.notna(row.close) else float("nan")
        v_val = float(row.volume) if pd.notna(row.volume) else 0.0

        if not math.isfinite(c_val) or c_val <= 0:
            continue

        is_holiday_dup = (
            prev_close is not None
            and prev_vol is not None
            and c_val == prev_close
            and v_val == prev_vol
            and v_val > 0
        )
        if not is_holiday_dup:
            dedup_closes.append(c_val)

        prev_close = c_val
        prev_vol = v_val

        latest_c = dedup_closes[-1]
        if len(dedup_closes) >= ma_days:
            window = dedup_closes[-ma_days:]
            ma_val = sum(window) / float(ma_days)
            bullish = latest_c >= ma_val
        else:
            ma_val = float("nan")
            bullish = True

        dates_out.append(d_str)
        states_out.append((latest_c, ma_val, bullish))

    return dates_out, states_out


def _lookup_regime(
    target_date: str,
    bench_dates: list[str],
    bench_states: list[tuple[float, float, bool]],
) -> tuple[float, float, bool]:
    if not bench_dates:
        return float("nan"), float("nan"), True
    idx = bisect_right(bench_dates, target_date) - 1
    if idx < 0:
        return float("nan"), float("nan"), True
    return bench_states[idx]


def _parse_bool_flag(val: Any, default: bool) -> bool:
    """Parse boolean flag safely, honoring default on None/NaN and falsy strings."""
    if val is None:
        return default
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            return default
        return fval != 0.0
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("nan", "none", "null", "na"):
            return default
        if s in ("0", "false", "no", "off", "f", "n", ""):
            return False
        if s in ("1", "true", "yes", "on", "t", "y"):
            return True
        try:
            fval = float(s)
            return default if not math.isfinite(fval) else (fval != 0.0)
        except ValueError:
            return bool(s)
    try:
        if pd.isna(val):
            return default
    except (TypeError, ValueError):
        pass
    return bool(val)


def _passes_momentum_cohort_filters(snap: FeatureSnapshot, cfg: Config) -> bool:
    if not re.fullmatch(r"\d{4}", snap.stock_id):
        return False
    if not (cfg.PRICE_MIN <= snap.close <= cfg.PRICE_MAX):
        return False
    if snap.history_len < 21:
        return False
    if not (
        snap.value >= cfg.MIN_AVG_TURNOVER_20D
        or snap.avg_turnover_20d >= cfg.MIN_AVG_TURNOVER_20D
    ):
        return False
    if not (
        math.isfinite(snap.ma20)
        and math.isfinite(snap.ma5)
        and math.isfinite(snap.ma20_slope)
        and math.isfinite(snap.bias_ma20)
    ):
        return False
    if not (
        snap.close > snap.ma20
        and snap.close >= snap.ma5
        and snap.ma20_slope > 0.0
        and snap.bias_ma20 <= cfg.MAX_MA20_BIAS_PCT
        and snap.close >= snap.open
        and snap.upper_shadow_pct <= cfg.AI_UPPER_SHADOW_WARN_PCT
    ):
        return False
    return (
        math.isfinite(snap.raw_A)
        and math.isfinite(snap.raw_B)
        and math.isfinite(snap.raw_C)
    )


def compute_features(
    quotes_df: pd.DataFrame,
    benchmark_id: str = "0050",
    config: Config | None = None,
    zscore_cohort: Literal["active", "momentum"] = "active",
) -> dict[str, dict[str, FeatureSnapshot]]:
    """Compute strictly causal FeatureSnapshots keyed by {date: {stock_id: FeatureSnapshot}}."""
    if quotes_df is None or len(quotes_df) == 0:
        raise ValueError("quotes_df must be a non-empty DataFrame")

    required_columns = ("date", "stock_id", "close")
    missing_columns = [col for col in required_columns if col not in quotes_df.columns]
    if missing_columns:
        raise ValueError(f"quotes_df missing required columns: {missing_columns}")

    cfg = config or get_config()
    df = quotes_df.copy()
    df["date"] = df["date"].astype(str)
    df["stock_id"] = df["stock_id"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["date", "stock_id"], keep="last")
    df = df.sort_values(["stock_id", "date"], kind="mergesort").reset_index(drop=True)

    for col in ("open", "high", "low", "close", "volume", "value"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    for chip_col in ("foreign_buy_shares", "trust_buy_shares", "dealer_buy_shares"):
        if chip_col in df.columns:
            col_num = pd.to_numeric(df[chip_col], errors="coerce")
            df[chip_col] = col_num.where(np.isfinite(col_num), 0.0)
        else:
            df[chip_col] = 0.0

    for margin_col in ("margin_balance", "margin_change"):
        if margin_col in df.columns:
            df[margin_col] = pd.to_numeric(df[margin_col], errors="coerce")
        else:
            df[margin_col] = np.nan

    has_is_active = "is_active" in df.columns
    has_is_suspended = "is_suspended" in df.columns

    bench_dates, bench_states = compute_benchmark_regime_map(
        df, benchmark_id=benchmark_id, ma_days=cfg.MARKET_MA_DAYS
    )

    by_date: dict[str, dict[str, FeatureSnapshot]] = {}
    validity_by_date: dict[str, dict[str, bool]] = {}

    for sid, grp in df.groupby("stock_id", sort=False):
        g = grp.reset_index(drop=True)
        n = len(g)

        open_s = g["open"].astype("float64")
        high_s = g["high"].astype("float64")
        low_s = g["low"].astype("float64")
        close_s = g["close"].astype("float64")
        vol_s = g["volume"].astype("float64")
        val_s = g["value"].astype("float64")

        foreign_s = g["foreign_buy_shares"].astype("float64")
        trust_s = g["trust_buy_shares"].astype("float64")
        dealer_s = g["dealer_buy_shares"].astype("float64")
        margin_bal_s = g["margin_balance"].astype("float64")
        margin_chg_s = g["margin_change"].astype("float64")

        history_len_arr = np.arange(1, n + 1, dtype=np.int64)

        ma5_s = close_s.rolling(5, min_periods=5).mean()
        ma10_s = close_s.rolling(10, min_periods=10).mean()
        ma20_s = close_s.rolling(20, min_periods=20).mean()
        ma20_slope_s = ma20_s - ma20_s.shift(1)

        bias_ma5_s = pd.Series(
            np.where(ma5_s > 0, (close_s - ma5_s) / ma5_s * 100.0, np.nan),
            index=g.index,
            dtype="float64",
        )
        bias_ma20_s = pd.Series(
            np.where(ma20_s > 0, (close_s - ma20_s) / ma20_s * 100.0, np.nan),
            index=g.index,
            dtype="float64",
        )

        k_body_pct_s = pd.Series(
            np.where(open_s > 0, (close_s - open_s) / open_s * 100.0, 0.0),
            index=g.index,
            dtype="float64",
        )
        upper_shadow_pct_s = pd.Series(
            np.where(
                close_s > 0,
                (high_s - np.maximum(open_s, close_s)) / close_s * 100.0,
                0.0,
            ),
            index=g.index,
            dtype="float64",
        )

        high_10d_s = high_s.rolling(10, min_periods=1).max()
        low_10d_s = low_s.rolling(10, min_periods=1).min()
        prior_high_10d_s = high_10d_s.shift(1)
        prior_low_10d_s = low_10d_s.shift(1)
        range_10d_pct_s = pd.Series(
            np.where(
                prior_low_10d_s > 0,
                (prior_high_10d_s - prior_low_10d_s) / prior_low_10d_s * 100.0,
                np.nan,
            ),
            index=g.index,
            dtype="float64",
        )
        high_20d_s = close_s.rolling(20, min_periods=20).max()

        prev_close_s = close_s.shift(1)
        tr_df = pd.DataFrame(
            {
                "hl": high_s - low_s,
                "hc": (high_s - prev_close_s).abs(),
                "lc": (low_s - prev_close_s).abs(),
            }
        )
        tr_s = tr_df.max(axis=1, skipna=False)
        atr_raw_s = tr_s.rolling(14, min_periods=1).mean()
        atr_14_s = pd.Series(
            np.where(atr_raw_s.notna() & (atr_raw_s > 0), atr_raw_s, close_s * 0.03),
            index=g.index,
            dtype="float64",
        )

        close_lag19 = close_s.shift(19)
        cum_ret_vals = np.where(
            close_lag19.isna(),
            np.nan,
            np.where(close_lag19 > 0, (close_s - close_lag19) / close_lag19, 0.0),
        )
        cum_return_20d_s = pd.Series(cum_ret_vals, index=g.index, dtype="float64")

        daily_ret_s = pd.Series(
            np.where(prev_close_s > 0, (close_s - prev_close_s) / prev_close_s, np.nan),
            index=g.index,
            dtype="float64",
        )
        std_20d_s = daily_ret_s.rolling(20, min_periods=15).std(ddof=0)

        vol_ma5_s = vol_s.rolling(5, min_periods=1).mean()
        vol_ma20_s = vol_s.rolling(20, min_periods=1).mean()
        vol_prior5_s = vol_ma5_s.shift(1)
        vol_ratio_s = pd.Series(
            np.where(vol_ma5_s > 0, vol_s / vol_ma5_s, 1.0),
            index=g.index,
            dtype="float64",
        )
        avg_turnover_20d_s = val_s.rolling(20, min_periods=1).mean()

        trust_buy_days_5d_s = (
            (trust_s > 0).astype("int64").rolling(5, min_periods=1).sum().astype("int64")
        )
        trust_sum_5d_raw = trust_s.rolling(5, min_periods=1).sum()
        trust_sum_5d_s = trust_sum_5d_raw.where(np.isfinite(trust_sum_5d_raw), 0.0).round().astype("int64")
        trust_net_lots_5d_arr = np.floor_divide(trust_sum_5d_s.to_numpy(), 1000)

        ft_weighted_s = trust_s * 1.5 + foreign_s
        inst_buy_days_5d_s = (
            (ft_weighted_s > 0).astype("int64").rolling(5, min_periods=1).sum().astype("int64")
        )
        ft_sum_5d_raw = (foreign_s + trust_s).rolling(5, min_periods=1).sum()
        ft_sum_5d_s = ft_sum_5d_raw.where(np.isfinite(ft_sum_5d_raw), 0.0).round().astype("int64")
        inst_net_lots_5d_arr = np.floor_divide(ft_sum_5d_s.to_numpy(), 1000)

        ftd_raw = foreign_s + trust_s + dealer_s
        ftd_today_s = ftd_raw.where(np.isfinite(ftd_raw), 0.0).round().astype("int64")
        inst_today_lots_arr = np.floor_divide(ftd_today_s.to_numpy(), 1000)

        margin_avail_s = margin_bal_s.notna() & margin_chg_s.notna()
        valid_margin_chg_s = margin_chg_s.where(margin_avail_s, np.nan)
        margin_change_3d_s = valid_margin_chg_s.rolling(3, min_periods=3).sum()
        margin_change_5d_s = valid_margin_chg_s.rolling(5, min_periods=5).sum()

        inst_val_s = ft_weighted_s * close_s
        sum_inst_val_5d_s = inst_val_s.rolling(5, min_periods=5).sum()
        sum_val_5d_s = val_s.rolling(5, min_periods=5).sum()
        cont_mult_arr = np.where(
            inst_buy_days_5d_s > 0, 0.5 + 0.1 * inst_buy_days_5d_s, 1.0
        )
        raw_A_arr = np.where(
            (history_len_arr >= 5) & (sum_val_5d_s > 0),
            (sum_inst_val_5d_s / sum_val_5d_s) * cont_mult_arr,
            np.nan,
        )

        raw_B_arr = np.where(
            (history_len_arr >= 20) & std_20d_s.notna(),
            np.where(std_20d_s > 1e-6, cum_return_20d_s / std_20d_s, 0.0),
            np.nan,
        )

        avg_vol_20d_lots_s = vol_ma20_s / 1000.0
        raw_C_arr = np.where(
            (history_len_arr >= 20)
            & (avg_vol_20d_lots_s > 0)
            & margin_change_5d_s.notna()
            & margin_avail_s,
            -1.0 * margin_change_5d_s / avg_vol_20d_lots_s,
            np.nan,
        )

        dates_arr = g["date"].to_numpy()
        is_active_arr = g["is_active"].to_numpy() if has_is_active else None
        is_susp_arr = g["is_suspended"].to_numpy() if has_is_suspended else None

        for idx in range(n):
            d_str = str(dates_arr[idx])
            bm_close, bm_ma20, bm_bull = _lookup_regime(d_str, bench_dates, bench_states)

            o_v = float(open_s.iat[idx])
            h_v = float(high_s.iat[idx])
            l_v = float(low_s.iat[idx])
            c_v = float(close_s.iat[idx])
            v_v = float(vol_s.iat[idx])
            val_v = float(val_s.iat[idx])

            rA = float(raw_A_arr[idx])
            rB = float(raw_B_arr[idx])
            rC = float(raw_C_arr[idx])

            snap = FeatureSnapshot(
                date=d_str,
                stock_id=str(sid),
                history_len=int(history_len_arr[idx]),
                open=o_v,
                high=h_v,
                low=l_v,
                close=c_v,
                volume=v_v,
                value=val_v,
                ma5=float(ma5_s.iat[idx]),
                ma10=float(ma10_s.iat[idx]),
                ma20=float(ma20_s.iat[idx]),
                ma20_slope=float(ma20_slope_s.iat[idx]),
                bias_ma5=float(bias_ma5_s.iat[idx]),
                bias_ma20=float(bias_ma20_s.iat[idx]),
                atr_14=float(atr_14_s.iat[idx]),
                cum_return_20d=float(cum_return_20d_s.iat[idx]),
                std_20d=float(std_20d_s.iat[idx]),
                k_body_pct=float(k_body_pct_s.iat[idx]),
                upper_shadow_pct=float(upper_shadow_pct_s.iat[idx]),
                high_10d=float(high_10d_s.iat[idx]),
                low_10d=float(low_10d_s.iat[idx]),
                prior_high_10d=float(prior_high_10d_s.iat[idx]),
                prior_low_10d=float(prior_low_10d_s.iat[idx]),
                high_20d=float(high_20d_s.iat[idx]),
                range_10d_pct=float(range_10d_pct_s.iat[idx]),
                vol_ma5=float(vol_ma5_s.iat[idx]),
                vol_ma20=float(vol_ma20_s.iat[idx]),
                vol_prior5=float(vol_prior5_s.iat[idx]),
                vol_ratio=float(vol_ratio_s.iat[idx]),
                avg_turnover_20d=float(avg_turnover_20d_s.iat[idx]),
                foreign_buy_shares=float(foreign_s.iat[idx]),
                trust_buy_shares=float(trust_s.iat[idx]),
                dealer_buy_shares=float(dealer_s.iat[idx]),
                trust_buy_days_5d=int(trust_buy_days_5d_s.iat[idx]),
                trust_net_lots_5d=int(trust_net_lots_5d_arr[idx]),
                inst_buy_days_5d=int(inst_buy_days_5d_s.iat[idx]),
                inst_net_lots_5d=int(inst_net_lots_5d_arr[idx]),
                inst_today_lots=int(inst_today_lots_arr[idx]),
                margin_balance=float(margin_bal_s.iat[idx]),
                margin_change=float(margin_chg_s.iat[idx]),
                margin_change_3d=float(margin_change_3d_s.iat[idx]),
                margin_change_5d=float(margin_change_5d_s.iat[idx]),
                margin_data_available=bool(margin_avail_s.iat[idx]),
                raw_A=rA,
                raw_B=rB,
                raw_C=rC,
                z_A=float("nan"),
                z_B=float("nan"),
                z_C=float("nan"),
                market_0050_close=float(bm_close),
                market_0050_ma20=float(bm_ma20),
                market_bullish=bool(bm_bull),
            )

            active_ok = (
                True
                if is_active_arr is None
                else _parse_bool_flag(is_active_arr[idx], default=True)
            )
            not_susp = (
                True
                if is_susp_arr is None
                else (not _parse_bool_flag(is_susp_arr[idx], default=False))
            )

            pool_ok = (
                str(sid) != str(benchmark_id)
                and active_ok
                and not_susp
                and math.isfinite(v_v)
                and v_v > 0.0
                and math.isfinite(c_v)
                and c_v > 0.0
                and math.isfinite(o_v)
                and o_v > 0.0
                and math.isfinite(h_v)
                and math.isfinite(l_v)
                and h_v >= l_v > 0.0
                and snap.history_len >= 21
                and math.isfinite(rA)
                and math.isfinite(rB)
                and math.isfinite(rC)
            )
            if pool_ok and zscore_cohort == "momentum":
                pool_ok = _passes_momentum_cohort_filters(snap, cfg)

            by_date.setdefault(d_str, {})[str(sid)] = snap
            validity_by_date.setdefault(d_str, {})[str(sid)] = pool_ok

    for d_str, stock_map in by_date.items():
        flags = validity_by_date[d_str]
        eligible = [snap for sid, snap in stock_map.items() if flags.get(sid, False)]
        if not eligible:
            continue
        z_a_list = winsorize_and_zscore([s.raw_A for s in eligible])
        z_b_list = winsorize_and_zscore([s.raw_B for s in eligible])
        z_c_list = winsorize_and_zscore([s.raw_C for s in eligible])
        for snap, za, zb, zc in zip(eligible, z_a_list, z_b_list, z_c_list):
            snap.z_A = za
            snap.z_B = zb
            snap.z_C = zc

    return dict(sorted(by_date.items(), key=lambda kv: kv[0]))


def compute_snapshot_for_date(
    quotes_df: pd.DataFrame,
    target_date: str,
    benchmark_id: str = "0050",
    config: Config | None = None,
    zscore_cohort: Literal["active", "momentum"] = "active",
) -> dict[str, FeatureSnapshot]:
    """Compute FeatureSnapshots for target_date strictly slicing quotes_df <= target_date."""
    if quotes_df is None or quotes_df.empty:
        return {}
    sliced = quotes_df[quotes_df["date"].astype(str) <= str(target_date)]
    if sliced.empty:
        return {}
    features = compute_features(
        sliced,
        benchmark_id=benchmark_id,
        config=config,
        zscore_cohort=zscore_cohort,
    )
    return features.get(str(target_date), {})


def score_momentum_cohort(
    snapshots: Iterable[FeatureSnapshot],
    blacklist: set[str] | None = None,
    config: Config | None = None,
) -> list[tuple[FeatureSnapshot, float, float, float, float]]:
    """Apply 1_screener.py MOMENTUM filters and cohort-level 5%-95% winsorized Z-scoring."""
    cfg = config or get_config()
    bl = blacklist or set()
    candidates = [
        snap
        for snap in snapshots
        if snap.stock_id not in bl and _passes_momentum_cohort_filters(snap, cfg)
    ]
    if not candidates:
        return []

    z_a_list = winsorize_and_zscore([s.raw_A for s in candidates])
    z_b_list = winsorize_and_zscore([s.raw_B for s in candidates])
    z_c_list = winsorize_and_zscore([s.raw_C for s in candidates])

    scored: list[tuple[FeatureSnapshot, float, float, float, float]] = []
    for snap, za, zb, zc in zip(candidates, z_a_list, z_b_list, z_c_list):
        q_score = round(0.45 * za + 0.35 * zb + 0.20 * zc, 4)
        scored.append((snap, za, zb, zc, q_score))

    scored.sort(key=lambda item: (-item[4], item[0].stock_id))
    return scored

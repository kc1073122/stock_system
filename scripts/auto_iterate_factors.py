#!/usr/bin/env python3
"""
Zero-token evolutionary factor-stacking auto-iterator for TWSE (上市) stocks.

- Strictly non-day-trade (T close signal -> T+1 open buy, earliest exit T+2).
- Strictly listed common stocks only (market = '上市', 4-digit code starting 1-9).
- Realistic Taiwan transaction costs (0.1425% buy fee + 0.1425% sell fee + 0.30% tax + 0.10% slippage/side).
- Three-way chronological split:
    * Train (IS):       2024-03-01 ~ 2025-06-30
    * Validation (Val): 2025-07-01 ~ 2026-03-31
    * Holdout (OOS):    2026-04-01 ~ 2026-12-21  (locked during evolution; evaluated once at end)
- Zero API tokens, pure NumPy/Pandas local execution.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "research_quotes.db"
OUT_JSON = ROOT / "data" / "auto_iterate_results.json"
OUT_HTML = ROOT / "data" / "auto_iterate_report.html"

BUY_COST = 0.001425 + 0.0010   # fee + slippage
SELL_COST = 0.001425 + 0.0030 + 0.0010  # fee + tax + slippage

TRAIN_START, TRAIN_END = "2024-03-01", "2025-06-30"
VAL_START, VAL_END = "2025-07-01", "2026-03-31"
OOS_START, OOS_END = "2026-04-01", "2026-12-21"


# ---------------------------------------------------------------------------
# Factor block definitions (name -> direction hint; weights can still be signed or positive)
# ---------------------------------------------------------------------------
FACTOR_BLOCKS = [
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "snr_20d",
    "bias_ma20",
    "bias_ma60",
    "ma20_slope_5d",
    "dist_high_60d",
    "neg_vcp_ratio",      # higher = tighter volatility contraction
    "neg_atr_pct_14",     # higher = calmer volatility
    "vol_ratio_20",
    "up_down_vol_10",
    "foreign_5d_ratio",
    "trust_5d_ratio",
    "inst_5d_ratio",
    "inst_10d_ratio",
    "neg_margin_5d_chg",  # higher = retail margin shrinking
    "inst_minus_margin",  # inst buying + margin shrinking
    "ind_ret_10d",        # industry momentum
    "neg_bias_ma20",      # pullback / lower extension from MA20
    "ret_20d_minus_5d",   # medium uptrend with short-term rest
    "close_pos_in_bar",   # close strength inside daily high-low range
    "inst_pos_days_5",    # persistence of institutional buying (days > 0 in 5d)
]

TREND_FILTERS = ["none", "above_ma20", "ma20_gt_ma60", "above_ma20_and_ma60"]
LIQUIDITY_FILTERS = [50e6, 100e6, 150e6, 300e6]
MAX_BIAS_FILTERS = [None, 8.0, 12.0, 18.0]
CANDLE_FILTERS = ["none", "red_or_flat", "tight_shadow_3", "red_and_tight_shadow"]
CHIP_FILTERS = ["none", "inst_5d_pos", "trust_5d_pos", "margin_not_up", "inst_pos_and_margin_dn"]
BREADTH_GATES = [0.0, 0.35, 0.45, 0.55]

MAX_SLOTS_OPTS = [3, 5, 8]
MAX_HOLD_OPTS = [3, 5, 10, 20, 40]
STOP_ATR_OPTS = [1.5, 2.0, 2.5, 3.0]
TRAIL_OPTS = ["none", "atr_2.0", "atr_3.0", "below_ma10", "below_ma20"]
TP_R_OPTS = [None, 2.5, 3.5, 5.0]


@dataclass
class Genome:
    factors: List[str]
    weights: List[float]
    trend_filter: str
    min_turnover: float
    max_bias_ma20: Optional[float]
    candle_filter: str
    chip_filter: str
    breadth_gate: float
    max_slots: int
    max_hold_days: int
    stop_atr: float
    trail_mode: str
    tp_r: Optional[float]

    def key(self) -> str:
        fpart = ",".join(f"{f}:{w:.2f}" for f, w in sorted(zip(self.factors, self.weights)))
        return (
            f"{fpart}|{self.trend_filter}|{self.min_turnover}|{self.max_bias_ma20}|"
            f"{self.candle_filter}|{self.chip_filter}|{self.breadth_gate}|"
            f"{self.max_slots}|{self.max_hold_days}|{self.stop_atr}|{self.trail_mode}|{self.tp_r}"
        )


def random_genome(rng: random.Random) -> Genome:
    k = rng.randint(2, 4)
    factors = rng.sample(FACTOR_BLOCKS, k)
    raw_w = [rng.uniform(0.2, 1.0) for _ in range(k)]
    s = sum(raw_w)
    weights = [round(w / s, 3) for w in raw_w]
    return Genome(
        factors=factors,
        weights=weights,
        trend_filter=rng.choice(TREND_FILTERS),
        min_turnover=rng.choice(LIQUIDITY_FILTERS),
        max_bias_ma20=rng.choice(MAX_BIAS_FILTERS),
        candle_filter=rng.choice(CANDLE_FILTERS),
        chip_filter=rng.choice(CHIP_FILTERS),
        breadth_gate=rng.choice(BREADTH_GATES),
        max_slots=rng.choice(MAX_SLOTS_OPTS),
        max_hold_days=rng.choice(MAX_HOLD_OPTS),
        stop_atr=rng.choice(STOP_ATR_OPTS),
        trail_mode=rng.choice(TRAIL_OPTS),
        tp_r=rng.choice(TP_R_OPTS),
    )


def mutate_genome(g: Genome, rng: random.Random) -> Genome:
    factors = list(g.factors)
    weights = list(g.weights)
    # 1-3 mutations per child
    n_mut = rng.randint(1, 3)
    trend_filter = g.trend_filter
    min_turnover = g.min_turnover
    max_bias_ma20 = g.max_bias_ma20
    candle_filter = g.candle_filter
    chip_filter = g.chip_filter
    breadth_gate = g.breadth_gate
    max_slots = g.max_slots
    max_hold_days = g.max_hold_days
    stop_atr = g.stop_atr
    trail_mode = g.trail_mode
    tp_r = g.tp_r

    for _ in range(n_mut):
        kind = rng.choice([
            "swap_factor", "add_drop_factor", "tweak_weight",
            "trend", "liq", "bias", "candle", "chip", "breadth",
            "slots", "hold", "stop", "trail", "tp",
        ])
        if kind == "swap_factor":
            pool = [f for f in FACTOR_BLOCKS if f not in factors]
            if pool:
                factors[rng.randrange(len(factors))] = rng.choice(pool)
        elif kind == "add_drop_factor":
            if len(factors) < 4 and (len(factors) == 2 or rng.random() < 0.5):
                pool = [f for f in FACTOR_BLOCKS if f not in factors]
                if pool:
                    factors.append(rng.choice(pool))
                    weights.append(rng.uniform(0.15, 0.5))
            elif len(factors) > 2:
                idx = rng.randrange(len(factors))
                factors.pop(idx)
                weights.pop(idx)
        elif kind == "tweak_weight":
            idx = rng.randrange(len(weights))
            weights[idx] = max(0.05, weights[idx] * rng.uniform(0.6, 1.4))
        elif kind == "trend":
            trend_filter = rng.choice(TREND_FILTERS)
        elif kind == "liq":
            min_turnover = rng.choice(LIQUIDITY_FILTERS)
        elif kind == "bias":
            max_bias_ma20 = rng.choice(MAX_BIAS_FILTERS)
        elif kind == "candle":
            candle_filter = rng.choice(CANDLE_FILTERS)
        elif kind == "chip":
            chip_filter = rng.choice(CHIP_FILTERS)
        elif kind == "breadth":
            breadth_gate = rng.choice(BREADTH_GATES)
        elif kind == "slots":
            max_slots = rng.choice(MAX_SLOTS_OPTS)
        elif kind == "hold":
            max_hold_days = rng.choice(MAX_HOLD_OPTS)
        elif kind == "stop":
            stop_atr = rng.choice(STOP_ATR_OPTS)
        elif kind == "trail":
            trail_mode = rng.choice(TRAIL_OPTS)
        elif kind == "tp":
            tp_r = rng.choice(TP_R_OPTS)

    s = sum(weights)
    weights = [round(w / s, 3) for w in weights]
    return Genome(
        factors=factors, weights=weights, trend_filter=trend_filter,
        min_turnover=min_turnover, max_bias_ma20=max_bias_ma20,
        candle_filter=candle_filter, chip_filter=chip_filter,
        breadth_gate=breadth_gate, max_slots=max_slots,
        max_hold_days=max_hold_days, stop_atr=stop_atr,
        trail_mode=trail_mode, tp_r=tp_r,
    )


def crossover(a: Genome, b: Genome, rng: random.Random) -> Genome:
    # Mix factor lists up to 4
    combined = list(dict.fromkeys(a.factors + b.factors))
    rng.shuffle(combined)
    k = min(4, max(2, rng.choice([len(a.factors), len(b.factors)])))
    factors = combined[:k]
    w_map = {**dict(zip(a.factors, a.weights)), **dict(zip(b.factors, b.weights))}
    raw_w = [w_map.get(f, 0.3) * rng.uniform(0.85, 1.15) for f in factors]
    s = sum(raw_w)
    weights = [round(w / s, 3) for w in raw_w]
    return Genome(
        factors=factors,
        weights=weights,
        trend_filter=rng.choice([a.trend_filter, b.trend_filter]),
        min_turnover=rng.choice([a.min_turnover, b.min_turnover]),
        max_bias_ma20=rng.choice([a.max_bias_ma20, b.max_bias_ma20]),
        candle_filter=rng.choice([a.candle_filter, b.candle_filter]),
        chip_filter=rng.choice([a.chip_filter, b.chip_filter]),
        breadth_gate=rng.choice([a.breadth_gate, b.breadth_gate]),
        max_slots=rng.choice([a.max_slots, b.max_slots]),
        max_hold_days=rng.choice([a.max_hold_days, b.max_hold_days]),
        stop_atr=rng.choice([a.stop_atr, b.stop_atr]),
        trail_mode=rng.choice([a.trail_mode, b.trail_mode]),
        tp_r=rng.choice([a.tp_r, b.tp_r]),
    )


# ---------------------------------------------------------------------------
# Precomputed matrix panel (fast NumPy arrays of shape [T, N])
# ---------------------------------------------------------------------------
class MarketPanel:
    def __init__(self, db_path: Path):
        t0 = time.time()
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        stocks_df = pd.read_sql_query(
            "SELECT stock_id, industry, market FROM stocks WHERE market = '上市'",
            con,
        )
        # Keep only 4-digit common stocks (exclude ETFs / warrants / DRs)
        stocks_df = stocks_df[stocks_df["stock_id"].str.match(r"^[1-9]\d{3}$")].copy()
        valid_ids = set(stocks_df["stock_id"])
        ind_map = dict(zip(stocks_df["stock_id"], stocks_df["industry"].fillna("OTHER")))

        q = pd.read_sql_query(
            """
            SELECT date, stock_id, open, high, low, close, volume, value,
                   foreign_buy_shares, trust_buy_shares, dealer_buy_shares,
                   margin_balance, margin_change
            FROM daily_quotes
            ORDER BY date, stock_id
            """,
            con,
        )
        con.close()
        q = q[q["stock_id"].isin(valid_ids)].copy()
        q["date"] = pd.to_datetime(q["date"])
        q = q.drop_duplicates(subset=["date", "stock_id"], keep="last")

        def piv(col: str) -> pd.DataFrame:
            return q.pivot(index="date", columns="stock_id", values=col).sort_index()

        opn = piv("open").astype(np.float32)
        hig = piv("high").astype(np.float32)
        low = piv("low").astype(np.float32)
        cls = piv("close").astype(np.float32)
        vol = piv("volume").fillna(0).astype(np.float32)
        val = piv("value").fillna(0).astype(np.float32)
        fgn = piv("foreign_buy_shares").fillna(0).astype(np.float32)
        trs = piv("trust_buy_shares").fillna(0).astype(np.float32)
        dlr = piv("dealer_buy_shares").fillna(0).astype(np.float32)
        mbal = piv("margin_balance").fillna(0).astype(np.float32)
        mchg = piv("margin_change").fillna(0).astype(np.float32)

        self.dates = cls.index
        self.date_strs = [d.strftime("%Y-%m-%d") for d in self.dates]
        self.symbols = list(cls.columns)
        self.T, self.N = cls.shape

        self.open = opn.to_numpy()
        self.high = hig.to_numpy()
        self.low = low.to_numpy()
        self.close = cls.to_numpy()
        self.volume = vol.to_numpy()
        self.value = val.to_numpy()

        # Moving averages & ATR
        ma5 = cls.rolling(5, min_periods=5).mean()
        ma10 = cls.rolling(10, min_periods=10).mean()
        ma20 = cls.rolling(20, min_periods=20).mean()
        ma60 = cls.rolling(60, min_periods=40).mean()
        self.ma10 = ma10.to_numpy()
        self.ma20 = ma20.to_numpy()
        self.ma60 = ma60.to_numpy()

        prev_cls = cls.shift(1)
        tr = np.maximum(
            (hig - low).to_numpy(),
            np.maximum(
                np.abs((hig - prev_cls).to_numpy()),
                np.abs((low - prev_cls).to_numpy()),
            ),
        )
        tr_df = pd.DataFrame(tr, index=cls.index, columns=cls.columns)
        atr5 = tr_df.rolling(5, min_periods=5).mean()
        atr14 = tr_df.rolling(14, min_periods=14).mean()
        atr20 = tr_df.rolling(20, min_periods=20).mean()
        self.atr14 = atr14.to_numpy()
        self.prev_close = prev_cls.to_numpy()

        # Volume averages & turnover
        vol20 = vol.rolling(20, min_periods=15).mean()
        self.turnover_20d = val.rolling(20, min_periods=15).mean().to_numpy()

        # Candle quality
        upper_shadow = (hig - np.maximum(opn, cls)) / cls.replace(0, np.nan) * 100.0
        self.upper_shadow_pct = upper_shadow.to_numpy()
        self.is_red_or_flat = (cls >= opn).to_numpy()

        # Market breadth: % of valid stocks with close > ma20
        valid_ma20 = np.isfinite(self.close) & np.isfinite(self.ma20)
        above_ma20 = (self.close > self.ma20) & valid_ma20
        denom = np.maximum(valid_ma20.sum(axis=1), 1)
        self.mkt_breadth = (above_ma20.sum(axis=1) / denom).astype(np.float32)

        # Raw factor dataframes
        ret1 = cls.pct_change(1)
        ret5 = cls.pct_change(5)
        ret10 = cls.pct_change(10)
        ret20 = cls.pct_change(20)
        ret60 = cls.pct_change(60)
        vol20_std = ret1.rolling(20, min_periods=15).std().replace(0, np.nan)
        bias_ma20 = (cls - ma20) / ma20 * 100.0
        bias_ma60 = (cls - ma60) / ma60 * 100.0
        self.bias_ma20 = bias_ma20.to_numpy()

        ma20_slope = (ma20 / ma20.shift(5) - 1.0) * 100.0
        hi60 = hig.rolling(60, min_periods=30).max()
        dist_hi60 = cls / hi60.replace(0, np.nan) - 1.0
        vcp = atr5 / atr20.replace(0, np.nan)
        atr_pct = atr14 / cls.replace(0, np.nan)
        vol_ratio = vol / vol20.replace(0, np.nan)

        up_vol = vol.where(cls > prev_cls, 0.0).rolling(10, min_periods=5).sum()
        dn_vol = vol.where(cls < prev_cls, 0.0).rolling(10, min_periods=5).sum()
        ud_vol = up_vol / (dn_vol + 1e-6)

        inst = fgn + trs + dlr
        vol20_safe = vol20.replace(0, np.nan)
        fgn_5r = fgn.rolling(5, min_periods=3).sum() / (vol20_safe * 5.0)
        trs_5r = trs.rolling(5, min_periods=3).sum() / (vol20_safe * 5.0)
        inst_5r = inst.rolling(5, min_periods=3).sum() / (vol20_safe * 5.0)
        inst_10r = inst.rolling(10, min_periods=5).sum() / (vol20_safe * 10.0)
        self.inst_5r_raw = inst_5r.to_numpy()
        self.trs_5r_raw = trs_5r.to_numpy()

        m5_chg = mchg.rolling(5, min_periods=3).sum() / (mbal.rolling(20, min_periods=5).mean().replace(0, np.nan) + 1.0)
        self.m5_chg_raw = m5_chg.to_numpy()

        # Industry 10d return
        inds = pd.Series([ind_map.get(s, "OTHER") for s in self.symbols], index=cls.columns)
        ind_ret_df = ret10.T.groupby(inds).transform("mean").T

        # Pullback & persistence factors
        bar_range = (hig - low).replace(0, np.nan)
        close_pos = (cls - low) / bar_range
        inst_pos_days_5 = (inst > 0).astype(np.float32).rolling(5, min_periods=3).sum()

        raw_factors = {
            "ret_5d": ret5,
            "ret_10d": ret10,
            "ret_20d": ret20,
            "ret_60d": ret60,
            "snr_20d": ret20 / vol20_std,
            "bias_ma20": bias_ma20,
            "bias_ma60": bias_ma60,
            "ma20_slope_5d": ma20_slope,
            "dist_high_60d": dist_hi60,
            "neg_vcp_ratio": -vcp,
            "neg_atr_pct_14": -atr_pct,
            "vol_ratio_20": vol_ratio,
            "up_down_vol_10": ud_vol,
            "foreign_5d_ratio": fgn_5r,
            "trust_5d_ratio": trs_5r,
            "inst_5d_ratio": inst_5r,
            "inst_10d_ratio": inst_10r,
            "neg_margin_5d_chg": -m5_chg,
            "inst_minus_margin": inst_5r - m5_chg,
            "ind_ret_10d": ind_ret_df,
            "neg_bias_ma20": -bias_ma20,
            "ret_20d_minus_5d": ret20 - ret5,
            "close_pos_in_bar": close_pos,
            "inst_pos_days_5": inst_pos_days_5,
        }

        # Precompute cross-sectional z-scores clipped to [-3, 3]
        self.z_factors: Dict[str, np.ndarray] = {}
        for name, df in raw_factors.items():
            arr = df.to_numpy(dtype=np.float32, copy=True)
            # replace inf with nan
            arr[~np.isfinite(arr)] = np.nan
            mean = np.nanmean(arr, axis=1, keepdims=True)
            std = np.nanstd(arr, axis=1, keepdims=True)
            std = np.where((std < 1e-8) | ~np.isfinite(std), 1.0, std)
            z = np.clip((arr - mean) / std, -3.0, 3.0)
            z[~np.isfinite(z)] = np.nan
            self.z_factors[name] = z.astype(np.float32)

        # Tradable mask for T+1 open buy (not limit-up, finite open, volume > 0)
        limit_up = self.open >= self.prev_close * 1.095
        self.can_buy_next = (
            np.isfinite(self.open)
            & (self.open > 0)
            & np.isfinite(self.close)
            & (self.volume > 0)
            & (~limit_up)
        )
        print(f"Loaded MarketPanel: T={self.T} days ({self.date_strs[0]}..{self.date_strs[-1]}), N={self.N} 上市 stocks in {time.time()-t0:.2f}s")

    def date_slice(self, start: str, end: str) -> Tuple[int, int]:
        s = next(i for i, d in enumerate(self.date_strs) if d >= start)
        e = max(i for i, d in enumerate(self.date_strs) if d <= end)
        return s, e


def backtest_genome(
    panel: MarketPanel,
    g: Genome,
    start_date: str,
    end_date: str,
    return_curve: bool = False,
) -> Dict:
    s_idx, e_idx = panel.date_slice(start_date, end_date)
    if e_idx <= s_idx + 10:
        return {"return_pct": -99.0, "mdd_pct": 100.0, "trades": 0, "sharpe": -10.0, "calmar": -10.0, "pf": 0.0, "win_rate": 0.0}

    # Build eligibility filter mask [T, N] for slice [s_idx, e_idx]
    sl = slice(s_idx, e_idx + 1)
    c = panel.close[sl]
    o = panel.open[sl]
    h = panel.high[sl]
    l = panel.low[sl]
    ma10 = panel.ma10[sl]
    ma20 = panel.ma20[sl]
    ma60 = panel.ma60[sl]
    atr = panel.atr14[sl]
    turn = panel.turnover_20d[sl]
    bias20 = panel.bias_ma20[sl]
    ushad = panel.upper_shadow_pct[sl]
    red = panel.is_red_or_flat[sl]
    inst5 = panel.inst_5r_raw[sl]
    trs5 = panel.trs_5r_raw[sl]
    m5 = panel.m5_chg_raw[sl]
    breadth = panel.mkt_breadth[sl]

    elig = np.isfinite(c) & (c >= 15.0) & np.isfinite(atr) & (atr > 0) & (turn >= g.min_turnover)

    if g.trend_filter == "above_ma20":
        elig &= (c > ma20)
    elif g.trend_filter == "ma20_gt_ma60":
        elig &= (ma20 > ma60)
    elif g.trend_filter == "above_ma20_and_ma60":
        elig &= (c > ma20) & (ma20 > ma60)

    if g.max_bias_ma20 is not None:
        elig &= np.isfinite(bias20) & (bias20 <= g.max_bias_ma20)

    if g.candle_filter == "red_or_flat":
        elig &= red
    elif g.candle_filter == "tight_shadow_3":
        elig &= np.isfinite(ushad) & (ushad <= 3.0)
    elif g.candle_filter == "red_and_tight_shadow":
        elig &= red & np.isfinite(ushad) & (ushad <= 3.0)

    if g.chip_filter == "inst_5d_pos":
        elig &= np.isfinite(inst5) & (inst5 > 0)
    elif g.chip_filter == "trust_5d_pos":
        elig &= np.isfinite(trs5) & (trs5 > 0)
    elif g.chip_filter == "margin_not_up":
        elig &= np.isfinite(m5) & (m5 <= 0)
    elif g.chip_filter == "inst_pos_and_margin_dn":
        elig &= np.isfinite(inst5) & (inst5 > 0) & np.isfinite(m5) & (m5 <= 0)

    # Composite factor score
    score = np.zeros_like(c, dtype=np.float32)
    valid_score = np.ones_like(elig, dtype=bool)
    for f, w in zip(g.factors, g.weights):
        zf = panel.z_factors[f][sl]
        valid_score &= np.isfinite(zf)
        score += np.where(np.isfinite(zf), w * zf, 0.0)
    elig &= valid_score

    # Strict T+1 portfolio simulation (equal-weight slots)
    T_len = c.shape[0]
    cash = 1_000_000.0
    # positions: list of dicts {idx, entry_day, entry_price, shares, stop, peak, init_risk}
    positions = []
    equity_curve = np.empty(T_len, dtype=np.float64)
    trade_returns = []

    for t in range(T_len):
        # 1) Check exits on active positions (only if entered strictly before today -> non-day-trade)
        new_pos = []
        for pos in positions:
            j = pos["idx"]
            if t <= pos["entry_day"]:
                new_pos.append(pos)
                continue
            ot = o[t, j]
            ht = h[t, j]
            lt = l[t, j]
            ct = c[t, j]
            if not np.isfinite(ct) or ct <= 0:
                new_pos.append(pos)
                continue

            held = t - pos["entry_day"]
            exit_price = None

            # Update peak
            if np.isfinite(ht) and ht > pos["peak"]:
                pos["peak"] = ht

            # Stop loss / trailing stop (intraday hit or open gap down)
            if np.isfinite(ot) and ot <= pos["stop"]:
                exit_price = ot
            elif np.isfinite(lt) and lt <= pos["stop"]:
                exit_price = pos["stop"]
            elif g.tp_r is not None:
                tp_price = pos["entry_price"] + g.tp_r * pos["init_risk"]
                if np.isfinite(ot) and ot >= tp_price:
                    exit_price = ot
                elif np.isfinite(ht) and ht >= tp_price:
                    exit_price = tp_price

            # MA trailing checked on close (exit next open or close; use close here only if held >= 1)
            if exit_price is None:
                if g.trail_mode == "below_ma10" and np.isfinite(ma10[t, j]) and ct < ma10[t, j]:
                    exit_price = ct
                elif g.trail_mode == "below_ma20" and np.isfinite(ma20[t, j]) and ct < ma20[t, j]:
                    exit_price = ct
                elif held >= g.max_hold_days:
                    exit_price = ct

            if exit_price is not None:
                proceeds = pos["shares"] * float(exit_price) * (1.0 - SELL_COST)
                cost = pos["shares"] * pos["entry_price"] * (1.0 + BUY_COST)
                trade_returns.append((proceeds - cost) / cost)
                cash += proceeds
            else:
                # Update ATR trailing stop for next day
                if g.trail_mode == "atr_2.0" and np.isfinite(atr[t, j]):
                    pos["stop"] = max(pos["stop"], float(pos["peak"] - 2.0 * atr[t, j]))
                elif g.trail_mode == "atr_3.0" and np.isfinite(atr[t, j]):
                    pos["stop"] = max(pos["stop"], float(pos["peak"] - 3.0 * atr[t, j]))
                new_pos.append(pos)
        positions = new_pos

        # 2) Mark-to-market equity
        pos_val = 0.0
        for pos in positions:
            ct = c[t, pos["idx"]]
            px = float(ct) if np.isfinite(ct) and ct > 0 else pos["entry_price"]
            pos_val += pos["shares"] * px
        eq = cash + pos_val
        equity_curve[t] = eq

        # 3) Generate signals on day T close -> enter on T+1 open (if t < T_len - 1)
        if t < T_len - 1 and len(positions) < g.max_slots and breadth[t] >= g.breadth_gate:
            open_slots = g.max_slots - len(positions)
            held_set = {p["idx"] for p in positions}
            cand_idx = np.where(elig[t])[0]
            if cand_idx.size > 0:
                cand_scores = score[t, cand_idx]
                order = np.argsort(-cand_scores)
                slot_budget = eq / g.max_slots
                for oi in order:
                    if open_slots <= 0 or cash < slot_budget * 0.5:
                        break
                    j = int(cand_idx[oi])
                    if j in held_set:
                        continue
                    # Strict T+1 open fill check (skip limit-up/untradable)
                    if not panel.can_buy_next[s_idx + t + 1, j]:
                        continue
                    entry_px = float(o[t + 1, j])
                    if entry_px <= 0 or not np.isfinite(entry_px):
                        continue
                    alloc = min(slot_budget, cash)
                    shares = alloc / (entry_px * (1.0 + BUY_COST))
                    init_risk = float(g.stop_atr * atr[t, j])
                    if init_risk <= 0 or not np.isfinite(init_risk):
                        continue
                    cash -= shares * entry_px * (1.0 + BUY_COST)
                    positions.append({
                        "idx": j,
                        "entry_day": t + 1,
                        "entry_price": entry_px,
                        "shares": shares,
                        "stop": entry_px - init_risk,
                        "peak": entry_px,
                        "init_risk": init_risk,
                    })
                    held_set.add(j)
                    open_slots -= 1

    # Metrics
    total_ret = (equity_curve[-1] / equity_curve[0] - 1.0) * 100.0
    peaks = np.maximum.accumulate(equity_curve)
    dd = (peaks - equity_curve) / np.maximum(peaks, 1.0)
    mdd = float(np.max(dd) * 100.0)
    d_ret = np.diff(equity_curve) / np.maximum(equity_curve[:-1], 1.0)
    std = float(np.std(d_ret))
    sharpe = float((np.mean(d_ret) / std) * math.sqrt(252)) if std > 1e-8 else 0.0
    ann_ret = ((equity_curve[-1] / equity_curve[0]) ** (252.0 / max(T_len, 1)) - 1.0) * 100.0
    calmar = ann_ret / mdd if mdd > 0.5 else 0.0

    n_trades = len(trade_returns)
    if n_trades > 0:
        arr = np.array(trade_returns, dtype=np.float64)
        win_rate = float(np.mean(arr > 0) * 100.0)
        gains = float(np.sum(arr[arr > 0]))
        losses = float(abs(np.sum(arr[arr < 0])))
        pf = gains / losses if losses > 1e-8 else (3.0 if gains > 0 else 0.0)
    else:
        win_rate, pf = 0.0, 0.0

    res = {
        "return_pct": round(total_ret, 2),
        "ann_ret_pct": round(ann_ret, 2),
        "mdd_pct": round(mdd, 2),
        "sharpe": round(sharpe, 3),
        "calmar": round(calmar, 3),
        "trades": n_trades,
        "win_rate": round(win_rate, 2),
        "pf": round(pf, 3),
    }
    if return_curve:
        dates = panel.date_strs[s_idx : e_idx + 1]
        norm = (equity_curve / equity_curve[0] - 1.0) * 100.0
        dd_pct = dd * 100.0
        res["dates"] = dates
        res["eq_pct"] = [round(float(x), 2) for x in norm]
        res["dd_pct"] = [round(float(x), 2) for x in dd_pct]
    return res


def compute_benchmark_curve(panel: MarketPanel, start_date: str, end_date: str) -> Dict:
    s_idx, e_idx = panel.date_slice(start_date, end_date)
    c = panel.close[s_idx : e_idx + 1]
    rets = np.zeros(c.shape[0], dtype=np.float64)
    for t in range(1, c.shape[0]):
        prev = c[t - 1]
        curr = c[t]
        valid = np.isfinite(prev) & (prev > 0) & np.isfinite(curr) & (curr > 0)
        if valid.any():
            r = np.clip(curr[valid] / prev[valid] - 1.0, -0.105, 0.105)
            rets[t] = float(np.mean(r))
    eq = np.cumprod(1.0 + rets)
    return {
        "dates": panel.date_strs[s_idx : e_idx + 1],
        "eq_pct": [round(float((x - 1.0) * 100.0), 2) for x in eq],
    }


def fitness_score(tr: Dict, va: Dict, g: Genome) -> float:
    # Hard anti-overfitting & consistency gates: BOTH Train and Val must be profitable
    if tr["trades"] < 30 or va["trades"] < 15:
        return -50.0
    if tr["mdd_pct"] > 30.0 or va["mdd_pct"] > 30.0:
        return -35.0
    if tr["return_pct"] <= 0.0 or va["return_pct"] <= 0.0:
        return -25.0 + 0.1 * (tr["return_pct"] + va["return_pct"])
    if tr["sharpe"] < 0.25 or va["sharpe"] < 0.25:
        return -15.0 + tr["sharpe"] + va["sharpe"]
    # Balanced Sharpe + Calmar across both IS & Val
    tr_s = tr["sharpe"] + 0.5 * min(tr["calmar"], 4.0)
    va_s = va["sharpe"] + 0.5 * min(va["calmar"], 4.0)
    base = 0.50 * tr_s + 0.50 * va_s
    # Penalize large divergence between Train and Val (either direction)
    gap_penalty = max(0.0, abs(tr["sharpe"] - va["sharpe"]) - 0.5) * 0.45
    # Mild complexity penalty
    comp_penalty = 0.04 * len(g.factors)
    return base - gap_penalty - comp_penalty


def _svg_polyline(xs: List[float], ys: List[float], color: str, width: float = 2.0, dash: str = "") -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{da} points="{pts}" stroke-linejoin="round" stroke-linecap="round"/>'


def write_html_report(out_html: Path, meta: Dict, bench: Dict, top: List[Dict]) -> None:
    colors = ["#38bdf8", "#34d399", "#fbbf24", "#f472b6", "#a78bfa"]
    dates = bench["dates"]
    n = len(dates)

    # Compute chart bounds across Top-5 full curves + benchmark
    curves = [bench["eq_pct"]] + [r["full"]["eq_pct"] for r in top[:5]]
    ymin = min(min(c) for c in curves)
    ymax = max(max(c) for c in curves)
    pad = max(5.0, (ymax - ymin) * 0.08)
    ymin -= pad
    ymax += pad

    W, H = 980, 360
    PL, PR, PT, PB = 58, 22, 24, 34
    cw, ch = W - PL - PR, H - PT - PB

    def sx(i: int) -> float:
        return PL + (i / max(n - 1, 1)) * cw

    def sy(v: float) -> float:
        return PT + (1.0 - (v - ymin) / max(ymax - ymin, 1e-6)) * ch

    # Region shading indices for Train / Val / OOS
    i_val = next((i for i, d in enumerate(dates) if d >= VAL_START), n - 1)
    i_oos = next((i for i, d in enumerate(dates) if d >= OOS_START), n - 1)

    grid_svg = []
    for k in range(6):
        yv = ymin + (ymax - ymin) * (k / 5.0)
        yy = sy(yv)
        grid_svg.append(f'<line x1="{PL}" y1="{yy:.1f}" x2="{W-PR}" y2="{yy:.1f}" stroke="#243041" stroke-width="1"/>')
        grid_svg.append(f'<text x="{PL-8}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:+.0f}%</text>')
    # Zero line
    if ymin < 0 < ymax:
        y0 = sy(0.0)
        grid_svg.append(f'<line x1="{PL}" y1="{y0:.1f}" x2="{W-PR}" y2="{y0:.1f}" stroke="#64748b" stroke-width="1" stroke-dasharray="4 4"/>')

    # Date ticks
    for idx in [0, i_val // 2, i_val, (i_val + i_oos) // 2, i_oos, (i_oos + n - 1) // 2, n - 1]:
        xx = sx(idx)
        grid_svg.append(f'<text x="{xx:.1f}" y="{H-10}" text-anchor="middle" fill="#94a3b8" font-size="10">{dates[idx][:7]}</text>')

    region_svg = (
        f'<rect x="{sx(0):.1f}" y="{PT}" width="{sx(i_val)-sx(0):.1f}" height="{ch}" fill="#1e293b" opacity="0.35"/>'
        f'<rect x="{sx(i_val):.1f}" y="{PT}" width="{sx(i_oos)-sx(i_val):.1f}" height="{ch}" fill="#0f766e" opacity="0.10"/>'
        f'<rect x="{sx(i_oos):.1f}" y="{PT}" width="{sx(n-1)-sx(i_oos):.1f}" height="{ch}" fill="#92400e" opacity="0.15"/>'
        f'<line x1="{sx(i_val):.1f}" y1="{PT}" x2="{sx(i_val):.1f}" y2="{PT+ch}" stroke="#334155" stroke-dasharray="4 4"/>'
        f'<line x1="{sx(i_oos):.1f}" y1="{PT}" x2="{sx(i_oos):.1f}" y2="{PT+ch}" stroke="#f59e0b" stroke-dasharray="4 4"/>'
        f'<text x="{(sx(0)+sx(i_val))/2:.1f}" y="{PT+14}" text-anchor="middle" fill="#94a3b8" font-size="11">TRAIN (IS)</text>'
        f'<text x="{(sx(i_val)+sx(i_oos))/2:.1f}" y="{PT+14}" text-anchor="middle" fill="#5eead4" font-size="11">VALIDATION</text>'
        f'<text x="{(sx(i_oos)+sx(n-1))/2:.1f}" y="{PT+14}" text-anchor="middle" fill="#fbbf24" font-size="11">HOLDOUT (OOS 鎖死驗收)</text>'
    )

    xs = [sx(i) for i in range(n)]
    lines_svg = [_svg_polyline(xs, [sy(v) for v in bench["eq_pct"]], "#94a3b8", 1.8, "5 4")]
    legend_items = ['<span class="leg"><i style="background:#94a3b8"></i>上市等權基準 (EW)</span>']
    for k, r in enumerate(top[:5]):
        col = colors[k]
        lines_svg.append(_svg_polyline(xs, [sy(v) for v in r["full"]["eq_pct"]], col, 2.6 if k == 0 else 1.8))
        legend_items.append(
            f'<span class="leg"><i style="background:{col}"></i>#{k+1} 策略 (全期 {r["full"]["return_pct"]:+.1f}% / OOS {r["oos"]["return_pct"]:+.1f}%)</span>'
        )

    # Drawdown chart for #1
    dd1 = top[0]["full"]["dd_pct"]
    dmax = max(max(dd1), 5.0) * 1.1
    DH = 160
    dch = DH - 20 - 24
    def dsy(v: float) -> float:
        return 20 + (v / dmax) * dch
    dd_pts = f"{PL:.1f},{20:.1f} " + " ".join(f"{sx(i):.1f},{dsy(v):.1f}" for i, v in enumerate(dd1)) + f" {W-PR:.1f},{20:.1f}"
    dd_svg = (
        f'<line x1="{PL}" y1="20" x2="{W-PR}" y2="20" stroke="#475569" stroke-width="1"/>'
        f'<line x1="{PL}" y1="{dsy(dmax*0.5):.1f}" x2="{W-PR}" y2="{dsy(dmax*0.5):.1f}" stroke="#243041" stroke-width="1"/>'
        f'<line x1="{PL}" y1="{dsy(dmax):.1f}" x2="{W-PR}" y2="{dsy(dmax):.1f}" stroke="#243041" stroke-width="1"/>'
        f'<text x="{PL-8}" y="24" text-anchor="end" fill="#94a3b8" font-size="11">0%</text>'
        f'<text x="{PL-8}" y="{dsy(dmax*0.5)+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">-{dmax*0.5:.0f}%</text>'
        f'<text x="{PL-8}" y="{dsy(dmax)+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">-{dmax:.0f}%</text>'
        f'<polygon points="{dd_pts}" fill="#ef4444" opacity="0.28"/>'
        f'{_svg_polyline(xs, [dsy(v) for v in dd1], "#f87171", 1.8)}'
        f'<line x1="{sx(i_val):.1f}" y1="20" x2="{sx(i_val):.1f}" y2="{20+dch}" stroke="#334155" stroke-dasharray="4 4"/>'
        f'<line x1="{sx(i_oos):.1f}" y1="20" x2="{sx(i_oos):.1f}" y2="{20+dch}" stroke="#f59e0b" stroke-dasharray="4 4"/>'
    )

    rows_html = []
    for i, r in enumerate(top, 1):
        g = r["genome"]
        f_str = " + ".join(f"{w:.2f}×{f}" for f, w in zip(g["factors"], g["weights"]))
        filt = f'trend={g["trend_filter"]}, 額≥{int(g["min_turnover"]/1e6)}M, bias≤{g["max_bias_ma20"]}, K棒={g["candle_filter"]}, 籌碼={g["chip_filter"]}, 廣度≥{g["breadth_gate"]}'
        ex = f'{g["max_slots"]}檔 / {g["max_hold_days"]}日 / 停損{g["stop_atr"]}ATR / 移動={g["trail_mode"]} / 停利={g["tp_r"]}R'
        oos_cls = "pos" if r["oos"]["return_pct"] > 0 else "neg"
        rows_html.append(f"""
        <tr>
          <td><b>#{i}</b></td>
          <td class="num">{r['fitness']:.2f}</td>
          <td class="num pos">{r['train']['return_pct']:+.1f}%<br><small>Sh {r['train']['sharpe']:.2f} / MDD {r['train']['mdd_pct']:.1f}% ({r['train']['trades']}t)</small></td>
          <td class="num pos">{r['val']['return_pct']:+.1f}%<br><small>Sh {r['val']['sharpe']:.2f} / MDD {r['val']['mdd_pct']:.1f}% ({r['val']['trades']}t)</small></td>
          <td class="num {oos_cls}"><b>{r['oos']['return_pct']:+.1f}%</b><br><small>Sh {r['oos']['sharpe']:.2f} / MDD {r['oos']['mdd_pct']:.1f}% ({r['oos']['trades']}t)</small></td>
          <td class="num">{r['full']['return_pct']:+.1f}%<br><small>MDD {r['full']['mdd_pct']:.1f}% / PF {r['full']['pf']:.2f}</small></td>
          <td class="desc"><div><b>因子：</b>{f_str}</div><div><b>濾網：</b>{filt}</div><div><b>出場：</b>{ex}</div></td>
        </tr>""")

    b1 = top[0]
    html = f"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8"/>
<title>TWSE 0-Token 因子積木自動演化報告</title>
<style>
  body {{ background:#0b1120; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; margin:0; padding:28px; }}
  .wrap {{ max-width:1180px; margin:0 auto; }}
  h1 {{ font-size:22px; margin:0 0 6px; }}
  .sub {{ color:#94a3b8; font-size:13px; margin-bottom:20px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:20px; }}
  .card {{ background:#111827; border:1px solid #1f2937; border-radius:10px; padding:14px 16px; }}
  .card .lbl {{ color:#94a3b8; font-size:12px; }}
  .card .val {{ font-size:24px; font-weight:700; margin-top:4px; }}
  .panel {{ background:#111827; border:1px solid #1f2937; border-radius:10px; padding:16px; margin-bottom:18px; }}
  .panel h2 {{ font-size:15px; margin:0 0 10px; color:#f1f5f9; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:14px; font-size:12px; color:#cbd5e1; margin-bottom:8px; }}
  .leg i {{ display:inline-block; width:12px; height:3px; vertical-align:middle; margin-right:6px; border-radius:2px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ border-bottom:1px solid #1f2937; padding:10px 8px; text-align:left; vertical-align:top; }}
  th {{ color:#94a3b8; font-weight:600; font-size:12px; }}
  .num {{ text-align:right; white-space:nowrap; }}
  .pos {{ color:#34d399; }}
  .neg {{ color:#f87171; }}
  .desc {{ font-size:12px; color:#cbd5e1; line-height:1.5; }}
  small {{ color:#94a3b8; font-size:11px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>TWSE 上市股 0-Token 因子積木自動演化報告</h1>
  <div class="sub">僅讀本機 research_quotes.db｜純上市普通股 1,080 檔｜嚴格 T+1 非當沖｜含手續費+證交稅+雙邊滑價 (來回 ~0.785%)｜共測試 <b>{meta['evaluated']}</b> 組（耗時 {meta['elapsed_sec']}s，0 API Token）</div>
  <div class="kpis">
    <div class="card"><div class="lbl">#1 全期累積報酬</div><div class="val pos">{b1['full']['return_pct']:+.1f}%</div><small>上市等權基準 {bench['eq_pct'][-1]:+.1f}%</small></div>
    <div class="card"><div class="lbl">#1 Holdout (OOS 鎖死)</div><div class="val {'pos' if b1['oos']['return_pct']>0 else 'neg'}">{b1['oos']['return_pct']:+.1f}%</div><small>Sharpe {b1['oos']['sharpe']:.2f}｜MDD {b1['oos']['mdd_pct']:.1f}%</small></div>
    <div class="card"><div class="lbl">#1 Train / Val 表現</div><div class="val">{b1['train']['return_pct']:+.1f}% / {b1['val']['return_pct']:+.1f}%</div><small>兩段強制正報酬＋低衰退</small></div>
    <div class="card"><div class="lbl">#1 全期最大回撤 (MDD)</div><div class="val">{b1['full']['mdd_pct']:.1f}%</div><small>勝率 {b1['full']['win_rate']:.1f}%｜PF {b1['full']['pf']:.2f}</small></div>
  </div>
  <div class="panel">
    <h2>Top-5 策略累積報酬曲線 vs 上市等權基準</h2>
    <div class="legend">{''.join(legend_items)}</div>
    <svg viewBox="0 0 {W} {H}" width="100%">{region_svg}{''.join(grid_svg)}{''.join(lines_svg)}</svg>
  </div>
  <div class="panel">
    <h2>#1 策略回撤曲線 (Drawdown)</h2>
    <svg viewBox="0 0 {W} {DH}" width="100%">{dd_svg}</svg>
  </div>
  <div class="panel">
    <h2>Top-10 候選策略排行榜（Holdout 僅最後驗收一次）</h2>
    <table>
      <thead><tr><th>名次</th><th class="num">Fit</th><th class="num">Train (IS)</th><th class="num">Validation</th><th class="num">Holdout (OOS)</th><th class="num">Full 全期</th><th>積木配方（因子 / 濾網 / 出場）</th></tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </div>
</div>
</body>
</html>"""
    out_html.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pop", type=int, default=60, help="Population size per generation")
    parser.add_argument("--gens", type=int, default=6, help="Number of generations")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    panel = MarketPanel(DB_PATH)

    print(f"\nSplit: Train={TRAIN_START}..{TRAIN_END} | Val={VAL_START}..{VAL_END} | Holdout(OOS)={OOS_START}..{OOS_END}")
    print(f"Evolution: pop={args.pop}, gens={args.gens}, seed={args.seed} (0 API tokens)\n")

    seen = set()
    population: List[Genome] = []
    while len(population) < args.pop:
        g = random_genome(rng)
        if g.key() not in seen:
            seen.add(g.key())
            population.append(g)

    all_evaluated = []
    t_start = time.time()

    for gen in range(args.gens):
        scored = []
        for g in population:
            tr = backtest_genome(panel, g, TRAIN_START, TRAIN_END)
            va = backtest_genome(panel, g, VAL_START, VAL_END)
            fit = fitness_score(tr, va, g)
            rec = {"gen": gen, "fitness": round(fit, 4), "genome": asdict(g), "train": tr, "val": va}
            scored.append((fit, g, rec))
            all_evaluated.append(rec)

        scored.sort(key=lambda x: x[0], reverse=True)
        best_f, _, best_r = scored[0]
        print(
            f"Gen {gen:2d} | Best fit={best_f:6.3f} | "
            f"Train ret={best_r['train']['return_pct']:+6.1f}% MDD={best_r['train']['mdd_pct']:4.1f}% Sh={best_r['train']['sharpe']:5.2f} ({best_r['train']['trades']}t) | "
            f"Val ret={best_r['val']['return_pct']:+6.1f}% MDD={best_r['val']['mdd_pct']:4.1f}% Sh={best_r['val']['sharpe']:5.2f} ({best_r['val']['trades']}t)"
        )

        if gen == args.gens - 1:
            break

        # Next generation: keep top 10 elites, breed rest via mutation/crossover + 10% fresh random
        elites = [g for _, g, _ in scored[:10]]
        next_pop = list(elites)
        fresh_target = max(4, args.pop // 10)
        while len(next_pop) < args.pop - fresh_target:
            if rng.random() < 0.35:
                p1, p2 = rng.sample(elites, 2)
                child = mutate_genome(crossover(p1, p2, rng), rng)
            else:
                parent = rng.choice(elites)
                child = mutate_genome(parent, rng)
            if child.key() not in seen:
                seen.add(child.key())
                next_pop.append(child)
        while len(next_pop) < args.pop:
            g = random_genome(rng)
            if g.key() not in seen:
                seen.add(g.key())
                next_pop.append(g)
        population = next_pop

    # Deduplicate and evaluate Top-10 ONLY ONCE on locked Holdout (OOS)
    all_evaluated.sort(key=lambda r: r["fitness"], reverse=True)
    top_unique = []
    used = set()
    for r in all_evaluated:
        g = Genome(**r["genome"])
        if g.key() not in used:
            used.add(g.key())
            top_unique.append(r)
        if len(top_unique) >= 10:
            break

    print(f"\n=== Top 10 Candidates Audited on LOCKED Holdout ({OOS_START}..{OOS_END}) ===")
    for i, r in enumerate(top_unique, 1):
        g = Genome(**r["genome"])
        oos = backtest_genome(panel, g, OOS_START, OOS_END)
        full = backtest_genome(panel, g, TRAIN_START, OOS_END, return_curve=True)
        r["oos"] = oos
        r["full"] = full
        f_str = " + ".join(f"{w:.2f}*{f}" for f, w in zip(g.factors, g.weights))
        print(
            f"#{i:2d} fit={r['fitness']:5.2f} | "
            f"IS:{r['train']['return_pct']:+6.1f}% (Sh {r['train']['sharpe']:4.2f}, MDD {r['train']['mdd_pct']:4.1f}%) | "
            f"VAL:{r['val']['return_pct']:+6.1f}% (Sh {r['val']['sharpe']:4.2f}, MDD {r['val']['mdd_pct']:4.1f}%) | "
            f"OOS:{oos['return_pct']:+6.1f}% (Sh {oos['sharpe']:4.2f}, MDD {oos['mdd_pct']:4.1f}%, {oos['trades']}t)"
        )
        print(f"    Score: {f_str}")
        print(f"    Filter: trend={g.trend_filter}, turn>={int(g.min_turnover/1e6)}M, bias<={g.max_bias_ma20}, candle={g.candle_filter}, chip={g.chip_filter}, breadth>={g.breadth_gate}")
        print(f"    Exit: slots={g.max_slots}, hold={g.max_hold_days}d, stop={g.stop_atr}ATR, trail={g.trail_mode}, tp={g.tp_r}R")

    bench = compute_benchmark_curve(panel, TRAIN_START, OOS_END)
    out = {
        "elapsed_sec": round(time.time() - t_start, 2),
        "evaluated": len(all_evaluated),
        "splits": {
            "train": [TRAIN_START, TRAIN_END],
            "val": [VAL_START, VAL_END],
            "oos": [OOS_START, OOS_END],
        },
        "benchmark_ew_return_pct": bench["eq_pct"][-1],
        "top_10": [
            {k: v for k, v in r.items() if k != "full"} | {"full": {k: v for k, v in r["full"].items() if k not in ("dates", "eq_pct", "dd_pct")}}
            for r in top_unique
        ],
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_html_report(OUT_HTML, out, bench, top_unique)
    print(f"\nSaved JSON to {OUT_JSON}")
    print(f"Saved HTML report to {OUT_HTML}")
    print(f"Done in {out['elapsed_sec']}s ({len(all_evaluated)} strategies tested, EW benchmark {bench['eq_pct'][-1]:+.1f}%)")


if __name__ == "__main__":
    main()

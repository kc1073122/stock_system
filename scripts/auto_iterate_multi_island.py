#!/usr/bin/env python3
"""
Multi-Island Evolutionary Factor-Stacking Auto-Iterator (Zero Token, Offline).

- Runs 6 style-constrained islands (~9,600 strategies total) on local research_quotes.db.
- Strictly TWSE listed common stocks only (market = '上市', 4-digit code starting 1-9).
- Strictly non-day-trade T+1 open execution with realistic Taiwan costs.
- Locked Holdout OOS audit + Stress Tests (2x slippage, drop top-2 winners).
- Cross-island daily return correlation matrix + Full OOS trade log in offline HTML.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auto_iterate_factors as aif

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "data" / "multi_island_results.json"
OUT_HTML = ROOT / "data" / "multi_island_report.html"

ISLANDS: List[Tuple[str, str, List[str]]] = [
    ("TREND_MOMENTUM", "趨勢動能島", ["ret_10d", "ret_20d", "ret_60d", "snr_20d", "ma20_slope_5d", "dist_high_60d"]),
    ("CHIPS_SMART", "法人籌碼島", ["foreign_5d_ratio", "trust_5d_ratio", "inst_5d_ratio", "inst_10d_ratio", "inst_minus_margin", "inst_pos_days_5", "neg_margin_5d_chg"]),
    ("VCP_LOWVOL", "收斂低波島", ["neg_vcp_ratio", "neg_atr_pct_14", "dist_high_60d", "close_pos_in_bar"]),
    ("PULLBACK_DIP", "強勢回測島", ["neg_bias_ma20", "ret_20d_minus_5d", "neg_vcp_ratio"]),
    ("INDUSTRY_VOL", "族群量能島", ["ind_ret_10d", "vol_ratio_20", "up_down_vol_10"]),
    ("FREE_EXPLORE", "自由演化島", list(aif.FACTOR_BLOCKS)),
]


ROBUST_SLOTS_OPTS = [5, 8, 10]


def island_random_genome(rng: random.Random, core_pool: List[str]) -> aif.Genome:
    k = rng.randint(2, 4)
    first = rng.choice(core_pool)
    rest_pool = [f for f in aif.FACTOR_BLOCKS if f != first]
    factors = [first] + rng.sample(rest_pool, k - 1)
    raw_w = [rng.uniform(0.25, 1.0) for _ in range(k)]
    s = sum(raw_w)
    weights = [round(w / s, 3) for w in raw_w]
    return aif.Genome(
        factors=factors,
        weights=weights,
        trend_filter=rng.choice(aif.TREND_FILTERS),
        min_turnover=rng.choice(aif.LIQUIDITY_FILTERS),
        max_bias_ma20=rng.choice(aif.MAX_BIAS_FILTERS),
        candle_filter=rng.choice(aif.CANDLE_FILTERS),
        chip_filter=rng.choice(aif.CHIP_FILTERS),
        breadth_gate=rng.choice(aif.BREADTH_GATES),
        max_slots=rng.choice(ROBUST_SLOTS_OPTS),
        max_hold_days=rng.choice(aif.MAX_HOLD_OPTS),
        stop_atr=rng.choice(aif.STOP_ATR_OPTS),
        trail_mode=rng.choice(aif.TRAIL_OPTS),
        tp_r=rng.choice(aif.TP_R_OPTS),
    )


def ensure_core(g: aif.Genome, core_pool: List[str], rng: random.Random) -> aif.Genome:
    d = asdict(g)
    if not any(f in core_pool for f in g.factors):
        factors = list(g.factors)
        factors[0] = rng.choice(core_pool)
        d["factors"] = factors
    if d["max_slots"] < 5:
        d["max_slots"] = rng.choice(ROBUST_SLOTS_OPTS)
    return aif.Genome(**d)


def robust_fitness(tr: Dict, va: Dict, g: aif.Genome) -> float:
    # Strict anti-overfitting: forced sample size + diversification + MDD cap + both profitable
    if tr["trades"] < 50 or va["trades"] < 25:
        return -60.0
    if tr["mdd_pct"] > 25.0 or va["mdd_pct"] > 25.0:
        return -40.0
    if tr["return_pct"] <= 0.0 or va["return_pct"] <= 0.0:
        return -30.0 + 0.1 * (tr["return_pct"] + va["return_pct"])
    if tr["sharpe"] < 0.30 or va["sharpe"] < 0.30:
        return -15.0 + tr["sharpe"] + va["sharpe"]
    # Require positive profit factor edge (> 1.15) on BOTH periods
    if tr["pf"] < 1.15 or va["pf"] < 1.15:
        return -10.0 + tr["pf"] + va["pf"]
    # Reward balanced Sharpe + Calmar + PF across IS & Val (penalize fragile gaps)
    tr_s = tr["sharpe"] + 0.4 * min(tr["calmar"], 3.5) + 0.35 * min(tr["pf"] - 1.0, 1.5)
    va_s = va["sharpe"] + 0.4 * min(va["calmar"], 3.5) + 0.35 * min(va["pf"] - 1.0, 1.5)
    base = 0.50 * tr_s + 0.50 * va_s
    # Favor higher trade count slightly (more statistical confidence)
    sample_bonus = min(0.25, (tr["trades"] + va["trades"]) / 800.0)
    gap_penalty = max(0.0, abs(tr["sharpe"] - va["sharpe"]) - 0.5) * 0.55
    comp_penalty = 0.04 * len(g.factors)
    return base + sample_bonus - gap_penalty - comp_penalty


def detailed_backtest(
    panel: aif.MarketPanel,
    g: aif.Genome,
    name_map: Dict[str, str],
    start_date: str,
    end_date: str,
    slippage: float = 0.0010,
) -> Dict:
    buy_cost = 0.001425 + slippage
    sell_cost = 0.001425 + 0.0030 + slippage

    s_idx, e_idx = panel.date_slice(start_date, end_date)
    sl = slice(s_idx, e_idx + 1)
    c, o, h, l = panel.close[sl], panel.open[sl], panel.high[sl], panel.low[sl]
    ma10, ma20, ma60, atr = panel.ma10[sl], panel.ma20[sl], panel.ma60[sl], panel.atr14[sl]
    turn, bias20, ushad, red = panel.turnover_20d[sl], panel.bias_ma20[sl], panel.upper_shadow_pct[sl], panel.is_red_or_flat[sl]
    inst5, trs5, m5, breadth = panel.inst_5r_raw[sl], panel.trs_5r_raw[sl], panel.m5_chg_raw[sl], panel.mkt_breadth[sl]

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

    score = np.zeros_like(c, dtype=np.float32)
    valid_score = np.ones_like(elig, dtype=bool)
    for f, w in zip(g.factors, g.weights):
        zf = panel.z_factors[f][sl]
        valid_score &= np.isfinite(zf)
        score += np.where(np.isfinite(zf), w * zf, 0.0)
    elig &= valid_score

    T_len = c.shape[0]
    dates = panel.date_strs[s_idx : e_idx + 1]
    cash = 1_000_000.0
    positions = []
    eq_curve = np.empty(T_len, dtype=np.float64)
    trades = []

    for t in range(T_len):
        new_pos = []
        for pos in positions:
            j = pos["idx"]
            if t <= pos["entry_day"]:
                new_pos.append(pos)
                continue
            ot, ht, lt, ct = o[t, j], h[t, j], l[t, j], c[t, j]
            if not np.isfinite(ct) or ct <= 0:
                new_pos.append(pos)
                continue
            if np.isfinite(ht) and ht > pos["peak"]:
                pos["peak"] = ht
            held = t - pos["entry_day"]
            exit_px, reason = None, None
            if np.isfinite(ot) and ot <= pos["stop"]:
                exit_px, reason = ot, "停損(開盤)"
            elif np.isfinite(lt) and lt <= pos["stop"]:
                exit_px, reason = pos["stop"], "移動/停損"
            elif g.tp_r is not None:
                tp_px = pos["entry_price"] + g.tp_r * pos["init_risk"]
                if np.isfinite(ot) and ot >= tp_px:
                    exit_px, reason = ot, "停利(開盤)"
                elif np.isfinite(ht) and ht >= tp_px:
                    exit_px, reason = tp_px, f"停利{g.tp_r}R"
            if exit_px is None:
                if g.trail_mode == "below_ma10" and np.isfinite(ma10[t, j]) and ct < ma10[t, j]:
                    exit_px, reason = ct, "破MA10"
                elif g.trail_mode == "below_ma20" and np.isfinite(ma20[t, j]) and ct < ma20[t, j]:
                    exit_px, reason = ct, "破MA20"
                elif held >= g.max_hold_days:
                    exit_px, reason = ct, f"滿{g.max_hold_days}日"

            if exit_px is not None:
                cost = pos["shares"] * pos["entry_price"] * (1.0 + buy_cost)
                proceeds = pos["shares"] * float(exit_px) * (1.0 - sell_cost)
                ret_pct = (proceeds - cost) / cost * 100.0
                cash += proceeds
                sym = panel.symbols[j]
                trades.append({
                    "symbol": sym,
                    "name": name_map.get(sym, ""),
                    "entry_date": dates[pos["entry_day"]],
                    "exit_date": dates[t],
                    "held": held,
                    "entry_px": round(pos["entry_price"], 2),
                    "exit_px": round(float(exit_px), 2),
                    "ret_pct": round(ret_pct, 2),
                    "reason": reason,
                })
            else:
                if g.trail_mode == "atr_2.0" and np.isfinite(atr[t, j]):
                    pos["stop"] = max(pos["stop"], float(pos["peak"] - 2.0 * atr[t, j]))
                elif g.trail_mode == "atr_3.0" and np.isfinite(atr[t, j]):
                    pos["stop"] = max(pos["stop"], float(pos["peak"] - 3.0 * atr[t, j]))
                new_pos.append(pos)
        positions = new_pos

        pos_val = sum(p["shares"] * (float(c[t, p["idx"]]) if np.isfinite(c[t, p["idx"]]) and c[t, p["idx"]] > 0 else p["entry_price"]) for p in positions)
        eq = cash + pos_val
        eq_curve[t] = eq

        if t < T_len - 1 and len(positions) < g.max_slots and breadth[t] >= g.breadth_gate:
            open_slots = g.max_slots - len(positions)
            held_set = {p["idx"] for p in positions}
            cand = np.where(elig[t])[0]
            if cand.size > 0:
                order = np.argsort(-score[t, cand])
                slot_budget = eq / g.max_slots
                for oi in order:
                    if open_slots <= 0 or cash < slot_budget * 0.5:
                        break
                    j = int(cand[oi])
                    if j in held_set or not panel.can_buy_next[s_idx + t + 1, j]:
                        continue
                    ep = float(o[t + 1, j])
                    ir = float(g.stop_atr * atr[t, j])
                    if ep <= 0 or ir <= 0 or not np.isfinite(ir):
                        continue
                    alloc = min(slot_budget, cash)
                    sh = alloc / (ep * (1.0 + buy_cost))
                    cash -= sh * ep * (1.0 + buy_cost)
                    positions.append({"idx": j, "entry_day": t + 1, "entry_price": ep, "shares": sh, "stop": ep - ir, "peak": ep, "init_risk": ir})
                    held_set.add(j)
                    open_slots -= 1

    total_ret = (eq_curve[-1] / eq_curve[0] - 1.0) * 100.0
    peaks = np.maximum.accumulate(eq_curve)
    dd = (peaks - eq_curve) / np.maximum(peaks, 1.0)
    mdd = float(np.max(dd) * 100.0)
    d_ret = np.diff(eq_curve) / np.maximum(eq_curve[:-1], 1.0)
    std = float(np.std(d_ret))
    sharpe = float((np.mean(d_ret) / std) * math.sqrt(252)) if std > 1e-8 else 0.0
    rets = [tr["ret_pct"] for tr in trades]
    win_rate = float(np.mean([r > 0 for r in rets]) * 100.0) if rets else 0.0
    gains = sum(r for r in rets if r > 0)
    losses = abs(sum(r for r in rets if r < 0))
    pf = gains / losses if losses > 1e-8 else (3.0 if gains > 0 else 0.0)
    # Drop top-2 winners metric (avg trade return %)
    rets_sorted = sorted(rets)
    ex_top2_avg = float(np.mean(rets_sorted[:-2])) if len(rets_sorted) > 2 else 0.0
    ex_top2_sum = float(np.sum(rets_sorted[:-2])) if len(rets_sorted) > 2 else 0.0

    return {
        "return_pct": round(total_ret, 2),
        "mdd_pct": round(mdd, 2),
        "sharpe": round(sharpe, 3),
        "trades_count": len(trades),
        "win_rate": round(win_rate, 2),
        "pf": round(pf, 3),
        "ex_top2_avg_pct": round(ex_top2_avg, 2),
        "ex_top2_sum_pct": round(ex_top2_sum, 2),
        "dates": dates,
        "eq_pct": [round(float((x / eq_curve[0] - 1.0) * 100.0), 2) for x in eq_curve],
        "daily_ret": d_ret.tolist(),
        "trades": trades,
    }


def run_island(panel: aif.MarketPanel, island_id: str, label: str, core_pool: List[str], pop: int, gens: int, seed: int) -> Dict:
    rng = random.Random(seed)
    seen = set()
    population = []
    while len(population) < pop:
        g = island_random_genome(rng, core_pool)
        if g.key() not in seen:
            seen.add(g.key())
            population.append(g)

    best_rec = None
    tested = 0
    for gen in range(gens):
        scored = []
        for g in population:
            tr = aif.backtest_genome(panel, g, aif.TRAIN_START, aif.TRAIN_END)
            va = aif.backtest_genome(panel, g, aif.VAL_START, aif.VAL_END)
            fit = robust_fitness(tr, va, g)
            rec = {"island_id": island_id, "label": label, "gen": gen, "fitness": round(fit, 4), "genome": asdict(g), "train": tr, "val": va}
            scored.append((fit, g, rec))
            tested += 1
        scored.sort(key=lambda x: x[0], reverse=True)
        if best_rec is None or scored[0][0] > best_rec["fitness"]:
            best_rec = scored[0][2]
        if gen == gens - 1:
            break
        elites = [g for _, g, _ in scored[:10]]
        next_pop = list(elites)
        fresh = max(4, pop // 10)
        while len(next_pop) < pop - fresh:
            if rng.random() < 0.35:
                p1, p2 = rng.sample(elites, 2)
                child = ensure_core(aif.mutate_genome(aif.crossover(p1, p2, rng), rng), core_pool, rng)
            else:
                child = ensure_core(aif.mutate_genome(rng.choice(elites), rng), core_pool, rng)
            if child.key() not in seen:
                seen.add(child.key())
                next_pop.append(child)
        while len(next_pop) < pop:
            g = island_random_genome(rng, core_pool)
            if g.key() not in seen:
                seen.add(g.key())
                next_pop.append(g)
        population = next_pop

    best_rec["tested"] = tested
    return best_rec


def write_html(out_html: Path, meta: Dict, bench: Dict, champions: List[Dict], corr: List[List[float]]) -> None:
    colors = ["#38bdf8", "#34d399", "#fbbf24", "#f472b6", "#a78bfa", "#fb923c"]
    dates = bench["dates"]
    n = len(dates)
    W, H = 980, 360
    PL, PR, PT, PB = 58, 22, 24, 34
    cw, ch = W - PL - PR, H - PT - PB

    curves = [bench["eq_pct"]] + [ch_r["full"]["eq_pct"] for ch_r in champions]
    ymin = min(min(c) for c in curves)
    ymax = max(max(c) for c in curves)
    pad = max(5.0, (ymax - ymin) * 0.08)
    ymin -= pad
    ymax += pad

    def sx(i: int) -> float:
        return PL + (i / max(n - 1, 1)) * cw

    def sy(v: float) -> float:
        return PT + (1.0 - (v - ymin) / max(ymax - ymin, 1e-6)) * ch

    i_val = next((i for i, d in enumerate(dates) if d >= aif.VAL_START), n - 1)
    i_oos = next((i for i, d in enumerate(dates) if d >= aif.OOS_START), n - 1)
    xs = [sx(i) for i in range(n)]

    grid = []
    for k in range(6):
        yv = ymin + (ymax - ymin) * (k / 5.0)
        yy = sy(yv)
        grid.append(f'<line x1="{PL}" y1="{yy:.1f}" x2="{W-PR}" y2="{yy:.1f}" stroke="#243041"/>')
        grid.append(f'<text x="{PL-8}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:+.0f}%</text>')
    if ymin < 0 < ymax:
        grid.append(f'<line x1="{PL}" y1="{sy(0):.1f}" x2="{W-PR}" y2="{sy(0):.1f}" stroke="#64748b" stroke-dasharray="4 4"/>')
    for idx in [0, i_val // 2, i_val, (i_val + i_oos) // 2, i_oos, (i_oos + n - 1) // 2, n - 1]:
        grid.append(f'<text x="{sx(idx):.1f}" y="{H-10}" text-anchor="middle" fill="#94a3b8" font-size="10">{dates[idx][:7]}</text>')

    region = (
        f'<rect x="{sx(0):.1f}" y="{PT}" width="{sx(i_val)-sx(0):.1f}" height="{ch}" fill="#1e293b" opacity="0.35"/>'
        f'<rect x="{sx(i_val):.1f}" y="{PT}" width="{sx(i_oos)-sx(i_val):.1f}" height="{ch}" fill="#0f766e" opacity="0.10"/>'
        f'<rect x="{sx(i_oos):.1f}" y="{PT}" width="{sx(n-1)-sx(i_oos):.1f}" height="{ch}" fill="#92400e" opacity="0.15"/>'
        f'<line x1="{sx(i_val):.1f}" y1="{PT}" x2="{sx(i_val):.1f}" y2="{PT+ch}" stroke="#334155" stroke-dasharray="4 4"/>'
        f'<line x1="{sx(i_oos):.1f}" y1="{PT}" x2="{sx(i_oos):.1f}" y2="{PT+ch}" stroke="#f59e0b" stroke-dasharray="4 4"/>'
        f'<text x="{(sx(0)+sx(i_val))/2:.1f}" y="{PT+14}" text-anchor="middle" fill="#94a3b8" font-size="11">TRAIN (IS)</text>'
        f'<text x="{(sx(i_val)+sx(i_oos))/2:.1f}" y="{PT+14}" text-anchor="middle" fill="#5eead4" font-size="11">VALIDATION</text>'
        f'<text x="{(sx(i_oos)+sx(n-1))/2:.1f}" y="{PT+14}" text-anchor="middle" fill="#fbbf24" font-size="11">HOLDOUT (OOS 鎖死驗收)</text>'
    )

    lines = [aif._svg_polyline(xs, [sy(v) for v in bench["eq_pct"]], "#94a3b8", 1.8, "5 4")]
    legs = ['<span class="leg"><i style="background:#94a3b8"></i>上市等權基準</span>']
    for k, ch_r in enumerate(champions):
        col = colors[k % len(colors)]
        lines.append(aif._svg_polyline(xs, [sy(v) for v in ch_r["full"]["eq_pct"]], col, 2.3 if k == 0 else 1.8))
        legs.append(f'<span class="leg"><i style="background:{col}"></i>{ch_r["label"]} (全期 {ch_r["full"]["return_pct"]:+.1f}% / OOS {ch_r["oos"]["return_pct"]:+.1f}%)</span>')

    # Correlation table
    corr_head = "<th></th>" + "".join(f'<th class="num">{c["label"]}</th>' for c in champions)
    corr_rows = []
    for i, ci in enumerate(champions):
        cells = []
        for j, _ in enumerate(champions):
            v = corr[i][j]
            bg = f"rgba(56,189,248,{min(abs(v)*0.55,0.55):.2f})" if i != j else "#1e293b"
            cells.append(f'<td class="num" style="background:{bg}">{v:.2f}</td>')
        corr_rows.append(f"<tr><td><b>{ci['label']}</b></td>{''.join(cells)}</tr>")

    # Summary table
    sum_rows = []
    for i, r in enumerate(champions):
        g = r["genome"]
        f_str = " + ".join(f"{w:.2f}×{f}" for f, w in zip(g["factors"], g["weights"]))
        filt = f'trend={g["trend_filter"]}, 額≥{int(g["min_turnover"]/1e6)}M, bias≤{g["max_bias_ma20"]}, K棒={g["candle_filter"]}, 籌碼={g["chip_filter"]}, 廣度≥{g["breadth_gate"]}'
        ex = f'{g["max_slots"]}檔 / {g["max_hold_days"]}日 / 停損{g["stop_atr"]}ATR / 移動={g["trail_mode"]} / 停利={g["tp_r"]}R'
        oos_cls = "pos" if r["oos"]["return_pct"] > 0 else "neg"
        s2_cls = "pos" if r["stress_2x_slip"]["return_pct"] > 0 else "neg"
        ex2_cls = "pos" if r["oos"]["ex_top2_avg_pct"] > 0 else "neg"
        sum_rows.append(f"""
        <tr>
          <td><span class="dot" style="background:{colors[i % len(colors)]}"></span><b>{r['label']}</b><br><small>fit {r['fitness']:.2f}</small></td>
          <td class="num pos">{r['train']['return_pct']:+.1f}%<br><small>Sh {r['train']['sharpe']:.2f} / MDD {r['train']['mdd_pct']:.1f}%</small></td>
          <td class="num pos">{r['val']['return_pct']:+.1f}%<br><small>Sh {r['val']['sharpe']:.2f} / MDD {r['val']['mdd_pct']:.1f}%</small></td>
          <td class="num {oos_cls}"><b>{r['oos']['return_pct']:+.1f}%</b><br><small>Sh {r['oos']['sharpe']:.2f} / MDD {r['oos']['mdd_pct']:.1f}% ({r['oos']['trades_count']}t)</small></td>
          <td class="num {s2_cls}">{r['stress_2x_slip']['return_pct']:+.1f}%<br><small>雙倍滑價全期</small></td>
          <td class="num {ex2_cls}">{r['oos']['ex_top2_avg_pct']:+.2f}%<br><small>剔前2大均報酬</small></td>
          <td class="desc"><div><b>因子：</b>{f_str}</div><div><b>濾網：</b>{filt}</div><div><b>出場：</b>{ex}</div></td>
        </tr>""")

    # Full OOS trade log details blocks
    trade_blocks = []
    for i, r in enumerate(champions):
        trs = r["oos"]["trades"]
        trows = []
        for t in trs:
            rc = "pos" if t["ret_pct"] > 0 else "neg"
            trows.append(f"""<tr><td>{t['symbol']} {t['name']}</td><td>{t['entry_date']}</td><td>{t['exit_date']}</td><td class="num">{t['held']}d</td><td class="num">{t['entry_px']:.2f} → {t['exit_px']:.2f}</td><td class="num {rc}"><b>{t['ret_pct']:+.2f}%</b></td><td>{t['reason']}</td></tr>""")
        open_attr = " open" if i == 0 else ""
        trade_blocks.append(f"""
        <details class="tlog"{open_attr}>
          <summary><span class="dot" style="background:{colors[i % len(colors)]}"></span><b>{r['label']}</b> — OOS 實際交易明細（共 {len(trs)} 筆｜勝率 {r['oos']['win_rate']:.1f}%｜PF {r['oos']['pf']:.2f}｜淨報酬 {r['oos']['return_pct']:+.1f}%）</summary>
          <table><thead><tr><th>股票</th><th>買進日</th><th>賣出日</th><th class="num">天數</th><th class="num">買 → 賣</th><th class="num">淨報酬</th><th>出場原因</th></tr></thead>
          <tbody>{''.join(trows)}</tbody></table>
        </details>""")

    b0 = champions[0]
    html = f"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8"/>
<title>TWSE 多島 GA 大規模演化報告（含壓力測試＋選股明細）</title>
<style>
  body {{ background:#0b1120; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; margin:0; padding:26px; }}
  .wrap {{ max-width:1240px; margin:0 auto; }}
  h1 {{ font-size:22px; margin:0 0 6px; }}
  .sub {{ color:#94a3b8; font-size:13px; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:18px; }}
  .card {{ background:#111827; border:1px solid #1f2937; border-radius:10px; padding:14px 16px; }}
  .lbl {{ color:#94a3b8; font-size:12px; }}
  .val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .panel {{ background:#111827; border:1px solid #1f2937; border-radius:10px; padding:16px; margin-bottom:18px; }}
  .panel h2 {{ font-size:15px; margin:0 0 10px; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:14px; font-size:12px; color:#cbd5e1; margin-bottom:8px; }}
  .leg i, .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; vertical-align:middle; margin-right:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ border-bottom:1px solid #1f2937; padding:8px 7px; text-align:left; vertical-align:top; }}
  th {{ color:#94a3b8; font-size:11.5px; }}
  .num {{ text-align:right; white-space:nowrap; }}
  .pos {{ color:#34d399; }}
  .neg {{ color:#f87171; }}
  .desc {{ font-size:11.5px; color:#cbd5e1; line-height:1.45; }}
  small {{ color:#94a3b8; font-size:11px; }}
  details.tlog {{ border:1px solid #1f2937; border-radius:8px; padding:10px 12px; margin-bottom:10px; background:#0f172a; }}
  details.tlog summary {{ cursor:pointer; font-size:13px; padding:4px 0; }}
  details.tlog table {{ margin-top:10px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>TWSE 上市股 多島 GA 大規模演化報告</h1>
  <div class="sub">僅讀本機 research_quotes.db｜純上市普通股 1,080 檔｜嚴格 T+1 非當沖｜<b>6 島共測試 {meta['total_tested']:,} 組</b>（耗時 {meta['elapsed_sec']}s，0 API Token，0 網路請求）</div>
  <div class="kpis">
    <div class="card"><div class="lbl">最強島冠軍</div><div class="val">{b0['label']}</div><small>fit {b0['fitness']:.2f}</small></div>
    <div class="card"><div class="lbl">全期累積報酬</div><div class="val pos">{b0['full']['return_pct']:+.1f}%</div><small>上市等權基準 {bench['eq_pct'][-1]:+.1f}%</small></div>
    <div class="card"><div class="lbl">Holdout (OOS 鎖死)</div><div class="val {'pos' if b0['oos']['return_pct']>0 else 'neg'}">{b0['oos']['return_pct']:+.1f}%</div><small>MDD {b0['oos']['mdd_pct']:.1f}%｜{b0['oos']['trades_count']} 筆</small></div>
    <div class="card"><div class="lbl">雙倍滑價全期報酬</div><div class="val {'pos' if b0['stress_2x_slip']['return_pct']>0 else 'neg'}">{b0['stress_2x_slip']['return_pct']:+.1f}%</div><small>來回成本 ~0.985%</small></div>
  </div>
  <div class="panel">
    <h2>6 島冠軍累積報酬曲線 vs 上市等權基準</h2>
    <div class="legend">{''.join(legs)}</div>
    <svg viewBox="0 0 {W} {H}" width="100%">{region}{''.join(grid)}{''.join(lines)}</svg>
  </div>
  <div class="panel">
    <h2>各島冠軍表現 ＋ 壓力測試 ＋ 積木配方</h2>
    <table>
      <thead><tr><th>島嶼冠軍</th><th class="num">Train (IS)</th><th class="num">Validation</th><th class="num">Holdout (OOS)</th><th class="num">壓力:2倍滑價</th><th class="num">壓力:剔前2大</th><th>配方（因子 / 濾網 / 出場）</th></tr></thead>
      <tbody>{''.join(sum_rows)}</tbody>
    </table>
  </div>
  <div class="panel">
    <h2>各島日報酬相關係數矩陣（越低越互補）</h2>
    <table><thead><tr>{corr_head}</tr></thead><tbody>{''.join(corr_rows)}</tbody></table>
  </div>
  <div class="panel">
    <h2>OOS 實際選股交易明細（2026-04 ~ 2026-12，點開查看各島）</h2>
    {''.join(trade_blocks)}
  </div>
</div>
</body>
</html>"""
    out_html.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pop", type=int, default=80)
    parser.add_argument("--gens", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    t0 = time.time()
    panel = aif.MarketPanel(aif.DB_PATH)
    con = sqlite3.connect(f"file:{aif.DB_PATH}?mode=ro", uri=True)
    name_map = dict(con.execute("SELECT stock_id, stock_name FROM stocks").fetchall())
    con.close()

    print(f"\nRunning {len(ISLANDS)} style islands × pop={args.pop} × gens={args.gens} ≈ {len(ISLANDS)*args.pop*args.gens:,} strategies (0 tokens)\n")
    champions = []
    total_tested = 0
    for idx, (iid, label, pool) in enumerate(ISLANDS):
        ti = time.time()
        rec = run_island(panel, iid, label, pool, args.pop, args.gens, args.seed + idx * 97)
        total_tested += rec["tested"]
        g = aif.Genome(**rec["genome"])
        rec["oos"] = detailed_backtest(panel, g, name_map, aif.OOS_START, aif.OOS_END, slippage=0.0010)
        rec["full"] = detailed_backtest(panel, g, name_map, aif.TRAIN_START, aif.OOS_END, slippage=0.0010)
        rec["stress_2x_slip"] = detailed_backtest(panel, g, name_map, aif.TRAIN_START, aif.OOS_END, slippage=0.0020)
        champions.append(rec)
        print(
            f"[{label}] fit={rec['fitness']:5.2f} | IS:{rec['train']['return_pct']:+6.1f}% | VAL:{rec['val']['return_pct']:+6.1f}% | "
            f"OOS:{rec['oos']['return_pct']:+6.1f}% (MDD {rec['oos']['mdd_pct']:4.1f}%, {rec['oos']['trades_count']}t) | "
            f"2xSlip:{rec['stress_2x_slip']['return_pct']:+6.1f}% | exTop2:{rec['oos']['ex_top2_avg_pct']:+5.2f}% ({time.time()-ti:.1f}s)"
        )

    champions.sort(key=lambda r: r["fitness"], reverse=True)

    # Correlation matrix on full daily returns
    k = len(champions)
    corr = [[1.0] * k for _ in range(k)]
    for i in range(k):
        ri = np.array(champions[i]["full"]["daily_ret"])
        for j in range(k):
            rj = np.array(champions[j]["full"]["daily_ret"])
            m = min(len(ri), len(rj))
            si, sj = np.std(ri[:m]), np.std(rj[:m])
            corr[i][j] = round(float(np.corrcoef(ri[:m], rj[:m])[0, 1]), 2) if si > 1e-8 and sj > 1e-8 else 0.0

    bench = aif.compute_benchmark_curve(panel, aif.TRAIN_START, aif.OOS_END)
    meta = {
        "elapsed_sec": round(time.time() - t0, 2),
        "total_tested": total_tested,
        "benchmark_ew_return_pct": bench["eq_pct"][-1],
        "islands": [
            {
                "island_id": r["island_id"],
                "label": r["label"],
                "fitness": r["fitness"],
                "genome": r["genome"],
                "train": r["train"],
                "val": r["val"],
                "oos": {kk: vv for kk, vv in r["oos"].items() if kk not in ("dates", "eq_pct", "daily_ret")},
                "full": {kk: vv for kk, vv in r["full"].items() if kk not in ("dates", "eq_pct", "daily_ret", "trades")},
                "stress_2x_slip": {"return_pct": r["stress_2x_slip"]["return_pct"], "mdd_pct": r["stress_2x_slip"]["mdd_pct"], "sharpe": r["stress_2x_slip"]["sharpe"]},
            }
            for r in champions
        ],
        "corr_matrix": corr,
    }
    OUT_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    write_html(OUT_HTML, meta, bench, champions, corr)
    print(f"\nSaved JSON: {OUT_JSON}")
    print(f"Saved HTML: {OUT_HTML}")
    print(f"Done in {meta['elapsed_sec']}s ({total_tested:,} strategies tested, EW benchmark {bench['eq_pct'][-1]:+.1f}%)")


if __name__ == "__main__":
    main()

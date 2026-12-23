#!/usr/bin/env python3
"""
8-Island Orthogonal Strategy Discovery (Zero Token, Offline, Read-Only DB).

Searches 8 distinct trading styles specifically looking for:
1) New standalone strategies that pass ALL 3 periods (IS, Val, Locked Holdout OOS)
2) Low-correlation partners to pair with the FREE_EXPLORE champion (inst_minus_margin + ma20_slope_5d + snr_20d)
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auto_iterate_factors as aif
import auto_iterate_multi_island as mi

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "data" / "eight_islands_results.json"
OUT_HTML = ROOT / "data" / "eight_islands_report.html"

# Each island config constrains factors / style / execution
ISLAND_SPECS: List[Dict] = [
    {
        "id": "SHORT_SWING",
        "label": "短線快打島 (2-5日)",
        "core": ["ret_5d", "close_pos_in_bar", "vol_ratio_20", "inst_5d_ratio"],
        "hold": [2, 3, 5],
        "slots": [5, 8],
        "min_turn": [100e6, 150e6, 200e6],
        "trend": aif.TREND_FILTERS,
        "chip": aif.CHIP_FILTERS,
    },
    {
        "id": "LONG_WAVE",
        "label": "大波段騎乘島 (20-60日)",
        "core": ["ret_60d", "snr_20d", "ma20_slope_5d", "dist_high_60d"],
        "hold": [20, 40, 60],
        "slots": [5, 8, 10],
        "min_turn": [100e6, 150e6, 200e6, 300e6],
        "trend": ["above_ma20", "ma20_gt_ma60", "above_ma20_and_ma60"],
        "chip": aif.CHIP_FILTERS,
    },
    {
        "id": "LARGE_CAP",
        "label": "權值大股島 (≥3億)",
        "core": ["foreign_5d_ratio", "inst_10d_ratio", "snr_20d", "ma20_slope_5d"],
        "hold": [5, 10, 20],
        "slots": [5, 8],
        "min_turn": [300e6, 500e6],
        "trend": aif.TREND_FILTERS,
        "chip": aif.CHIP_FILTERS,
    },
    {
        "id": "TRUST_ONLY",
        "label": "投信認養島",
        "core": ["trust_5d_ratio", "inst_pos_days_5", "neg_margin_5d_chg"],
        "hold": [5, 10, 20],
        "slots": [5, 8, 10],
        "min_turn": [80e6, 150e6, 200e6],
        "trend": aif.TREND_FILTERS,
        "chip": ["trust_5d_pos"],
    },
    {
        "id": "SQUEEZE_BREAK",
        "label": "壓縮突破島 (VCP)",
        "core": ["neg_vcp_ratio", "neg_atr_pct_14", "vol_ratio_20", "dist_high_60d"],
        "hold": [5, 10, 20],
        "slots": [5, 8],
        "min_turn": [100e6, 150e6, 200e6],
        "trend": ["above_ma20", "ma20_gt_ma60", "above_ma20_and_ma60"],
        "chip": aif.CHIP_FILTERS,
    },
    {
        "id": "SECTOR_LEADER",
        "label": "強勢族群領頭島",
        "core": ["ind_ret_10d", "close_pos_in_bar", "ret_10d"],
        "hold": [5, 10, 15, 20],
        "slots": [5, 8],
        "min_turn": [100e6, 150e6, 200e6],
        "trend": ["above_ma20", "ma20_gt_ma60", "above_ma20_and_ma60"],
        "chip": aif.CHIP_FILTERS,
    },
    {
        "id": "REVERSAL_BOUNCE",
        "label": "跌深弱轉強島",
        "core": ["neg_bias_ma20", "close_pos_in_bar", "inst_pos_days_5"],
        "hold": [3, 5, 10],
        "slots": [5, 8, 10],
        "min_turn": [100e6, 150e6, 200e6],
        "trend": ["none", "above_ma20"],
        "chip": ["none", "inst_5d_pos", "margin_not_up"],
    },
    {
        "id": "CHIPS_CLEAN_WIDE",
        "label": "籌碼洗淨波段島",
        "core": ["inst_minus_margin", "neg_margin_5d_chg", "up_down_vol_10"],
        "hold": [10, 15, 20, 30],
        "slots": [5, 8, 10],
        "min_turn": [100e6, 150e6, 200e6],
        "trend": ["above_ma20", "ma20_gt_ma60", "above_ma20_and_ma60"],
        "chip": ["margin_not_up", "inst_pos_and_margin_dn"],
    },
]


def spec_random(rng: random.Random, sp: Dict) -> aif.Genome:
    k = rng.randint(2, 4)
    first = rng.choice(sp["core"])
    rest = [f for f in aif.FACTOR_BLOCKS if f != first]
    factors = [first] + rng.sample(rest, k - 1)
    rw = [rng.uniform(0.25, 1.0) for _ in range(k)]
    s = sum(rw)
    return aif.Genome(
        factors=factors,
        weights=[round(w / s, 3) for w in rw],
        trend_filter=rng.choice(sp["trend"]),
        min_turnover=rng.choice(sp["min_turn"]),
        max_bias_ma20=rng.choice(aif.MAX_BIAS_FILTERS),
        candle_filter=rng.choice(aif.CANDLE_FILTERS),
        chip_filter=rng.choice(sp["chip"]),
        breadth_gate=rng.choice([0.35, 0.40, 0.45, 0.50, 0.55]),
        max_slots=rng.choice(sp["slots"]),
        max_hold_days=rng.choice(sp["hold"]),
        stop_atr=rng.choice(aif.STOP_ATR_OPTS),
        trail_mode=rng.choice(aif.TRAIL_OPTS),
        tp_r=rng.choice(aif.TP_R_OPTS),
    )


def enforce_spec(g: aif.Genome, sp: Dict, rng: random.Random) -> aif.Genome:
    d = asdict(g)
    if not any(f in sp["core"] for f in d["factors"]):
        fs = list(d["factors"])
        fs[0] = rng.choice(sp["core"])
        d["factors"] = fs
    if d["max_hold_days"] not in sp["hold"]:
        d["max_hold_days"] = rng.choice(sp["hold"])
    if d["max_slots"] not in sp["slots"]:
        d["max_slots"] = rng.choice(sp["slots"])
    if d["min_turnover"] not in sp["min_turn"]:
        d["min_turnover"] = rng.choice(sp["min_turn"])
    if d["trend_filter"] not in sp["trend"]:
        d["trend_filter"] = rng.choice(sp["trend"])
    if d["chip_filter"] not in sp["chip"]:
        d["chip_filter"] = rng.choice(sp["chip"])
    return aif.Genome(**d)


def run_spec_island(panel: aif.MarketPanel, sp: Dict, pop: int, gens: int, seed: int) -> Dict:
    rng = random.Random(seed)
    seen = set()
    population = []
    while len(population) < pop:
        g = spec_random(rng, sp)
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
            # slightly lower min trades for LONG_WAVE (20-60d holds)
            min_tr = 30 if sp["id"] == "LONG_WAVE" else 45
            min_va = 15 if sp["id"] == "LONG_WAVE" else 20
            if tr["trades"] < min_tr or va["trades"] < min_va:
                fit = -60.0
            else:
                fit = mi.robust_fitness(
                    {**tr, "trades": max(tr["trades"], 50)} if sp["id"] == "LONG_WAVE" else tr,
                    {**va, "trades": max(va["trades"], 25)} if sp["id"] == "LONG_WAVE" else va,
                    g,
                )
            rec = {"island_id": sp["id"], "label": sp["label"], "gen": gen, "fitness": round(fit, 4), "genome": asdict(g), "train": tr, "val": va}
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
                child = enforce_spec(aif.mutate_genome(aif.crossover(p1, p2, rng), rng), sp, rng)
            else:
                child = enforce_spec(aif.mutate_genome(rng.choice(elites), rng), sp, rng)
            if child.key() not in seen:
                seen.add(child.key())
                next_pop.append(child)
        while len(next_pop) < pop:
            g = spec_random(rng, sp)
            if g.key() not in seen:
                seen.add(g.key())
                next_pop.append(g)
        population = next_pop

    best_rec["tested"] = tested
    return best_rec


def main():
    t0 = time.time()
    panel = aif.MarketPanel(aif.DB_PATH)
    con = sqlite3.connect(f"file:{aif.DB_PATH}?mode=ro", uri=True)
    name_map = dict(con.execute("SELECT stock_id, stock_name FROM stocks").fetchall())
    con.close()

    # Load previous champion (FREE_EXPLORE, with 200M liquidity) as reference anchor
    anchor_g = aif.Genome(
        factors=["inst_minus_margin", "ma20_slope_5d", "snr_20d"],
        weights=[0.34, 0.33, 0.33],
        trend_filter="above_ma20_and_ma60",
        min_turnover=200e6,
        max_bias_ma20=8.0,
        candle_filter="tight_shadow_3",
        chip_filter="margin_not_up",
        breadth_gate=0.45,
        max_slots=5,
        max_hold_days=10,
        stop_atr=3.0,
        trail_mode="none",
        tp_r=None,
    )
    anchor_full = mi.detailed_backtest(panel, anchor_g, name_map, aif.TRAIN_START, aif.OOS_END, 0.0010)
    anchor_oos = mi.detailed_backtest(panel, anchor_g, name_map, aif.OOS_START, aif.OOS_END, 0.0010)
    anchor_dr = np.array(anchor_full["daily_ret"])

    pop, gens = 70, 18
    print(f"\nRunning {len(ISLAND_SPECS)} NEW orthogonal islands × {pop}×{gens} ≈ {len(ISLAND_SPECS)*pop*gens:,} strategies (0 tokens)\n")
    print(f"[參考基準: 上輪冠軍(2億版)] Full:{anchor_full['return_pct']:+6.1f}% | OOS:{anchor_oos['return_pct']:+6.1f}% (MDD {anchor_oos['mdd_pct']:4.1f}%, {anchor_oos['trades_count']}t)\n")

    results = []
    total_tested = 0
    for idx, sp in enumerate(ISLAND_SPECS):
        ti = time.time()
        rec = run_spec_island(panel, sp, pop, gens, seed=500 + idx * 131)
        total_tested += rec["tested"]
        g = aif.Genome(**rec["genome"])
        rec["oos"] = mi.detailed_backtest(panel, g, name_map, aif.OOS_START, aif.OOS_END, 0.0010)
        rec["full"] = mi.detailed_backtest(panel, g, name_map, aif.TRAIN_START, aif.OOS_END, 0.0010)
        rec["stress_2x_slip"] = mi.detailed_backtest(panel, g, name_map, aif.TRAIN_START, aif.OOS_END, 0.0020)
        # Correlation vs anchor champion
        rd = np.array(rec["full"]["daily_ret"])
        m = min(len(rd), len(anchor_dr))
        corr = float(np.corrcoef(rd[:m], anchor_dr[:m])[0, 1]) if np.std(rd[:m]) > 1e-8 else 0.0
        rec["corr_vs_champ"] = round(corr, 2)
        results.append(rec)
        print(
            f"[{sp['label']:<14s}] fit={rec['fitness']:5.2f} | "
            f"IS:{rec['train']['return_pct']:+6.1f}% | VAL:{rec['val']['return_pct']:+6.1f}% | "
            f"OOS:{rec['oos']['return_pct']:+6.1f}% (MDD {rec['oos']['mdd_pct']:4.1f}%, {rec['oos']['trades_count']:2d}t) | "
            f"2xSlip:{rec['stress_2x_slip']['return_pct']:+6.1f}% | exTop2:{rec['oos']['ex_top2_avg_pct']:+5.2f}% | "
            f"corr={corr:.2f} ({time.time()-ti:.1f}s)"
        )

    results.sort(key=lambda r: (r["oos"]["return_pct"] > 0, r["oos"]["ex_top2_avg_pct"], r["fitness"]), reverse=True)
    bench = aif.compute_benchmark_curve(panel, aif.TRAIN_START, aif.OOS_END)

    # Save JSON + reuse HTML writer
    k = len(results)
    corr_mat = [[1.0] * k for _ in range(k)]
    for i in range(k):
        ri = np.array(results[i]["full"]["daily_ret"])
        for j in range(k):
            rj = np.array(results[j]["full"]["daily_ret"])
            m = min(len(ri), len(rj))
            si, sj = np.std(ri[:m]), np.std(rj[:m])
            corr_mat[i][j] = round(float(np.corrcoef(ri[:m], rj[:m])[0, 1]), 2) if si > 1e-8 and sj > 1e-8 else 0.0

    meta = {
        "elapsed_sec": round(time.time() - t0, 2),
        "total_tested": total_tested,
        "benchmark_ew_return_pct": bench["eq_pct"][-1],
        "islands": [
            {
                "island_id": r["island_id"],
                "label": r["label"],
                "fitness": r["fitness"],
                "corr_vs_champ": r["corr_vs_champ"],
                "genome": r["genome"],
                "train": r["train"],
                "val": r["val"],
                "oos": {kk: vv for kk, vv in r["oos"].items() if kk not in ("dates", "eq_pct", "daily_ret")},
                "full": {kk: vv for kk, vv in r["full"].items() if kk not in ("dates", "eq_pct", "daily_ret", "trades")},
                "stress_2x_slip": {"return_pct": r["stress_2x_slip"]["return_pct"], "mdd_pct": r["stress_2x_slip"]["mdd_pct"], "sharpe": r["stress_2x_slip"]["sharpe"]},
            }
            for r in results
        ],
    }
    OUT_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    mi.write_html(OUT_HTML, meta, bench, results, corr_mat)

    print(f"\nSaved HTML: {OUT_HTML}")
    print(f"Done in {meta['elapsed_sec']}s ({total_tested:,} strategies tested)")


if __name__ == "__main__":
    main()

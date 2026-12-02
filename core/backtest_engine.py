"""Dual-mode (Single-Symbol & Cross-Sectional Portfolio) T+1 backtest engine."""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from core.broker import Broker, InsufficientCashError
from core.config import Config, get_config
from core.data_manager import get_quotes, get_universe_quotes
from core.feature_engine import (
    FeatureSnapshot,
    compute_features,
    score_momentum_cohort,
)
import core.strategy_sandbox as strategy_sandbox
from plugins.registry import get_execution, get_screener


@dataclass
class _Candidate:
    strategy: str
    snap: FeatureSnapshot
    score: float
    reason: str


def _to_unix_ts(date_str: str) -> int:
    dt = datetime.strptime(date_str[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def _snap_to_bar(snap: FeatureSnapshot) -> dict[str, Any]:
    return {
        "date": snap.date,
        "time": _to_unix_ts(snap.date),
        "open": float(snap.open),
        "high": float(snap.high),
        "low": float(snap.low),
        "close": float(snap.close),
        "volume": float(snap.volume),
    }


def _has_valid_ohlc(snap: FeatureSnapshot | None) -> bool:
    if snap is None:
        return False
    for px in (snap.open, snap.high, snap.low, snap.close):
        if px is None or isinstance(px, bool):
            return False
        try:
            fpx = float(px)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(fpx) or fpx <= 0.0:
            return False
    return True


def _parse_exec_raw_price(raw_val: Any, fallback: float) -> float:
    if raw_val is None:
        px = float(fallback)
    elif isinstance(raw_val, bool):
        raise ValueError(f"Execution plugin returned invalid raw_price={raw_val!r}")
    else:
        px = float(raw_val)
    if not math.isfinite(px) or px <= 0.0:
        raise ValueError(f"Execution plugin returned invalid raw_price={raw_val!r}")
    return px


def _emit_log(
    logs: list[str],
    msg: str,
    progress_cb: Callable[[str], None] | None,
) -> None:
    logs.append(msg)
    if progress_cb is not None:
        progress_cb(msg)


def _empty_result(
    mode: str,
    initial_capital: float,
    logs: list[str],
) -> dict[str, Any]:
    return {
        "status": "success",
        "mode": mode,
        "simulation_assumption": "daily_bar_conservative_approximation",
        "bars": [],
        "benchmark_bars": [],
        "trades": [],
        "equity_curve": [],
        "metrics": {
            "initial_capital": round(initial_capital, 4),
            "final_equity": round(initial_capital, 4),
            "total_return": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "total_trades": 0,
            "closed_trades": 0,
            "total_commission": 0.0,
            "total_tax": 0.0,
            "total_slippage": 0.0,
        },
        "strategy_breakdown": {},
        "exit_reason_breakdown": {},
        "logs": logs,
    }


def _normalize_trades(raw_trades: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for t in raw_trades:
        item = dict(t)
        status = str(item.get("status", "")).upper()
        if status == "CLOSED":
            item["commission"] = float(item.get("commission") or 0.0)
            item["tax"] = float(item.get("tax") or 0.0)
            item["slippage_cost"] = float(item.get("slippage_cost") or 0.0)
        elif status == "HOLDING":
            item["commission"] = float(item.get("commission") or item.get("buy_commission") or 0.0)
            item["tax"] = float(item.get("tax") or 0.0)
            item["slippage_cost"] = float(
                item.get("slippage_cost") or item.get("buy_slippage_cost") or 0.0
            )
        else:
            item["commission"] = 0.0
            item["tax"] = 0.0
            item["slippage_cost"] = 0.0
        normalized.append(item)
    return normalized


def _parse_screener_ids(screener_id: str) -> list[str]:
    if not isinstance(screener_id, str) or not screener_id.strip():
        raise ValueError("screener_id must be a non-empty string")
    seen: set[str] = set()
    out: list[str] = []
    for part in screener_id.split(","):
        norm = part.strip().upper()
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    if not out:
        raise ValueError("screener_id must contain at least one screener identifier")
    return out


def run_backtest(
    symbol: str,
    screener_id: str,
    execution_id: str = "DEFAULT_ATR",
    start_date: str | None = None,
    end_date: str | None = None,
    initial_capital: float = 1_000_000.0,
    min_broker_fee: float | None = None,
    screener_params: dict[str, Any] | None = None,
    execution_params: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
    progress_cb: Callable[[str], None] | None = None,
    config: Config | None = None,
) -> dict[str, Any]:
    """Run a strict t -> t+1 single-symbol or cross-sectional portfolio backtest."""
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol must be a non-empty string")
    if (
        initial_capital is None
        or isinstance(initial_capital, bool)
        or not isinstance(initial_capital, numbers.Real)
        or not math.isfinite(float(initial_capital))
        or float(initial_capital) <= 0.0
    ):
        raise ValueError(f"initial_capital must be > 0, got {initial_capital!r}")

    if min_broker_fee is not None:
        if (
            isinstance(min_broker_fee, bool)
            or not isinstance(min_broker_fee, numbers.Real)
            or not math.isfinite(float(min_broker_fee))
            or float(min_broker_fee) < 0.0
        ):
            raise ValueError(
                f"min_broker_fee must be finite and >= 0, got {min_broker_fee!r}"
            )

    cap_val = float(initial_capital)
    screener_ids = _parse_screener_ids(screener_id)
    is_exec_only = len(screener_ids) == 1 and screener_ids[0] in ("NONE", "EXECUTION_ONLY")
    if is_exec_only and symbol.strip().upper() in ("ALL", "PORTFOLIO"):
        raise ValueError(
            "Execution-only mode (screener_id='NONE') is only supported for a single stock symbol"
        )
    screeners = [] if is_exec_only else [get_screener(sid) for sid in screener_ids]
    exec_plugin = get_execution(execution_id)

    cfg = config or get_config()
    exec_cfg = (
        cfg
        if getattr(exec_plugin, "is_builtin", False)
        else strategy_sandbox.make_safe_config_proxy(cfg)
    )
    sym_clean = symbol.strip()
    sym_upper = sym_clean.upper()
    is_portfolio = sym_upper in ("ALL", "PORTFOLIO")
    mode = "portfolio" if is_portfolio else "single"
    benchmark_id = cfg.MARKET_REGIME_BENCHMARK

    logs: list[str] = []
    _emit_log(
        logs,
        f"[INIT] mode={mode} symbol={sym_clean} screeners={screener_ids} execution={exec_plugin.name} capital={cap_val:,.0f}",
        progress_cb,
    )

    if is_portfolio:
        quotes_df = get_universe_quotes(end_date=end_date, db_path=db_path, config=cfg)
        sym_df = quotes_df
    else:
        sym_df = get_quotes(sym_clean, end_date=end_date, db_path=db_path, config=cfg)
        if sym_df.empty:
            _emit_log(logs, f"[EMPTY] No quotes found for symbol={sym_clean}", progress_cb)
            return _empty_result(mode, cap_val, logs)
        if sym_clean != benchmark_id:
            bm_df = get_quotes(benchmark_id, end_date=end_date, db_path=db_path, config=cfg)
            quotes_df = pd.concat([sym_df, bm_df], ignore_index=True) if not bm_df.empty else sym_df
        else:
            quotes_df = sym_df

    if quotes_df.empty:
        _emit_log(logs, "[EMPTY] No quotes available in database for requested range", progress_cb)
        return _empty_result(mode, cap_val, logs)

    if is_portfolio:
        bm_dates = quotes_df.loc[
            quotes_df["stock_id"].astype(str) == benchmark_id, "date"
        ].astype(str)
        date_series = bm_dates if not bm_dates.empty else quotes_df["date"].astype(str)
    else:
        date_series = sym_df["date"].astype(str)
    all_target_dates = sorted(date_series.unique())
    sim_dates = [
        d
        for d in all_target_dates
        if (start_date is None or d >= start_date) and (end_date is None or d <= end_date)
    ]
    if not sim_dates:
        _emit_log(logs, "[EMPTY] No trading dates within requested [start_date, end_date]", progress_cb)
        return _empty_result(mode, cap_val, logs)

    features_by_date = compute_features(
        quotes_df,
        benchmark_id=benchmark_id,
        config=cfg,
        zscore_cohort="active",
    )

    benchmark_bars = [
        _snap_to_bar(features_by_date[d][benchmark_id])
        for d in sim_dates
        if benchmark_id in features_by_date.get(d, {})
    ]
    if is_portfolio:
        bars = list(benchmark_bars)
    else:
        bars = [
            _snap_to_bar(features_by_date[d][sym_clean])
            for d in sim_dates
            if sym_clean in features_by_date.get(d, {})
        ]

    broker = Broker(
        config=cfg,
        db_path=None,
        initial_capital=cap_val,
        min_broker_fee=min_broker_fee,
    )

    prev_close_map: dict[str, float] = {}
    last_close_map: dict[str, float] = {}
    first_sim_date = sim_dates[0]
    for pre_d, snap_map in features_by_date.items():
        if pre_d >= first_sim_date:
            break
        for sid, snap in snap_map.items():
            if math.isfinite(snap.close) and snap.close > 0.0:
                prev_close_map[sid] = float(snap.close)
                last_close_map[sid] = float(snap.close)

    total_days = len(sim_dates)
    warned_insufficient_lot = False
    for idx, d_t in enumerate(sim_dates):
        snaps_t = features_by_date.get(d_t, {})
        if idx == 0 or idx == total_days - 1 or (idx % 10 == 0):
            _emit_log(logs, f"[SIM] Day {idx + 1}/{total_days}: {d_t}", progress_cb)

        # Phase 1: Open Matching for APPROVED orders queued from <= t-1
        for order in broker.get_trades(status="APPROVED"):
            vdate = order.get("valid_date")
            if vdate is not None and d_t < str(vdate):
                continue
            sid = str(order["stock_id"])
            snap = snaps_t.get(sid)
            if not _has_valid_ohlc(snap):
                continue

            entry_quote = {
                "open": float(snap.open),
                "high": float(snap.high),
                "low": float(snap.low),
                "close": float(snap.close),
                "volume": float(snap.volume),
                "is_daily_bar": True,
            }
            res = exec_plugin.on_entry_quote(order, entry_quote, exec_cfg, execution_params)
            if not isinstance(res, dict):
                raise TypeError(
                    f"on_entry_quote() must return a dict, got {type(res).__name__}"
                )
            action = str(res.get("action", "SKIP")).upper()
            if action == "SKIP":
                broker.transition_trade(
                    order["id"],
                    "SKIPPED",
                    date=d_t,
                    exit_reason=str(res.get("reason", "SKIPPED")),
                )
            elif action == "WAIT_PULLBACK":
                broker.transition_trade(
                    order["id"],
                    "WAITING_PULLBACK",
                    date=d_t,
                    ref_price=res.get("ref_price"),
                )
            elif action == "FILL":
                raw_px = _parse_exec_raw_price(res.get("raw_price"), snap.open)
                try:
                    broker.transition_trade(
                        order["id"],
                        "HOLDING",
                        date=d_t,
                        price=raw_px,
                        apply_slippage=True,
                        holding_days=1,
                    )
                except InsufficientCashError:
                    broker.transition_trade(
                        order["id"],
                        "SKIPPED",
                        date=d_t,
                        exit_reason="INSUFFICIENT_CASH",
                    )

        # Phase 2: Intraday Pullback Matching for WAITING_PULLBACK orders
        for order in broker.get_trades(status="WAITING_PULLBACK"):
            sid = str(order["stock_id"])
            snap = snaps_t.get(sid)
            if not _has_valid_ohlc(snap):
                continue
            pb_quote = {
                "open": float(snap.open),
                "high": float(snap.high),
                "low": float(snap.low),
                "close": float(snap.close),
                "volume": float(snap.volume),
                "is_daily_bar": True,
            }
            res = exec_plugin.on_entry_quote(order, pb_quote, exec_cfg, execution_params)
            if not isinstance(res, dict):
                raise TypeError(
                    f"on_entry_quote() must return a dict, got {type(res).__name__}"
                )
            action = str(res.get("action", "SKIP")).upper()
            if action == "FILL":
                raw_px = _parse_exec_raw_price(res.get("raw_price"), snap.close)
                try:
                    broker.transition_trade(
                        order["id"],
                        "HOLDING",
                        date=d_t,
                        price=raw_px,
                        apply_slippage=True,
                        holding_days=1,
                    )
                except InsufficientCashError:
                    broker.transition_trade(
                        order["id"],
                        "SKIPPED",
                        date=d_t,
                        exit_reason="INSUFFICIENT_CASH",
                    )
            elif action == "SKIP":
                broker.transition_trade(
                    order["id"],
                    "SKIPPED",
                    date=d_t,
                    exit_reason=str(res.get("reason", "PULLBACK_TIMEOUT")),
                )

        # Phase 3: Holding Risk & Exits (including same-day fills)
        closed_today_sids: set[str] = set()
        for pos in broker.get_trades(status="HOLDING"):
            sid = str(pos["stock_id"])
            holding_days = 1 if pos.get("entry_date") == d_t else int(pos.get("holding_days") or 1) + 1
            snap = snaps_t.get(sid)
            if not _has_valid_ohlc(snap):
                broker.update_holding_metrics(pos["id"], holding_days=holding_days)
                continue

            pos_quote = {
                "open": float(snap.open),
                "high": float(snap.high),
                "low": float(snap.low),
                "close": float(snap.close),
                "prev_close": prev_close_map.get(sid),
                "is_daily_bar": True,
            }
            indicators = {
                "ma5": float(snap.ma5) if math.isfinite(snap.ma5) else None,
                "ma10": float(snap.ma10) if math.isfinite(snap.ma10) else None,
                "ma20": float(snap.ma20) if math.isfinite(snap.ma20) else None,
            }
            pos_for_quote = {**pos, "holding_days": holding_days}
            res = exec_plugin.on_position_quote(
                pos_for_quote, pos_quote, indicators, exec_cfg, execution_params
            )
            if not isinstance(res, dict):
                raise TypeError(
                    f"on_position_quote() must return a dict, got {type(res).__name__}"
                )
            action = str(res.get("action", "HOLD")).upper()
            if action == "EXIT":
                raw_px = _parse_exec_raw_price(res.get("raw_price"), snap.close)
                broker.transition_trade(
                    pos["id"],
                    "CLOSED",
                    date=d_t,
                    price=raw_px,
                    apply_slippage=True,
                    exit_reason=str(res.get("reason", "EXIT")),
                    holding_days=holding_days,
                )
                closed_today_sids.add(sid)
            elif action == "EXTEND_TIME_STOP":
                broker.update_holding_metrics(
                    pos["id"],
                    peak_price=res.get("peak_price"),
                    trough_price=res.get("trough_price"),
                    is_breakeven_active=res.get("is_breakeven_active"),
                    time_stop_days=res.get("new_time_stop_days"),
                    holding_days=holding_days,
                )
            else:
                broker.update_holding_metrics(
                    pos["id"],
                    peak_price=res.get("peak_price"),
                    trough_price=res.get("trough_price"),
                    is_breakeven_active=res.get("is_breakeven_active"),
                    holding_days=holding_days,
                )

        # Update prev_close / last_close after today's bar resolves
        for sid, snap in snaps_t.items():
            if math.isfinite(snap.close) and snap.close > 0.0:
                prev_close_map[sid] = float(snap.close)
                last_close_map[sid] = float(snap.close)

        # Phase 4: EOD Pending Order Expiry (releases committed_cash & slots)
        broker.expire_pending_orders(d_t, end_of_day=True)

        # Phase 5: EOD Mark-to-Market Equity
        eq_snap = broker.record_equity(d_t, last_close_map)

        # Phase 6: Post-Market Screening on d_t -> APPROVED for d_{t+1} (never on last bar)
        if idx + 1 >= total_days:
            continue

        next_date = sim_dates[idx + 1]
        market_bullish = (
            bool(next(iter(snaps_t.values())).market_bullish) if snaps_t else True
        )

        # RANK_HOLD_BUFFER=15: extend time_stop_days for top-15 MOMENTUM holdings above stop
        holdings = broker.get_trades(status="HOLDING")
        momentum_ranked: list[tuple[FeatureSnapshot, float, float, float, float]] | None = None
        if holdings and ("MOMENTUM" in screener_ids or is_portfolio):
            non_holding_bl = {
                str(t["stock_id"])
                for t in broker.get_trades(status=("PENDING", "APPROVED", "WAITING_PULLBACK"))
            }
            momentum_ranked = score_momentum_cohort(
                snaps_t.values(), blacklist=non_holding_bl, config=cfg
            )
            rank_map = {
                snap.stock_id: rank_i
                for rank_i, (snap, _, _, _, _) in enumerate(momentum_ranked, start=1)
            }
            for h in holdings:
                sid = str(h["stock_id"])
                r_idx = rank_map.get(sid)
                h_snap = snaps_t.get(sid)
                if (
                    r_idx is not None
                    and r_idx <= int(cfg.RANK_HOLD_BUFFER)
                    and h_snap is not None
                    and h_snap.close > float(h.get("stop_loss_price") or 0.0)
                ):
                    cur_tstop = int(h.get("time_stop_days") or cfg.DEFAULT_TIME_STOP_DAYS)
                    h_days = int(h.get("holding_days") or 0)
                    new_tstop = max(cur_tstop, h_days + int(cfg.TIME_STOP_EXTEND_DAYS))
                    if new_tstop > cur_tstop:
                        broker.update_holding_metrics(h["id"], time_stop_days=new_tstop)

        avail_slots = broker.available_slots()
        if avail_slots <= 0:
            continue

        blacklist = broker.get_active_blacklist()
        if is_exec_only:
            snap_one = snaps_t.get(sym_clean)
            if (
                not _has_valid_ohlc(snap_one)
                or sym_clean in blacklist
                or sym_clean in closed_today_sids
            ):
                continue
            winners = [
                _Candidate(
                    strategy=f"EXEC_ONLY:{exec_plugin.name}",
                    snap=snap_one,
                    score=1.0,
                    reason="Execution-only entry (no screener)",
                )
            ]
        else:
            target_regime = "BULL" if market_bullish else "BEAR"
            active_screeners = [
                scr
                for scr in screeners
                if cfg.FORCE_ALL_STRATEGIES or scr.regime in (target_regime, "ANY")
            ]
            if not active_screeners:
                continue

            strategy_queues: list[list[_Candidate]] = []

            for scr in active_screeners:
                cap = (int(scr.max_slots) + 2) if scr.max_slots else (avail_slots + 3)
                cands: list[_Candidate] = []

                if scr.name == "MOMENTUM" and is_portfolio and not screener_params:
                    if momentum_ranked is None:
                        non_holding_bl = {
                            str(t["stock_id"])
                            for t in broker.get_trades(
                                status=("PENDING", "APPROVED", "WAITING_PULLBACK")
                            )
                        }
                        momentum_ranked = score_momentum_cohort(
                            snaps_t.values(), blacklist=non_holding_bl, config=cfg
                        )
                    for snap, za, zb, zc, q_score in momentum_ranked:
                        if snap.stock_id in blacklist or snap.stock_id == benchmark_id:
                            continue
                        cands.append(
                            _Candidate(
                                strategy="MOMENTUM",
                                snap=snap,
                                score=q_score,
                                reason=f"Z_A:{za:+.2f} Z_B:{zb:+.2f} Z_C:{zc:+.2f}",
                            )
                        )
                else:
                    if is_portfolio:
                        pool = [
                            s
                            for sid, s in snaps_t.items()
                            if sid != benchmark_id and sid not in blacklist
                        ]
                    else:
                        s_one = snaps_t.get(sym_clean)
                        pool = [s_one] if (s_one is not None and sym_clean not in blacklist) else []

                    for snap in pool:
                        res = scr.evaluate(snap, screener_params)
                        if not hasattr(res, "passed") or not hasattr(res, "score"):
                            raise TypeError(
                                "Screener evaluate() must return ScreenResult(passed, score, reason)"
                            )
                        if res.passed:
                            cands.append(
                                _Candidate(
                                    strategy=scr.name,
                                    snap=snap,
                                    score=float(res.score),
                                    reason=str(res.reason),
                                )
                            )
                    cands.sort(key=lambda c: (-c.score, c.snap.stock_id))

                if cands:
                    strategy_queues.append(cands[:cap])

            if not strategy_queues:
                continue

            # Round-Robin allocation across active strategy queues
            max_pool = avail_slots * 2 + 2
            seen_sids = set(blacklist)
            winners: list[_Candidate] = []
            while len(winners) < max_pool and any(strategy_queues):
                progressed = False
                for q in strategy_queues:
                    while q and q[0].snap.stock_id in seen_sids:
                        q.pop(0)
                    if q:
                        cand = q.pop(0)
                        seen_sids.add(cand.snap.stock_id)
                        winners.append(cand)
                        progressed = True
                        if len(winners) >= max_pool:
                            break
                if not progressed:
                    break

        running_equity = float(eq_snap["total_equity"])
        running_free_cash = broker.free_cash
        approved_count = 0

        for cand in winners:
            if approved_count >= avail_slots:
                break
            plan = exec_plugin.on_sizing(
                cand.snap,
                equity=running_equity,
                free_cash=running_free_cash,
                config=exec_cfg,
                params=execution_params,
            )
            if not isinstance(plan, dict):
                raise TypeError(
                    f"on_sizing() must return a dict, got {type(plan).__name__}"
                )
            lots = int(plan.get("order_lots") or 0)
            if lots < 1:
                lot_cost = float(cand.snap.close) * cfg.SHARES_PER_LOT
                if not warned_insufficient_lot and running_free_cash < lot_cost:
                    warned_insufficient_lot = True
                    _emit_log(
                        logs,
                        f"[WARN] 資金不足以買進 1 張 {cand.snap.stock_id} "
                        f"(需約 {lot_cost:,.0f} 元，可用資金 {running_free_cash:,.0f} 元)",
                        progress_cb,
                    )
                continue

            raw_plan_gap = plan.get("max_open_gap_pct")
            max_gap = float(
                raw_plan_gap if raw_plan_gap is not None else cfg.DEFAULT_MAX_OPEN_GAP_PCT
            )
            try:
                broker.submit_order(
                    stock_id=cand.snap.stock_id,
                    trigger_date=d_t,
                    trigger_close=float(cand.snap.close),
                    order_lots=lots,
                    stop_loss_price=float(plan["stop_loss_price"]),
                    status="APPROVED",
                    valid_date=next_date,
                    ref_price=float(cand.snap.close),
                    strategy_type=cand.strategy,
                    quant_score=cand.score,
                    factor_details=cand.reason,
                    breakeven_threshold=plan.get("breakeven_threshold"),
                    max_open_gap_pct=max_gap,
                    time_stop_days=plan.get("time_stop_days"),
                    ma20_slope=float(cand.snap.ma20_slope)
                    if math.isfinite(cand.snap.ma20_slope)
                    else 0.0,
                    trigger_turnover=float(cand.snap.value)
                    if math.isfinite(cand.snap.value)
                    else 0.0,
                    trigger_volume_lots=int(cand.snap.volume // cfg.SHARES_PER_LOT)
                    if math.isfinite(cand.snap.volume)
                    else 0,
                )
            except (InsufficientCashError, ValueError):
                continue

            cash_buffer_mult = max(
                1.0 + max_gap + float(cfg.BROKER_FEE_RATE),
                (1.0 + float(cfg.SLIPPAGE_RATE)) * (1.0 + float(cfg.BROKER_FEE_RATE)),
            )
            running_free_cash = max(
                0.0,
                running_free_cash
                - float(lots) * float(cfg.SHARES_PER_LOT) * float(cand.snap.close) * cash_buffer_mult,
            )
            approved_count += 1

    # Finalize metrics & breakdowns
    trades = _normalize_trades(broker.get_trades())
    equity_curve = list(broker.equity_curve)
    entered_trades = [t for t in trades if t.get("entry_date") is not None]
    closed_trades = [t for t in trades if str(t.get("status", "")).upper() == "CLOSED"]

    wins = [t for t in closed_trades if float(t.get("net_pnl") or 0.0) > 0.0]
    losses = [t for t in closed_trades if float(t.get("net_pnl") or 0.0) < 0.0]
    total_profit = sum(float(t.get("net_pnl") or 0.0) for t in wins)
    total_loss = abs(sum(float(t.get("net_pnl") or 0.0) for t in losses))

    win_rate = round(len(wins) / len(closed_trades), 4) if closed_trades else 0.0
    if total_loss > 0.0:
        profit_factor = round(total_profit / total_loss, 4)
    elif total_profit > 0.0:
        profit_factor = 99.9
    else:
        profit_factor = 0.0

    final_equity = float(equity_curve[-1]["total_equity"]) if equity_curve else cap_val
    total_return = round((final_equity - cap_val) / cap_val, 6)
    max_dd_pct = abs(min((float(pt["drawdown_pct"]) for pt in equity_curve), default=0.0))
    max_drawdown = round(max_dd_pct / 100.0, 6)

    total_commission = round(sum(float(t["commission"]) for t in trades), 4)
    total_tax = round(sum(float(t["tax"]) for t in trades), 4)
    total_slippage = round(sum(float(t["slippage_cost"]) for t in trades), 4)

    strategy_breakdown: dict[str, dict[str, Any]] = {}
    for t in entered_trades:
        strat = str(t.get("strategy_type") or "UNKNOWN").upper()
        sb = strategy_breakdown.setdefault(
            strat,
            {
                "total_trades": 0,
                "closed_trades": 0,
                "wins": 0,
                "win_rate": 0.0,
                "net_pnl": 0.0,
                "avg_return_pct": 0.0,
                "_ret_sum": 0.0,
            },
        )
        sb["total_trades"] += 1
        if str(t.get("status", "")).upper() == "CLOSED":
            sb["closed_trades"] += 1
            npnl = float(t.get("net_pnl") or 0.0)
            sb["net_pnl"] += npnl
            sb["_ret_sum"] += float(t.get("return_pct") or 0.0)
            if npnl > 0.0:
                sb["wins"] += 1

    for sb in strategy_breakdown.values():
        c_cnt = sb["closed_trades"]
        sb["win_rate"] = round(sb["wins"] / c_cnt, 4) if c_cnt > 0 else 0.0
        sb["net_pnl"] = round(sb["net_pnl"], 2)
        sb["avg_return_pct"] = round(sb["_ret_sum"] / c_cnt, 4) if c_cnt > 0 else 0.0
        sb.pop("_ret_sum", None)

    exit_reason_breakdown: dict[str, int] = {}
    for t in closed_trades:
        reason = str(t.get("exit_reason") or "CLOSED").upper()
        exit_reason_breakdown[reason] = exit_reason_breakdown.get(reason, 0) + 1

    _emit_log(
        logs,
        f"[DONE] trades={len(entered_trades)} closed={len(closed_trades)} final_equity={final_equity:,.2f} return={total_return*100:+.2f}%",
        progress_cb,
    )

    return {
        "status": "success",
        "mode": mode,
        "simulation_assumption": "daily_bar_conservative_approximation",
        "bars": bars,
        "benchmark_bars": benchmark_bars,
        "trades": trades,
        "equity_curve": equity_curve,
        "metrics": {
            "initial_capital": round(cap_val, 4),
            "final_equity": round(final_equity, 4),
            "total_return": total_return,
            "max_drawdown": max_drawdown,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "total_trades": len(entered_trades),
            "closed_trades": len(closed_trades),
            "total_commission": total_commission,
            "total_tax": total_tax,
            "total_slippage": total_slippage,
        },
        "strategy_breakdown": strategy_breakdown,
        "exit_reason_breakdown": exit_reason_breakdown,
        "logs": logs,
    }

"""TSMC_SWING_EXEC execution plugin: high-price single-stock sizing & Chandelier/MA20 trailing."""

from __future__ import annotations

import math
from typing import Any

from core.config import Config, get_config
from plugins.executions.default_atr_exec import DefaultATRExecution
from plugins.registry import register_execution

PARAM_SCHEMA: list[dict[str, Any]] = [
    {
        "id": "max_position_pct",
        "name": "max_position_pct",
        "label": "Max Position Allocation (0~1)",
        "type": "number",
        "default": 0.90,
        "min": 0.10,
        "max": 1.00,
        "step": 0.05,
    },
    {
        "id": "atr_multiplier",
        "name": "atr_multiplier",
        "label": "ATR Stop Multiplier",
        "type": "number",
        "default": 2.5,
        "min": 0.5,
        "max": 6.0,
        "step": 0.25,
    },
    {
        "id": "max_risk_distance_pct",
        "name": "max_risk_distance_pct",
        "label": "Max Stop Distance (%)",
        "type": "number",
        "default": 7.0,
        "min": 1.0,
        "max": 20.0,
        "step": 0.5,
    },
    {
        "id": "max_open_gap_pct",
        "name": "max_open_gap_pct",
        "label": "Max Open Gap Up (ratio)",
        "type": "number",
        "default": 0.03,
        "min": 0.005,
        "max": 0.09,
        "step": 0.005,
    },
    {
        "id": "breakeven_threshold",
        "name": "breakeven_threshold",
        "label": "Breakeven Trigger (ratio)",
        "type": "number",
        "default": 0.05,
        "min": 0.01,
        "max": 0.30,
        "step": 0.005,
    },
    {
        "id": "breakeven_buffer_pct",
        "name": "breakeven_buffer_pct",
        "label": "Breakeven Buffer (ratio)",
        "type": "number",
        "default": 0.006,
        "min": 0.0,
        "max": 0.05,
        "step": 0.001,
    },
    {
        "id": "trailing_profit_pct",
        "name": "trailing_profit_pct",
        "label": "Trailing Stop Trigger (ratio)",
        "type": "number",
        "default": 0.07,
        "min": 0.02,
        "max": 0.50,
        "step": 0.01,
    },
    {
        "id": "trailing_drawdown_pct",
        "name": "trailing_drawdown_pct",
        "label": "Chandelier Peak Drawdown (ratio)",
        "type": "number",
        "default": 0.07,
        "min": 0.02,
        "max": 0.25,
        "step": 0.005,
    },
    {
        "id": "use_ma20_exit",
        "name": "use_ma20_exit",
        "label": "Exit Below MA20 After Profit Trigger",
        "type": "checkbox",
        "default": True,
    },
    {
        "id": "stagnation_days",
        "name": "stagnation_days",
        "label": "Stagnation Exit Days (0 = Off)",
        "type": "number",
        "default": 0,
        "min": 0,
        "max": 60,
        "step": 1,
    },
]


def _cfg_or_default(config: Any) -> Config:
    return config if config is not None else get_config()


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _opt_float(p: dict[str, Any], key: str, default: float) -> float:
    val = p.get(key)
    return float(default if val is None else val)


def _opt_int(p: dict[str, Any], key: str, default: int) -> int:
    val = p.get(key)
    return int(default if val is None else val)


def _opt_bool(p: dict[str, Any], key: str, default: bool) -> bool:
    val = p.get(key)
    return bool(default if val is None else val)


@register_execution(
    name="TSMC_SWING_EXEC",
    display_name="台積電波段風控 (TSMC_SWING_EXEC)",
    description="高價股波段執行策略：最高90%單股倉位、2.5x ATR / 7% 停損、+5%保本(+0.6%)、+7% 啟動吊燈(7%回撤)與月線(MA20)雙重移動停利。",
    param_schema=PARAM_SCHEMA,
)
class TsmcSwingExecution(DefaultATRExecution):
    """Swing-oriented sizing and Chandelier/MA20 trailing stop execution for 2330."""

    default_max_position_pct: float = 0.90
    default_atr_multiplier: float = 2.5
    default_max_risk_distance_pct: float = 7.0
    default_max_open_gap_pct: float = 0.03
    default_breakeven_threshold: float = 0.05
    default_breakeven_buffer_pct: float = 0.006
    default_trailing_profit_pct: float = 0.07
    default_trailing_drawdown_pct: float = 0.07
    trailing_ma_key: str = "ma20"

    def on_sizing(
        self,
        snapshot: Any,
        equity: float,
        free_cash: float,
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = _cfg_or_default(config)
        p = params or {}

        close = _safe_float(getattr(snapshot, "close", None))
        max_open_gap_pct = _opt_float(p, "max_open_gap_pct", self.default_max_open_gap_pct)
        be_threshold = _opt_float(p, "breakeven_threshold", self.default_breakeven_threshold)
        stagnation_days = _opt_int(p, "stagnation_days", 0)
        time_stop_val = stagnation_days if stagnation_days > 0 else 999

        if close is None or close <= 0.0:
            return {
                "order_lots": 0,
                "stop_loss_price": 0.0,
                "breakeven_threshold": be_threshold,
                "max_open_gap_pct": max_open_gap_pct,
                "time_stop_days": time_stop_val,
            }

        max_pos_pct = _opt_float(p, "max_position_pct", self.default_max_position_pct)
        atr_mult = _opt_float(p, "atr_multiplier", self.default_atr_multiplier)
        max_risk_pct = _opt_float(p, "max_risk_distance_pct", self.default_max_risk_distance_pct)

        atr_val = _safe_float(getattr(snapshot, "atr_14", None))
        atr = atr_val if (atr_val is not None and atr_val > 0.0) else (close * 0.025)
        stop_loss_price = round(
            max(close - atr_mult * atr, close * (1.0 - max_risk_pct / 100.0)),
            2,
        )

        shares_per_lot = int(getattr(cfg, "SHARES_PER_LOT", 1000))
        fee_rate = float(getattr(cfg, "BROKER_FEE_RATE", 0.000855))
        min_fee = float(getattr(cfg, "MIN_BROKER_FEE", 20.0))
        slippage_rate = float(getattr(cfg, "SLIPPAGE_RATE", 0.001))

        cash_buffer_mult = 1.0 + max_open_gap_pct + fee_rate
        effective_cash_mult = max(
            cash_buffer_mult,
            (1.0 + slippage_rate) * (1.0 + fee_rate),
        )
        lot_notional = close * shares_per_lot
        slipped_lot_notional = max(
            lot_notional * (1.0 + slippage_rate),
            round(close * (1.0 + slippage_rate), 2) * shares_per_lot,
        )
        min_1_lot_cash = max(
            lot_notional * effective_cash_mult,
            slipped_lot_notional * (1.0 + fee_rate),
            slipped_lot_notional + min_fee,
        )

        max_by_position = (float(equity) * max_pos_pct) / lot_notional if lot_notional > 0 else 0.0
        if float(equity) <= 0.0 or float(free_cash) < min_1_lot_cash or max_by_position < 1.0:
            order_lots = 0
        else:
            max_by_cash = min(
                float(free_cash) / (lot_notional * effective_cash_mult),
                float(free_cash) / (slipped_lot_notional * (1.0 + fee_rate)),
                (float(free_cash) - min_fee) / slipped_lot_notional,
            )
            order_lots = max(1, int(min(max_by_position, max_by_cash)))

        return {
            "order_lots": order_lots,
            "stop_loss_price": stop_loss_price,
            "breakeven_threshold": be_threshold,
            "max_open_gap_pct": max_open_gap_pct,
            "time_stop_days": time_stop_val,
        }

    def on_position_quote(
        self,
        trade: dict[str, Any],
        quote: dict[str, Any],
        indicators: dict[str, Any],
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = _cfg_or_default(config)
        p = params or {}

        is_daily_bar = bool(quote.get("is_daily_bar", False)) or ("price" not in quote)
        entry_p = _safe_float(trade.get("entry_price")) or 0.0
        stop_p = _safe_float(trade.get("stop_loss_price")) or 0.0
        prior_peak = _safe_float(trade.get("peak_price")) or entry_p
        prior_trough = _safe_float(trade.get("trough_price")) or entry_p
        is_be_prior = bool(trade.get("is_breakeven_active", False))

        be_threshold = (
            float(trade["breakeven_threshold"])
            if trade.get("breakeven_threshold") is not None
            else _opt_float(p, "breakeven_threshold", self.default_breakeven_threshold)
        )
        be_buffer_pct = _opt_float(p, "breakeven_buffer_pct", self.default_breakeven_buffer_pct)
        trailing_profit_pct = _opt_float(p, "trailing_profit_pct", self.default_trailing_profit_pct)
        trailing_dd_pct = _opt_float(p, "trailing_drawdown_pct", self.default_trailing_drawdown_pct)
        use_ma20_exit = _opt_bool(p, "use_ma20_exit", True)
        stagnation_days = _opt_int(p, "stagnation_days", 0)
        holding_days = int(trade.get("holding_days") or 1)
        slippage_rate = float(getattr(cfg, "SLIPPAGE_RATE", 0.001))
        limit_down_pct = float(getattr(cfg, "LIMIT_DOWN_THRESHOLD_PCT", -0.095))

        cur_price = _safe_float(quote.get("price"))
        bar_close = _safe_float(quote.get("close"))
        if cur_price is None:
            cur_price = bar_close
        if bar_close is None:
            bar_close = cur_price
        if cur_price is None or bar_close is None:
            return {
                "action": "HOLD",
                "reason": "NO_QUOTE",
                "peak_price": prior_peak,
                "trough_price": prior_trough,
                "is_breakeven_active": is_be_prior,
            }

        bar_open = _safe_float(quote.get("open"))
        if bar_open is None:
            bar_open = cur_price
        bar_high = _safe_float(quote.get("high"))
        if bar_high is None:
            bar_high = cur_price
        bar_low = _safe_float(quote.get("low"))
        if bar_low is None:
            bar_low = cur_price
        prev_close = _safe_float(quote.get("prev_close"))

        if prev_close is not None and prev_close > 0.0:
            trap_ref = bar_high if is_daily_bar else cur_price
            if ((trap_ref - prev_close) / prev_close) <= limit_down_pct:
                return {
                    "action": "HOLD",
                    "reason": "LIMIT_DOWN_TRAP",
                    "peak_price": prior_peak,
                    "trough_price": min(prior_trough, bar_low),
                    "is_breakeven_active": is_be_prior,
                }

        check_low = bar_low if is_daily_bar else cur_price
        check_close = bar_close if is_daily_bar else cur_price
        prior_peak_gain = ((prior_peak - entry_p) / entry_p) if entry_p > 0.0 else 0.0

        # 1. Conservative dynamic floor from prior_peak (no intra-bar look-ahead)
        dyn_floor = stop_p
        floor_reason = "STOP_LOSS"
        if entry_p > 0.0 and is_be_prior:
            be_defense = round(entry_p * (1.0 + be_buffer_pct), 2)
            if be_defense > dyn_floor:
                dyn_floor = be_defense
                floor_reason = "BREAKEVEN"
        if prior_peak > 0.0 and prior_peak_gain >= trailing_profit_pct:
            trail_line = round(prior_peak * (1.0 - trailing_dd_pct), 2)
            if trail_line > dyn_floor:
                dyn_floor = trail_line
                floor_reason = "TRAILING_STOP"

        if dyn_floor > 0.0 and check_low <= dyn_floor:
            raw_exit = (
                bar_open
                if (is_daily_bar and bar_open <= dyn_floor)
                else (dyn_floor if is_daily_bar else cur_price)
            )
            return {
                "action": "EXIT",
                "reason": floor_reason,
                "raw_price": raw_exit,
                "exit_price": round(raw_exit * (1.0 - slippage_rate), 2),
                "peak_price": prior_peak,
                "trough_price": min(prior_trough, bar_low),
                "is_breakeven_active": is_be_prior,
            }

        # 2. Update peak/trough and breakeven activation
        new_peak = max(prior_peak, bar_high if is_daily_bar else cur_price)
        new_trough = min(prior_trough, bar_low if is_daily_bar else cur_price)
        new_peak_gain = ((new_peak - entry_p) / entry_p) if entry_p > 0.0 else 0.0
        be_activated = (not is_be_prior) and (new_peak_gain >= be_threshold - 1e-12)
        is_be_now = is_be_prior or be_activated

        # 3. EOD MA20 trailing exit once in profit >= trailing_profit_pct
        ind = indicators or {}
        ma20 = _safe_float(ind.get(self.trailing_ma_key))
        if (
            use_ma20_exit
            and new_peak_gain >= trailing_profit_pct
            and ma20 is not None
            and check_close < ma20
        ):
            return {
                "action": "EXIT",
                "reason": "TRAILING_MA20",
                "raw_price": check_close,
                "exit_price": round(check_close * (1.0 - slippage_rate), 2),
                "peak_price": new_peak,
                "trough_price": new_trough,
                "is_breakeven_active": is_be_now,
            }

        # 4. Optional stagnation exit
        if (
            stagnation_days > 0
            and holding_days >= stagnation_days
            and entry_p > 0.0
            and check_close <= entry_p * (1.0 + be_buffer_pct)
        ):
            return {
                "action": "EXIT",
                "reason": "STAGNATION_STOP",
                "raw_price": check_close,
                "exit_price": round(check_close * (1.0 - slippage_rate), 2),
                "peak_price": new_peak,
                "trough_price": new_trough,
                "is_breakeven_active": is_be_now,
            }

        return {
            "action": "ACTIVATE_BREAKEVEN" if be_activated else "HOLD",
            "reason": "BREAKEVEN_ACTIVATED" if be_activated else "HOLD",
            "peak_price": new_peak,
            "trough_price": new_trough,
            "is_breakeven_active": is_be_now,
        }

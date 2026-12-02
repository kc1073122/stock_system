"""DEFAULT_ATR built-in execution plugin matching Raspberry Pi 1_screener/3_executor parity."""

from __future__ import annotations

import math
from typing import Any

from core.config import Config, get_config
from plugins.registry import ExecutionPlugin, register_execution

PARAM_SCHEMA: list[dict[str, Any]] = [
    {"id": "atr_multiplier", "name": "atr_multiplier", "label": "ATR Stop Multiplier", "type": "number", "default": 2.0},
    {"id": "max_risk_distance_pct", "name": "max_risk_distance_pct", "label": "Max Stop Distance (%)", "type": "number", "default": 8.5},
    {"id": "breakeven_threshold", "name": "breakeven_threshold", "label": "Breakeven Trigger (%)", "type": "number", "default": 0.05},
    {"id": "breakeven_buffer_pct", "name": "breakeven_buffer_pct", "label": "Breakeven Buffer (%)", "type": "number", "default": 0.003},
    {"id": "trailing_profit_pct", "name": "trailing_profit_pct", "label": "Trailing Stop Trigger (%)", "type": "number", "default": 0.08},
    {"id": "time_stop_days", "name": "time_stop_days", "label": "Time Stop (Days)", "type": "number", "default": 5},
    {"id": "time_stop_extend_days", "name": "time_stop_extend_days", "label": "Time Stop Extend (Days)", "type": "number", "default": 3},
]


def _cfg_or_default(config: Any) -> Config:
    return config if config is not None else get_config()


def _safe_float(val: Any) -> float | None:
    if val is None:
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


@register_execution(
    name="DEFAULT_ATR",
    display_name="預設 ATR 風控 (DEFAULT_ATR)",
    description="對齊 Pi 實盤：2x ATR / 8.5% 停損上限、+2% 跳空轉拉回、+5% 保本(+0.3%)、+8% 10MA 移動停利、5日時間停損(+3日展延)。",
    param_schema=PARAM_SCHEMA,
)
class DefaultATRExecution(ExecutionPlugin):
    """Exact parity implementation of stock_system ATR sizing & 3_executor risk management."""

    default_max_risk_distance_pct: float = 8.5
    default_breakeven_threshold: float = 0.05
    default_breakeven_buffer_pct: float = 0.003
    default_trailing_profit_pct: float = 0.08
    trailing_ma_key: str = "ma10"
    default_time_stop_days: int = 5
    default_time_stop_extend_days: int = 3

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
        if close is None or close <= 0.0:
            return {
                "order_lots": 0,
                "stop_loss_price": 0.0,
                "breakeven_threshold": self.default_breakeven_threshold,
                "max_open_gap_pct": float(cfg.DEFAULT_MAX_OPEN_GAP_PCT),
                "time_stop_days": self.default_time_stop_days,
            }

        atr_mult = _opt_float(p, "atr_multiplier", 2.0)
        max_risk_pct = _opt_float(p, "max_risk_distance_pct", self.default_max_risk_distance_pct)
        be_threshold = _opt_float(p, "breakeven_threshold", self.default_breakeven_threshold)
        max_open_gap_pct = _opt_float(p, "max_open_gap_pct", float(cfg.DEFAULT_MAX_OPEN_GAP_PCT))
        time_stop_days = _opt_int(p, "time_stop_days", self.default_time_stop_days)

        atr_val = _safe_float(getattr(snapshot, "atr_14", None))
        atr = atr_val if (atr_val is not None and atr_val > 0.0) else (close * 0.03)
        stop_loss_price = round(
            max(close - atr_mult * atr, close * (1.0 - max_risk_pct / 100.0)),
            2,
        )

        shares_per_lot = int(getattr(cfg, "SHARES_PER_LOT", 1000))
        fee_rate = float(getattr(cfg, "BROKER_FEE_RATE", 0.000855))
        min_fee = float(getattr(cfg, "MIN_BROKER_FEE", 20.0))
        slippage_rate = float(getattr(cfg, "SLIPPAGE_RATE", 0.001))
        risk_pct = float(getattr(cfg, "RISK_PER_TRADE_PCT", 0.015))
        max_pos_pct = float(getattr(cfg, "MAX_POSITION_VALUE_PCT", 0.20))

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

        if float(equity) <= 0.0 or float(free_cash) < min_1_lot_cash:
            order_lots = 0
        else:
            risk_budget = float(equity) * risk_pct
            risk_per_lot = max((close - stop_loss_price) * shares_per_lot, lot_notional * 0.02)
            max_by_risk = risk_budget / risk_per_lot if risk_per_lot > 0.0 else 1.0
            max_by_position = (float(equity) * max_pos_pct) / lot_notional
            max_by_cash = min(
                float(free_cash) / (lot_notional * effective_cash_mult),
                float(free_cash) / (slipped_lot_notional * (1.0 + fee_rate)),
                (float(free_cash) - min_fee) / slipped_lot_notional,
            )
            order_lots = max(1, int(min(max_by_risk, max_by_position, max_by_cash)))

        return {
            "order_lots": order_lots,
            "stop_loss_price": stop_loss_price,
            "breakeven_threshold": be_threshold,
            "max_open_gap_pct": max_open_gap_pct,
            "time_stop_days": time_stop_days,
        }

    def on_entry_quote(
        self,
        trade: dict[str, Any],
        quote: dict[str, Any],
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = _cfg_or_default(config)
        p = params or {}

        status = str(trade.get("status", "APPROVED")).upper()
        ref_price = _safe_float(trade.get("ref_price")) or _safe_float(trade.get("trigger_close"))
        stop_loss_price = _safe_float(trade.get("stop_loss_price")) or 0.0
        raw_gap = trade.get("max_open_gap_pct")
        if raw_gap is None:
            raw_gap = p.get("max_open_gap_pct")
        if raw_gap is None:
            raw_gap = cfg.DEFAULT_MAX_OPEN_GAP_PCT
        max_open_gap_pct = float(raw_gap)
        limit_up_pct = float(getattr(cfg, "LIMIT_UP_THRESHOLD_PCT", 0.095))
        max_down_gap_pct = float(getattr(cfg, "DEFAULT_MAX_OPEN_DOWN_GAP_PCT", 0.035))
        enable_pullback = bool(getattr(cfg, "ENABLE_PULLBACK_ENTRY", True))
        pb_min_gain = float(getattr(cfg, "PULLBACK_ENTRY_MIN_GAIN_PCT", 0.005))
        pb_max_gain = float(getattr(cfg, "PULLBACK_ENTRY_MAX_GAIN_PCT", 0.015))
        slippage_rate = float(getattr(cfg, "SLIPPAGE_RATE", 0.001))

        if ref_price is None or ref_price <= 0.0:
            return {"action": "SKIP", "reason": "NO_OPEN_QUOTE"}

        if status == "APPROVED":
            open_p = _safe_float(quote.get("open"))
            if open_p is None:
                open_p = _safe_float(quote.get("price"))
            if open_p is None or open_p <= 0.0:
                return {"action": "SKIP", "reason": "NO_OPEN_QUOTE"}

            open_gap_ratio = (open_p - ref_price) / ref_price
            if open_gap_ratio >= limit_up_pct - 1e-12:
                return {"action": "SKIP", "reason": "LIMIT_UP_LOCKED"}
            if open_gap_ratio < -max_down_gap_pct or (stop_loss_price > 0.0 and open_p <= stop_loss_price):
                return {"action": "SKIP", "reason": "GAP_DOWN_CRASH"}
            if open_gap_ratio > max_open_gap_pct:
                if enable_pullback:
                    return {
                        "action": "WAIT_PULLBACK",
                        "ref_price": ref_price,
                        "reason": "EXCEED_MAX_GAP_WAIT_PULLBACK",
                    }
                return {"action": "SKIP", "reason": "EXCEED_MAX_GAP"}

            raw_p = float(open_p)
            fill_p = round(raw_p * (1.0 + slippage_rate), 2)
            return {
                "action": "FILL",
                "raw_price": raw_p,
                "fill_price": fill_p,
                "reason": "OPEN_FILL",
            }

        if status == "WAITING_PULLBACK":
            is_daily_bar = bool(quote.get("is_daily_bar", False)) or (
                "price" not in quote and "low" in quote and "high" in quote
            )
            zone_low = ref_price * (1.0 + pb_min_gain - 1e-12)
            zone_high = ref_price * (1.0 + pb_max_gain + 1e-12)

            if not is_daily_bar and "price" in quote:
                cur_p = _safe_float(quote.get("price"))
                if cur_p is None or cur_p <= 0.0:
                    return {"action": "HOLD_WAIT", "reason": "NO_PRICE"}
                gain_ratio = (cur_p - ref_price) / ref_price
                time_str = str(quote.get("time") or "").strip()

                if gain_ratio >= limit_up_pct - 1e-12:
                    return {"action": "HOLD_WAIT", "reason": "LIMIT_UP_WAIT"}
                if stop_loss_price > 0.0 and cur_p <= stop_loss_price:
                    return {"action": "SKIP", "reason": "PULLBACK_BROKE_STOP"}
                if time_str and time_str >= "13:20:00":
                    return {"action": "SKIP", "reason": "PULLBACK_TIMEOUT"}
                if (pb_min_gain - 1e-12) <= gain_ratio <= (pb_max_gain + 1e-12):
                    fill_p = round(cur_p * (1.0 + slippage_rate), 2)
                    return {
                        "action": "FILL",
                        "raw_price": cur_p,
                        "fill_price": fill_p,
                        "reason": "PULLBACK_FILL",
                    }
                return {"action": "HOLD_WAIT", "reason": "WAITING_PULLBACK"}

            bar_low = _safe_float(quote.get("low")) or _safe_float(quote.get("close")) or 0.0
            bar_high = _safe_float(quote.get("high")) or _safe_float(quote.get("close")) or 0.0
            if bar_low <= zone_high and bar_high >= zone_low and bar_high > 0.0:
                raw_p = round(min(bar_high, ref_price * (1.0 + pb_max_gain)), 2)
                fill_p = round(raw_p * (1.0 + slippage_rate), 2)
                return {
                    "action": "FILL",
                    "raw_price": raw_p,
                    "fill_price": fill_p,
                    "reason": "PULLBACK_FILL",
                }
            if stop_loss_price > 0.0 and bar_low > 0.0 and bar_low <= stop_loss_price:
                return {"action": "SKIP", "reason": "PULLBACK_BROKE_STOP"}
            return {"action": "SKIP", "reason": "PULLBACK_TIMEOUT"}

        return {"action": "SKIP", "reason": f"UNSUPPORTED_STATUS_{status}"}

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
        time_stop_days = (
            int(trade["time_stop_days"])
            if trade.get("time_stop_days") is not None
            else _opt_int(p, "time_stop_days", self.default_time_stop_days)
        )
        time_stop_extend_days = _opt_int(p, "time_stop_extend_days", self.default_time_stop_extend_days)
        holding_days = int(trade.get("holding_days") or 1)
        slippage_rate = float(getattr(cfg, "SLIPPAGE_RATE", 0.001))
        limit_down_pct = float(getattr(cfg, "LIMIT_DOWN_THRESHOLD_PCT", -0.095))
        exempt_on_profit = bool(getattr(cfg, "TIME_STOP_EXEMPT_ON_PROFIT", True))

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

        # Limit-down trap guard: defer stop/exit until liquidity returns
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

        ind = indicators or {}
        trailing_ma = _safe_float(ind.get(self.trailing_ma_key))
        ma5 = _safe_float(ind.get("ma5"))

        # 1. Conservative STOP_LOSS first (evaluated before updating peak_price from bar_high)
        check_low = bar_low if is_daily_bar else cur_price
        if stop_p > 0.0 and check_low <= stop_p:
            raw_exit = (
                bar_open
                if (is_daily_bar and bar_open <= stop_p)
                else (stop_p if is_daily_bar else cur_price)
            )
            return {
                "action": "EXIT",
                "reason": "STOP_LOSS",
                "raw_price": raw_exit,
                "exit_price": round(raw_exit * (1.0 - slippage_rate), 2),
                "peak_price": prior_peak,
                "trough_price": min(prior_trough, bar_low),
                "is_breakeven_active": is_be_prior,
            }

        be_defense_price = entry_p * (1.0 + be_buffer_pct) if entry_p > 0.0 else 0.0
        prior_peak_gain = ((prior_peak - entry_p) / entry_p) if entry_p > 0.0 else 0.0
        check_close = bar_close if is_daily_bar else cur_price

        # 2. Prior-active BREAKEVEN vs graduated TRAILING_STOP
        if is_be_prior and entry_p > 0.0 and check_low <= be_defense_price:
            if (
                prior_peak_gain >= trailing_profit_pct
                and trailing_ma is not None
                and check_close < trailing_ma
            ):
                return {
                    "action": "EXIT",
                    "reason": "TRAILING_STOP",
                    "raw_price": check_close,
                    "exit_price": round(check_close * (1.0 - slippage_rate), 2),
                    "peak_price": prior_peak,
                    "trough_price": min(prior_trough, bar_low),
                    "is_breakeven_active": True,
                }
            raw_be_exit = min(bar_open, be_defense_price) if is_daily_bar else cur_price
            return {
                "action": "EXIT",
                "reason": "BREAKEVEN",
                "raw_price": raw_be_exit,
                "exit_price": round(raw_be_exit * (1.0 - slippage_rate), 2),
                "peak_price": prior_peak,
                "trough_price": min(prior_trough, bar_low),
                "is_breakeven_active": True,
            }

        # Update peak/trough & check breakeven activation
        new_peak = max(prior_peak, bar_high if is_daily_bar else cur_price)
        new_trough = min(prior_trough, bar_low if is_daily_bar else cur_price)
        new_peak_gain = ((new_peak - entry_p) / entry_p) if entry_p > 0.0 else 0.0
        be_activated = (not is_be_prior) and (new_peak_gain >= be_threshold - 1e-12)
        is_be_now = is_be_prior or be_activated

        # Same-bar breakeven spike followed by EOD fade below defense line
        if is_daily_bar and be_activated and entry_p > 0.0 and bar_close <= be_defense_price:
            if (
                new_peak_gain >= trailing_profit_pct
                and trailing_ma is not None
                and bar_close < trailing_ma
            ):
                return {
                    "action": "EXIT",
                    "reason": "TRAILING_STOP",
                    "raw_price": bar_close,
                    "exit_price": round(bar_close * (1.0 - slippage_rate), 2),
                    "peak_price": new_peak,
                    "trough_price": new_trough,
                    "is_breakeven_active": True,
                }
            return {
                "action": "EXIT",
                "reason": "BREAKEVEN",
                "raw_price": bar_close,
                "exit_price": round(bar_close * (1.0 - slippage_rate), 2),
                "peak_price": new_peak,
                "trough_price": new_trough,
                "is_breakeven_active": True,
            }

        # 3. TRAILING_STOP once peak_gain >= trailing_profit_pct and price < trailing_ma
        if (
            new_peak_gain >= trailing_profit_pct
            and trailing_ma is not None
            and check_close < trailing_ma
        ):
            return {
                "action": "EXIT",
                "reason": "TRAILING_STOP",
                "raw_price": check_close,
                "exit_price": round(check_close * (1.0 - slippage_rate), 2),
                "peak_price": new_peak,
                "trough_price": new_trough,
                "is_breakeven_active": is_be_now,
            }

        # 4. TIME_STOP / EXTEND_TIME_STOP
        time_str = str(quote.get("time") or "").strip()
        time_ok = is_daily_bar or (not time_str) or (time_str >= "13:25:00")
        if holding_days >= time_stop_days and time_ok:
            ma5_ok = (ma5 is None) or (check_close >= ma5)
            if exempt_on_profit and entry_p > 0.0 and check_close > entry_p and ma5_ok:
                return {
                    "action": "EXTEND_TIME_STOP",
                    "new_time_stop_days": time_stop_days + time_stop_extend_days,
                    "reason": "TIME_STOP_EXTEND",
                    "peak_price": new_peak,
                    "trough_price": new_trough,
                    "is_breakeven_active": is_be_now,
                }
            return {
                "action": "EXIT",
                "reason": "TIME_STOP",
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

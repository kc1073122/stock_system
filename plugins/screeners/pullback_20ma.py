"""PULLBACK_20MA built-in screener plugin (rising 20MA pullback with Taiwan red-K)."""

from __future__ import annotations

import math
import re
from typing import Any

from core.feature_engine import FeatureSnapshot
from plugins.registry import ScreenResult, register_screener

PARAM_SCHEMA: list[dict[str, Any]] = [
    {"id": "price_min", "name": "price_min", "label": "Min Price", "type": "number", "default": 25.0},
    {"id": "price_max", "name": "price_max", "label": "Max Price", "type": "number", "default": 400.0},
    {"id": "min_turnover", "name": "min_turnover", "label": "Min Turnover (TWD)", "type": "number", "default": 105_000_000.0},
    {"id": "bias_min", "name": "bias_min", "label": "Min MA20 Bias (%)", "type": "number", "default": 0.0},
    {"id": "bias_max", "name": "bias_max", "label": "Max MA20 Bias (%)", "type": "number", "default": 3.5},
    {"id": "vol_ratio_max", "name": "vol_ratio_max", "label": "Max Volume Ratio", "type": "number", "default": 1.35},
    {
        "id": "candle_rule",
        "name": "candle_rule",
        "label": "Candle Rule (TW Red K)",
        "type": "select",
        "default": "tw_red_or_doji",
        "options": ["tw_red_or_doji", "tw_strict_red", "any"],
    },
]


def _opt_float(p: dict[str, Any], key: str, default: float) -> float:
    val = p.get(key)
    return float(default if val is None else val)


@register_screener(
    name="PULLBACK_20MA",
    display_name="強勢股回測月線 (PULLBACK_20MA)",
    regime="BULL",
    max_slots=2,
    description="20MA上升且乖離0%~3.5%、台股收紅止穩(close>=open)、量縮<=1.35x、5日外投買超且融資未增。",
    icon="ArrowDownUp",
    param_schema=PARAM_SCHEMA,
)
def evaluate(f: FeatureSnapshot, params: dict[str, Any] | None = None) -> ScreenResult:
    p = params or {}
    price_min = _opt_float(p, "price_min", 25.0)
    price_max = _opt_float(p, "price_max", 400.0)
    min_turnover = _opt_float(p, "min_turnover", 105_000_000.0)
    bias_min = _opt_float(p, "bias_min", 0.0)
    bias_max = _opt_float(p, "bias_max", 3.5)
    vol_ratio_max = _opt_float(p, "vol_ratio_max", 1.35)
    raw_rule = p.get("candle_rule")
    candle_rule = ("tw_red_or_doji" if raw_rule is None else str(raw_rule)).strip().lower()
    valid_candle_rules = {"tw_red_or_doji", "tw_strict_red", "any"}
    if candle_rule not in valid_candle_rules:
        raise ValueError(
            f"Unsupported candle_rule={candle_rule!r}; expected one of {sorted(valid_candle_rules)}"
        )

    if not re.fullmatch(r"\d{4}", str(f.stock_id)):
        return ScreenResult(passed=False, score=0.0, reason="non_4digit_stock_id")

    if not (math.isfinite(f.close) and math.isfinite(f.open) and price_min <= f.close <= price_max):
        return ScreenResult(passed=False, score=0.0, reason="price_out_of_range")

    if int(f.history_len) < 21:
        return ScreenResult(passed=False, score=0.0, reason="insufficient_history")

    if not (math.isfinite(f.value) and f.value >= min_turnover):
        return ScreenResult(passed=False, score=0.0, reason="insufficient_turnover")

    if not (
        math.isfinite(f.ma20)
        and f.ma20 > 0.0
        and math.isfinite(f.ma20_slope)
        and f.ma20_slope > 0.0
        and math.isfinite(f.bias_ma20)
        and bias_min <= f.bias_ma20 <= bias_max
    ):
        return ScreenResult(passed=False, score=0.0, reason="failed_ma20_pullback_filter")

    if candle_rule == "tw_strict_red":
        if not (f.close > f.open):
            return ScreenResult(passed=False, score=0.0, reason="not_tw_strict_red_candle")
    elif candle_rule == "tw_red_or_doji":
        if not (f.close >= f.open):
            return ScreenResult(passed=False, score=0.0, reason="not_tw_red_candle")

    if not (math.isfinite(f.vol_ratio) and f.vol_ratio <= vol_ratio_max):
        return ScreenResult(passed=False, score=0.0, reason="volume_not_contracted")

    if int(f.inst_net_lots_5d) <= 0:
        return ScreenResult(passed=False, score=0.0, reason="non_positive_5d_inst")

    if not (
        bool(f.margin_data_available)
        and math.isfinite(f.margin_change_5d)
        and f.margin_change_5d <= 0.0
    ):
        return ScreenResult(passed=False, score=0.0, reason="margin_invalid_or_increasing")

    score = round(
        (3.5 - f.bias_ma20) * 0.6 + min(3.0, float(f.inst_net_lots_5d) / 400.0),
        4,
    )
    reason = f"Bias20:{f.bias_ma20:.2f}% VolR:{f.vol_ratio:.2f} Inst5d:{f.inst_net_lots_5d}lots"
    return ScreenResult(passed=True, score=score, reason=reason)

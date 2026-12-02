"""MOMENTUM built-in screener plugin (3-factor cross-sectional Z-Score)."""

from __future__ import annotations

import math
import re
from typing import Any

from core.feature_engine import FeatureSnapshot
from plugins.registry import ScreenResult, register_screener

PARAM_SCHEMA: list[dict[str, Any]] = [
    {"id": "price_min", "name": "price_min", "label": "Min Price", "type": "number", "default": 25.0},
    {"id": "price_max", "name": "price_max", "label": "Max Price", "type": "number", "default": 400.0},
    {"id": "min_turnover", "name": "min_turnover", "label": "Min Turnover (TWD)", "type": "number", "default": 150_000_000.0},
    {"id": "max_bias_ma20", "name": "max_bias_ma20", "label": "Max MA20 Bias (%)", "type": "number", "default": 14.0},
    {"id": "max_upper_shadow_pct", "name": "max_upper_shadow_pct", "label": "Max Upper Shadow (%)", "type": "number", "default": 3.0},
    {"id": "weight_a", "name": "weight_a", "label": "Weight Factor A (Inst)", "type": "number", "default": 0.45},
    {"id": "weight_b", "name": "weight_b", "label": "Weight Factor B (Mom)", "type": "number", "default": 0.35},
    {"id": "weight_c", "name": "weight_c", "label": "Weight Factor C (Margin)", "type": "number", "default": 0.20},
]


def _opt_float(p: dict[str, Any], key: str, default: float) -> float:
    val = p.get(key)
    return float(default if val is None else val)


@register_screener(
    name="MOMENTUM",
    display_name="動能三因子 (MOMENTUM)",
    regime="BULL",
    max_slots=5,
    description="5日法人籌碼(45%) + 20日風險調整動能(35%) + 5日散戶融資減肥(20%)，搭配均線多頭與上影線品質過濾。",
    icon="TrendingUp",
    param_schema=PARAM_SCHEMA,
)
def evaluate(f: FeatureSnapshot, params: dict[str, Any] | None = None) -> ScreenResult:
    p = params or {}
    price_min = _opt_float(p, "price_min", 25.0)
    price_max = _opt_float(p, "price_max", 400.0)
    min_turnover = _opt_float(p, "min_turnover", 150_000_000.0)
    max_bias_ma20 = _opt_float(p, "max_bias_ma20", 14.0)
    max_upper_shadow_pct = _opt_float(p, "max_upper_shadow_pct", 3.0)
    w_a = _opt_float(p, "weight_a", 0.45)
    w_b = _opt_float(p, "weight_b", 0.35)
    w_c = _opt_float(p, "weight_c", 0.20)

    if not re.fullmatch(r"\d{4}", str(f.stock_id)):
        return ScreenResult(passed=False, score=0.0, reason="non_4digit_stock_id")

    if not (math.isfinite(f.close) and math.isfinite(f.open) and price_min <= f.close <= price_max):
        return ScreenResult(passed=False, score=0.0, reason="price_out_of_range")

    if int(f.history_len) < 21:
        return ScreenResult(passed=False, score=0.0, reason="insufficient_history")

    if not (math.isfinite(f.volume) and f.volume > 0.0):
        return ScreenResult(passed=False, score=0.0, reason="zero_volume")

    val_ok = (math.isfinite(f.value) and f.value >= min_turnover) or (
        math.isfinite(f.avg_turnover_20d) and f.avg_turnover_20d >= min_turnover
    )
    if not val_ok:
        return ScreenResult(passed=False, score=0.0, reason="insufficient_turnover")

    if not (
        math.isfinite(f.ma20)
        and math.isfinite(f.ma5)
        and math.isfinite(f.ma20_slope)
        and math.isfinite(f.bias_ma20)
        and math.isfinite(f.upper_shadow_pct)
    ):
        return ScreenResult(passed=False, score=0.0, reason="nan_trend_indicators")

    if not (
        f.close > f.ma20
        and f.close >= f.ma5
        and f.ma20_slope > 0.0
        and f.bias_ma20 <= max_bias_ma20
        and f.close >= f.open
        and f.upper_shadow_pct <= max_upper_shadow_pct
    ):
        return ScreenResult(passed=False, score=0.0, reason="failed_trend_or_candle_filter")

    if not (
        math.isfinite(f.z_A)
        and math.isfinite(f.z_B)
        and math.isfinite(f.z_C)
    ):
        return ScreenResult(passed=False, score=0.0, reason="nan_zscore_factors")

    score = round(w_a * f.z_A + w_b * f.z_B + w_c * f.z_C, 4)
    reason = f"Z_A:{f.z_A:+.2f} Z_B:{f.z_B:+.2f} Z_C:{f.z_C:+.2f}"
    return ScreenResult(passed=True, score=score, reason=reason)

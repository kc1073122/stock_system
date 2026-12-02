"""TSMC_TREND_WAVE screener plugin tailored for large-cap trend leaders like 2330."""

from __future__ import annotations

import math
from typing import Any

from core.feature_engine import FeatureSnapshot
from plugins.registry import ScreenResult, register_screener

PARAM_SCHEMA: list[dict[str, Any]] = [
    {
        "id": "max_bias_ma20",
        "name": "max_bias_ma20",
        "label": "Max MA20 Bias (%)",
        "type": "number",
        "default": 6.5,
        "min": 1.0,
        "max": 20.0,
        "step": 0.5,
    },
    {
        "id": "min_turnover",
        "name": "min_turnover",
        "label": "Min Daily Turnover",
        "type": "number",
        "default": 100000000.0,
        "min": 0.0,
        "step": 10000000.0,
    },
    {
        "id": "require_red_k",
        "name": "require_red_k",
        "label": "Require Bullish Candle (Close >= Open)",
        "type": "checkbox",
        "default": True,
    },
]


def _opt_float(p: dict[str, Any], key: str, default: float) -> float:
    val = p.get(key)
    return float(default if val is None else val)


def _opt_bool(p: dict[str, Any], key: str, default: bool) -> bool:
    val = p.get(key)
    return bool(default if val is None else val)


@register_screener(
    name="TSMC_TREND_WAVE",
    display_name="台積電波段趨勢 (TSMC_TREND_WAVE)",
    regime="ANY",
    max_slots=1,
    description="專為 2330 等大型權值龍頭設計：站穩月線(MA20)且 5MA>=10MA 多頭排列、低乖離不追高，不依賴籌碼欄位。",
    icon="TrendingUp",
    param_schema=PARAM_SCHEMA,
)
def evaluate(f: FeatureSnapshot, params: dict[str, Any] | None = None) -> ScreenResult:
    """Evaluate trend alignment and controlled MA20 extension for large-cap swing entries."""
    p = params or {}
    max_bias = _opt_float(p, "max_bias_ma20", 6.5)
    min_turnover = _opt_float(p, "min_turnover", 100_000_000.0)
    require_red_k = _opt_bool(p, "require_red_k", True)

    if f.history_len < 21:
        return ScreenResult(passed=False, score=0.0, reason="insufficient_history")

    for val in (f.open, f.close, f.volume, f.value, f.ma5, f.ma10, f.ma20, f.bias_ma20):
        if not math.isfinite(float(val)):
            return ScreenResult(passed=False, score=0.0, reason="non_finite_feature")

    if f.close <= 0.0 or f.volume <= 0.0 or f.value < min_turnover:
        return ScreenResult(passed=False, score=0.0, reason="liquidity_filter")

    if f.close <= f.ma20:
        return ScreenResult(passed=False, score=0.0, reason="below_ma20")

    if f.ma5 < f.ma10:
        return ScreenResult(passed=False, score=0.0, reason="short_ma_bearish")

    if f.bias_ma20 < 0.0 or f.bias_ma20 > max_bias:
        return ScreenResult(passed=False, score=0.0, reason="bias_out_of_range")

    if require_red_k and f.close < f.open:
        return ScreenResult(passed=False, score=0.0, reason="black_k_skipped")

    ma_spread_pct = ((f.ma5 / f.ma10) - 1.0) * 100.0 if f.ma10 > 0.0 else 0.0
    score = round(max(0.0, (max_bias - f.bias_ma20) + ma_spread_pct), 4)
    return ScreenResult(
        passed=True,
        score=score,
        reason=f"trend_wave bias20={f.bias_ma20:.2f}% ma5/10={ma_spread_pct:+.2f}%",
    )

"""VCP_BREAKOUT built-in screener plugin (volatility contraction + tight range breakout)."""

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
    {"id": "max_range_10d_pct", "name": "max_range_10d_pct", "label": "Max Prior 10d Range (%)", "type": "number", "default": 12.0},
    {"id": "min_k_body_pct", "name": "min_k_body_pct", "label": "Min Body (%)", "type": "number", "default": 2.0},
    {"id": "vol_ratio_min", "name": "vol_ratio_min", "label": "Min Volume Ratio", "type": "number", "default": 1.5},
    {"id": "vol_ratio_max", "name": "vol_ratio_max", "label": "Max Volume Ratio", "type": "number", "default": 3.5},
]


def _opt_float(p: dict[str, Any], key: str, default: float) -> float:
    val = p.get(key)
    return float(default if val is None else val)


@register_screener(
    name="VCP_BREAKOUT",
    display_name="VCP 收斂突破 (VCP_BREAKOUT)",
    regime="BULL",
    max_slots=2,
    description="前10日振幅<=12%且前5日量縮<=20日均量，當日長紅實體>=2%突破前10日高點、量比1.5~3.5x、三大法人買超。",
    icon="Zap",
    param_schema=PARAM_SCHEMA,
)
def evaluate(f: FeatureSnapshot, params: dict[str, Any] | None = None) -> ScreenResult:
    p = params or {}
    price_min = _opt_float(p, "price_min", 25.0)
    price_max = _opt_float(p, "price_max", 400.0)
    min_turnover = _opt_float(p, "min_turnover", 150_000_000.0)
    max_bias_ma20 = _opt_float(p, "max_bias_ma20", 14.0)
    max_range_10d_pct = _opt_float(p, "max_range_10d_pct", 12.0)
    min_k_body_pct = _opt_float(p, "min_k_body_pct", 2.0)
    vol_ratio_min = _opt_float(p, "vol_ratio_min", 1.5)
    vol_ratio_max = _opt_float(p, "vol_ratio_max", 3.5)

    if not re.fullmatch(r"\d{4}", str(f.stock_id)):
        return ScreenResult(passed=False, score=0.0, reason="non_4digit_stock_id")

    if not (math.isfinite(f.close) and price_min <= f.close <= price_max):
        return ScreenResult(passed=False, score=0.0, reason="price_out_of_range")

    if int(f.history_len) < 20:
        return ScreenResult(passed=False, score=0.0, reason="insufficient_history")

    if not (math.isfinite(f.value) and f.value >= min_turnover):
        return ScreenResult(passed=False, score=0.0, reason="insufficient_turnover")

    if not (
        math.isfinite(f.ma20)
        and f.close > f.ma20
        and math.isfinite(f.bias_ma20)
        and f.bias_ma20 <= max_bias_ma20
    ):
        return ScreenResult(passed=False, score=0.0, reason="failed_ma20_filter")

    if not (math.isfinite(f.range_10d_pct) and f.range_10d_pct <= max_range_10d_pct):
        return ScreenResult(passed=False, score=0.0, reason="range_10d_too_wide")

    if not (
        math.isfinite(f.vol_prior5)
        and math.isfinite(f.vol_ma20)
        and f.vol_ma20 > 0.0
        and f.vol_prior5 <= f.vol_ma20
    ):
        return ScreenResult(passed=False, score=0.0, reason="prior_volume_not_contracted")

    if not (math.isfinite(f.prior_high_10d) and f.close > f.prior_high_10d):
        return ScreenResult(passed=False, score=0.0, reason="did_not_break_prior_high_10d")

    if not (math.isfinite(f.k_body_pct) and f.k_body_pct >= min_k_body_pct):
        return ScreenResult(passed=False, score=0.0, reason="candle_body_too_small")

    if not (math.isfinite(f.vol_ratio) and vol_ratio_min <= f.vol_ratio <= vol_ratio_max):
        return ScreenResult(passed=False, score=0.0, reason="vol_ratio_out_of_range")

    if int(f.inst_today_lots) <= 0:
        return ScreenResult(passed=False, score=0.0, reason="no_today_inst_buy")

    score = round(
        (12.0 - f.range_10d_pct) * 0.3
        + f.vol_ratio * 0.8
        + min(3.0, float(f.inst_today_lots) / 500.0),
        4,
    )
    reason = f"Range10d:{f.range_10d_pct:.2f}% VolR:{f.vol_ratio:.2f} InstToday:{f.inst_today_lots}lots"
    return ScreenResult(passed=True, score=score, reason=reason)

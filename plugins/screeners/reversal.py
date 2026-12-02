"""REVERSAL built-in screener plugin (bear-market panic flush + institutional accumulation)."""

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
    {"id": "max_bias_ma5", "name": "max_bias_ma5", "label": "Max 5MA Bias (%)", "type": "number", "default": -10.0},
]


def _opt_float(p: dict[str, Any], key: str, default: float) -> float:
    val = p.get(key)
    return float(default if val is None else val)


@register_screener(
    name="REVERSAL",
    display_name="乖離反轉 (REVERSAL)",
    regime="BEAR",
    max_slots=2,
    description="空頭市場急跌負乖離<=-10%、近3日融資斷頭減少、當日外資與投信合計買超。",
    icon="RotateCcw",
    param_schema=PARAM_SCHEMA,
)
def evaluate(f: FeatureSnapshot, params: dict[str, Any] | None = None) -> ScreenResult:
    p = params or {}
    price_min = _opt_float(p, "price_min", 25.0)
    price_max = _opt_float(p, "price_max", 400.0)
    min_turnover = _opt_float(p, "min_turnover", 150_000_000.0)
    max_bias_ma5 = _opt_float(p, "max_bias_ma5", -10.0)

    if not re.fullmatch(r"\d{4}", str(f.stock_id)):
        return ScreenResult(passed=False, score=0.0, reason="non_4digit_stock_id")

    if not (math.isfinite(f.close) and price_min <= f.close <= price_max):
        return ScreenResult(passed=False, score=0.0, reason="price_out_of_range")

    if int(f.history_len) < 6:
        return ScreenResult(passed=False, score=0.0, reason="insufficient_history")

    if not (math.isfinite(f.value) and f.value >= min_turnover):
        return ScreenResult(passed=False, score=0.0, reason="insufficient_turnover")

    if not (math.isfinite(f.bias_ma5) and f.bias_ma5 <= max_bias_ma5):
        return ScreenResult(passed=False, score=0.0, reason="bias_ma5_not_oversold")

    if not (
        bool(f.margin_data_available)
        and math.isfinite(f.margin_change_3d)
        and f.margin_change_3d < 0.0
    ):
        return ScreenResult(passed=False, score=0.0, reason="margin_3d_not_contracting")

    if not (
        math.isfinite(f.foreign_buy_shares)
        and math.isfinite(f.trust_buy_shares)
        and (f.foreign_buy_shares + f.trust_buy_shares) > 0.0
    ):
        return ScreenResult(passed=False, score=0.0, reason="no_foreign_or_trust_buy")

    if not (math.isfinite(f.volume) and f.volume > 0.0):
        return ScreenResult(passed=False, score=0.0, reason="zero_volume")

    inst_pct = ((f.foreign_buy_shares + f.trust_buy_shares) / f.volume) * 100.0
    score = round(abs(f.bias_ma5) + inst_pct, 4)
    reason = f"Bias5:{f.bias_ma5:.2f}% Margin3d:{f.margin_change_3d:.0f} InstPct:{inst_pct:.2f}%"
    return ScreenResult(passed=True, score=score, reason=reason)

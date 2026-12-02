"""TRUST_BREAKOUT built-in screener plugin (institutional trust buying + 20d high breakout)."""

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
    {"id": "min_trust_buy_days_5d", "name": "min_trust_buy_days_5d", "label": "Min Trust Buy Days (5d)", "type": "number", "default": 3},
    {"id": "vol_ratio_min", "name": "vol_ratio_min", "label": "Min Volume Ratio", "type": "number", "default": 1.5},
    {"id": "vol_ratio_max", "name": "vol_ratio_max", "label": "Max Volume Ratio", "type": "number", "default": 3.5},
]


def _opt_float(p: dict[str, Any], key: str, default: float) -> float:
    val = p.get(key)
    return float(default if val is None else val)


def _opt_int(p: dict[str, Any], key: str, default: int) -> int:
    val = p.get(key)
    return int(default if val is None else val)


@register_screener(
    name="TRUST_BREAKOUT",
    display_name="投信連買突破 (TRUST_BREAKOUT)",
    regime="BULL",
    max_slots=2,
    description="近5日投信買超>=3天 + 收盤創20日新高 + 量比1.5~3.5倍。",
    icon="Award",
    param_schema=PARAM_SCHEMA,
)
def evaluate(f: FeatureSnapshot, params: dict[str, Any] | None = None) -> ScreenResult:
    p = params or {}
    price_min = _opt_float(p, "price_min", 25.0)
    price_max = _opt_float(p, "price_max", 400.0)
    min_turnover = _opt_float(p, "min_turnover", 150_000_000.0)
    min_trust_days = _opt_int(p, "min_trust_buy_days_5d", 3)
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

    if int(f.trust_buy_days_5d) < min_trust_days:
        return ScreenResult(passed=False, score=0.0, reason="insufficient_trust_buy_days")

    if not (math.isfinite(f.high_20d) and f.close >= f.high_20d):
        return ScreenResult(passed=False, score=0.0, reason="not_at_20d_high")

    if not (math.isfinite(f.vol_ratio) and vol_ratio_min <= f.vol_ratio <= vol_ratio_max):
        return ScreenResult(passed=False, score=0.0, reason="vol_ratio_out_of_range")

    vol_ma5_lots = max(1.0, (f.vol_ma5 if math.isfinite(f.vol_ma5) else 0.0) / 1000.0)
    score = round(
        float(f.trust_buy_days_5d) * 1.0
        + (float(f.trust_net_lots_5d) / vol_ma5_lots) * 10.0,
        4,
    )
    reason = f"TrustDays:{f.trust_buy_days_5d}/5d TrustLots:{f.trust_net_lots_5d} VolR:{f.vol_ratio:.2f}"
    return ScreenResult(passed=True, score=score, reason=reason)

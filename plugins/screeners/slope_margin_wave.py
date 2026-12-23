"""大波段騎乘選股外掛（SLOPE_MARGIN_WAVE）。

由多島 GA 演化與 32/32 參數高原體檢選出（2024-2026 上市全市場 OOS +83.2% ~ +106.9%）：
- 僅做上市 4 碼普通股
- 大盤多頭濾網（0050 >= MA20）
- 均線多頭（MA20 > MA60）、月線乖離 <= 8%（嚴格不追高）
- 20 日均成交額 >= 2 億（高流動性、實盤低滑價）
- 近 5 日融資未增（散戶籌碼洗淨）
- 評分：0.61 × MA20 斜率 + 0.39 × 融資減肥 Z-Score (z_C)
"""

from __future__ import annotations

import math
import re
from typing import Any

from core.feature_engine import FeatureSnapshot
from plugins.registry import ScreenResult, register_screener

PARAM_SCHEMA: list[dict[str, Any]] = [
    {"id": "price_min", "name": "price_min", "label": "最低股價", "type": "number", "default": 15.0},
    {"id": "min_turnover", "name": "min_turnover", "label": "最小20日均成交額 (TWD)", "type": "number", "default": 200_000_000.0},
    {"id": "max_bias_ma20", "name": "max_bias_ma20", "label": "月線乖離上限 (%)", "type": "number", "default": 8.0},
    {"id": "require_market_bullish", "name": "require_market_bullish", "label": "要求大盤 0050 >= MA20", "type": "boolean", "default": True},
    {"id": "weight_slope", "name": "weight_slope", "label": "MA20斜率權重", "type": "number", "default": 0.61},
    {"id": "weight_margin", "name": "weight_margin", "label": "融資減肥權重 (z_C)", "type": "number", "default": 0.39},
]


def _opt_float(p: dict[str, Any], key: str, default: float) -> float:
    val = p.get(key)
    return float(default if val is None else val)


def _opt_bool(p: dict[str, Any], key: str, default: bool) -> bool:
    val = p.get(key)
    if val is None:
        return bool(default)
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(val)


@register_screener(
    name="SLOPE_MARGIN_WAVE",
    display_name="大波段騎乘 (SLOPE_MARGIN_WAVE)",
    regime="BULL",
    max_slots=5,
    description="極簡雙因子波段（MA20斜率 + 融資減肥），搭配 MA20>MA60、乖離<=8%、20日均額>=2億與大盤濾網。",
    icon="TrendingUp",
    param_schema=PARAM_SCHEMA,
)
def evaluate(f: FeatureSnapshot, params: dict[str, Any] | None = None) -> ScreenResult:
    p = params or {}
    price_min = _opt_float(p, "price_min", 15.0)
    min_turnover = _opt_float(p, "min_turnover", 200_000_000.0)
    max_bias_ma20 = _opt_float(p, "max_bias_ma20", 8.0)
    require_market_bullish = _opt_bool(p, "require_market_bullish", True)
    w_slope = _opt_float(p, "weight_slope", 0.61)
    w_margin = _opt_float(p, "weight_margin", 0.39)

    if not re.fullmatch(r"[1-9]\d{3}", str(f.stock_id)):
        return ScreenResult(passed=False, score=0.0, reason="non_common_4digit_stock_id")

    if require_market_bullish and not bool(f.market_bullish):
        return ScreenResult(passed=False, score=0.0, reason="market_not_bullish")

    if int(f.history_len) < 60:
        return ScreenResult(passed=False, score=0.0, reason="insufficient_history")

    if not (math.isfinite(f.close) and f.close >= price_min and math.isfinite(f.volume) and f.volume > 0.0):
        return ScreenResult(passed=False, score=0.0, reason="price_or_volume_invalid")

    if not (math.isfinite(f.avg_turnover_20d) and f.avg_turnover_20d >= min_turnover):
        return ScreenResult(passed=False, score=0.0, reason="insufficient_turnover")

    if not (
        math.isfinite(f.ma20)
        and math.isfinite(f.ma60)
        and math.isfinite(f.ma20_slope)
        and math.isfinite(f.bias_ma20)
    ):
        return ScreenResult(passed=False, score=0.0, reason="nan_trend_indicators")

    if not (f.ma20 > f.ma60 and f.ma20_slope > 0.0 and f.bias_ma20 <= max_bias_ma20):
        return ScreenResult(passed=False, score=0.0, reason="failed_trend_or_bias_filter")

    if not f.margin_data_available or not math.isfinite(f.margin_change_5d) or f.margin_change_5d > 0.0:
        return ScreenResult(passed=False, score=0.0, reason="margin_not_clean")

    if not math.isfinite(f.z_C):
        return ScreenResult(passed=False, score=0.0, reason="nan_z_C")

    # Normalize ma20_slope (%) to a comparable scale alongside z_C
    slope_norm = max(-3.0, min(3.0, f.ma20_slope / 1.5))
    score = round(w_slope * slope_norm + w_margin * f.z_C, 4)
    reason = f"slope:{f.ma20_slope:+.2f}% z_C:{f.z_C:+.2f} bias:{f.bias_ma20:+.1f}%"
    return ScreenResult(passed=True, score=score, reason=reason)

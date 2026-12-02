"""TIGHT_TRAIL built-in execution plugin (-4.5% stop, +3.5% BE/+0.6%, +5% 5MA trail)."""

from __future__ import annotations

from typing import Any

from plugins.executions.default_atr_exec import DefaultATRExecution
from plugins.registry import register_execution

PARAM_SCHEMA: list[dict[str, Any]] = [
    {"id": "atr_multiplier", "name": "atr_multiplier", "label": "ATR Stop Multiplier", "type": "number", "default": 2.0},
    {"id": "max_risk_distance_pct", "name": "max_risk_distance_pct", "label": "Max Stop Distance (%)", "type": "number", "default": 4.5},
    {"id": "breakeven_threshold", "name": "breakeven_threshold", "label": "Breakeven Trigger (%)", "type": "number", "default": 0.035},
    {"id": "breakeven_buffer_pct", "name": "breakeven_buffer_pct", "label": "Breakeven Buffer (%)", "type": "number", "default": 0.006},
    {"id": "trailing_profit_pct", "name": "trailing_profit_pct", "label": "Trailing Stop Trigger (%)", "type": "number", "default": 0.05},
    {"id": "time_stop_days", "name": "time_stop_days", "label": "Time Stop (Days)", "type": "number", "default": 5},
    {"id": "time_stop_extend_days", "name": "time_stop_extend_days", "label": "Time Stop Extend (Days)", "type": "number", "default": 3},
]


@register_execution(
    name="TIGHT_TRAIL",
    display_name="緊密移動停利 (TIGHT_TRAIL)",
    description="緊密風控：-4.5% 最大停損、+3.5% 保本(+0.6%覆蓋手續費滑價)、+5% 5MA 階梯移動停利。",
    param_schema=PARAM_SCHEMA,
)
class TightTrailExecution(DefaultATRExecution):
    """Tighter stop-loss, fee-covering breakeven, and 5MA trailing stop execution plugin."""

    default_max_risk_distance_pct: float = 4.5
    default_breakeven_threshold: float = 0.035
    default_breakeven_buffer_pct: float = 0.006
    default_trailing_profit_pct: float = 0.05
    trailing_ma_key: str = "ma5"
    default_time_stop_days: int = 5
    default_time_stop_extend_days: int = 3

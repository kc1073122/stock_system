"""Streamlined two-way Discord monitoring & notification package for tw_quant_system."""

from __future__ import annotations

from bot.discord_bot import (
    TradingControlPanelView,
    create_bot,
    execute_command_text,
    format_close_summary_alert,
    format_deploy_alert,
    format_intraday_event_alert,
    format_open_execution_alert,
    format_positions,
    format_queue,
    format_screening_alert,
    format_stats,
    get_discord_panel_components,
    html_to_discord_markdown,
    notify_event,
    run_discord_bot,
    send_notification,
    split_discord_text,
)

__all__ = [
    "TradingControlPanelView",
    "create_bot",
    "execute_command_text",
    "format_close_summary_alert",
    "format_deploy_alert",
    "format_intraday_event_alert",
    "format_open_execution_alert",
    "format_positions",
    "format_queue",
    "format_screening_alert",
    "format_stats",
    "get_discord_panel_components",
    "html_to_discord_markdown",
    "notify_event",
    "run_discord_bot",
    "send_notification",
    "split_discord_text",
]

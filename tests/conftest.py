"""Shared pytest fixtures for Milestone M1 unit and integration tests."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.broker import Broker
from core.config import Config, reload_config
from core.data_manager import init_db


def _trading_dates(n: int, start: date = date(2026, 9, 1)) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


@pytest.fixture
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    """Provide an isolated Config pointing DBs into tmp_path with blank secrets."""
    db_path = tmp_path / "trading.db"
    cache_path = tmp_path / "research_cache.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("RESEARCH_CACHE_DB_PATH", str(cache_path))
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "")
    monkeypatch.setenv("DISCORD_CHANNEL_ID", "")
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "")
    monkeypatch.setenv("PI_HOST", "127.0.0.1")
    monkeypatch.setenv("PI_USER", "bot")
    monkeypatch.setenv("PI_STOCK_DIR", "/opt/quant_system")
    monkeypatch.setenv("MIN_BROKER_FEE", "20.0")
    return reload_config(env_path=tmp_path / ".nonexistent_env")


@pytest.fixture
def tmp_db_path(isolated_config: Config) -> Path:
    """Initialize a clean SQLite trading.db inside tmp_path."""
    return init_db(isolated_config.DB_PATH, config=isolated_config)


@pytest.fixture
def sample_quotes_df() -> pd.DataFrame:
    """Deterministic 30-trading-day universe fixture covering benchmark, active, suspended, and NaN-margin stocks."""
    dates = _trading_dates(30)
    rows: list[dict] = []

    for i, d in enumerate(dates):
        # 0050 benchmark: rising trend with one holiday carry-over duplicate at index 10
        bm_close = 80.0 + i * 0.4
        bm_vol = 5_000_000
        if i == 10:
            bm_close = 80.0 + 9 * 0.4
            bm_vol = 5_000_000
        rows.append(
            {
                "date": d,
                "stock_id": "0050",
                "open": bm_close - 0.2,
                "high": bm_close + 0.3,
                "low": bm_close - 0.4,
                "close": bm_close,
                "volume": bm_vol,
                "value": int(bm_close * bm_vol),
                "foreign_buy_shares": 0,
                "trust_buy_shares": 0,
                "dealer_buy_shares": 0,
                "margin_balance": 1000,
                "margin_change": 0,
            }
        )

        # 2330: liquid uptrending winner
        c_2330 = 100.0 + i * 1.2 + (0.3 if i % 2 == 0 else -0.1)
        o_2330 = c_2330 - 0.8
        rows.append(
            {
                "date": d,
                "stock_id": "2330",
                "open": o_2330,
                "high": c_2330 + 0.5,
                "low": o_2330 - 0.4,
                "close": c_2330,
                "volume": 3_000_000 + i * 50_000,
                "value": int(c_2330 * (3_000_000 + i * 50_000)),
                "foreign_buy_shares": 500_000 + i * 10_000,
                "trust_buy_shares": 200_000,
                "dealer_buy_shares": 50_000,
                "margin_balance": 30_000 - i * 50,
                "margin_change": -50,
            }
        )

        # 2317: normal liquid stock with milder trend
        c_2317 = 60.0 + i * 0.3 + (0.2 if i % 3 == 0 else -0.05)
        o_2317 = c_2317 - 0.3
        rows.append(
            {
                "date": d,
                "stock_id": "2317",
                "open": o_2317,
                "high": c_2317 + 0.2,
                "low": o_2317 - 0.2,
                "close": c_2317,
                "volume": 4_000_000,
                "value": int(c_2317 * 4_000_000),
                "foreign_buy_shares": 100_000,
                "trust_buy_shares": 50_000,
                "dealer_buy_shares": 10_000,
                "margin_balance": 20_000,
                "margin_change": 0,
            }
        )

        # 2454: third active stock for non-degenerate cross-sectional Z-score
        c_2454 = 150.0 + i * 0.8 + (0.4 if i % 2 == 1 else -0.15)
        o_2454 = c_2454 - 0.6
        rows.append(
            {
                "date": d,
                "stock_id": "2454",
                "open": o_2454,
                "high": c_2454 + 0.4,
                "low": o_2454 - 0.3,
                "close": c_2454,
                "volume": 2_000_000,
                "value": int(c_2454 * 2_000_000),
                "foreign_buy_shares": -100_000,
                "trust_buy_shares": 150_000,
                "dealer_buy_shares": 20_000,
                "margin_balance": 10_000 + i * 20,
                "margin_change": 20,
            }
        )

        # 9998: suspended/zero-volume outlier on final day
        rows.append(
            {
                "date": d,
                "stock_id": "9998",
                "open": 50.0,
                "high": 50.5,
                "low": 49.5,
                "close": 50.0,
                "volume": 0 if i == 29 else 1_000_000,
                "value": 0 if i == 29 else 50_000_000,
                "foreign_buy_shares": 1_000_000,
                "trust_buy_shares": 500_000,
                "dealer_buy_shares": 0,
                "margin_balance": 5_000,
                "margin_change": -500,
            }
        )

        # 9999: non-margin-eligible stock (margin columns are NaN)
        c_9999 = 40.0 + i * 0.2
        rows.append(
            {
                "date": d,
                "stock_id": "9999",
                "open": c_9999 - 0.2,
                "high": c_9999 + 0.2,
                "low": c_9999 - 0.3,
                "close": c_9999,
                "volume": 1_500_000,
                "value": int(c_9999 * 1_500_000),
                "foreign_buy_shares": 50_000,
                "trust_buy_shares": 10_000,
                "dealer_buy_shares": 0,
                "margin_balance": np.nan,
                "margin_change": np.nan,
            }
        )

    return pd.DataFrame(rows)


@pytest.fixture
def memory_broker(isolated_config: Config) -> Broker:
    return Broker(config=isolated_config, db_path=None)


@pytest.fixture
def sqlite_broker(isolated_config: Config, tmp_db_path: Path) -> Broker:
    return Broker(config=isolated_config, db_path=tmp_db_path)

"""Unit tests for core.data_manager."""

from __future__ import annotations

import os
import sqlite3
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from core.config import Config
from core.data_manager import (
    backfill_symbol_twse,
    backfill_twse,
    ensure_stock_record,
    get_connection,
    get_data_date_range,
    get_quotes,
    get_symbols,
    get_universe_quotes,
    init_db,
    init_research_cache_db,
    is_valid_stock_code,
    parse_roc_date,
    parse_twse_float,
    parse_twse_int,
    sync_from_pi,
)


def test_init_db_schema_indexes_and_cache_separation(isolated_config: Config) -> None:
    db_path = init_db(isolated_config.DB_PATH, config=isolated_config)
    cache_path = init_research_cache_db(
        isolated_config.RESEARCH_CACHE_DB_PATH, config=isolated_config
    )

    assert db_path != cache_path
    assert db_path.exists()
    assert cache_path.exists()

    conn = get_connection(db_path, config=isolated_config)
    try:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"stocks", "trades", "daily_quotes", "account"}.issubset(tables)
        assert "backtest_runs" not in tables

        indexes = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert {
            "idx_trades_status",
            "idx_trades_stock_status",
            "idx_trades_exit_date",
            "idx_quotes_stock_date",
        }.issubset(indexes)

        assert conn.execute("PRAGMA journal_mode;").fetchone()[0].lower() == "wal"
        assert conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1

        acct = conn.execute(
            "SELECT id, initial_cash, available_cash FROM account WHERE id = 1"
        ).fetchone()
        assert acct == (1, 1_000_000.0, 1_000_000.0)
    finally:
        conn.close()

    # Re-running init_db does not overwrite mutated available_cash
    conn = get_connection(db_path, config=isolated_config)
    with conn:
        conn.execute("UPDATE account SET available_cash = 500000.0 WHERE id = 1")
    conn.close()
    init_db(db_path, config=isolated_config)
    conn = get_connection(db_path, readonly=True, config=isolated_config)
    assert conn.execute("SELECT available_cash FROM account WHERE id = 1").fetchone()[0] == 500000.0
    conn.close()

    # Research cache contains its own isolated tables
    c_conn = get_connection(cache_path, readonly=True, config=isolated_config)
    c_tables = {
        r[0]
        for r in c_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    c_conn.close()
    assert {"backtest_runs", "feature_cache"}.issubset(c_tables)


def test_sync_from_pi_wal_safe_backup_and_sidecar_cleanup(
    tmp_path: Path, isolated_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build source Pi-like DB in WAL mode with uncheckpointed -wal frames
    remote_dir = tmp_path / "remote_pi"
    remote_dir.mkdir()
    remote_db = remote_dir / "trading.db"
    init_db(remote_db, config=isolated_config)

    src_conn = sqlite3.connect(str(remote_db))
    src_conn.execute("PRAGMA journal_mode = WAL;")
    src_conn.execute("PRAGMA wal_autocheckpoint = 0;")
    ensure_stock_record(src_conn, "2330", "台積電")
    src_conn.execute(
        """
        INSERT INTO daily_quotes (date, stock_id, open, high, low, close, volume, value)
        VALUES ('2026-11-20', '2330', 100.0, 102.0, 99.5, 101.5, 2000000, 203000000)
        """
    )
    src_conn.commit()

    wal_file = Path(f"{remote_db}-wal")
    assert wal_file.exists() and wal_file.stat().st_size > 0
    remote_mtime_before = remote_db.stat().st_mtime_ns

    # Initialize local research cache to verify sync never touches it
    cache_path = init_research_cache_db(
        isolated_config.RESEARCH_CACHE_DB_PATH, config=isolated_config
    )
    cache_conn = get_connection(cache_path, config=isolated_config)
    with cache_conn:
        cache_conn.execute(
            "INSERT INTO backtest_runs (run_id, created_at, symbol) VALUES ('r1', '2026-11-20', '2330')"
        )
    cache_conn.close()

    # Create stale local trading.db + -wal/-shm sidecars that must be cleared on sync
    local_db = isolated_config.DB_PATH
    init_db(local_db, config=isolated_config)
    Path(f"{local_db}-wal").write_bytes(b"stale_wal_junk")
    Path(f"{local_db}-shm").write_bytes(b"stale_shm_junk")

    def fake_ssh_run(cmd, capture_output=True, timeout=60, check=False):
        backup_file = tmp_path / "streamed_backup.db"
        ro = sqlite3.connect(f"file:{remote_db}?mode=ro", uri=True)
        dst = sqlite3.connect(str(backup_file))
        try:
            ro.backup(dst)
            dst.commit()
        finally:
            dst.close()
            ro.close()
        payload = backup_file.read_bytes()
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=payload, stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_ssh_run)
    try:
        res = sync_from_pi(db_path=local_db, config=isolated_config)
        assert remote_db.stat().st_mtime_ns == remote_mtime_before
    finally:
        src_conn.close()

    assert res["status"] == "success"
    assert res["daily_quotes"] == 1
    assert res["min_date"] == "2026-11-20"
    assert not Path(f"{local_db}-wal").exists()
    assert not Path(f"{local_db}-shm").exists()
    assert list(local_db.parent.glob(".sync_*")) == []

    df = get_quotes("2330", db_path=local_db, config=isolated_config)
    assert len(df) == 1
    assert float(df.iloc[0]["close"]) == 101.5

    # Local research cache remained intact
    c_conn = get_connection(cache_path, readonly=True, config=isolated_config)
    assert c_conn.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0] == 1
    c_conn.close()


def test_sync_from_pi_corrupt_payload_preserves_existing_db(
    isolated_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_db = init_db(isolated_config.DB_PATH, config=isolated_config)
    conn = get_connection(local_db, config=isolated_config)
    with conn:
        ensure_stock_record(conn, "2330", "台積電")
    conn.close()

    def bad_ssh_run(cmd, capture_output=True, timeout=60, check=False):
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=b"not a valid sqlite database", stderr=b""
        )

    monkeypatch.setattr(subprocess, "run", bad_ssh_run)
    with pytest.raises(Exception):
        sync_from_pi(db_path=local_db, config=isolated_config)

    # Original local DB remains valid
    conn = get_connection(local_db, readonly=True, config=isolated_config)
    assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
    assert conn.execute("SELECT COUNT(*) FROM stocks").fetchone()[0] == 1
    conn.close()
    assert list(local_db.parent.glob(".sync_*")) == []


def test_twse_parsers() -> None:
    assert parse_roc_date("1151120") == "2026-11-20"
    assert parse_roc_date("115/11/20") == "2026-11-20"
    assert parse_roc_date("2026-11-20") == "2026-11-20"
    assert parse_roc_date("invalid") is None
    assert parse_twse_float("1,234.50") == pytest.approx(1234.5)
    assert parse_twse_float("--") is None
    assert parse_twse_float("---") is None
    assert parse_twse_int("874,056,273") == 874056273
    assert parse_twse_int("--") is None
    assert is_valid_stock_code("2330") is True
    assert is_valid_stock_code("0050") is True
    assert is_valid_stock_code("00878") is False


def test_backfill_twse_preserves_null_margin_vs_zero_and_validates_roc_date(
    isolated_config: Config,
) -> None:
    db_path = init_db(isolated_config.DB_PATH, config=isolated_config)

    # Seed a historical row > 90 days ago to verify backfill never deletes old rows
    conn = get_connection(db_path, config=isolated_config)
    with conn:
        ensure_stock_record(conn, "2330", "台積電")
        conn.execute(
            """
            INSERT INTO daily_quotes (date, stock_id, open, high, low, close, volume, value)
            VALUES ('2025-01-02', '2330', 90.0, 91.0, 89.0, 90.5, 1000000, 90500000)
            """
        )
    conn.close()

    observed_headers: list[dict] = []

    def fake_get(url: str, headers: dict, timeout: int):
        observed_headers.append(headers)
        resp = MagicMock()
        resp.raise_for_status = MagicMock()

        if "MI_INDEX" in url and "20261119" in url:
            # Simulate MI_INDEX returning ok with 2330, 2317 (zero margin change), 9999 (non-margin), 1538 ('--' skipped)
            resp.json.return_value = {
                "stat": "OK",
                "tables": [
                    {"fields": ["指數"], "data": [["發行量加權股價指數", "22000"]]},
                    {
                        "fields": ["證券代號", "證券名稱", "成交股數", "成交筆數", "成交金額", "開盤價", "最高價", "最低價", "收盤價"],
                        "data": [
                            ["2330", "台積電", "10,000,000", "100", "1,000,000,000", "100.0", "102.0", "99.0", "101.0"],
                            ["2317", "鴻海", "5,000,000", "80", "300,000,000", "60.0", "61.0", "59.5", "60.5"],
                            ["9999", "非信用股", "1,000,000", "20", "40,000,000", "40.0", "40.5", "39.5", "40.0"],
                            ["1538", "正峰", "0", "0", "0", "--", "--", "--", "--"],
                        ],
                    },
                ],
            }
        elif "MI_INDEX" in url and "20261120" in url:
            # Force fallback to STOCK_DAY_ALL on 2026-11-20
            resp.json.return_value = {"stat": "很抱歉，沒有符合條件的資料!"}
        elif "STOCK_DAY_ALL" in url:
            # Return ROC date matching 2026-11-20 ('1151120')
            resp.json.return_value = [
                {
                    "Date": "1151120",
                    "Code": "2330",
                    "Name": "台積電",
                    "TradeVolume": "12000000",
                    "TradeValue": "1236000000",
                    "OpeningPrice": "101.0",
                    "HighestPrice": "104.0",
                    "LowestPrice": "100.5",
                    "ClosingPrice": "103.0",
                }
            ]
        elif "T86" in url and "20261119" in url:
            resp.json.return_value = {
                "stat": "OK",
                "data": [
                    ["2330", "台積電", "0", "0", "1,500,000", "0", "0", "50,000", "0", "0", "300,000", "-20,000"],
                ],
            }
        elif "MI_MARGN" in url and "20261119" in url:
            # 2330 has -200 change, 2317 has exact 0 change, 9999 is absent -> stays NULL
            resp.json.return_value = {
                "stat": "OK",
                "tables": [
                    {
                        "fields": ["股票代號", "股票名稱", "買進", "賣出", "現金償還", "前日餘額", "今日餘額"],
                        "data": [
                            ["2330", "台積電", "100", "300", "0", "30,000", "29,800"],
                            ["2317", "鴻海", "50", "50", "0", "20,000", "20,000"],
                        ],
                    }
                ],
            }
        else:
            resp.json.return_value = {"stat": "EMPTY"}
        return resp

    session = MagicMock()
    session.get.side_effect = fake_get

    stats = backfill_twse(
        "2026-11-19",
        "2026-11-20",
        db_path=db_path,
        sleep_sec=0.0,
        session=session,
        config=isolated_config,
    )

    assert stats["status"] == "success"
    assert stats["dates_processed"] == 2
    assert stats["quotes_upserted"] == 4
    assert all("Mozilla/5.0" in h["User-Agent"] for h in observed_headers)

    uni = get_universe_quotes(db_path=db_path, config=isolated_config)
    # 2025-01-02 historical row was NOT deleted (no 90-day pruning in backfill)
    assert "2025-01-02" in set(uni["date"])

    row_2330 = uni[(uni["date"] == "2026-11-19") & (uni["stock_id"] == "2330")].iloc[0]
    assert int(row_2330["foreign_buy_shares"]) == 1_550_000
    assert int(row_2330["trust_buy_shares"]) == 300_000
    assert int(row_2330["dealer_buy_shares"]) == -20_000
    assert float(row_2330["margin_balance"]) == 29_800.0
    assert float(row_2330["margin_change"]) == -200.0

    # Verified zero margin change stays 0.0 (not NULL)
    row_2317 = uni[(uni["date"] == "2026-11-19") & (uni["stock_id"] == "2317")].iloc[0]
    assert float(row_2317["margin_balance"]) == 20_000.0
    assert float(row_2317["margin_change"]) == 0.0

    # Non-margin stock absent from MI_MARGN stays NaN/NULL (distinct from 0)
    row_9999 = uni[(uni["date"] == "2026-11-19") & (uni["stock_id"] == "9999")].iloc[0]
    assert pd.isna(row_9999["margin_balance"])
    assert pd.isna(row_9999["margin_change"])

    assert get_symbols(db_path=db_path, include_all=True, config=isolated_config) == [
        "ALL",
        "2317",
        "2330",
        "9999",
    ]


def test_backfill_twse_rejects_stale_stock_day_all_roc_date(
    isolated_config: Config,
) -> None:
    db_path = init_db(isolated_config.DB_PATH, config=isolated_config)

    def stale_get(url: str, headers: dict, timeout: int):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        if "STOCK_DAY_ALL" in url:
            resp.json.return_value = [
                {
                    "Date": "1151118",  # Mismatches target 2026-11-19
                    "Code": "2330",
                    "Name": "台積電",
                    "TradeVolume": "1000",
                    "TradeValue": "100000",
                    "OpeningPrice": "100",
                    "HighestPrice": "100",
                    "LowestPrice": "100",
                    "ClosingPrice": "100",
                }
            ]
        else:
            resp.json.return_value = {"stat": "NO_DATA"}
        return resp

    session = MagicMock()
    session.get.side_effect = stale_get

    stats = backfill_twse(
        "2026-11-19",
        "2026-11-19",
        db_path=db_path,
        sleep_sec=0.0,
        session=session,
        config=isolated_config,
    )
    assert stats["dates_processed"] == 0
    assert stats["dates_skipped"] == 1
    assert get_quotes("2330", db_path=db_path, config=isolated_config).empty


def test_sync_from_pi_rejects_empty_or_whitespace_host_and_remote_path(
    isolated_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_db = isolated_config.DB_PATH

    def forbid_subprocess(*args, **kwargs):
        raise AssertionError("subprocess.run must not be called for invalid host/remote_path")

    monkeypatch.setattr(subprocess, "run", forbid_subprocess)

    for bad_host in ("", "   ", "\t\n"):
        with pytest.raises(ValueError, match="host"):
            sync_from_pi(
                db_path=local_db,
                host=bad_host,
                remote_path="/tmp/pi.db",
                config=isolated_config,
            )

    for bad_remote in ("", "   ", "\t\n"):
        with pytest.raises(ValueError, match="remote_path"):
            sync_from_pi(
                db_path=local_db,
                host="127.0.0.1",
                remote_path=bad_remote,
                config=isolated_config,
            )

    for bad_user in ("", "   "):
        with pytest.raises(ValueError, match="user"):
            sync_from_pi(
                db_path=local_db,
                host="127.0.0.1",
                user=bad_user,
                remote_path="/tmp/pi.db",
                config=isolated_config,
            )

    assert list(local_db.parent.glob(".sync_*")) == []

    # Explicit None falls back to config defaults (verifying host=None / remote_path=None path)
    called: list[list[str]] = []

    def fake_fail(cmd, capture_output=True, timeout=60, check=False):
        called.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=1, stdout=b"", stderr=b"offline")

    monkeypatch.setattr(subprocess, "run", fake_fail)
    with pytest.raises(RuntimeError, match="Pi SQLite backup sync failed"):
        sync_from_pi(db_path=local_db, host=None, remote_path=None, config=isolated_config)
    assert len(called) == 1
    assert f"{isolated_config.PI_USER}@{isolated_config.PI_HOST}" in called[0]
    assert list(local_db.parent.glob(".sync_*")) == []


def test_backfill_symbol_twse_and_get_data_date_range(isolated_config: Config) -> None:
    db_path = init_db(isolated_config.DB_PATH, config=isolated_config)
    empty_cov = get_data_date_range(db_path=db_path, stock_id="2330", config=isolated_config)
    assert empty_cov["min_date"] is None
    assert empty_cov["symbol_dates"] == 0

    def fake_stock_day(url: str, headers: dict, timeout: int):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        if "stockNo=2330" in url and "20260701" in url:
            resp.json.return_value = {
                "stat": "OK",
                "title": "115年07月 2330 台積電 各日成交資訊",
                "data": [
                    ["115/07/01", "37,544,470", "93,600,076,825", "2,495.00", "2,505.00", "2,475.00", "2,505.00", "+95.00", "111,091", ""],
                    ["115/07/02", "0", "0", "--", "--", "--", "--", "0.00", "0", ""],
                ],
            }
        elif "stockNo=0050" in url and "20260701" in url:
            resp.json.return_value = {
                "stat": "OK",
                "title": "115年07月 0050 元大台灣50 各日成交資訊",
                "data": [
                    ["115/07/01", "10,000,000", "2,000,000,000", "200.00", "201.00", "199.00", "200.50", "+1.00", "10,000", ""],
                ],
            }
        else:
            resp.json.return_value = {"stat": "NO_DATA"}
        return resp

    session = MagicMock()
    session.get.side_effect = fake_stock_day

    res = backfill_symbol_twse(
        "2330",
        "2026-07-01",
        "2026-07-10",
        db_path=db_path,
        sleep_sec=0.0,
        session=session,
        config=isolated_config,
    )
    assert res["status"] == "success"
    assert res["quotes_upserted"] == 2  # 2330 (1 valid row) + 0050 (1 valid row)

    cov = get_data_date_range(db_path=db_path, stock_id="2330", config=isolated_config)
    assert cov["min_date"] == "2026-07-01"
    assert cov["max_date"] == "2026-07-01"
    assert cov["symbol_min_date"] == "2026-07-01"
    assert cov["symbol_dates"] == 1


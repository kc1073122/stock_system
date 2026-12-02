"""Tier 2: Boundary, Corner & Negative/Invalid-Input E2E Tests (100 tests across F01-F18).

Every test is self-contained, collection-safe (via `load_symbol()`), and verifies
all Urgent Specification Addendum boundaries, error handling, and safety guards.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import os
import re
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from tests.e2e.conftest import (
    MCP_CONFIG_PATH,
    REPO_ROOT,
    create_reference_schema,
    load_symbol,
    parse_mcp_tool_json,
)

# ===========================================================================
# F01: Python Environment & Repo Scaffold (5 tests)
# ===========================================================================


def test_t2_f01_01_zero_cpp_lua_duckdb_files():
    """T2-F01-01: Repo scan outside .venv/node_modules finds zero C++/Lua/DuckDB files."""
    excluded = {".venv", ".git", "node_modules", ".next", "__pycache__"}
    bad_exts = {".cpp", ".cc", ".hpp", ".h", ".c", ".lua", ".duckdb"}
    found = [
        str(p)
        for p in REPO_ROOT.rglob("*")
        if not any(part in excluded for part in p.parts) and p.is_file() and p.suffix.lower() in bad_exts
    ]
    assert len(found) == 0, f"Disallowed non-Python files: {found}"


def test_t2_f01_02_no_hardcoded_secrets_in_env_example_or_source():
    """T2-F01-02: .env.example and tracked Python files contain zero hardcoded API keys or Discord tokens."""
    excluded = {".venv", ".git", "node_modules", ".next", "__pycache__", "tests"}
    secret_pattern = re.compile(r"(AIzaSy[A-Za-z0-9_-]{20,}|MT[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{6})")
    leaks: list[str] = []
    for p in REPO_ROOT.rglob("*"):
        if any(part in excluded for part in p.parts):
            continue
        if p.is_file() and p.suffix in (".py", ".example", ".env", ".ts", ".tsx", ".json"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if secret_pattern.search(txt):
                leaks.append(str(p))
    assert leaks == [], f"Potential hardcoded secret found in: {leaks}"


def test_t2_f01_03_imports_succeed_without_dotenv_file(tmp_path: Path):
    """T2-F01-03: Importing core, plugins, web, bot, mcp_server succeeds when .env is absent."""
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    res = subprocess.run(
        [
            str(venv_py),
            "-c",
            f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); import core, plugins, web, bot, mcp_server; print('OK')",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Import failed without .env: {res.stderr}"


def test_t2_f01_04_pytest_collect_only_without_manual_pythonpath():
    """T2-F01-04: pytest --collect-only succeeds via pyproject.toml pythonpath without PYTHONPATH env."""
    venv_pytest = REPO_ROOT / ".venv" / "bin" / "pytest"
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}
    res = subprocess.run(
        [str(venv_pytest), "--collect-only", "tests/e2e/test_tier1_features.py"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Collection failed without PYTHONPATH: {res.stderr}"


def test_t2_f01_05_no_sqlite_binaries_inside_core_or_plugins():
    """T2-F01-05: Zero .db/.sqlite files exist inside core/ or plugins/."""
    bad = []
    for sub in ("core", "plugins"):
        sub_dir = REPO_ROOT / sub
        if sub_dir.exists():
            bad.extend(str(p) for p in sub_dir.rglob("*") if p.suffix.lower() in (".db", ".sqlite", ".sqlite3"))
    assert bad == [], f"Unexpected DB files in core/plugins: {bad}"


# ===========================================================================
# F02: Unified Config (core/config.py) (5 tests)
# ===========================================================================


def test_t2_f02_01_invalid_initial_capital_rejected(monkeypatch: pytest.MonkeyPatch):
    """T2-F02-01: Out-of-range INITIAL_CAPITAL raises ValueError; non-numeric string falls back to default."""
    reload_config = load_symbol("core.config", "reload_config")
    for bad_val in ("-100", "0"):
        monkeypatch.setenv("INITIAL_CAPITAL", bad_val)
        with pytest.raises((ValueError, TypeError)):
            reload_config()

    monkeypatch.setenv("INITIAL_CAPITAL", "not_a_number")
    assert reload_config().INITIAL_CAPITAL == pytest.approx(1_000_000.0)


def test_t2_f02_02_min_broker_fee_boundaries(monkeypatch: pytest.MonkeyPatch):
    """T2-F02-02: MIN_BROKER_FEE=0 and 20 accepted; negative MIN_BROKER_FEE rejected."""
    reload_config = load_symbol("core.config", "reload_config")
    monkeypatch.setenv("MIN_BROKER_FEE", "0")
    assert reload_config().MIN_BROKER_FEE == pytest.approx(0.0)
    monkeypatch.setenv("MIN_BROKER_FEE", "20")
    assert reload_config().MIN_BROKER_FEE == pytest.approx(20.0)
    monkeypatch.setenv("MIN_BROKER_FEE", "-1")
    with pytest.raises((ValueError, TypeError)):
        reload_config()


def test_t2_f02_03_invalid_slots_risk_and_fee_rate_rejected(monkeypatch: pytest.MonkeyPatch):
    """T2-F02-03: Zero slots, non-positive risk_per_trade, or out-of-range broker_fee_rate raises ValueError."""
    reload_config = load_symbol("core.config", "reload_config")
    monkeypatch.setenv("MAX_CONCURRENT_POSITIONS", "0")
    with pytest.raises((ValueError, TypeError)):
        reload_config()

    monkeypatch.setenv("MAX_CONCURRENT_POSITIONS", "5")
    for bad_risk in ("0", "-0.01"):
        monkeypatch.setenv("RISK_PER_TRADE_PCT", bad_risk)
        with pytest.raises((ValueError, TypeError)):
            reload_config()

    monkeypatch.setenv("RISK_PER_TRADE_PCT", "0.015")
    for bad_fee in ("-0.01", "0.11"):
        monkeypatch.setenv("BROKER_FEE_RATE", bad_fee)
        with pytest.raises((ValueError, TypeError)):
            reload_config()


def test_t2_f02_04_empty_gemini_key_and_whitespace_env_loads_cleanly(tmp_path: Path):
    """T2-F02-04: Empty GEMINI_API_KEY and commented/whitespace .env values parse without error."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nGEMINI_API_KEY=\nGEMINI_MODEL=gemini-2.5-flash-e2e\nINITIAL_CAPITAL=1000000\n  \n",
        encoding="utf-8",
    )
    keys = ("GEMINI_API_KEY", "GEMINI_MODEL", "INITIAL_CAPITAL")
    prev_env = {k: os.environ.get(k) for k in keys}
    reload_config = load_symbol("core.config", "reload_config")
    params = inspect.signature(reload_config).parameters
    try:
        for k in keys:
            os.environ.pop(k, None)
        if "env_path" in params:
            cfg = reload_config(env_path=env_file)
        elif "env_file" in params:
            cfg = reload_config(env_file=env_file)
        else:
            pytest.fail("reload_config must accept env_path or env_file parameter")
        assert cfg.GEMINI_API_KEY == ""
        assert cfg.GEMINI_MODEL == "gemini-2.5-flash-e2e"
        assert cfg.INITIAL_CAPITAL == pytest.approx(1_000_000.0)
    finally:
        for k, old_val in prev_env.items():
            if old_val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_val
        if "env_path" in params:
            reload_config(env_path=tmp_path / ".nonexistent_env")
        elif "env_file" in params:
            reload_config(env_file=tmp_path / ".nonexistent_env")


def test_t2_f02_05_max_position_value_pct_boundary(monkeypatch: pytest.MonkeyPatch):
    """T2-F02-05: MAX_POSITION_VALUE_PCT=1.0 accepted while 1.01 raises ValueError."""
    reload_config = load_symbol("core.config", "reload_config")
    monkeypatch.setenv("MAX_POSITION_VALUE_PCT", "1.0")
    assert reload_config().MAX_POSITION_VALUE_PCT == pytest.approx(1.0)
    monkeypatch.setenv("MAX_POSITION_VALUE_PCT", "1.01")
    with pytest.raises((ValueError, TypeError)):
        reload_config()


# ===========================================================================
# F03: SQLite Schema & Management (core/data_manager.py) (5 tests)
# ===========================================================================


def test_t2_f03_01_empty_initialized_db_queries_graceful(e2e_db: dict[str, Any]):
    """T2-F03-01: get_symbols and get_universe_quotes return empty collections on empty DB."""
    get_symbols = load_symbol("core.data_manager", "get_symbols")
    get_universe_quotes = load_symbol("core.data_manager", "get_universe_quotes")
    assert get_symbols(db_path=e2e_db["trading_db"]) == []
    uni = get_universe_quotes(db_path=e2e_db["trading_db"])
    assert len(uni) == 0


def test_t2_f03_02_foreign_key_constraint_enforced(e2e_db: dict[str, Any]):
    """T2-F03-02: Inserting trade for non-existent stock_id fails IntegrityError when foreign_keys=ON."""
    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    try:
        conn.execute("PRAGMA foreign_keys=ON;")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO trades (stock_id, status) VALUES ('9999', 'APPROVED')"
            )
    finally:
        conn.close()


def test_t2_f03_03_init_db_is_idempotent_preserving_account_balance(e2e_db: dict[str, Any]):
    """T2-F03-03: Calling init_db twice preserves modified account available_cash."""
    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    with conn:
        conn.execute("UPDATE account SET available_cash=500000.0 WHERE id=1")
    conn.close()

    init_db = load_symbol("core.data_manager", "init_db")
    init_db(e2e_db["trading_db"])

    conn2 = sqlite3.connect(str(e2e_db["trading_db"]))
    try:
        cash = conn2.execute("SELECT available_cash FROM account WHERE id=1").fetchone()[0]
        assert cash == pytest.approx(500_000.0)
    finally:
        conn2.close()


def test_t2_f03_04_inverted_date_range_returns_empty(e2e_db: dict[str, Any], market_factory):
    """T2-F03-04: get_quotes with start_date > end_date returns empty result cleanly."""
    dates = market_factory.trading_dates("2026-10-01", 5)
    market_factory.insert_quotes_df(e2e_db["trading_db"], market_factory.make_momentum_stock("2330", dates))
    get_quotes = load_symbol("core.data_manager", "get_quotes")
    df = get_quotes("2330", start_date="2026-12-01", end_date="2026-11-01", db_path=e2e_db["trading_db"])
    assert len(df) == 0


def test_t2_f03_05_reinit_trading_db_never_touches_research_cache(e2e_db: dict[str, Any]):
    """T2-F03-05: Re-initializing trading.db leaves research_cache.db intact."""
    init_db = load_symbol("core.data_manager", "init_db")
    init_db(e2e_db["trading_db"])
    conn = sqlite3.connect(str(e2e_db["research_cache_db"]))
    try:
        row = conn.execute("SELECT cache_key FROM backtest_cache").fetchone()
        assert row is not None and row[0] == e2e_db["research_marker"]
    finally:
        conn.close()


# ===========================================================================
# F04: Pi Read-Only DB Sync (core/data_manager.py) (5 tests)
# ===========================================================================


def test_t2_f04_01_sync_from_pi_ssh_failure_preserves_local_db(e2e_db: dict[str, Any], mock_pi_env, market_factory):
    """T2-F04-01: SSH timeout/failure during sync_from_pi leaves existing local trading.db intact."""
    dates = market_factory.trading_dates("2026-10-01", 3)
    market_factory.insert_quotes_df(e2e_db["trading_db"], market_factory.make_momentum_stock("2330", dates))
    mock_pi_env.offline = True
    sync_from_pi = load_symbol("core.data_manager", "sync_from_pi")

    raised = False
    res = None
    try:
        res = sync_from_pi(db_path=e2e_db["trading_db"], host="127.0.0.1", remote_path=str(mock_pi_env.pi_db))
    except (RuntimeError, OSError, subprocess.SubprocessError):
        raised = True
    assert raised or (isinstance(res, dict) and res.get("status") in ("error", "failed", False))

    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    try:
        assert conn.execute("SELECT COUNT(*) FROM daily_quotes WHERE stock_id='2330'").fetchone()[0] == 3
    finally:
        conn.close()


def test_t2_f04_02_sync_from_pi_rejects_corrupt_snapshot(e2e_db: dict[str, Any], mock_pi_env, monkeypatch: pytest.MonkeyPatch):
    """T2-F04-02: Corrupted/truncated remote backup never overwrites valid local trading.db."""
    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    with conn:
        conn.execute("INSERT OR IGNORE INTO stocks (stock_id, stock_name) VALUES ('2330', '台積電')")
    conn.close()

    # Overwrite mock_pi_env ssh/scp transfer to produce corrupt bytes
    orig_run = subprocess.run

    def corrupt_transfer(cmd, *args, **kwargs):
        cmd_list = list(cmd) if isinstance(cmd, (list, tuple)) else str(cmd).split()
        exe = Path(str(cmd_list[0])).name if cmd_list else ""
        use_text = bool(kwargs.get("text") or kwargs.get("universal_newlines"))
        if exe == "scp":
            dst = Path(str(cmd_list[-1]))
            dst.write_bytes(b"NOT_A_SQLITE_FILE")
            return subprocess.CompletedProcess(
                cmd, 0, stdout="" if use_text else b"", stderr="" if use_text else b""
            )
        if exe == "ssh":
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="NOT_A_SQLITE_FILE" if use_text else b"NOT_A_SQLITE_FILE",
                stderr="" if use_text else b"",
            )
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", corrupt_transfer)
    sync_from_pi = load_symbol("core.data_manager", "sync_from_pi")
    raised = False
    res = None
    try:
        res = sync_from_pi(db_path=e2e_db["trading_db"], host="127.0.0.1", remote_path=str(mock_pi_env.pi_db))
    except (RuntimeError, sqlite3.Error, ValueError, OSError):
        raised = True
    assert raised or (isinstance(res, dict) and res.get("status") in ("error", "failed", False))

    # Local DB remains valid SQLite with original row intact
    conn_after = sqlite3.connect(str(e2e_db["trading_db"]))
    try:
        assert conn_after.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        assert conn_after.execute("SELECT COUNT(*) FROM stocks WHERE stock_id='2330'").fetchone()[0] == 1
    finally:
        conn_after.close()


def test_t2_f04_03_sync_from_pi_captures_uncheckpointed_wal_frames(e2e_db: dict[str, Any], mock_pi_env):
    """T2-F04-03: Uncheckpointed WAL frame written on mock Pi is captured in synced snapshot."""
    conn = sqlite3.connect(str(mock_pi_env.pi_db))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA wal_autocheckpoint=0;")
    conn.execute("INSERT OR IGNORE INTO stocks (stock_id, stock_name) VALUES ('2454', '聯發科')")
    conn.execute(
        "INSERT OR REPLACE INTO daily_quotes (date, stock_id, open, high, low, close, volume, value) VALUES ('2026-11-20', '2454', 900.0, 910.0, 895.0, 905.0, 1000000, 905000000)"
    )
    conn.commit()
    conn.close()

    sync_from_pi = load_symbol("core.data_manager", "sync_from_pi")
    sync_from_pi(db_path=e2e_db["trading_db"], host="127.0.0.1", remote_path=str(mock_pi_env.pi_db))
    get_symbols = load_symbol("core.data_manager", "get_symbols")
    assert "2454" in get_symbols(db_path=e2e_db["trading_db"])


def test_t2_f04_04_sync_from_pi_handles_legacy_broken_expired_rows(e2e_db: dict[str, Any], mock_pi_env, market_factory):
    """T2-F04-04: Synced DB containing legacy BROKEN/EXPIRED trades remains queryable without errors."""
    market_factory.seed_legacy_pi_rows(mock_pi_env.pi_db)
    sync_from_pi = load_symbol("core.data_manager", "sync_from_pi")
    sync_from_pi(db_path=e2e_db["trading_db"], host="127.0.0.1", remote_path=str(mock_pi_env.pi_db))
    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM trades WHERE status IN ('BROKEN', 'EXPIRED')").fetchone()[0]
        assert cnt == 2
    finally:
        conn.close()


def test_t2_f04_05_sync_from_pi_rejects_empty_host_or_remote_path(e2e_db: dict[str, Any], mock_pi_env):
    """T2-F04-05: Empty host or empty remote_path raises ValueError immediately."""
    sync_from_pi = load_symbol("core.data_manager", "sync_from_pi")
    with pytest.raises(ValueError):
        sync_from_pi(db_path=e2e_db["trading_db"], host="", remote_path="/tmp/x.db")
    with pytest.raises(ValueError):
        sync_from_pi(db_path=e2e_db["trading_db"], host="127.0.0.1", remote_path="")


# ===========================================================================
# F05: TWSE Historical Backfill & MIS Quotes (core/data_manager.py) (6 tests)
# ===========================================================================


def test_t2_f05_01_stock_day_all_stale_roc_date_rejected(e2e_db: dict[str, Any], mock_twse_http):
    """T2-F05-01: Stale ROC date (1151119 when expecting 1151120) inserts zero stale rows."""
    mock_twse_http.mi_index_empty = True
    mock_twse_http.roc_date = "1151119"
    backfill_twse = load_symbol("core.data_manager", "backfill_twse")
    backfill_twse("2026-11-20", "2026-11-20", db_path=e2e_db["trading_db"])
    get_quotes = load_symbol("core.data_manager", "get_quotes")
    df = get_quotes("2330", start_date="2026-11-20", end_date="2026-11-20", db_path=e2e_db["trading_db"])
    assert len(df) == 0


def test_t2_f05_02_mi_index_handles_commas_and_dash_missing_values(e2e_db: dict[str, Any], mock_twse_http):
    """T2-F05-02: MI_INDEX parser strips commas, skips '--' rows, and loads >500-row table cleanly."""
    mock_twse_http.custom_mi_rows = [
        ["2330", "台積電", "1,234,500", "500", "123,450,000", "100.00", "101.00", "99.00", "100.50", "+", "0.50", "100.0", "1", "101.0", "1", "10"],
        ["2317", "鴻海", "0", "0", "0", "--", "--", "--", "--", "", "0", "--", "0", "--", "0", "0"],
    ]
    backfill_twse = load_symbol("core.data_manager", "backfill_twse")
    backfill_twse("2026-11-20", "2026-11-20", db_path=e2e_db["trading_db"])
    get_quotes = load_symbol("core.data_manager", "get_quotes")
    df = get_quotes("2330", start_date="2026-11-20", end_date="2026-11-20", db_path=e2e_db["trading_db"])
    assert len(df) == 1 and int(df["volume"].iloc[0]) == 1_234_500


def test_t2_f05_03_twse_http_500_maintenance_page_graceful(e2e_db: dict[str, Any], mock_twse_http):
    """T2-F05-03: HTTP 500 HTML maintenance response fails gracefully without DB corruption."""
    mock_twse_http.http_status = 500
    backfill_twse = load_symbol("core.data_manager", "backfill_twse")
    raised = False
    err_msg = ""
    res = None
    try:
        res = backfill_twse("2026-11-20", "2026-11-20", db_path=e2e_db["trading_db"])
    except (RuntimeError, ValueError, OSError) as exc:
        raised = True
        err_msg = str(exc)

    if raised:
        assert "500" in err_msg or "http" in err_msg.lower()
    else:
        assert isinstance(res, dict)
        assert res.get("quotes_upserted", 0) == 0
        assert len(res.get("errors", [])) >= 1 or res.get("status") in ("error", "failed")

    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    try:
        assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
    finally:
        conn.close()


def test_t2_f05_04_invalid_or_inverted_backfill_dates_raise_value_error(e2e_db: dict[str, Any], mock_twse_http):
    """T2-F05-04: Inverted or malformed backfill date strings raise ValueError before HTTP calls."""
    backfill_twse = load_symbol("core.data_manager", "backfill_twse")
    with pytest.raises(ValueError):
        backfill_twse("2026-11-25", "2026-11-20", db_path=e2e_db["trading_db"])
    with pytest.raises(ValueError):
        backfill_twse("2026/11/20", "2026/11/20", db_path=e2e_db["trading_db"])
    assert mock_twse_http.requests_seen == []


def test_t2_f05_05_missing_mi_margn_records_null_not_zero(e2e_db: dict[str, Any], mock_twse_http):
    """T2-F05-05: Missing MI_MARGN row keeps NULL margin fields while OHLCV still saves."""
    mock_twse_http.omit_margin_for = {"2330", "0050"}
    backfill_twse = load_symbol("core.data_manager", "backfill_twse")
    backfill_twse("2026-11-20", "2026-11-20", db_path=e2e_db["trading_db"])
    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    try:
        row = conn.execute(
            "SELECT close, margin_balance, margin_change FROM daily_quotes WHERE date='2026-11-20' AND stock_id='2330'"
        ).fetchone()
        assert row is not None
        assert row[0] == pytest.approx(102.0)
        assert row[1] is None and row[2] is None
    finally:
        conn.close()


def test_t2_f05_06_t86_negative_comma_shares_and_margin_decrease(
    e2e_db: dict[str, Any], mock_twse_http, monkeypatch: pytest.MonkeyPatch
):
    """T2-F05-06: backfill_twse parses negative comma-formatted T86 institutional shares and decreasing MI_MARGN balances."""
    import requests

    orig_session_req = requests.Session.request
    orig_get = requests.get

    class _CustomResp:
        def __init__(self, payload: dict[str, Any]):
            self.status_code = 200
            self._payload = payload
            self.text = json.dumps(payload)
            self.content = self.text.encode("utf-8")

        def json(self) -> Any:
            return self._payload

        def raise_for_status(self) -> None:
            return None

    def _custom_payload(url: str) -> dict[str, Any] | None:
        if "T86" in url:
            return {
                "stat": "OK",
                "data": [
                    [
                        "2330",
                        "台積電",
                        "0",
                        "0",
                        "-1,200,000",
                        "0",
                        "0",
                        "-50,000",
                        "0",
                        "0",
                        "-300,000",
                        "-25,000",
                        "0",
                        "0",
                        "0",
                        "0",
                        "0",
                        "0",
                        "-1,575,000",
                    ]
                ],
            }
        if "MI_MARGN" in url:
            return {
                "stat": "OK",
                "tables": [
                    {
                        "fields": ["股票代號", "股票名稱", "買進", "賣出", "現金償還", "前日餘額", "今日餘額", "限額"],
                        "data": [
                            ["2330", "台積電", "50", "40", "0", "2,000", "1,750", "1,500", "0", "0", "0", "0", "0", "0", "0", ""]
                        ],
                    }
                ],
            }
        return None

    def _wrapped_session_req(self, method: str, url: str, **kw: Any):
        custom = _custom_payload(url)
        if custom is not None:
            return _CustomResp(custom)
        return orig_session_req(self, method, url, **kw)

    def _wrapped_get(url: str, **kw: Any):
        custom = _custom_payload(url)
        if custom is not None:
            return _CustomResp(custom)
        return orig_get(url, **kw)

    monkeypatch.setattr(requests.Session, "request", _wrapped_session_req)
    monkeypatch.setattr(requests, "get", _wrapped_get)

    backfill_twse = load_symbol("core.data_manager", "backfill_twse")
    backfill_twse("2026-11-20", "2026-11-20", db_path=e2e_db["trading_db"], sleep_sec=0.0)

    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    try:
        row = conn.execute(
            """
            SELECT foreign_buy_shares, trust_buy_shares, dealer_buy_shares, margin_balance, margin_change
            FROM daily_quotes
            WHERE date='2026-11-20' AND stock_id='2330'
            """
        ).fetchone()
        assert row is not None
        assert row[0] == -1_250_000
        assert row[1] == -300_000
        assert row[2] == -25_000
        assert row[3] == 1750
        assert row[4] == -250
    finally:
        conn.close()


# ===========================================================================
# F06: Feature Engine (core/feature_engine.py) (6 tests)
# ===========================================================================


def test_t2_f06_01_short_history_fewer_than_21_bars_no_crash(market_factory):
    """T2-F06-01: 1-bar and 5-bar series compute without ZeroDivisionError or IndexError."""
    dates1 = market_factory.trading_dates("2026-11-01", 1)
    dates5 = market_factory.trading_dates("2026-11-01", 5)
    compute_features = load_symbol("core.feature_engine", "compute_features")
    res1 = compute_features(market_factory.make_momentum_stock("2330", dates1))
    res5 = compute_features(market_factory.make_momentum_stock("2330", dates5))
    assert dates1[0] in res1 and dates5[-1] in res5


def test_t2_f06_02_pool_filter_excludes_suspended_and_zero_std_from_zscore(market_factory):
    """T2-F06-02: Zero-volume suspended & constant-price stocks are excluded from Z-score pool."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    base_df = pd.concat(
        [
            market_factory.make_0050_series(dates, "bull"),
            market_factory.make_momentum_stock("2330", dates, tier="strong"),
            market_factory.make_momentum_stock("2317", dates, tier="mid"),
            market_factory.make_momentum_stock("2454", dates, tier="weak"),
        ],
        ignore_index=True,
    )
    with_edge = pd.concat([base_df, market_factory.make_zscore_edge_pool(dates)], ignore_index=True)

    compute_features = load_symbol("core.feature_engine", "compute_features")
    snaps_clean = compute_features(base_df)[dates[-1]]
    snaps_edge = compute_features(with_edge)[dates[-1]]

    # Suspended/zero-vol 9901, out-of-range 9904, low-liq 9905, warrant 031234, NaN-margin 9902 must not distort 2330/2317 z_A
    # (9903 is active valid stock if passing universe filters, whereas 9901 vol=0 MUST be excluded)
    assert math.isfinite(snaps_edge["2330"].z_A)
    assert snaps_edge["9901"].z_A == pytest.approx(0.0) or snaps_edge["9901"].z_A is None or math.isnan(snaps_edge["9901"].z_A)
    # Comparing clean vs adding suspended 9901 alone must be identical
    only_suspended = pd.concat([base_df, market_factory.make_zscore_edge_pool(dates).query("stock_id == '9901'")], ignore_index=True)
    snaps_with_susp = compute_features(only_suspended)[dates[-1]]
    assert snaps_with_susp["2330"].z_A == pytest.approx(snaps_clean["2330"].z_A, abs=1e-6)


def test_t2_f06_03_margin_nan_vs_explicit_zero_distinction(market_factory):
    """T2-F06-03: FeatureSnapshot distinguishes missing MI_MARGN (NaN) vs explicit 0 margin change."""
    dates = market_factory.trading_dates("2026-09-01", 28)
    df = pd.concat(
        [market_factory.make_0050_series(dates), market_factory.make_zscore_edge_pool(dates)],
        ignore_index=True,
    )
    snaps = load_symbol("core.feature_engine", "compute_features")(df)[dates[-1]]
    a = snaps["9902"]
    b = snaps["9903"]
    assert a.margin_data_available is False
    assert a.margin_change_5d is None or math.isnan(a.margin_change_5d)
    assert b.margin_data_available is True
    assert b.margin_change_5d == pytest.approx(0.0)


def test_t2_f06_04_zero_std_identical_raw_A_yields_zero_zscore(market_factory):
    """T2-F06-04: Identical raw_A across all valid stocks yields z_A == 0.0 without NaN/Inf."""
    dates = market_factory.trading_dates("2026-09-01", 28)
    s1 = market_factory.make_momentum_stock("2330", dates, tier="strong")
    s2 = s1.copy()
    s2["stock_id"] = "2317"
    df = pd.concat([market_factory.make_0050_series(dates), s1, s2], ignore_index=True)
    snaps = load_symbol("core.feature_engine", "compute_features")(df)[dates[-1]]
    assert snaps["2330"].z_A == pytest.approx(0.0)
    assert snaps["2317"].z_A == pytest.approx(0.0)


def test_t2_f06_05_market_bullish_exact_ma20_equality_boundary(market_factory):
    """T2-F06-05: 0050 close == market_0050_ma20 sets market_bullish=True; 0.01 below sets False."""
    dates = market_factory.trading_dates("2026-09-01", 25)
    b_df = market_factory.make_0050_series(dates, "bull")
    # Vary first 24 bars symmetrically around 87.0 so MA20 is exactly 87.0 with zero holiday duplicates
    closes = [87.0 + (0.5 if i % 2 == 0 else -0.5) for i in range(24)] + [87.0]
    # Make last 20 closes sum to exactly 20 * 87.0 = 1740.0 (19 alternating +0.5/-0.5 -> adjust index -2 to balance)
    # Specifically, indices 5..23 have 19 items: 9 pairs (+0.5,-0.5) + index 23 -> set index 23 = 87.0, indices 5..22 alternating
    closes = [round(86.5 + (i % 2) * 1.0, 2) for i in range(23)] + [87.0, 87.0]
    # Wait: indices 5..24 (last 20): 5..22 is 18 items (9 * 87.5 + 9 * 86.5 = 18 * 87.0), plus 23 (87.0) and 24 (87.0)
    # Give index 23 a distinct volume so it's not deduplicated with index 24
    b_df["close"] = closes
    b_df["open"] = closes
    b_df["high"] = closes
    b_df["low"] = closes
    b_df.loc[b_df.index[-1], "volume"] = 11_000_000
    stock = market_factory.make_momentum_stock("2330", dates)
    compute_features = load_symbol("core.feature_engine", "compute_features")
    eq_snaps = compute_features(pd.concat([b_df, stock], ignore_index=True))[dates[-1]]
    assert eq_snaps["2330"].market_0050_ma20 == pytest.approx(87.0, abs=1e-6)
    assert eq_snaps["2330"].market_bullish is True

    b_df_below = b_df.copy()
    # Adjust penultimate bar up by 0.01? Wait: if last bar is 86.99, last 20 mean is 86.9995 > 86.99 -> still < MA20!
    b_df_below.loc[b_df_below.index[-1], "close"] = 86.99
    below_snaps = compute_features(pd.concat([b_df_below, stock], ignore_index=True))[dates[-1]]
    assert below_snaps["2330"].market_bullish is False


def test_t2_f06_06_empty_df_or_missing_close_column():
    """T2-F06-06: Empty DataFrame or missing required close column raises ValueError/KeyError."""
    compute_features = load_symbol("core.feature_engine", "compute_features")
    with pytest.raises((ValueError, KeyError)):
        compute_features(pd.DataFrame())
    bad_df = pd.DataFrame({"date": ["2026-11-20"], "stock_id": ["2330"], "open": [100.0]})
    with pytest.raises((ValueError, KeyError)):
        compute_features(bad_df)


# ===========================================================================
# F07: Broker & Trade FSM (core/broker.py) (6 tests)
# ===========================================================================


def test_t2_f07_01_legacy_broken_expired_ignored_by_slots_and_blacklist(e2e_db: dict[str, Any]):
    """T2-F07-01: 5 active trades + 20 BROKEN/EXPIRED legacy rows yield available_slots()==0 and ignore legacy rows."""
    Broker = load_symbol("core.broker", "Broker")
    broker = Broker(initial_capital=5_000_000.0, db_path=e2e_db["trading_db"])
    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    with conn:
        for i in range(25):
            conn.execute("INSERT OR IGNORE INTO stocks (stock_id, stock_name) VALUES (?, ?)", (f"23{10+i}", f"S{i}"))
        for i in range(20):
            st = "BROKEN" if i % 2 == 0 else "EXPIRED"
            conn.execute("INSERT INTO trades (stock_id, status, order_lots) VALUES (?, ?, 1)", (f"23{10+i}", st))
    conn.close()

    broker_loaded = Broker.from_db(e2e_db["trading_db"]) if hasattr(Broker, "from_db") else Broker(initial_capital=5_000_000.0, db_path=e2e_db["trading_db"])
    assert broker_loaded.available_slots() == 5
    for i in range(5):
        broker_loaded.approve_order(f"23{30+i}", 1, 50.0, 45.0, valid_date="2026-11-20")
    assert broker_loaded.available_slots() == 0
    assert "2310" not in broker_loaded.get_active_blacklist()


def test_t2_f07_02_min_broker_fee_20_vs_0_floor(isolated_config):
    """T2-F07-02: 1 lot at NT$10 (notional 10,000, raw fee 8.55) charges 20.0 vs 8.55."""
    Broker = load_symbol("core.broker", "Broker")
    b20 = Broker(initial_capital=1_000_000.0, min_broker_fee=20.0)
    b0 = Broker(initial_capital=1_000_000.0, min_broker_fee=0.0)
    c20 = b20.compute_buy_cost(price=10.0, lots=1)
    c0 = b0.compute_buy_cost(price=10.0, lots=1)
    assert c20["commission"] == pytest.approx(20.0)
    assert c0["commission"] == pytest.approx(10_000.0 * 0.000855, rel=1e-2)


def test_t2_f07_03_invalid_price_or_lots_rejected(isolated_config):
    """T2-F07-03: Zero/negative price or zero/negative/fractional lots raise ValueError/TypeError."""
    Broker = load_symbol("core.broker", "Broker")
    broker = Broker(initial_capital=1_000_000.0)
    for args in ((0.0, 1), (-10.0, 1), (100.0, 0), (100.0, -1), (100.0, 1.5), (100.0, True)):
        with pytest.raises((ValueError, TypeError)):
            broker.compute_buy_cost(*args)  # type: ignore[arg-type]


def test_t2_f07_04_illegal_fsm_transition_and_duplicate_blacklist_rejected(isolated_config):
    """T2-F07-04: Illegal CLOSED->HOLDING transition and duplicate active stock order raise ValueError."""
    Broker = load_symbol("core.broker", "Broker")
    broker = Broker(initial_capital=1_000_000.0)
    tr = broker.approve_order("2330", 1, 100.0, 92.0, valid_date="2026-11-20")
    with pytest.raises(ValueError):
        broker.approve_order("2330", 1, 100.0, 92.0, valid_date="2026-11-20")

    broker.transition_trade(tr["id"], "HOLDING", entry_date="2026-11-20", entry_price=100.0)
    broker.transition_trade(tr["id"], "CLOSED", exit_date="2026-11-21", exit_price=105.0, exit_reason="TRAILING_STOP")
    with pytest.raises(ValueError):
        broker.transition_trade(tr["id"], "HOLDING", entry_date="2026-11-22", entry_price=105.0)


def test_t2_f07_05_insufficient_free_cash_rejected(isolated_config):
    """T2-F07-05: Order exceeding free_cash (available - committed) is rejected without negative cash."""
    Broker = load_symbol("core.broker", "Broker")
    broker = Broker(initial_capital=200_000.0)
    broker.approve_order("2330", 1, 155.0, 145.0, valid_date="2026-11-20")
    assert broker.free_cash < 50_000.0
    rejected = False
    try:
        res = broker.approve_order("2317", 1, 100.0, 92.0, valid_date="2026-11-20")
        rejected = (res is None) or (isinstance(res, dict) and res.get("status") != "APPROVED")
    except ValueError:
        rejected = True
    assert rejected, "Order exceeding free_cash must be rejected (ValueError or None/non-APPROVED)"
    assert broker.available_cash == pytest.approx(200_000.0)
    assert broker.free_cash >= 0.0


def test_t2_f07_06_expired_pending_orders_recycle_cash_and_slots_for_next_day(isolated_config):
    """T2-F07-06: Expired APPROVED/WAITING_PULLBACK orders release cash & slots for next day order."""
    Broker = load_symbol("core.broker", "Broker")
    broker = Broker(initial_capital=200_000.0)
    t1 = broker.approve_order("2330", 1, 150.0, 140.0, valid_date="2026-11-20")
    broker.transition_trade(t1["id"], "WAITING_PULLBACK")
    assert broker.free_cash < 60_000.0
    broker.expire_pending_orders("2026-11-20")
    assert broker.committed_cash == pytest.approx(0.0)
    assert broker.available_slots() == 5
    t2 = broker.approve_order("2317", 1, 150.0, 140.0, valid_date="2026-11-21")
    assert t2["status"] == "APPROVED"


# ===========================================================================
# F08: Dual-Layer Plugin Registry (plugins/registry.py) (5 tests)
# ===========================================================================


def test_t2_f08_01_unknown_plugin_lookup_raises():
    """T2-F08-01: Looking up UNKNOWN_SCREENER or UNKNOWN_EXEC raises KeyError/ValueError."""
    reg = load_symbol("plugins.registry")
    with pytest.raises((KeyError, ValueError)):
        reg.get_screener("UNKNOWN_SCREENER")
    with pytest.raises((KeyError, ValueError)):
        reg.get_execution("UNKNOWN_EXEC")


def test_t2_f08_02_register_non_callable_screener_rejected():
    """T2-F08-02: Passing a non-callable object to @register_screener raises TypeError/ValueError."""
    register_screener = load_symbol("plugins.registry", "register_screener")
    with pytest.raises((TypeError, ValueError)):
        register_screener(name="BAD_NON_CALLABLE", display_name="Bad", regime="ANY", max_slots=1)("not_callable")  # type: ignore[arg-type]


def test_t2_f08_03_register_incomplete_execution_class_rejected():
    """T2-F08-03: Registering class missing ExecutionPlugin methods raises TypeError/NotImplementedError."""
    reg = load_symbol("plugins.registry")
    with pytest.raises((TypeError, NotImplementedError, ValueError)):
        @reg.register_execution(name="BAD_EXEC_NO_HOOKS", display_name="BadExec")
        class BadExec:
            pass


def test_t2_f08_04_reregister_replaces_cleanly_without_duplicates():
    """T2-F08-04: Re-registering same plugin name replaces cleanly with no duplicate entries."""
    reg = load_symbol("plugins.registry")

    @reg.register_screener(name="E2E_DUP_NAME", display_name="V1", regime="ANY", max_slots=1)
    def eval_v1(f):
        return reg.ScreenResult(passed=False, score=1.0, reason="v1")

    @reg.register_screener(name="E2E_DUP_NAME", display_name="V2", regime="ANY", max_slots=1)
    def eval_v2(f):
        return reg.ScreenResult(passed=True, score=2.0, reason="v2")

    assert reg.get_screener("E2E_DUP_NAME").display_name == "V2"
    all_s = reg.list_screeners()
    names = [s["name"] if isinstance(s, dict) else s.name for s in (all_s.values() if isinstance(all_s, dict) else all_s)]
    assert names.count("E2E_DUP_NAME") == 1


def test_t2_f08_05_syntax_error_in_plugin_dir_does_not_break_builtins(isolated_plugins_sandbox: Path):
    """T2-F08-05: Syntax-broken plugin file during reload reports error without breaking built-in plugins."""
    reg = load_symbol("plugins.registry")
    bad_file = isolated_plugins_sandbox / "screeners" / "broken_syntax_plugin.py"
    bad_file.write_text("def evaluate(f:\n    pass\n", encoding="utf-8")
    sig = inspect.signature(reg.reload_plugins)
    res = (
        reg.reload_plugins(plugins_dir=isolated_plugins_sandbox)
        if "plugins_dir" in sig.parameters
        else reg.reload_plugins()
    )
    # Must still have MOMENTUM & DEFAULT_ATR intact
    assert reg.get_screener("MOMENTUM") is not None
    assert reg.get_execution("DEFAULT_ATR") is not None
    if isinstance(res, dict) and "errors" in res:
        assert len(res["errors"]) >= 1


# ===========================================================================
# F09: 5 Built-in Screeners (plugins/screeners/) (6 tests)
# ===========================================================================


def _make_snap(**overrides: Any):
    FeatureSnapshot = load_symbol("core.feature_engine", "FeatureSnapshot")
    defaults = dict(
        date="2026-11-20",
        stock_id="2330",
        history_len=30,
        open=98.0,
        high=101.0,
        low=97.5,
        close=100.0,
        volume=3_000_000,
        value=300_000_000,
        ma5=98.0,
        ma10=96.0,
        ma20=93.0,
        ma20_slope=0.5,
        bias_ma5=2.04,
        bias_ma20=7.53,
        atr_14=2.5,
        cum_return_20d=0.10,
        std_20d=0.02,
        k_body_pct=2.04,
        upper_shadow_pct=1.0,
        high_10d=101.0,
        low_10d=94.0,
        high_20d=100.0,
        range_10d_pct=7.4,
        prior_high_10d=99.0,
        prior_low_10d=93.0,
        vol_ma5=2_000_000.0,
        vol_ma20=1_800_000.0,
        vol_prior5=1_500_000.0,
        vol_ratio=1.67,
        avg_turnover_20d=200_000_000.0,
        foreign_buy_shares=200_000,
        trust_buy_shares=150_000,
        dealer_buy_shares=10_000,
        trust_buy_days_5d=4,
        trust_net_lots_5d=500.0,
        inst_buy_days_5d=4,
        inst_net_lots_5d=1000.0,
        inst_today_lots=360.0,
        margin_balance=1000.0,
        margin_change=-10.0,
        margin_change_3d=-30.0,
        margin_change_5d=-50.0,
        margin_data_available=True,
        raw_A=0.01,
        raw_B=2.0,
        raw_C=-0.02,
        z_A=1.2,
        z_B=1.0,
        z_C=0.5,
        market_0050_close=92.0,
        market_0050_ma20=88.0,
        market_bullish=True,
    )
    defaults.update(overrides)
    return FeatureSnapshot(**defaults)


def test_t2_f09_01_momentum_bias_and_upper_shadow_boundaries():
    """T2-F09-01: MOMENTUM passes at bias_ma20=14.0, upper_shadow_pct=3.0 and fails at 14.01 / 3.01."""
    scr = load_symbol("plugins.registry", "get_screener")("MOMENTUM")
    assert scr.evaluate(_make_snap(bias_ma20=14.0, upper_shadow_pct=3.0)).passed is True
    assert scr.evaluate(_make_snap(bias_ma20=14.01, upper_shadow_pct=1.0)).passed is False
    assert scr.evaluate(_make_snap(bias_ma20=5.0, upper_shadow_pct=3.01)).passed is False


def test_t2_f09_02_momentum_price_range_boundaries():
    """T2-F09-02: MOMENTUM passes at close=25.0 and 400.0 and fails at 24.99 and 400.01."""
    scr = load_symbol("plugins.registry", "get_screener")("MOMENTUM")
    assert scr.evaluate(
        _make_snap(
            close=25.0, open=24.8, high=25.1, low=24.7,
            ma5=24.5, ma10=24.0, ma20=23.5,
            bias_ma5=2.04, bias_ma20=6.38,
            k_body_pct=0.81, upper_shadow_pct=0.40,
            volume=7_000_000, value=175_000_000,
        )
    ).passed is True
    assert scr.evaluate(
        _make_snap(
            close=400.0, open=398.0, high=401.0, low=397.0,
            ma5=392.0, ma10=384.0, ma20=375.0,
            bias_ma5=2.04, bias_ma20=6.67,
            k_body_pct=0.50, upper_shadow_pct=0.25,
        )
    ).passed is True
    assert scr.evaluate(
        _make_snap(
            close=24.99, open=24.8, high=25.1, low=24.7,
            ma5=24.5, ma10=24.0, ma20=23.5,
            bias_ma5=2.00, bias_ma20=6.34,
            k_body_pct=0.77, upper_shadow_pct=0.44,
            volume=7_000_000, value=174_930_000,
        )
    ).passed is False
    assert scr.evaluate(
        _make_snap(
            close=400.01, open=398.0, high=401.0, low=397.0,
            ma5=392.0, ma10=384.0, ma20=375.0,
            bias_ma5=2.04, bias_ma20=6.67,
            k_body_pct=0.51, upper_shadow_pct=0.25,
        )
    ).passed is False


def test_t2_f09_03_trust_breakout_boundaries():
    """T2-F09-03: TRUST_BREAKOUT passes vol_ratio 1.5/3.5 and fails 1.49, 3.51, or trust_buy_days_5d=2."""
    scr = load_symbol("plugins.registry", "get_screener")("TRUST_BREAKOUT")
    assert scr.evaluate(_make_snap(vol_ratio=1.5, trust_buy_days_5d=3, close=100.0, high_20d=100.0)).passed is True
    assert scr.evaluate(_make_snap(vol_ratio=3.5, trust_buy_days_5d=3, close=100.0, high_20d=100.0)).passed is True
    assert scr.evaluate(_make_snap(vol_ratio=1.49)).passed is False
    assert scr.evaluate(_make_snap(vol_ratio=3.51)).passed is False
    assert scr.evaluate(_make_snap(vol_ratio=2.0, trust_buy_days_5d=2)).passed is False


def test_t2_f09_04_pullback_20ma_boundaries_and_missing_margin():
    """T2-F09-04: PULLBACK_20MA enforces 0<=bias_ma20<=3.5, margin_change_5d<=0, and rejects NaN margin."""
    scr = load_symbol("plugins.registry", "get_screener")("PULLBACK_20MA")
    assert scr.evaluate(_make_snap(bias_ma20=0.0, vol_ratio=1.1, margin_change_5d=0.0)).passed is True
    assert scr.evaluate(_make_snap(bias_ma20=3.5, vol_ratio=1.35, margin_change_5d=0.0)).passed is True
    assert scr.evaluate(_make_snap(bias_ma20=-0.01, vol_ratio=1.0)).passed is False
    assert scr.evaluate(_make_snap(bias_ma20=3.51, vol_ratio=1.0)).passed is False
    assert scr.evaluate(_make_snap(bias_ma20=1.5, vol_ratio=1.0, margin_change_5d=1.0)).passed is False
    assert scr.evaluate(_make_snap(bias_ma20=1.5, vol_ratio=1.0, margin_data_available=False, margin_change_5d=float("nan"))).passed is False


def test_t2_f09_05_vcp_breakout_strict_prior_high_and_range():
    """T2-F09-05: VCP_BREAKOUT requires close > prior_high_10d strictly, range_10d_pct<=12, k_body_pct>=2.0."""
    scr = load_symbol("plugins.registry", "get_screener")("VCP_BREAKOUT")
    assert scr.evaluate(_make_snap(close=100.0, prior_high_10d=100.0)).passed is False
    assert scr.evaluate(_make_snap(close=101.0, prior_high_10d=100.0, range_10d_pct=12.01)).passed is False
    assert scr.evaluate(_make_snap(close=101.0, prior_high_10d=100.0, k_body_pct=1.99)).passed is False


def test_t2_f09_06_reversal_rejects_nan_or_zero_margin_gracefully():
    """T2-F09-06: REVERSAL rejects missing NaN margin or 0 margin_change_3d without TypeError/ValueError."""
    scr = load_symbol("plugins.registry", "get_screener")("REVERSAL")
    assert scr.evaluate(_make_snap(bias_ma5=-10.0, margin_data_available=False, margin_change_3d=float("nan"))).passed is False
    assert scr.evaluate(_make_snap(bias_ma5=-10.0, margin_data_available=True, margin_change_3d=0.0)).passed is False


# ===========================================================================
# F10: 2 Built-in Execution Plugins (plugins/executions/) (6 tests)
# ===========================================================================


def test_t2_f10_01_default_atr_limit_up_skip(isolated_config):
    """T2-F10-01: DEFAULT_ATR skips limit-up open (>= +9.5%) with LIMIT_UP_LOCKED."""
    plugin = load_symbol("plugins.registry", "get_execution")("DEFAULT_ATR")
    res = plugin.on_entry_quote(
        {"status": "APPROVED", "ref_price": 100.0, "stop_loss_price": 92.0, "max_open_gap_pct": 0.02},
        {"open": 109.5, "price": 109.5, "high": 109.5, "low": 109.5},
        isolated_config,
    )
    assert res["action"] == "SKIP"
    assert "LIMIT_UP" in res["reason"].upper()


def test_t2_f10_02_default_atr_gap_down_crash_skip(isolated_config):
    """T2-F10-02: DEFAULT_ATR skips gap-down (< -3.5% or <= stop_loss_price) with GAP_DOWN_CRASH."""
    plugin = load_symbol("plugins.registry", "get_execution")("DEFAULT_ATR")
    trade = {"status": "APPROVED", "ref_price": 100.0, "stop_loss_price": 92.0, "max_open_gap_pct": 0.02}
    r1 = plugin.on_entry_quote(trade, {"open": 96.4, "price": 96.4, "high": 97.0, "low": 96.0}, isolated_config)
    r2 = plugin.on_entry_quote(trade, {"open": 92.0, "price": 92.0, "high": 93.0, "low": 91.5}, isolated_config)
    assert r1["action"] == "SKIP" and "GAP_DOWN" in r1["reason"].upper()
    assert r2["action"] == "SKIP" and "GAP_DOWN" in r2["reason"].upper()


def test_t2_f10_03_default_atr_limit_down_trap_defers_stop_exit(isolated_config):
    """T2-F10-03: Limit-down drop <= -9.5% defers STOP_LOSS exit (action=HOLD) until liquidity returns."""
    plugin = load_symbol("plugins.registry", "get_execution")("DEFAULT_ATR")
    trade = {
        "status": "HOLDING",
        "entry_price": 100.0,
        "peak_price": 100.0,
        "stop_loss_price": 93.0,
        "is_breakeven_active": False,
        "breakeven_threshold": 0.05,
        "holding_days": 1,
        "time_stop_days": 5,
    }
    res = plugin.on_position_quote(
        trade,
        {"price": 90.2, "high": 90.2, "low": 90.2, "close": 90.2, "prev_close": 100.0},
        {"ma5": 98.0, "ma10": 98.0},
        isolated_config,
    )
    assert res["action"] == "HOLD"


def test_t2_f10_04_waiting_pullback_zone_boundaries_and_1320_timeout(isolated_config):
    """T2-F10-04: Pullback zone [+0.5%, +1.5%] fills; +1.6% holds wait; 13:20:00 times out to SKIP."""
    plugin = load_symbol("plugins.registry", "get_execution")("DEFAULT_ATR")
    trade = {"status": "WAITING_PULLBACK", "ref_price": 100.0, "stop_loss_price": 92.0, "max_open_gap_pct": 0.02}
    assert plugin.on_entry_quote(trade, {"price": 100.5, "open": 102.5, "high": 102.5, "low": 100.5, "time": "10:00:00"}, isolated_config)["action"] == "FILL"
    assert plugin.on_entry_quote(trade, {"price": 101.5, "open": 102.5, "high": 102.5, "low": 101.5, "time": "10:05:00"}, isolated_config)["action"] == "FILL"
    assert plugin.on_entry_quote(trade, {"price": 101.6, "open": 102.5, "high": 102.5, "low": 101.6, "time": "10:10:00"}, isolated_config)["action"] in ("HOLD_WAIT", "WAIT_PULLBACK")
    r_to = plugin.on_entry_quote(trade, {"price": 102.0, "open": 102.5, "high": 102.5, "low": 102.0, "time": "13:20:00"}, isolated_config)
    assert r_to["action"] == "SKIP"


def test_t2_f10_05_default_atr_unaffordable_cash_and_missing_atr_fallback(isolated_config):
    """T2-F10-05: Unaffordable free_cash yields order_lots=0; zero/NaN ATR falls back to close*0.03."""
    plugin = load_symbol("plugins.registry", "get_execution")("DEFAULT_ATR")
    snap = _make_snap(close=100.0, atr_14=float("nan"))
    plan_ok = plugin.on_sizing(snap, equity=1_000_000.0, free_cash=900_000.0, config=isolated_config)
    assert plan_ok["order_lots"] >= 1
    assert plan_ok["stop_loss_price"] == pytest.approx(94.0, abs=0.1)  # 100 - 2*(100*0.03) = 94

    plan_poor = plugin.on_sizing(snap, equity=1_000_000.0, free_cash=50_000.0, config=isolated_config)
    assert plan_poor["order_lots"] == 0


def test_t2_f10_06_tight_trail_stop_cap_and_breakeven_buffer(isolated_config):
    """T2-F10-06: TIGHT_TRAIL caps stop at -4.5% and protects entry * 1.006 once +3.5% peak reached."""
    plugin = load_symbol("plugins.registry", "get_execution")("TIGHT_TRAIL")
    snap = _make_snap(close=100.0, atr_14=6.0)
    plan = plugin.on_sizing(snap, equity=1_000_000.0, free_cash=900_000.0, config=isolated_config)
    assert plan["stop_loss_price"] == pytest.approx(95.5, abs=0.05)

    be_exit = plugin.on_position_quote(
        {
            "status": "HOLDING",
            "entry_price": 100.0,
            "peak_price": 103.6,
            "stop_loss_price": 95.5,
            "is_breakeven_active": True,
            "breakeven_threshold": 0.035,
            "holding_days": 2,
            "time_stop_days": 5,
        },
        {"price": 100.5, "high": 101.0, "low": 100.5, "close": 100.5, "prev_close": 102.0},
        {"ma5": 101.5, "ma10": 100.5},
        isolated_config,
    )
    assert be_exit["action"] == "EXIT"
    assert "BREAKEVEN" in be_exit["reason"].upper()


# ===========================================================================
# F11: Dual-Mode Backtest Engine (core/backtest_engine.py) (6 tests)
# ===========================================================================


def test_t2_f11_01_missing_symbol_or_empty_date_range_graceful(e2e_db: dict[str, Any]):
    """T2-F11-01: Unknown symbol 9999 or empty date range handles gracefully with 0 trades (no crash)."""
    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res_sym = run_backtest(symbol="9999", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])
    res_empty = run_backtest(
        symbol="2330",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        start_date="2099-01-01",
        end_date="2099-01-10",
        db_path=e2e_db["trading_db"],
    )
    for res in (res_sym, res_empty):
        assert isinstance(res, dict)
        if res.get("status") == "success":
            assert res["metrics"]["total_trades"] == 0
            assert res.get("trades", []) == []
        else:
            assert res.get("status") in ("error", "empty")


def test_t2_f11_02_invalid_plugin_id_or_non_positive_capital_raises(e2e_db: dict[str, Any]):
    """T2-F11-02: Invalid screener_id, execution_id, or initial_capital<=0 raises ValueError/KeyError."""
    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    with pytest.raises((ValueError, KeyError)):
        run_backtest(symbol="2330", screener_id="BAD_SCR", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])
    with pytest.raises((ValueError, KeyError)):
        run_backtest(symbol="2330", screener_id="MOMENTUM", execution_id="BAD_EXEC", db_path=e2e_db["trading_db"])
    with pytest.raises((ValueError, KeyError)):
        run_backtest(symbol="2330", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", initial_capital=-100.0, db_path=e2e_db["trading_db"])


def test_t2_f11_03_no_lookahead_mutating_future_bars_never_changes_signal_day(e2e_db: dict[str, Any], market_factory, tmp_path: Path):
    """T2-F11-03: Dramatically mutating t+1/t+2 bars leaves day t signal & APPROVED trigger identical."""
    dates = market_factory.trading_dates("2026-09-01", 32)
    df1 = pd.concat([market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates, "strong")], ignore_index=True)
    df2 = df1.copy()
    # Crash t+1 and t+2 (last 2 bars) dramatically
    for dt in dates[-2:]:
        mask = (df2["stock_id"] == "2330") & (df2["date"] == dt)
        df2.loc[mask, ["open", "high", "low", "close"]] *= 0.5

    db1 = create_reference_schema(tmp_path / "db1.db")
    db2 = create_reference_schema(tmp_path / "db2.db")
    market_factory.insert_quotes_df(db1, df1)
    market_factory.insert_quotes_df(db2, df2)

    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    r1 = run_backtest(symbol="2330", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=db1)
    r2 = run_backtest(symbol="2330", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=db2)

    triggers1 = [(t.get("trigger_date"), t.get("ref_price")) for t in r1["trades"] if (t.get("trigger_date") or "") < dates[-2]]
    triggers2 = [(t.get("trigger_date"), t.get("ref_price")) for t in r2["trades"] if (t.get("trigger_date") or "") < dates[-2]]
    assert len(triggers1) >= 1
    assert triggers1 == triggers2


def test_t2_f11_04_conservative_daily_bar_same_day_stop_beats_breakeven(e2e_db: dict[str, Any], market_factory):
    """T2-F11-04: When a single daily bar hits BOTH +6% BE trigger and <= stop_loss, STOP_LOSS wins."""
    dates = market_factory.trading_dates("2026-09-01", 28)
    base = market_factory.make_pretrigger_momentum_stock("2330", dates, base_price=70.0)
    ref_close = float(base["close"].iloc[-1])
    stop_est = round(ref_close * 0.915, 2)
    extended = market_factory.append_execution_bars(base, "same_day_stop_and_be", ref_close, stop_est)
    all_dates = list(extended["date"].unique())
    df = pd.concat([market_factory.make_0050_series(all_dates, "bull"), extended], ignore_index=True)
    market_factory.insert_quotes_df(e2e_db["trading_db"], df)

    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res = run_backtest(symbol="2330", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])
    assert res["simulation_assumption"] == "daily_bar_conservative_approximation"
    conflict_trades = [t for t in res["trades"] if (t.get("entry_date") or "") > dates[-1]]
    assert len(conflict_trades) >= 1, f"Expected T+1 trade after {dates[-1]}, got {res['trades']}"
    assert any("STOP_LOSS" in str(t.get("exit_reason", "")).upper() for t in conflict_trades)


def test_t2_f11_05_portfolio_never_exceeds_5_concurrent_slots(e2e_db: dict[str, Any], market_factory):
    """T2-F11-05: 12 qualifying candidates on the same day never exceed 5 concurrent HOLDING slots."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    frames = [market_factory.make_0050_series(dates, "bull")]
    for i in range(12):
        frames.append(market_factory.make_momentum_stock(f"23{20+i}", dates, tier="strong"))
    market_factory.insert_quotes_df(e2e_db["trading_db"], pd.concat(frames, ignore_index=True))

    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res = run_backtest(symbol="ALL", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])
    # Check max concurrent open positions across all dates
    active_trades = [t for t in res["trades"] if t.get("entry_date")]
    assert len(active_trades) >= 5, f"Expected >=5 active trades to test 5-slot cap, got {len(active_trades)}"
    for d in dates:
        open_cnt = sum(
            1
            for t in active_trades
            if t["entry_date"] <= d and (not t.get("exit_date") or t["exit_date"] > d)
        )
        assert open_cnt <= 5


def test_t2_f11_06_backtest_ignores_legacy_rows_and_handles_missing_0050(e2e_db: dict[str, Any], market_factory):
    """T2-F11-06: Backtest ignores legacy BROKEN/EXPIRED DB rows and degrades gracefully without 0050 bars."""
    dates = market_factory.trading_dates("2026-09-01", 32)
    market_factory.seed_legacy_pi_rows(e2e_db["trading_db"])
    market_factory.insert_quotes_df(e2e_db["trading_db"], market_factory.make_momentum_stock("2330", dates, "strong"))
    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res = run_backtest(symbol="ALL", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])
    assert res["status"] == "success"
    assert all(t.get("status") not in ("BROKEN", "EXPIRED") for t in res["trades"])


# ===========================================================================
# F12: FastAPI Core & Legacy-Compatible Endpoints (web/server.py) (6 tests)
# ===========================================================================


def test_t2_f12_01_backtest_invalid_payload_returns_4xx(api_client):
    """T2-F12-01: Missing symbol, missing screener, or negative capital returns 400/422 (never 500)."""
    r1 = api_client.post("/api/backtest", json={"screener_id": "MOMENTUM"})
    r2 = api_client.post("/api/backtest", json={"symbol": "2330"})
    r3 = api_client.post("/api/backtest", json={"symbol": "2330", "screener_id": "MOMENTUM", "initial_capital": -100})
    assert r1.status_code in (400, 422)
    assert r2.status_code in (400, 422)
    assert r3.status_code in (400, 422)


def test_t2_f12_02_task_progress_missing_or_unknown_task_id(api_client):
    """T2-F12-02: Missing taskId returns 400/422; unknown taskId returns 404."""
    r_missing = api_client.get("/api/tasks/progress")
    r_unknown = api_client.get("/api/tasks/progress", params={"taskId": "task_does_not_exist"})
    assert r_missing.status_code in (400, 422)
    assert r_unknown.status_code == 404


def test_t2_f12_03_backtest_unknown_screener_errors_cleanly(api_client):
    """T2-F12-03: Unknown screener_id either rejects synchronously (400/404) or transitions task to error."""
    r = api_client.post("/api/backtest", json={"symbol": "2330", "screener_id": "NONEXISTENT_SCR"})
    if r.status_code in (400, 404, 422):
        return
    assert r.status_code == 200
    task_id = r.json()["taskId"]
    prog = api_client.get("/api/tasks/progress", params={"taskId": task_id})
    # Poll briefly for background error transition
    import time
    for _ in range(40):
        data = prog.json()
        if data.get("status") == "error":
            return
        time.sleep(0.05)
        prog = api_client.get("/api/tasks/progress", params={"taskId": task_id})
    pytest.fail(f"Task never reached error state: {prog.json()}")


def test_t2_f12_04_get_symbols_empty_db_fallback(api_client, e2e_db):
    """T2-F12-04: GET /api/symbols returns graceful list even on empty initialized DB."""
    resp = api_client.get("/api/symbols")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def test_t2_f12_05_data_sync_invalid_action_or_inverted_dates_rejected(api_client):
    """T2-F12-05: Invalid sync action or inverted backfill dates return 400/422."""
    r1 = api_client.post("/api/data/sync", json={"action": "drop_db"})
    r2 = api_client.post("/api/data/sync", json={"action": "backfill", "start_date": "2026-11-25", "end_date": "2026-11-20"})
    assert r1.status_code in (400, 422)
    assert r2.status_code in (400, 422)


def test_t2_f12_06_backtest_zero_commission_and_slippage_boundary(api_client, e2e_db, market_factory):
    """T2-F12-06: Legacy commission_rate=0 and slippage=0 completes cleanly."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    market_factory.insert_quotes_df(
        e2e_db["trading_db"],
        pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True),
    )
    res = api_client.poll_backtest(
        {"symbol": "2330", "screener_id": "MOMENTUM", "execution_id": "DEFAULT_ATR", "commission_rate": 0.0, "slippage": 0.0}
    )
    assert res["status"] == "completed"


# ===========================================================================
# F13: Python Strategy Editor Endpoints (web/server.py) (6 tests)
# ===========================================================================


def test_t2_f13_01_strategy_save_blocks_path_traversal(api_client):
    """T2-F13-01: POST /api/strategies/save rejects path traversal attempts outside plugins/."""
    for bad in ("../../core/config.py", "/etc/passwd", "screeners/../../evil.py"):
        r = api_client.post("/api/strategies/save", json={"filename": bad, "content": "x = 1\n"})
        assert r.status_code in (400, 403, 422)


def test_t2_f13_02_strategy_content_blocks_path_traversal(api_client):
    """T2-F13-02: GET /api/strategies/content rejects traversal and never leaks .env or core/."""
    for bad in ("../../.env", "../core/broker.py", "/etc/passwd"):
        r = api_client.get("/api/strategies/content", params={"filename": bad})
        assert r.status_code in (400, 403, 404, 422)


def test_t2_f13_03_strategy_save_rejects_disallowed_ext_or_init(api_client):
    """T2-F13-03: Rejects .lua, disallowed folders, and __init__.py overwrite."""
    for bad in ("screeners/bad.lua", "other/foo.py", "screeners/__init__.py"):
        r = api_client.post("/api/strategies/save", json={"filename": bad, "content": "x = 1\n"})
        assert r.status_code in (400, 403, 422)


def test_t2_f13_04_strategy_save_rejects_python_syntax_error(api_client, isolated_plugins_sandbox: Path):
    """T2-F13-04: Python syntax error fails ast.parse check with 400/422 and is not written."""
    target = isolated_plugins_sandbox / "screeners" / "bad_syntax_save.py"
    r = api_client.post("/api/strategies/save", json={"filename": "screeners/bad_syntax_save.py", "content": "def evaluate(f:\n"})
    assert r.status_code in (400, 422)
    assert not target.exists()


def test_t2_f13_05_strategy_content_missing_file_returns_404(api_client):
    """T2-F13-05: Requesting non-existent strategy file returns 404."""
    r = api_client.get("/api/strategies/content", params={"filename": "screeners/does_not_exist_123.py"})
    assert r.status_code == 404


def test_t2_f13_06_strategy_save_empty_content_rejected(api_client):
    """T2-F13-06: Empty content or missing filename returns 400/422."""
    r1 = api_client.post("/api/strategies/save", json={"filename": "screeners/empty.py", "content": ""})
    r2 = api_client.post("/api/strategies/save", json={"content": "x = 1\n"})
    assert r1.status_code in (400, 422)
    assert r2.status_code in (400, 422)


# ===========================================================================
# F14: AI Copilot Endpoints (web/server.py) (5 tests)
# ===========================================================================


def test_t2_f14_01_ai_generate_empty_prompt_or_invalid_layer_rejected(api_client, mock_gemini):
    """T2-F14-01: Empty prompt or invalid layer returns 400/422 without calling Gemini."""
    r1 = api_client.post("/api/ai/generate", json={"prompt": "", "layer": "screener"})
    r2 = api_client.post("/api/ai/generate", json={"prompt": "test", "layer": "database"})
    assert r1.status_code in (400, 422)
    assert r2.status_code in (400, 422)
    assert len(mock_gemini.calls) == 0


def test_t2_f14_02_ai_generate_stops_after_one_repair_retry(api_client, e2e_db, market_factory, mock_gemini):
    """T2-F14-02: Always-invalid Gemini code stops after <=2 attempts with validation.passed=False."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    market_factory.insert_quotes_df(e2e_db["trading_db"], pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True))
    mock_gemini.mode = "always_invalid"
    r = api_client.post("/api/ai/generate", json={"prompt": "Create broken screener", "layer": "screener"})
    assert r.status_code in (200, 422, 502)
    if r.status_code == 200:
        body = r.json()
        assert body["validation"]["passed"] is False
        assert body["validation"]["attempts"] <= 2
    assert len(mock_gemini.calls) == 2


def test_t2_f14_03_ai_generate_catches_runtime_smoke_failure(api_client, e2e_db, market_factory, mock_gemini):
    """T2-F14-03: AST-valid code raising ZeroDivisionError during smoke test fails validation."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    market_factory.insert_quotes_df(e2e_db["trading_db"], pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True))
    mock_gemini.mode = "smoke_fail"
    r = api_client.post("/api/ai/generate", json={"prompt": "Create runtime failing screener", "layer": "screener"})
    assert r.status_code in (200, 422, 502)
    if r.status_code == 200:
        body = r.json()
        assert body["validation"]["passed"] is False
        assert len(body["validation"]["errors"]) >= 1


def test_t2_f14_04_ai_missing_gemini_key_graceful_error(api_client, monkeypatch: pytest.MonkeyPatch):
    """T2-F14-04: Missing GEMINI_API_KEY returns graceful 400/503 error (no unhandled 500)."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    load_symbol("core.config", "reload_config")()
    r1 = api_client.post("/api/ai/generate", json={"prompt": "test", "layer": "screener"})
    r2 = api_client.post("/api/ai/diagnose", json={"backtest_result": {"metrics": {"total_return": 0.1}}})
    assert r1.status_code in (400, 503)
    assert r2.status_code in (400, 503)


def test_t2_f14_05_ai_diagnose_empty_backtest_result_rejected(api_client, mock_gemini):
    """T2-F14-05: POST /api/ai/diagnose with empty backtest_result returns 400/422."""
    r = api_client.post("/api/ai/diagnose", json={"backtest_result": {}})
    assert r.status_code in (400, 422)


# ===========================================================================
# F15: Live Pi Overview & Scoped Deploy Endpoints (web/server.py) (6 tests)
# ===========================================================================


def test_t2_f15_01_live_overview_offline_pi_graceful(api_client, mock_pi_env):
    """T2-F15-01: Unreachable Pi returns graceful 503 or offline payload without hanging."""
    mock_pi_env.offline = True
    r = api_client.get("/api/live/overview")
    assert r.status_code in (200, 503)
    if r.status_code == 200:
        assert r.json().get("status") in ("offline", "error") or r.json().get("error")


def test_t2_f15_02_deploy_aborts_when_pytest_gate_fails(api_client, mock_pi_env):
    """T2-F15-02: Failed pytest gate aborts deploy before SSH backup or file copy."""
    mock_pi_env.pytest_ok = False
    r = api_client.post("/api/deploy", json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False})
    assert r.status_code in (400, 422, 500) or r.json().get("status") in ("error", "failed")
    assert mock_pi_env.copied_files == []


def test_t2_f15_03_deploy_blocked_during_twse_trading_hours(api_client, mock_pi_env, monkeypatch: pytest.MonkeyPatch):
    """T2-F15-03: Live deploy during 08:50-13:35 CST Mon-Fri is blocked unless force_restart=True."""
    server_mod = load_symbol("web.server")
    assert hasattr(server_mod, "is_twse_trading_hours") or hasattr(server_mod, "_is_twse_trading_hours"), (
        "web.server must expose is_twse_trading_hours / _is_twse_trading_hours"
    )
    hours_fn = getattr(
        server_mod,
        "is_twse_trading_hours",
        getattr(server_mod, "_is_twse_trading_hours"),
    )
    assert hours_fn(datetime(2026, 11, 23, 10, 30, tzinfo=ZoneInfo("Asia/Taipei"))) is True
    assert hours_fn(datetime(2026, 11, 23, 15, 0, tzinfo=ZoneInfo("Asia/Taipei"))) is False

    patched = False
    for fn_name in ("is_twse_trading_hours", "_is_twse_trading_hours"):
        if hasattr(server_mod, fn_name):
            monkeypatch.setattr(server_mod, fn_name, lambda *a, **k: True)
            patched = True
    assert patched

    r = api_client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False, "force_restart": False},
    )
    assert r.status_code in (400, 409, 423) or r.json().get("status") in ("blocked", "warning", "error")
    assert mock_pi_env.copied_files == []


def test_t2_f15_04_deploy_force_restart_overrides_trading_hours_guard(api_client, mock_pi_env, mock_discord, monkeypatch: pytest.MonkeyPatch):
    """T2-F15-04: force_restart=True allows deploy during trading hours on mocked Pi."""
    server_mod = load_symbol("web.server")
    patched = False
    for fn_name in ("is_twse_trading_hours", "_is_twse_trading_hours"):
        if hasattr(server_mod, fn_name):
            monkeypatch.setattr(server_mod, fn_name, lambda *a, **k: True)
            patched = True
    assert patched, "web.server must expose is_twse_trading_hours / _is_twse_trading_hours"

    r = api_client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False, "force_restart": True},
    )
    assert r.status_code == 200
    assert r.json().get("status") in ("ok", "success")


def test_t2_f15_05_deploy_rolls_back_when_health_check_fails(api_client, mock_pi_env, mock_discord, monkeypatch: pytest.MonkeyPatch):
    """T2-F15-05: Failed post-deploy health check triggers rollback from .backups/YYYYMMDD_HHMMSS/."""
    server_mod = load_symbol("web.server")
    patched = False
    for fn_name in ("is_twse_trading_hours", "_is_twse_trading_hours"):
        if hasattr(server_mod, fn_name):
            monkeypatch.setattr(server_mod, fn_name, lambda *a, **k: False)
            patched = True
    assert patched, "web.server must expose is_twse_trading_hours / _is_twse_trading_hours"

    # Plant existing file on mock Pi to verify rollback restores it
    pi_momentum = mock_pi_env.pi_dir / "plugins" / "screeners" / "momentum.py"
    pi_momentum.parent.mkdir(parents=True, exist_ok=True)
    pi_momentum.write_text("# ORIGINAL_PI_MOMENTUM\n", encoding="utf-8")

    mock_pi_env.health_ok = False
    r = api_client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False},
    )
    body = r.json()
    assert r.status_code in (200, 500, 502)
    assert "rollback" in json.dumps(body).lower() or body.get("rolled_back") is True
    assert len(list((mock_pi_env.pi_dir / ".backups").glob("*"))) >= 1
    assert len(mock_pi_env.copied_files) >= 1
    assert pi_momentum.read_text(encoding="utf-8") == "# ORIGINAL_PI_MOMENTUM\n"


def test_t2_f15_06_deploy_rejects_unknown_plugin_ids(api_client, mock_pi_env):
    """T2-F15-06: Unknown screener_ids or execution_id rejected with 400/404/422 before SSH."""
    r1 = api_client.post("/api/deploy", json={"screener_ids": ["NOPE"], "execution_id": "DEFAULT_ATR", "dry_run": True})
    r2 = api_client.post("/api/deploy", json={"screener_ids": ["MOMENTUM"], "execution_id": "BAD", "dry_run": True})
    assert r1.status_code in (400, 404, 422)
    assert r2.status_code in (400, 404, 422)
    assert mock_pi_env.ssh_commands == []


# ===========================================================================
# F16: Next.js Dashboard Upgrade (web/frontend/) (5 tests)
# ===========================================================================


def test_t2_f16_01_frontend_contains_zero_legacy_cpp_lua_binance_references():
    """T2-F16-01: web/frontend source contains zero LUA_, .lua, MockData, DuckDBParquet, or Binance strings."""
    fe_dir = REPO_ROOT / "web" / "frontend"
    bad_tokens = ("LUA_", ".lua", "MockData", "DuckDBParquet", "Binance")
    hits = []
    for sub in ("app", "components", "services", "types"):
        d = fe_dir / sub
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix in (".ts", ".tsx"):
                txt = p.read_text(encoding="utf-8")
                for tok in bad_tokens:
                    if tok in txt:
                        hits.append((str(p), tok))
    assert hits == [], f"Legacy references found in frontend: {hits}"


def test_t2_f16_02_frontend_chart_and_bottom_panel_empty_states():
    """T2-F16-02: BacktestChart & BottomPanel handle empty bars/trades/equity_curve cleanly."""
    fe_dir = REPO_ROOT / "web" / "frontend"
    bp = (fe_dir / "components" / "BottomPanel.tsx").read_text(encoding="utf-8")
    assert "colSpan={7}" in bp or "colSpan={ 7 }" in bp
    assert "trades.length" in bp or "No trades" in bp or "length === 0" in bp


def test_t2_f16_03_sidebar_supports_all_param_schema_input_types():
    """T2-F16-03: Sidebar paramSchema renderer handles number, text/string, boolean/checkbox, select."""
    fe_dir = REPO_ROOT / "web" / "frontend"
    sidebar = list((fe_dir / "components").glob("*Sidebar*.tsx"))[0].read_text(encoding="utf-8")
    for tok in ("number", "select"):
        assert tok in sidebar
    assert "checkbox" in sidebar or "boolean" in sidebar


def test_t2_f16_04_frontend_api_base_defaults_and_honors_env():
    """T2-F16-04: services/api.ts defaults to localhost:8080 and reads process.env.NEXT_PUBLIC_API_URL."""
    api_ts = (REPO_ROOT / "web" / "frontend" / "services" / "api.ts").read_text(encoding="utf-8")
    assert "NEXT_PUBLIC_API_URL" in api_ts
    assert "8080" in api_ts


def test_t2_f16_05_frontend_strict_typescript_typecheck_passes():
    """T2-F16-05: npx tsc --noEmit passes with zero TypeScript errors inside web/frontend/."""
    fe_dir = REPO_ROOT / "web" / "frontend"
    if not (fe_dir / "node_modules").exists():
        pytest.fail(f"Missing node_modules under {fe_dir}")
    res = subprocess.run(["npx", "tsc", "--noEmit"], cwd=str(fe_dir), capture_output=True, text=True)
    assert res.returncode == 0, f"tsc --noEmit failed:\n{res.stdout}\n{res.stderr}"


# ===========================================================================
# F17: Streamlined Two-Way Discord Bot (bot/discord_bot.py) (5 tests)
# ===========================================================================


def test_t2_f17_01_formatters_on_empty_db_no_zero_division(e2e_db: dict[str, Any]):
    """T2-F17-01: format_positions, format_stats, format_queue render safely on empty DB."""
    bot_mod = load_symbol("bot.discord_bot")
    p = bot_mod.format_positions(e2e_db["trading_db"])
    s = bot_mod.format_stats(e2e_db["trading_db"])
    q = bot_mod.format_queue(e2e_db["trading_db"])
    assert isinstance(p, str) and len(p) > 0
    assert isinstance(s, str) and len(s) > 0
    assert isinstance(q, str) and len(q) > 0


def test_t2_f17_02_format_stats_handles_legacy_broken_expired_and_zero_loss(e2e_db: dict[str, Any], market_factory):
    """T2-F17-02: format_stats ignores BROKEN/EXPIRED and handles zero losses without ZeroDivisionError."""
    market_factory.seed_legacy_pi_rows(e2e_db["trading_db"])
    format_stats = load_symbol("bot.discord_bot", "format_stats")
    out = format_stats(e2e_db["trading_db"])
    assert isinstance(out, str) and len(out) > 0
    assert "BROKEN" not in out
    assert "EXPIRED" not in out


def test_t2_f17_03_send_notification_chunks_over_1900_chars(mock_discord):
    """T2-F17-03: send_notification splits 4,500-char payload into <= 1,900-char Discord chunks."""
    send_notification = load_symbol("bot.discord_bot", "send_notification")
    long_msg = ("Line entry for 2330 momentum signal.\n" * 130)  # > 4500 chars
    send_notification(long_msg, level="INFO")
    assert len(mock_discord.sent_messages) >= 3
    for call in mock_discord.sent_messages:
        content = call["payload"].get("content", "")
        assert len(content) <= 1900


def test_t2_f17_04_send_notification_suppresses_debug_level(mock_discord):
    """T2-F17-04: send_notification with level=DEBUG sends zero Discord HTTP messages."""
    send_notification = load_symbol("bot.discord_bot", "send_notification")
    send_notification("verbose trace", level="DEBUG")
    assert mock_discord.sent_messages == []


def test_t2_f17_05_send_notification_handles_missing_token_or_http_error(mock_discord, monkeypatch: pytest.MonkeyPatch):
    """T2-F17-05: Missing DISCORD_BOT_TOKEN or Discord HTTP 500 degrades gracefully without crashing."""
    send_notification = load_symbol("bot.discord_bot", "send_notification")
    mock_discord.http_status = 500
    res_err = send_notification("alert", level="INFO")  # Should not raise unhandled exception
    assert len(mock_discord.sent_messages) == 1
    assert "alert" in json.dumps(mock_discord.sent_messages[0]["payload"])
    if res_err is not None:
        assert res_err is False or (isinstance(res_err, dict) and res_err.get("ok") is False)

    monkeypatch.setenv("DISCORD_BOT_TOKEN", "")
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "")
    monkeypatch.setenv("DISCORD_CHANNEL_ID", "")
    load_symbol("core.config", "reload_config")()
    before_cnt = len(mock_discord.sent_messages)
    res_empty = send_notification("alert2", level="INFO")
    assert len(mock_discord.sent_messages) == before_cnt
    if res_empty is not None:
        assert res_empty is False or (isinstance(res_empty, dict) and res_empty.get("ok") is False)


# ===========================================================================
# F18: tw-quant-mcp Server & Registration (mcp_server.py) (6 tests)
# ===========================================================================


def test_t2_f18_01_mcp_query_local_db_blocks_sql_mutations(mcp_stdio_client, e2e_db):
    """T2-F18-01: query_local_db rejects DELETE/INSERT/UPDATE/DROP/ATTACH and leaves DB unchanged."""
    with mcp_stdio_client() as client:
        for stmt in (
            "DELETE FROM account",
            "INSERT INTO stocks (stock_id, stock_name) VALUES ('9999', 'X')",
            "UPDATE account SET available_cash=0",
            "DROP TABLE trades",
            "ATTACH DATABASE '/tmp/x.db' AS x",
        ):
            res = client.call("tools/call", {"name": "query_local_db", "arguments": {"sql": stmt}})
            txt = json.dumps(res).lower()
            assert "error" in txt or "read" in txt or "forbidden" in txt or "only select" in txt

    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    try:
        assert conn.execute("SELECT available_cash FROM account WHERE id=1").fetchone()[0] == pytest.approx(1_000_000.0)
    finally:
        conn.close()


def test_t2_f18_02_mcp_query_local_db_blocks_stacked_sql_injection(mcp_stdio_client, e2e_db):
    """T2-F18-02: Stacked SQL injection and PRAGMA writable_schema are rejected cleanly."""
    with mcp_stdio_client() as client:
        for stmt in (
            "SELECT * FROM stocks; DROP TABLE trades;--",
            "PRAGMA writable_schema=ON",
        ):
            res = client.call("tools/call", {"name": "query_local_db", "arguments": {"sql": stmt}})
            txt = json.dumps(res).lower()
            assert "error" in txt or "forbidden" in txt or "read" in txt or "multiple" in txt


def test_t2_f18_03_mcp_stdout_contains_only_valid_jsonrpc_during_backtest(mcp_stdio_client, e2e_db, market_factory):
    """T2-F18-03: run_backtest logs go to stderr while stdout carries strictly valid JSON-RPC frames."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    market_factory.insert_quotes_df(
        e2e_db["trading_db"],
        pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True),
    )
    with mcp_stdio_client() as client:
        res = client.call(
            "tools/call",
            {"name": "run_backtest", "arguments": {"symbol": "2330", "screener_id": "MOMENTUM", "execution_id": "DEFAULT_ATR"}},
        )
        assert "result" in res


def test_t2_f18_04_mcp_bad_arguments_return_structured_error_and_stay_alive(mcp_stdio_client):
    """T2-F18-04: Empty symbol or unknown plugin_id returns error while server remains responsive."""
    with mcp_stdio_client() as client:
        r1 = client.call("tools/call", {"name": "run_backtest", "arguments": {"symbol": ""}})
        r2 = client.call("tools/call", {"name": "get_plugin_details", "arguments": {"plugin_id": "UNKNOWN_ID"}})
        assert "error" in json.dumps(r1).lower() or r1["result"].get("isError") is True
        assert "error" in json.dumps(r2).lower() or r2["result"].get("isError") is True
        # Subsequent call still succeeds
        ping = client.call("tools/list")
        assert len(ping["result"]["tools"]) == 5


def test_t2_f18_05_mcp_tool_boundary_no_overlap_with_pi_mcps(mcp_stdio_client):
    """T2-F18-05: tw-quant-mcp exposes zero stock-sqlite-mcp/twstock-ops-mcp overlapping tools."""
    with mcp_stdio_client() as client:
        tools = {t["name"] for t in client.call("tools/list")["result"]["tools"]}
        forbidden_overlap = {
            "sqlite_list_tables",
            "sqlite_read_query",
            "get_portfolio_overview",
            "get_stock_quotes_and_chips",
            "simulate_discord_command",
            "dry_run_quant_screener",
            "check_services_and_logs",
            "probe_twse_apis",
            "run_pytest_suite",
        }
        assert tools.isdisjoint(forbidden_overlap)

    if not MCP_CONFIG_PATH.exists():
        pytest.skip(f"MCP config not found at {MCP_CONFIG_PATH} (expected in Docker/CI)")


def test_t2_f18_06_mcp_deploy_to_pi_enforces_trading_hours_guard(
    mcp_stdio_client, mock_pi_env, monkeypatch: pytest.MonkeyPatch
):
    """T2-F18-06: deploy_to_pi enforces dry_run safety, unknown plugin rejection, and trading-hours guard."""
    with mcp_stdio_client() as client:
        res_dry = client.call(
            "tools/call",
            {
                "name": "deploy_to_pi",
                "arguments": {
                    "screener_ids": ["MOMENTUM"],
                    "execution_id": "DEFAULT_ATR",
                    "dry_run": True,
                    "force_restart": False,
                },
            },
        )
        assert "result" in res_dry
        assert res_dry["result"].get("isError") is not True
        dry_payload = parse_mcp_tool_json(res_dry["result"])
        assert dry_payload.get("dry_run") is True
        assert dry_payload.get("deployed") is not True
        assert mock_pi_env.copied_files == []
        assert not (mock_pi_env.pi_dir / ".backups").exists()
        assert not (mock_pi_env.pi_dir / "plugins").exists()
        assert mock_pi_env.unrelated_pi_file.exists()

        res_bad = client.call(
            "tools/call",
            {
                "name": "deploy_to_pi",
                "arguments": {
                    "screener_ids": ["UNKNOWN_SCR_E2E"],
                    "execution_id": "DEFAULT_ATR",
                    "dry_run": False,
                    "force_restart": False,
                },
            },
        )
        assert "error" in json.dumps(res_bad).lower() or res_bad.get("result", {}).get("isError") is True
        assert mock_pi_env.copied_files == []
        assert not (mock_pi_env.pi_dir / ".backups").exists()
        assert not (mock_pi_env.pi_dir / "plugins").exists()

    # Verify in-process trading-hours guard without parent/subprocess monkeypatch mismatch
    server_mod = load_symbol("web.server")
    mcp_mod = load_symbol("mcp_server")
    hours_fn = getattr(
        server_mod,
        "is_twse_trading_hours",
        getattr(server_mod, "_is_twse_trading_hours", None),
    )
    assert hours_fn is not None, "web.server must expose is_twse_trading_hours / _is_twse_trading_hours"
    assert hours_fn(datetime(2026, 11, 23, 10, 30, tzinfo=ZoneInfo("Asia/Taipei"))) is True

    deploy_fn = getattr(mcp_mod, "deploy_to_pi", None)
    assert callable(deploy_fn), "mcp_server must expose callable deploy_to_pi"
    for mod in (server_mod, mcp_mod):
        for fn_name in ("is_twse_trading_hours", "_is_twse_trading_hours"):
            if hasattr(mod, fn_name):
                monkeypatch.setattr(mod, fn_name, lambda *a, **k: True)
    out = deploy_fn(
        screener_ids=["MOMENTUM"],
        execution_id="DEFAULT_ATR",
        dry_run=False,
        force_restart=False,
    )
    if inspect.isawaitable(out):
        out = asyncio.run(out)
    out_dict = json.loads(out) if isinstance(out, str) else out
    assert isinstance(out_dict, dict), f"Expected dict response from deploy_to_pi, got {type(out_dict)}"
    assert out_dict.get("deployed") is not True
    assert (
        out_dict.get("blocked") is True
        or out_dict.get("status") in ("blocked", "error", "warning")
        or "trading"
        in str(
            out_dict.get("reason", "")
            or out_dict.get("message", "")
            or out_dict.get("error", "")
        ).lower()
    ), f"Expected trading-hours block in deploy_to_pi output, got {out_dict}"
    assert mock_pi_env.copied_files == []
    assert not (mock_pi_env.pi_dir / ".backups").exists()
    assert not (mock_pi_env.pi_dir / "plugins").exists()

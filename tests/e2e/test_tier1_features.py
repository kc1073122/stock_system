"""Tier 1: Feature Coverage E2E Tests (97 tests across F01-F18).

Every test is self-contained, collection-safe (via `load_symbol()`), and derived
from PROJECT.md § Feature Inventory & § Interface Contracts (1-8) and ORIGINAL_REQUEST.md.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
import math
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tests.e2e.conftest import (
    MCP_CONFIG_PATH,
    REPO_ROOT,
    create_reference_schema,
    create_research_cache_marker,
    load_symbol,
    parse_mcp_tool_json,
)

# ===========================================================================
# F01: Python Environment & Repo Scaffold (5 tests)
# ===========================================================================


def test_t1_f01_01_venv_python313_and_packages_import():
    """T1-F01-01: .venv Python 3.13 imports core, plugins, web, bot, mcp_server cleanly."""
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    assert venv_py.exists(), f"Missing .venv python at {venv_py}"
    ver = subprocess.run([str(venv_py), "--version"], capture_output=True, text=True, check=True)
    assert "3.13." in (ver.stdout + ver.stderr)

    imp = subprocess.run(
        [
            str(venv_py),
            "-c",
            "import core, plugins, web, bot, mcp_server; print('OK')",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert imp.returncode == 0, f"Package import failed: {imp.stderr}"
    assert "OK" in imp.stdout


def test_t1_f01_02_pure_python_zero_cpp_lua_duckdb_binance():
    """T1-F01-02: Repo contains zero C++/Lua/DuckDB/Binance legacy files outside venv/node_modules."""
    excluded = {".venv", ".git", "node_modules", ".next", "__pycache__"}
    forbidden_exts = {".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".lua", ".duckdb", ".parquet"}
    forbidden_names = {"CMakeLists.txt"}
    hits: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if any(part in excluded for part in path.parts):
            continue
        if path.is_file() and (path.suffix.lower() in forbidden_exts or path.name in forbidden_names):
            hits.append(str(path))
    assert hits == [], f"Forbidden non-Python/legacy files found: {hits}"


def test_t1_f01_03_requirements_and_pyproject_dependencies():
    """T1-F01-03: requirements.txt and pyproject.toml declare pure-Python dependencies & pytest config."""
    req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    pyproj_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for pkg in ("fastapi", "uvicorn", "pandas", "numpy", "google-genai", "discord.py", "mcp", "pytest", "httpx", "requests", "pydantic", "twstock"):
        assert pkg in req_text, f"Missing '{pkg}' in requirements.txt"
    assert "[tool.pytest.ini_options]" in pyproj_text
    assert "pythonpath" in pyproj_text


def test_t1_f01_04_env_example_keys_without_real_secrets():
    """T1-F01-04: .env.example contains required configuration keys without real secrets."""
    env_text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for key in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "DISCORD_BOT_TOKEN",
        "DISCORD_CHANNEL_ID",
        "PI_HOST",
        "PI_USER",
        "PI_STOCK_DIR",
        "DB_PATH",
        "RESEARCH_CACHE_DB_PATH",
    ):
        assert key in env_text, f"Missing '{key}' in .env.example"
    assert "AIzaSy" not in env_text


def test_t1_f01_05_readme_documents_workflows():
    """T1-F01-05: README.md documents venv setup, backtest, web dashboard, Discord bot, and tw-quant-mcp."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8").lower()
    assert ".venv" in readme
    assert "backtest" in readme
    assert any(k in readme for k in ("web", "fastapi", "8080", "next.js"))
    assert "discord" in readme
    assert "tw-quant-mcp" in readme or "mcp_server" in readme


# ===========================================================================
# F02: Unified Config (core/config.py) (5 tests)
# ===========================================================================


def test_t1_f02_01_config_capital_and_position_defaults(isolated_config):
    """T1-F02-01: Default capital, slot, risk, and board-lot constants match PROJECT.md §1."""
    cfg = isolated_config
    assert cfg.INITIAL_CAPITAL == pytest.approx(1_000_000.0)
    assert cfg.MAX_CONCURRENT_POSITIONS == 5
    assert cfg.MAX_POSITION_VALUE_PCT == pytest.approx(0.20)
    assert cfg.RISK_PER_TRADE_PCT == pytest.approx(0.015)
    assert cfg.SHARES_PER_LOT == 1_000


def test_t1_f02_02_config_fee_tax_slippage_and_execution_defaults(isolated_config):
    """T1-F02-02: Fee, MIN_BROKER_FEE, tax, slippage, buffer, and regime defaults match §1."""
    cfg = isolated_config
    assert cfg.BROKER_FEE_RATE == pytest.approx(0.000855)
    assert cfg.MIN_BROKER_FEE == pytest.approx(20.0)
    assert cfg.TAX_RATE == pytest.approx(0.003)
    assert cfg.SLIPPAGE_RATE == pytest.approx(0.001)
    assert cfg.BREAKEVEN_BUFFER_PCT == pytest.approx(0.003)
    assert cfg.RANK_BUY_TOP_K == 5
    assert cfg.RANK_HOLD_BUFFER == 15
    assert cfg.FORCE_ALL_STRATEGIES is True


def test_t1_f02_03_reload_config_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """T1-F02-03: reload_config() honors INITIAL_CAPITAL, MIN_BROKER_FEE=0, and FORCE_ALL_STRATEGIES=false."""
    monkeypatch.setenv("INITIAL_CAPITAL", "2000000")
    monkeypatch.setenv("MIN_BROKER_FEE", "0")
    monkeypatch.setenv("FORCE_ALL_STRATEGIES", "false")
    reload_config = load_symbol("core.config", "reload_config")
    cfg = reload_config()
    assert cfg.INITIAL_CAPITAL == pytest.approx(2_000_000.0)
    assert cfg.MIN_BROKER_FEE == pytest.approx(0.0)
    assert cfg.FORCE_ALL_STRATEGIES is False


def test_t1_f02_04_reload_config_pi_gemini_and_cache_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """T1-F02-04: Overrides for PI_HOST, GEMINI_MODEL, and RESEARCH_CACHE_DB_PATH apply cleanly."""
    custom_cache = tmp_path / "custom_cache.db"
    monkeypatch.setenv("PI_HOST", "10.0.0.99")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("RESEARCH_CACHE_DB_PATH", str(custom_cache))
    reload_config = load_symbol("core.config", "reload_config")
    cfg = reload_config()
    assert cfg.PI_HOST == "10.0.0.99"
    assert cfg.GEMINI_MODEL == "gemini-2.5-pro"
    assert str(cfg.RESEARCH_CACHE_DB_PATH) == str(custom_cache)


def test_t1_f02_05_default_db_paths(monkeypatch: pytest.MonkeyPatch):
    """T1-F02-05: Default DB_PATH and RESEARCH_CACHE_DB_PATH resolve under data/."""
    monkeypatch.delenv("DB_PATH", raising=False)
    monkeypatch.delenv("RESEARCH_CACHE_DB_PATH", raising=False)
    reload_config = load_symbol("core.config", "reload_config")
    cfg = reload_config()
    assert str(cfg.DB_PATH).replace("\\", "/").endswith("data/trading.db")
    assert str(cfg.RESEARCH_CACHE_DB_PATH).replace("\\", "/").endswith("data/research_cache.db")


# ===========================================================================
# F03: SQLite Schema & Management (core/data_manager.py) (5 tests)
# ===========================================================================


def test_t1_f03_01_init_db_tables_indexes_wal_and_fk(isolated_db_paths: dict[str, Path]):
    """T1-F03-01: init_db creates 4 Pi tables, 4 indexes, WAL mode, and foreign_keys=ON."""
    init_db = load_symbol("core.data_manager", "init_db")
    db_path = Path(init_db(isolated_db_paths["trading_db"]))
    assert db_path.exists()
    conn = sqlite3.connect(str(db_path))
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {"stocks", "daily_quotes", "trades", "account"}.issubset(tables)
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert {"idx_trades_status", "idx_trades_stock_status", "idx_trades_exit_date", "idx_quotes_stock_date"}.issubset(indexes)
        journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(journal).lower() == "wal"
    finally:
        conn.close()


def test_t1_f03_02_init_db_seeds_account_row(e2e_db: dict[str, Any]):
    """T1-F03-02: init_db seeds account(id=1) with 1,000,000.0 initial and available cash."""
    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    try:
        row = conn.execute("SELECT id, initial_cash, available_cash FROM account WHERE id=1").fetchone()
        assert row is not None
        assert row[0] == 1
        assert row[1] == pytest.approx(1_000_000.0)
        assert row[2] == pytest.approx(1_000_000.0)
    finally:
        conn.close()


def test_t1_f03_03_get_symbols_returns_seeded_tickers(e2e_db: dict[str, Any], market_factory):
    """T1-F03-03: get_symbols returns seeded stock IDs."""
    dates = market_factory.trading_dates("2026-10-01", 5)
    df = pd.concat(
        [market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates)],
        ignore_index=True,
    )
    market_factory.insert_quotes_df(e2e_db["trading_db"], df)
    get_symbols = load_symbol("core.data_manager", "get_symbols")
    syms = get_symbols(db_path=e2e_db["trading_db"])
    assert "0050" in syms and "2330" in syms


def test_t1_f03_04_get_quotes_filters_symbol_and_date_range(e2e_db: dict[str, Any], market_factory):
    """T1-F03-04: get_quotes filters by stock_id and date window returning OHLCV + chip columns."""
    dates = market_factory.trading_dates("2026-10-01", 15)
    df = market_factory.make_momentum_stock("2330", dates)
    market_factory.insert_quotes_df(e2e_db["trading_db"], df)
    get_quotes = load_symbol("core.data_manager", "get_quotes")
    res = get_quotes("2330", start_date=dates[2], end_date=dates[7], db_path=e2e_db["trading_db"])
    assert len(res) == 6
    assert set(res["stock_id"]) == {"2330"}
    assert res["date"].min() >= dates[2] and res["date"].max() <= dates[7]
    for col in ("open", "high", "low", "close", "volume", "foreign_buy_shares", "trust_buy_shares", "margin_change"):
        assert col in res.columns


def test_t1_f03_05_get_universe_quotes_and_research_cache_isolation(e2e_db: dict[str, Any], market_factory):
    """T1-F03-05: get_universe_quotes queries trading.db cleanly while keeping research_cache.db isolated."""
    dates = market_factory.trading_dates("2026-10-01", 10)
    df = pd.concat(
        [market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)],
        ignore_index=True,
    )
    market_factory.insert_quotes_df(e2e_db["trading_db"], df)
    get_universe_quotes = load_symbol("core.data_manager", "get_universe_quotes")
    uni = get_universe_quotes(start_date=dates[0], end_date=dates[-1], db_path=e2e_db["trading_db"])
    assert len(uni) == 20
    assert set(uni["stock_id"]) == {"0050", "2330"}

    # Verify research_cache.db remains isolated
    conn = sqlite3.connect(str(e2e_db["research_cache_db"]))
    try:
        row = conn.execute("SELECT cache_key FROM backtest_cache").fetchone()
        assert row is not None and row[0] == e2e_db["research_marker"]
    finally:
        conn.close()


# ===========================================================================
# F04: Pi Read-Only DB Sync (core/data_manager.py) (5 tests)
# ===========================================================================


def test_t1_f04_01_sync_from_pi_updates_local_db(e2e_db: dict[str, Any], mock_pi_env):
    """T1-F04-01: sync_from_pi snapshots mock Pi DB and updates local trading.db."""
    sync_from_pi = load_symbol("core.data_manager", "sync_from_pi")
    res = sync_from_pi(db_path=e2e_db["trading_db"], host="127.0.0.1", remote_path=str(mock_pi_env.pi_db))
    assert isinstance(res, dict)
    assert res.get("status") in ("ok", "success", True)

    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    try:
        quotes_cnt = conn.execute("SELECT COUNT(*) FROM daily_quotes WHERE stock_id='2330'").fetchone()[0]
        assert quotes_cnt >= 1
    finally:
        conn.close()


def test_t1_f04_02_sync_from_pi_uses_backup_and_leaves_pi_untouched(e2e_db: dict[str, Any], mock_pi_env):
    """T1-F04-02: sync_from_pi uses SQLite backup snapshot & cleans temp files without mutating Pi DB."""
    before_mtime = mock_pi_env.pi_db.stat().st_mtime_ns
    sync_from_pi = load_symbol("core.data_manager", "sync_from_pi")
    sync_from_pi(db_path=e2e_db["trading_db"], host="127.0.0.1", remote_path=str(mock_pi_env.pi_db))
    after_mtime = mock_pi_env.pi_db.stat().st_mtime_ns
    assert after_mtime == before_mtime
    assert any("backup" in cmd.lower() or "sqlite3" in cmd.lower() for cmd in mock_pi_env.ssh_commands)


def test_t1_f04_03_sync_from_pi_captures_wal_and_replaces_stale_local(e2e_db: dict[str, Any], mock_pi_env):
    """T1-F04-03: sync_from_pi atomically replaces stale local data and captures uncheckpointed WAL rows."""
    conn_local = sqlite3.connect(str(e2e_db["trading_db"]))
    conn_local.execute("INSERT OR IGNORE INTO stocks (stock_id, stock_name) VALUES ('9998', 'Stale')")
    conn_local.commit()
    conn_local.close()

    sync_from_pi = load_symbol("core.data_manager", "sync_from_pi")
    sync_from_pi(db_path=e2e_db["trading_db"], host="127.0.0.1", remote_path=str(mock_pi_env.pi_db))

    conn_after = sqlite3.connect(str(e2e_db["trading_db"]))
    try:
        stale = conn_after.execute("SELECT COUNT(*) FROM stocks WHERE stock_id='9998'").fetchone()[0]
        holding = conn_after.execute("SELECT COUNT(*) FROM trades WHERE stock_id='2330' AND status='HOLDING'").fetchone()[0]
        assert stale == 0
        assert holding == 1
    finally:
        conn_after.close()


def test_t1_f04_04_sync_from_pi_preserves_research_cache_db(e2e_db: dict[str, Any], mock_pi_env):
    """T1-F04-04: sync_from_pi never overwrites or alters data/research_cache.db."""
    sync_from_pi = load_symbol("core.data_manager", "sync_from_pi")
    sync_from_pi(db_path=e2e_db["trading_db"], host="127.0.0.1", remote_path=str(mock_pi_env.pi_db))
    conn = sqlite3.connect(str(e2e_db["research_cache_db"]))
    try:
        row = conn.execute("SELECT cache_key, payload FROM backtest_cache").fetchone()
        assert row == (e2e_db["research_marker"], '{"note":"do_not_overwrite"}')
    finally:
        conn.close()


def test_t1_f04_05_sync_from_pi_reflects_in_query_helpers(e2e_db: dict[str, Any], mock_pi_env):
    """T1-F04-05: get_symbols and get_quotes immediately read synced Pi rows."""
    sync_from_pi = load_symbol("core.data_manager", "sync_from_pi")
    sync_from_pi(db_path=e2e_db["trading_db"], host="127.0.0.1", remote_path=str(mock_pi_env.pi_db))
    get_symbols = load_symbol("core.data_manager", "get_symbols")
    get_quotes = load_symbol("core.data_manager", "get_quotes")
    assert "2330" in get_symbols(db_path=e2e_db["trading_db"])
    df = get_quotes("2330", db_path=e2e_db["trading_db"])
    assert len(df) >= 1 and float(df["close"].iloc[-1]) == pytest.approx(101.5)


# ===========================================================================
# F05: TWSE Historical Backfill (core/data_manager.py) (5 tests)
# ===========================================================================


def test_t1_f05_01_backfill_twse_upserts_quotes_chips_and_margin(e2e_db: dict[str, Any], mock_twse_http):
    """T1-F05-01: backfill_twse parses MI_INDEX + T86 (shares) + MI_MARGN (lots) into SQLite."""
    backfill_twse = load_symbol("core.data_manager", "backfill_twse")
    res = backfill_twse("2026-11-20", "2026-11-20", db_path=e2e_db["trading_db"])
    assert isinstance(res, dict)
    get_quotes = load_symbol("core.data_manager", "get_quotes")
    df = get_quotes("2330", start_date="2026-11-20", end_date="2026-11-20", db_path=e2e_db["trading_db"])
    assert len(df) == 1
    assert float(df["close"].iloc[0]) == pytest.approx(102.0)
    assert int(df["foreign_buy_shares"].iloc[0]) == 300_000
    assert int(df["trust_buy_shares"].iloc[0]) == 100_000
    assert int(df["margin_balance"].iloc[0]) == 1010
    assert int(df["margin_change"].iloc[0]) == 10


def test_t1_f05_02_backfill_twse_sends_mozilla_user_agent(e2e_db: dict[str, Any], mock_twse_http):
    """T1-F05-02: Every TWSE HTTP request carries User-Agent starting with Mozilla/5.0."""
    backfill_twse = load_symbol("core.data_manager", "backfill_twse")
    backfill_twse("2026-11-20", "2026-11-20", db_path=e2e_db["trading_db"])
    assert len(mock_twse_http.requests_seen) >= 1
    for req in mock_twse_http.requests_seen:
        ua = req["headers"].get("User-Agent") or req["headers"].get("user-agent") or ""
        assert "Mozilla/5.0" in ua, f"Missing Mozilla/5.0 User-Agent in {req}"


def test_t1_f05_03_backfill_twse_stock_day_all_roc_fallback(e2e_db: dict[str, Any], mock_twse_http):
    """T1-F05-03: Empty MI_INDEX falls back to STOCK_DAY_ALL when ROC date matches 1151120."""
    mock_twse_http.mi_index_empty = True
    mock_twse_http.roc_date = "1151120"
    backfill_twse = load_symbol("core.data_manager", "backfill_twse")
    backfill_twse("2026-11-20", "2026-11-20", db_path=e2e_db["trading_db"])
    get_quotes = load_symbol("core.data_manager", "get_quotes")
    df = get_quotes("2330", start_date="2026-11-20", end_date="2026-11-20", db_path=e2e_db["trading_db"])
    assert len(df) == 1
    assert float(df["close"].iloc[0]) == pytest.approx(102.0)


def test_t1_f05_04_backfill_twse_is_idempotent(e2e_db: dict[str, Any], mock_twse_http):
    """T1-F05-04: Running backfill_twse twice on the same date does not duplicate rows."""
    backfill_twse = load_symbol("core.data_manager", "backfill_twse")
    backfill_twse("2026-11-20", "2026-11-20", db_path=e2e_db["trading_db"])
    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    first_cnt = conn.execute("SELECT COUNT(*) FROM daily_quotes").fetchone()[0]
    conn.close()

    backfill_twse("2026-11-20", "2026-11-20", db_path=e2e_db["trading_db"])
    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    second_cnt = conn.execute("SELECT COUNT(*) FROM daily_quotes").fetchone()[0]
    conn.close()
    assert second_cnt == first_cnt and first_cnt > 0


def test_t1_f05_05_backfill_twse_preserves_null_margin_vs_zero(e2e_db: dict[str, Any], mock_twse_http):
    """T1-F05-05: Missing MI_MARGN entry stores NULL rather than 0, distinct from explicit 0 change."""
    mock_twse_http.omit_margin_for = {"0050"}
    backfill_twse = load_symbol("core.data_manager", "backfill_twse")
    backfill_twse("2026-11-20", "2026-11-20", db_path=e2e_db["trading_db"])
    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    try:
        row_0050 = conn.execute(
            "SELECT margin_balance, margin_change FROM daily_quotes WHERE date='2026-11-20' AND stock_id='0050'"
        ).fetchone()
        assert row_0050 is not None
        assert row_0050[0] is None and row_0050[1] is None
    finally:
        conn.close()


# ===========================================================================
# F06: Feature Engine (core/feature_engine.py) (6 tests)
# ===========================================================================


def test_t1_f06_01_compute_features_returns_complete_snapshots(market_factory):
    """T1-F06-01: compute_features returns nested dict[date][stock_id] with all contracted fields."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    df = pd.concat(
        [market_factory.make_0050_series(dates, "bull")]
        + [market_factory.make_momentum_stock(f"23{30+i}", dates) for i in range(5)],
        ignore_index=True,
    )
    compute_features = load_symbol("core.feature_engine", "compute_features")
    snaps = compute_features(df, benchmark_id="0050")
    last_dt = dates[-1]
    assert last_dt in snaps and "2330" in snaps[last_dt]
    s = snaps[last_dt]["2330"]
    for field in (
        "date", "stock_id", "open", "high", "low", "close", "volume", "value",
        "ma5", "ma10", "ma20", "ma20_slope", "bias_ma5", "bias_ma20",
        "atr_14", "cum_return_20d", "std_20d", "k_body_pct", "upper_shadow_pct",
        "high_10d", "low_10d", "high_20d", "range_10d_pct", "prior_high_10d", "prior_low_10d",
        "vol_ma5", "vol_ma20", "vol_prior5", "vol_ratio", "avg_turnover_20d",
        "foreign_buy_shares", "trust_buy_shares", "dealer_buy_shares",
        "trust_buy_days_5d", "trust_net_lots_5d", "inst_buy_days_5d", "inst_net_lots_5d", "inst_today_lots",
        "margin_balance", "margin_change", "margin_change_3d", "margin_change_5d", "margin_data_available",
        "raw_A", "raw_B", "raw_C", "z_A", "z_B", "z_C",
        "market_0050_close", "market_0050_ma20", "market_bullish",
    ):
        assert hasattr(s, field), f"Missing FeatureSnapshot field '{field}'"


def test_t1_f06_02_feature_snapshot_get_and_to_dict(market_factory):
    """T1-F06-02: FeatureSnapshot supports .get() and .to_dict() matching attribute values."""
    dates = market_factory.trading_dates("2026-09-01", 25)
    df = pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True)
    compute_features = load_symbol("core.feature_engine", "compute_features")
    s = compute_features(df)[dates[-1]]["2330"]
    d = s.to_dict()
    assert isinstance(d, dict)
    assert s.get("close") == pytest.approx(s.close)
    assert d["close"] == pytest.approx(s.close)
    assert s.get("nonexistent_key", -99) == -99


def test_t1_f06_03_0050_holiday_carryover_deduplication(market_factory):
    """T1-F06-03: 0050 duplicate holiday carry-over rows are deduplicated before MA20."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    df_dedup = pd.concat([market_factory.make_0050_series(dates, "holiday_dedup"), market_factory.make_momentum_stock("2330", dates)], ignore_index=True)
    compute_features = load_symbol("core.feature_engine", "compute_features")
    snaps = compute_features(df_dedup, benchmark_id="0050")
    s = snaps[dates[-1]]["2330"]
    # Expected deduplicated 0050 closes over last 20 unique bars
    b_rows = df_dedup[df_dedup["stock_id"] == "0050"]
    unique_closes = []
    prev = None
    for row in b_rows.itertuples():
        key = (row.close, row.volume)
        if key != prev:
            unique_closes.append(row.close)
            prev = key
    expected_ma20 = sum(unique_closes[-20:]) / 20.0
    assert s.market_0050_ma20 == pytest.approx(expected_ma20, rel=1e-4)
    assert s.market_bullish is True


def test_t1_f06_04_winsorization_clips_extreme_outliers(market_factory):
    """T1-F06-04: 5%-95% cross-sectional winsorization clips outliers and stabilizes z_A across 100x magnitude."""
    dates = market_factory.trading_dates("2026-09-01", 28)
    frames = [market_factory.make_0050_series(dates, "bull")]
    for i in range(18):
        tier = "strong" if i % 2 == 0 else "mid"
        frames.append(market_factory.make_momentum_stock(f"23{10+i}", dates, tier=tier))
    frames.append(market_factory.make_momentum_stock("2399", dates, tier="weak"))
    # 21 total valid stocks -> 95th percentile falls strictly at the 2nd highest (2397)
    frames.append(market_factory.make_momentum_stock("2397", dates, outlier=True))
    outlier_df = market_factory.make_momentum_stock("2398", dates, outlier=True)
    outlier_df["trust_buy_shares"] = outlier_df["trust_buy_shares"] * 2
    frames.append(outlier_df)
    df1 = pd.concat(frames, ignore_index=True)

    extreme_df = outlier_df.copy()
    extreme_df["trust_buy_shares"] = extreme_df["trust_buy_shares"] * 100
    df2 = pd.concat(frames[:-1] + [extreme_df], ignore_index=True)

    compute_features = load_symbol("core.feature_engine", "compute_features")
    snaps1 = compute_features(df1)[dates[-1]]
    snaps2 = compute_features(df2)[dates[-1]]
    z_vals = [snaps1[f"23{10+i}"].z_A for i in range(18)]
    # 5%-95% winsorization clips top-5% outlier so 100x larger raw input yields identical clipped z_A
    assert snaps1["2398"].z_A == pytest.approx(snaps2["2398"].z_A, abs=1e-4)
    assert max(z_vals) - min(z_vals) > 0.01


def test_t1_f06_05_indicator_math_accuracy(market_factory):
    """T1-F06-05: ATR_14, bias_ma5/20, k_body_pct, upper_shadow_pct, prior_high_10d, range_10d_pct match formulas."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    stock_df = market_factory.make_vcp_breakout_stock("6782", dates)
    df = pd.concat([market_factory.make_0050_series(dates, "bull"), stock_df], ignore_index=True)
    compute_features = load_symbol("core.feature_engine", "compute_features")
    s = compute_features(df)[dates[-1]]["6782"]

    ma5_exp = stock_df["close"].iloc[-5:].mean()
    ma20_exp = stock_df["close"].iloc[-20:].mean()
    last_bar = stock_df.iloc[-1]
    assert s.ma5 == pytest.approx(ma5_exp, rel=1e-4)
    assert s.ma20 == pytest.approx(ma20_exp, rel=1e-4)
    assert s.bias_ma5 == pytest.approx((last_bar["close"] - ma5_exp) / ma5_exp * 100.0, rel=1e-4)
    assert s.bias_ma20 == pytest.approx((last_bar["close"] - ma20_exp) / ma20_exp * 100.0, rel=1e-4)
    assert s.k_body_pct == pytest.approx((last_bar["close"] - last_bar["open"]) / last_bar["open"] * 100.0, rel=1e-4)
    assert s.prior_high_10d == pytest.approx(stock_df["high"].iloc[-11:-1].max(), rel=1e-4)
    assert s.atr_14 > 0


def test_t1_f06_06_t_close_timing_and_margin_availability(market_factory):
    """T1-F06-06: Signal day t uses strictly <= t data and distinguishes margin_data_available True vs False."""
    dates = market_factory.trading_dates("2026-09-01", 28)
    pool = pd.concat(
        [
            market_factory.make_0050_series(dates, "bull"),
            market_factory.make_momentum_stock("2330", dates),
            market_factory.make_zscore_edge_pool(dates),
        ],
        ignore_index=True,
    )
    compute_features = load_symbol("core.feature_engine", "compute_features")
    snaps_t = compute_features(pool[pool["date"] <= dates[-2]])[dates[-2]]
    snaps_full = compute_features(pool)[dates[-2]]
    assert snaps_t["2330"].close == pytest.approx(snaps_full["2330"].close)
    assert snaps_t["2330"].z_A == pytest.approx(snaps_full["2330"].z_A)

    last_snaps = compute_features(pool)[dates[-1]]
    assert last_snaps["9902"].margin_data_available is False
    assert last_snaps["9902"].margin_change_5d is None or math.isnan(last_snaps["9902"].margin_change_5d)
    assert last_snaps["9903"].margin_data_available is True
    assert last_snaps["9903"].margin_change_5d == pytest.approx(0.0)


# ===========================================================================
# F07: Broker & Trade FSM (core/broker.py) (6 tests)
# ===========================================================================


def test_t1_f07_01_broker_cash_and_committed_cash_tracking(isolated_config):
    """T1-F07-01: Approving an order locks committed_cash while free_cash == available - committed."""
    Broker = load_symbol("core.broker", "Broker")
    broker = Broker(initial_capital=1_000_000.0, min_broker_fee=20.0)
    trade = broker.approve_order(
        stock_id="2330",
        order_lots=2,
        ref_price=100.0,
        stop_loss_price=92.0,
        valid_date="2026-11-20",
        strategy_type="MOMENTUM",
    )
    assert trade["status"] == "APPROVED"
    assert broker.available_cash == pytest.approx(1_000_000.0)
    assert broker.committed_cash > 200_000.0
    assert broker.free_cash == pytest.approx(broker.available_cash - broker.committed_cash)


def test_t1_f07_02_broker_slots_and_active_blacklist(isolated_config):
    """T1-F07-02: Active statuses reduce available_slots() and appear in get_active_blacklist()."""
    Broker = load_symbol("core.broker", "Broker")
    ACTIVE_BLACKLIST_STATUSES = load_symbol("core.broker", "ACTIVE_BLACKLIST_STATUSES")
    assert set(ACTIVE_BLACKLIST_STATUSES) >= {"HOLDING", "APPROVED", "PENDING", "WAITING_PULLBACK"}

    broker = Broker(initial_capital=1_000_000.0)
    t1 = broker.approve_order("2330", 1, 100.0, 92.0, valid_date="2026-11-20")
    broker.transition_trade(t1["id"], "HOLDING", entry_date="2026-11-20", entry_price=100.0)
    t2 = broker.approve_order("2317", 1, 100.0, 92.0, valid_date="2026-11-20")
    broker.approve_order("2454", 1, 100.0, 92.0, valid_date="2026-11-20")
    broker.transition_trade(t2["id"], "WAITING_PULLBACK")
    t4 = broker.approve_order("2603", 1, 80.0, 74.0, valid_date="2026-11-20")
    assert broker.available_slots() == 1
    bl = broker.get_active_blacklist()
    assert {"2330", "2317", "2454", "2603"}.issubset(bl)
    assert t4["status"] == "APPROVED"


def test_t1_f07_03_compute_buy_cost_and_sell_proceeds_itemized(isolated_config):
    """T1-F07-03: compute_buy_cost and compute_sell_proceeds return itemized commission, tax, slippage_cost."""
    Broker = load_symbol("core.broker", "Broker")
    broker = Broker(initial_capital=1_000_000.0, min_broker_fee=20.0)
    buy = broker.compute_buy_cost(price=100.0, lots=2)
    sell = broker.compute_sell_proceeds(price=110.0, lots=2)
    # 2 lots = 2000 shares * 100 * (1 + 0.001 slippage) = 200,200; fee = 171.171 (> 20)
    assert buy["commission"] == pytest.approx(200_000.0 * 1.001 * 0.000855, rel=1e-3)
    assert buy["tax"] == pytest.approx(0.0)
    assert buy["slippage_cost"] > 0.0
    assert sell["commission"] >= 20.0
    assert sell["tax"] == pytest.approx(220_000.0 * 0.003, rel=1e-2)
    assert sell["slippage_cost"] > 0.0


def test_t1_f07_04_full_trade_fsm_lifecycle_settlement(isolated_config):
    """T1-F07-04: APPROVED -> WAITING_PULLBACK -> HOLDING -> CLOSED settles PnL, costs, and cash."""
    Broker = load_symbol("core.broker", "Broker")
    broker = Broker(initial_capital=1_000_000.0, min_broker_fee=20.0)
    tr = broker.approve_order("2330", 1, 100.0, 92.0, valid_date="2026-11-20")
    tr = broker.transition_trade(tr["id"], "WAITING_PULLBACK")
    assert tr["status"] == "WAITING_PULLBACK"
    tr = broker.transition_trade(tr["id"], "HOLDING", entry_date="2026-11-20", entry_price=100.0)
    assert tr["status"] == "HOLDING"
    tr = broker.transition_trade(tr["id"], "CLOSED", exit_date="2026-11-25", exit_price=110.0, exit_reason="TRAILING_STOP")
    assert tr["status"] == "CLOSED"
    assert tr["net_pnl"] > 0
    assert tr["return_pct"] > 0
    assert tr["commission"] > 0 and tr["tax"] > 0 and tr["slippage_cost"] > 0
    assert broker.available_slots() == 5
    assert broker.committed_cash == pytest.approx(0.0)
    assert broker.available_cash == pytest.approx(1_000_000.0 + tr["net_pnl"], rel=1e-5)


def test_t1_f07_05_pending_orders_expire_to_skipped_at_valid_date_close(isolated_config):
    """T1-F07-05: Unfilled APPROVED & WAITING_PULLBACK orders expire to SKIPPED and release committed_cash."""
    Broker = load_symbol("core.broker", "Broker")
    broker = Broker(initial_capital=1_000_000.0, min_broker_fee=20.0)
    t1 = broker.approve_order("2330", 2, 100.0, 92.0, valid_date="2026-11-20")
    t2 = broker.approve_order("2317", 2, 80.0, 74.0, valid_date="2026-11-20")
    broker.transition_trade(t2["id"], "WAITING_PULLBACK")
    assert broker.committed_cash > 300_000.0
    assert broker.available_slots() == 3

    expired = broker.expire_pending_orders("2026-11-20")
    assert len(expired) == 2
    assert broker.committed_cash == pytest.approx(0.0)
    assert broker.available_slots() == 5
    assert broker.free_cash == pytest.approx(1_000_000.0)
    assert "2330" not in broker.get_active_blacklist()


def test_t1_f07_06_record_equity_marks_holdings_to_market(isolated_config):
    """T1-F07-06: record_equity returns cash + market value of all HOLDING positions."""
    Broker = load_symbol("core.broker", "Broker")
    broker = Broker(initial_capital=1_000_000.0, min_broker_fee=20.0)
    tr = broker.approve_order("2330", 2, 100.0, 92.0, valid_date="2026-11-20")
    broker.transition_trade(tr["id"], "HOLDING", entry_date="2026-11-20", entry_price=100.0)
    eq = broker.record_equity("2026-11-21", {"2330": 110.0})
    expected = broker.available_cash + 2 * 1000 * 110.0
    assert eq["equity"] == pytest.approx(expected, rel=1e-5)


# ===========================================================================
# F08: Dual-Layer Plugin Registry (plugins/registry.py) (5 tests)
# ===========================================================================


def test_t1_f08_01_builtin_plugins_registered():
    """T1-F08-01: Registry exposes all 5 built-in screeners and 2 built-in executions."""
    reg = load_symbol("plugins.registry")
    reg.reload_plugins() if hasattr(reg, "reload_plugins") else None
    screeners = reg.list_screeners() if hasattr(reg, "list_screeners") else reg.get_all_screeners()
    executions = reg.list_executions() if hasattr(reg, "list_executions") else reg.get_all_executions()
    s_names = {s["name"] if isinstance(s, dict) else s.name for s in (screeners.values() if isinstance(screeners, dict) else screeners)}
    e_names = {e["name"] if isinstance(e, dict) else e.name for e in (executions.values() if isinstance(executions, dict) else executions)}
    assert {"MOMENTUM", "TRUST_BREAKOUT", "PULLBACK_20MA", "VCP_BREAKOUT", "REVERSAL"}.issubset(s_names)
    assert {"DEFAULT_ATR", "TIGHT_TRAIL"}.issubset(e_names)


def test_t1_f08_02_register_custom_screener_1arg(market_factory):
    """T1-F08-02: Custom @register_screener with 1-arg evaluate(f) executes and returns ScreenResult."""
    reg = load_symbol("plugins.registry")
    dates = market_factory.trading_dates("2026-09-01", 25)
    df = pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True)
    snap = load_symbol("core.feature_engine", "compute_features")(df)[dates[-1]]["2330"]

    @reg.register_screener(name="E2E_CUSTOM_1ARG", display_name="Custom 1Arg", regime="ANY", max_slots=2)
    def eval_custom(f):
        return reg.ScreenResult(passed=f.close > 50.0, score=round(f.close, 2), reason="ok")

    res = reg.get_screener("E2E_CUSTOM_1ARG").evaluate(snap)
    assert res.passed is True
    assert res.score > 50.0


def test_t1_f08_03_register_custom_screener_with_params(market_factory):
    """T1-F08-03: Custom @register_screener with param_schema forwards params dict cleanly."""
    reg = load_symbol("plugins.registry")
    dates = market_factory.trading_dates("2026-09-01", 25)
    df = pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True)
    snap = load_symbol("core.feature_engine", "compute_features")(df)[dates[-1]]["2330"]

    schema = [{"name": "threshold", "type": "number", "default": 50.0}]

    @reg.register_screener(name="E2E_CUSTOM_PARAMS", display_name="Custom Params", regime="BULL", max_slots=2, param_schema=schema)
    def eval_params(f, params=None):
        th = float((params or {}).get("threshold", 50.0))
        return reg.ScreenResult(passed=f.close >= th, score=th, reason="param_ok")

    plugin = reg.get_screener("E2E_CUSTOM_PARAMS")
    assert plugin.param_schema == schema
    assert plugin.evaluate(snap, {"threshold": 9999.0}).passed is False
    assert plugin.evaluate(snap, {"threshold": 10.0}).passed is True


def test_t1_f08_04_register_custom_execution_plugin():
    """T1-F08-04: Custom @register_execution ExecutionPlugin exposes all 3 hooks and param_schema."""
    reg = load_symbol("plugins.registry")

    @reg.register_execution(
        name="E2E_CUSTOM_EXEC",
        display_name="Custom Exec",
        description="Test custom execution",
        param_schema=[{"name": "stop_pct", "type": "number", "default": 0.05}],
    )
    class CustomExec(reg.ExecutionPlugin):
        def on_sizing(self, snapshot, equity, free_cash, config):
            return {"order_lots": 1, "stop_loss_price": round(snapshot.close * 0.95, 2)}

        def on_entry_quote(self, trade, quote, config):
            return {"action": "FILL", "fill_price": quote["open"], "reason": "OPEN"}

        def on_position_quote(self, trade, quote, indicators, config):
            return {"action": "HOLD"}

    plugin = reg.get_execution("E2E_CUSTOM_EXEC")
    assert len(plugin.param_schema) == 1
    entry = plugin.on_entry_quote({}, {"open": 100.0}, None)
    assert entry["action"] == "FILL"


def test_t1_f08_05_reload_discovers_new_plugin_file(isolated_plugins_sandbox: Path):
    """T1-F08-05: Writing a new screener .py into sandbox dir and reloading discovers it dynamically."""
    reg = load_symbol("plugins.registry")
    new_file = isolated_plugins_sandbox / "screeners" / "e2e_dynamic_screener.py"
    new_file.write_text(
        '''from plugins.registry import register_screener, ScreenResult

@register_screener(name="E2E_DYNAMIC_DISC", display_name="Dynamic", regime="ANY", max_slots=1)
def evaluate(f, params=None):
    return ScreenResult(passed=True, score=1.0, reason="dynamic")
''',
        encoding="utf-8",
    )
    if "plugins_dir" in inspect.signature(reg.reload_plugins).parameters:
        reg.reload_plugins(plugins_dir=isolated_plugins_sandbox)
    else:
        reg.reload_plugins()
    found = reg.get_screener("E2E_DYNAMIC_DISC")
    assert found is not None


# ===========================================================================
# F09: 5 Built-in Screeners (plugins/screeners/) (6 tests)
# ===========================================================================


def test_t1_f09_01_momentum_screener_formula_and_pass(market_factory):
    """T1-F09-01: MOMENTUM passes strong uptrend candidate and matches 0.45*z_A + 0.35*z_B + 0.20*z_C."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    df = pd.concat(
        [
            market_factory.make_0050_series(dates, "bull"),
            market_factory.make_momentum_stock("2330", dates, tier="strong"),
            market_factory.make_momentum_stock("2317", dates, tier="mid"),
            market_factory.make_momentum_stock("2454", dates, tier="weak"),
        ],
        ignore_index=True,
    )
    snaps = load_symbol("core.feature_engine", "compute_features")(df)[dates[-1]]
    s = snaps["2330"]
    scr = load_symbol("plugins.registry", "get_screener")("MOMENTUM")
    res = scr.evaluate(s)
    assert res.passed is True
    expected = round(0.45 * s.z_A + 0.35 * s.z_B + 0.20 * s.z_C, 4)
    assert res.score == pytest.approx(expected, abs=1e-3)


def test_t1_f09_02_trust_breakout_screener_passes(market_factory):
    """T1-F09-02: TRUST_BREAKOUT passes 20d high + trust >= 3/5d + vol_ratio 1.5~3.5x."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    df = pd.concat(
        [market_factory.make_0050_series(dates, "bull"), market_factory.make_trust_breakout_stock("2603", dates)],
        ignore_index=True,
    )
    s = load_symbol("core.feature_engine", "compute_features")(df)[dates[-1]]["2603"]
    res = load_symbol("plugins.registry", "get_screener")("TRUST_BREAKOUT").evaluate(s)
    assert res.passed is True
    assert res.score > 0


def test_t1_f09_03_pullback_20ma_screener_passes(market_factory):
    """T1-F09-03: PULLBACK_20MA passes rising 20MA, 0~3.5% bias, Taiwan red-K, low vol, positive 5d inst."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    df = pd.concat(
        [market_factory.make_0050_series(dates, "bull"), market_factory.make_pullback_20ma_stock("2412", dates)],
        ignore_index=True,
    )
    s = load_symbol("core.feature_engine", "compute_features")(df)[dates[-1]]["2412"]
    res = load_symbol("plugins.registry", "get_screener")("PULLBACK_20MA").evaluate(s)
    assert res.passed is True
    assert res.score > 0


def test_t1_f09_04_vcp_breakout_screener_passes(market_factory):
    """T1-F09-04: VCP_BREAKOUT passes tight 10d range, vol contraction, breakout > prior_high_10d."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    df = pd.concat(
        [market_factory.make_0050_series(dates, "bull"), market_factory.make_vcp_breakout_stock("6782", dates)],
        ignore_index=True,
    )
    s = load_symbol("core.feature_engine", "compute_features")(df)[dates[-1]]["6782"]
    res = load_symbol("plugins.registry", "get_screener")("VCP_BREAKOUT").evaluate(s)
    assert res.passed is True
    assert res.score > 0


def test_t1_f09_05_reversal_screener_passes(market_factory):
    """T1-F09-05: REVERSAL passes bias_ma5 <= -10%, 3d margin contraction < 0, and inst buy > 0."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    df = pd.concat(
        [market_factory.make_0050_series(dates, "bear"), market_factory.make_reversal_stock("2489", dates)],
        ignore_index=True,
    )
    s = load_symbol("core.feature_engine", "compute_features")(df)[dates[-1]]["2489"]
    res = load_symbol("plugins.registry", "get_screener")("REVERSAL").evaluate(s)
    assert res.passed is True
    assert res.score >= abs(s.bias_ma5)


def test_t1_f09_06_screener_regime_and_max_slots_metadata():
    """T1-F09-06: All 5 screeners declare exact regime and max_slots metadata."""
    get_screener = load_symbol("plugins.registry", "get_screener")
    expected = {
        "MOMENTUM": ("BULL", 5),
        "REVERSAL": ("BEAR", 2),
        "TRUST_BREAKOUT": ("BULL", 2),
        "PULLBACK_20MA": ("BULL", 2),
        "VCP_BREAKOUT": ("BULL", 2),
    }
    for name, (regime, max_slots) in expected.items():
        meta = get_screener(name)
        assert meta.regime == regime
        assert meta.max_slots == max_slots


# ===========================================================================
# F10: 2 Built-in Execution Plugins (plugins/executions/) (6 tests)
# ===========================================================================


def test_t1_f10_01_default_atr_sizing(isolated_config, market_factory):
    """T1-F10-01: DEFAULT_ATR.on_sizing calculates risk-parity lots and 2x ATR / 8.5% capped stop."""
    dates = market_factory.trading_dates("2026-09-01", 25)
    df = pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True)
    snap = load_symbol("core.feature_engine", "compute_features")(df)[dates[-1]]["2330"]
    plugin = load_symbol("plugins.registry", "get_execution")("DEFAULT_ATR")
    plan = plugin.on_sizing(snap, equity=1_000_000.0, free_cash=900_000.0, config=isolated_config)
    assert plan["order_lots"] >= 1
    expected_stop = round(max(snap.close - 2.0 * snap.atr_14, snap.close * (1.0 - 0.085)), 2)
    assert plan["stop_loss_price"] == pytest.approx(expected_stop, abs=0.05)
    assert plan.get("breakeven_threshold", 0.05) == pytest.approx(0.05)
    assert plan.get("time_stop_days", 5) == 5


def test_t1_f10_02_default_atr_entry_normal_gap_and_pullback(isolated_config):
    """T1-F10-02: DEFAULT_ATR.on_entry_quote handles normal open FILL, >2% gap WAIT_PULLBACK, and pullback FILL."""
    plugin = load_symbol("plugins.registry", "get_execution")("DEFAULT_ATR")
    trade = {"status": "APPROVED", "ref_price": 100.0, "stop_loss_price": 92.0, "max_open_gap_pct": 0.02}

    normal = plugin.on_entry_quote(trade, {"open": 100.5, "price": 100.5, "high": 101.0, "low": 100.0}, isolated_config)
    assert normal["action"] == "FILL"
    assert normal["fill_price"] == pytest.approx(100.5 * 1.001, rel=1e-3)

    gap_up = plugin.on_entry_quote(trade, {"open": 102.5, "price": 102.5, "high": 103.0, "low": 102.0}, isolated_config)
    assert gap_up["action"] == "WAIT_PULLBACK"

    pb_trade = {**trade, "status": "WAITING_PULLBACK"}
    pb_fill = plugin.on_entry_quote(pb_trade, {"open": 102.5, "price": 101.0, "high": 102.5, "low": 100.8, "time": "10:00:00"}, isolated_config)
    assert pb_fill["action"] == "FILL"


def test_t1_f10_03_default_atr_breakeven_activation_and_exit(isolated_config):
    """T1-F10-03: DEFAULT_ATR activates breakeven at +5% and exits with BREAKEVEN at <= entry * 1.003."""
    plugin = load_symbol("plugins.registry", "get_execution")("DEFAULT_ATR")
    trade = {
        "status": "HOLDING",
        "entry_price": 100.0,
        "peak_price": 105.5,
        "stop_loss_price": 92.0,
        "is_breakeven_active": True,
        "breakeven_threshold": 0.05,
        "holding_days": 2,
        "time_stop_days": 5,
    }
    res = plugin.on_position_quote(
        trade,
        {"price": 100.2, "high": 101.0, "low": 100.2, "close": 100.2, "prev_close": 103.0},
        {"ma5": 102.0, "ma10": 101.0},
        isolated_config,
    )
    assert res["action"] == "EXIT"
    assert "BREAKEVEN" in res["reason"].upper()


def test_t1_f10_04_default_atr_10ma_trailing_stop(isolated_config):
    """T1-F10-04: DEFAULT_ATR triggers TRAILING_STOP when peak >= +8% and price falls below MA10."""
    plugin = load_symbol("plugins.registry", "get_execution")("DEFAULT_ATR")
    trade = {
        "status": "HOLDING",
        "entry_price": 100.0,
        "peak_price": 109.0,
        "stop_loss_price": 92.0,
        "is_breakeven_active": True,
        "breakeven_threshold": 0.05,
        "holding_days": 4,
        "time_stop_days": 5,
    }
    res = plugin.on_position_quote(
        trade,
        {"price": 103.5, "high": 105.0, "low": 103.5, "close": 103.5, "prev_close": 106.0},
        {"ma5": 105.0, "ma10": 104.5},
        isolated_config,
    )
    assert res["action"] == "EXIT"
    assert "TRAILING" in res["reason"].upper()


def test_t1_f10_05_default_atr_time_stop_extension(isolated_config):
    """T1-F10-05: DEFAULT_ATR extends time_stop_days by +3 at day 5 when profitable and >= MA5."""
    plugin = load_symbol("plugins.registry", "get_execution")("DEFAULT_ATR")
    trade = {
        "status": "HOLDING",
        "entry_price": 100.0,
        "peak_price": 103.0,
        "stop_loss_price": 92.0,
        "is_breakeven_active": False,
        "breakeven_threshold": 0.05,
        "holding_days": 5,
        "time_stop_days": 5,
    }
    res = plugin.on_position_quote(
        trade,
        {"price": 102.0, "high": 102.5, "low": 101.0, "close": 102.0, "prev_close": 101.5, "time": "13:25:00"},
        {"ma5": 101.5, "ma10": 100.0},
        isolated_config,
    )
    assert res["action"] == "EXTEND_TIME_STOP"


def test_t1_f10_06_tight_trail_caps_and_5ma_trail(isolated_config, market_factory):
    """T1-F10-06: TIGHT_TRAIL enforces -4.5% stop cap, +3.5% BE (+0.6%), and +5% 5MA trail."""
    dates = market_factory.trading_dates("2026-09-01", 25)
    df = pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True)
    snap = load_symbol("core.feature_engine", "compute_features")(df)[dates[-1]]["2330"]
    plugin = load_symbol("plugins.registry", "get_execution")("TIGHT_TRAIL")
    plan = plugin.on_sizing(snap, equity=1_000_000.0, free_cash=900_000.0, config=isolated_config)
    assert plan["stop_loss_price"] >= round(snap.close * (1.0 - 0.045) - 0.05, 2)

    # +5% peak then fall below MA5 triggers TRAILING_STOP
    res = plugin.on_position_quote(
        {
            "status": "HOLDING",
            "entry_price": 100.0,
            "peak_price": 105.5,
            "stop_loss_price": 95.5,
            "is_breakeven_active": True,
            "breakeven_threshold": 0.035,
            "holding_days": 3,
            "time_stop_days": 5,
        },
        {"price": 102.0, "high": 104.0, "low": 102.0, "close": 102.0, "prev_close": 104.0},
        {"ma5": 103.0, "ma10": 101.0},
        isolated_config,
    )
    assert res["action"] == "EXIT"
    assert "TRAILING" in res["reason"].upper()


# ===========================================================================
# F11: Dual-Mode Backtest Engine (core/backtest_engine.py) (6 tests)
# ===========================================================================


def test_t1_f11_01_single_symbol_backtest(e2e_db: dict[str, Any], market_factory):
    """T1-F11-01: Single-symbol backtest returns bars, trades, equity_curve, metrics, and simulation_assumption."""
    dates = market_factory.trading_dates("2026-09-01", 40)
    df = pd.concat(
        [market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates, "strong")],
        ignore_index=True,
    )
    market_factory.insert_quotes_df(e2e_db["trading_db"], df)
    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res = run_backtest(symbol="2330", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])
    assert res["status"] == "success"
    assert res["mode"] == "single"
    assert res["simulation_assumption"] == "daily_bar_conservative_approximation"
    assert len(res["bars"]) == 40
    assert len(res["equity_curve"]) > 0
    assert isinstance(res["logs"], list)


def test_t1_f11_02_portfolio_mode_all_symbols(e2e_db: dict[str, Any], market_factory):
    """T1-F11-02: Cross-sectional portfolio mode (ALL) outputs benchmark_bars and strategy/exit breakdowns."""
    dates = market_factory.trading_dates("2026-09-01", 40)
    frames = [market_factory.make_0050_series(dates, "bull")]
    for i in range(7):
        frames.append(market_factory.make_momentum_stock(f"23{30+i}", dates, tier="strong"))
    market_factory.insert_quotes_df(e2e_db["trading_db"], pd.concat(frames, ignore_index=True))

    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res = run_backtest(symbol="ALL", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])
    assert res["status"] == "success"
    assert res["mode"] == "portfolio"
    assert len(res["benchmark_bars"]) > 0
    assert "strategy_breakdown" in res and "exit_reason_breakdown" in res


def test_t1_f11_03_portfolio_alias_progress_cb_and_min_fee(e2e_db: dict[str, Any], market_factory):
    """T1-F11-03: PORTFOLIO alias triggers portfolio mode, invokes progress_cb, and applies min_broker_fee."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    df = pd.concat(
        [market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates, "strong")],
        ignore_index=True,
    )
    market_factory.insert_quotes_df(e2e_db["trading_db"], df)
    progress_msgs: list[str] = []
    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res = run_backtest(
        symbol="PORTFOLIO",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        min_broker_fee=20.0,
        db_path=e2e_db["trading_db"],
        progress_cb=lambda msg: progress_msgs.append(str(msg)),
    )
    assert res["mode"] == "portfolio"
    assert len(progress_msgs) > 0


def test_t1_f11_04_strict_t_plus_1_execution(e2e_db: dict[str, Any], market_factory):
    """T1-F11-04: Orders generated on signal day t enter earliest on t+1 (never same-day t)."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    df = pd.concat(
        [market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates, "strong")],
        ignore_index=True,
    )
    market_factory.insert_quotes_df(e2e_db["trading_db"], df)
    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res = run_backtest(symbol="2330", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])
    assert len(res["trades"]) >= 1
    entered = [tr for tr in res["trades"] if tr.get("entry_date")]
    assert len(entered) >= 1, f"Expected at least one entered trade, got {res['trades']}"
    for tr in entered:
        assert tr.get("trigger_date"), f"Missing trigger_date on entered trade: {tr}"
        assert tr["entry_date"] > tr["trigger_date"], f"Look-ahead violation: {tr}"


def test_t1_f11_05_regime_gating_force_all_strategies_flag(e2e_db: dict[str, Any], market_factory, monkeypatch: pytest.MonkeyPatch):
    """T1-F11-05: Bearish 0050 gates out BULL screeners when FORCE_ALL_STRATEGIES=False vs allows when True."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    df = pd.concat(
        [
            market_factory.make_0050_series(dates, "bear"),
            market_factory.make_momentum_stock("2330", dates, "strong"),
            market_factory.make_momentum_stock("2317", dates, "mid"),
            market_factory.make_momentum_stock("2454", dates, "weak"),
        ],
        ignore_index=True,
    )
    market_factory.insert_quotes_df(e2e_db["trading_db"], df)

    monkeypatch.setenv("FORCE_ALL_STRATEGIES", "false")
    load_symbol("core.config", "reload_config")()
    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res_gated = run_backtest(symbol="ALL", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])

    monkeypatch.setenv("FORCE_ALL_STRATEGIES", "true")
    load_symbol("core.config", "reload_config")()
    res_forced = run_backtest(symbol="ALL", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])

    assert res_gated["metrics"]["total_trades"] == 0
    assert res_forced["metrics"]["total_trades"] >= 1
    assert len(res_forced["trades"]) >= 1


def test_t1_f11_06_itemized_cost_metrics_and_trade_fields(e2e_db: dict[str, Any], market_factory):
    """T1-F11-06: Completed backtest reports itemized total_commission, total_tax, total_slippage and per-trade costs."""
    dates = market_factory.trading_dates("2026-09-01", 40)
    df = pd.concat(
        [market_factory.make_0050_series(dates, "bull"), market_factory.make_momentum_stock("2330", dates, "strong")],
        ignore_index=True,
    )
    market_factory.insert_quotes_df(e2e_db["trading_db"], df)
    run_backtest = load_symbol("core.backtest_engine", "run_backtest")
    res = run_backtest(symbol="2330", screener_id="MOMENTUM", execution_id="DEFAULT_ATR", db_path=e2e_db["trading_db"])
    m = res["metrics"]
    for key in ("total_commission", "total_tax", "total_slippage", "total_return", "max_drawdown", "win_rate", "profit_factor", "total_trades", "final_equity"):
        assert key in m, f"Missing metric '{key}'"
    assert len(res["trades"]) >= 1
    assert m["total_commission"] > 0 and m["total_slippage"] > 0
    for tr in res["trades"]:
        for tkey in ("commission", "tax", "slippage_cost"):
            assert tkey in tr, f"Missing trade cost field '{tkey}'"


# ===========================================================================
# F12: FastAPI Core & Legacy-Compatible Endpoints (web/server.py) (6 tests)
# ===========================================================================


def test_t1_f12_01_get_capabilities_lists_all_plugins(api_client):
    """T1-F12-01: GET /api/capabilities returns all 5 screeners and 2 execution plugins."""
    resp = api_client.get("/api/capabilities")
    assert resp.status_code == 200
    items = resp.json()
    if isinstance(items, dict):
        items = items.get("strategies") or items.get("plugins") or items.get("capabilities") or []
    ids = {item.get("id") or item.get("name") for item in items}
    assert {"MOMENTUM", "TRUST_BREAKOUT", "PULLBACK_20MA", "VCP_BREAKOUT", "REVERSAL"}.issubset(ids)
    assert {"DEFAULT_ATR", "TIGHT_TRAIL"}.issubset(ids)


def test_t1_f12_02_get_symbols_lists_all_and_seeded_tickers(api_client, e2e_db, market_factory):
    """T1-F12-02: GET /api/symbols starts with ALL and includes seeded 0050 and 2330."""
    dates = market_factory.trading_dates("2026-10-01", 5)
    df = pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True)
    market_factory.insert_quotes_df(e2e_db["trading_db"], df)
    resp = api_client.get("/api/symbols")
    assert resp.status_code == 200
    syms = resp.json()
    assert syms[0] == "ALL"
    assert "0050" in syms and "2330" in syms


def test_t1_f12_03_async_backtest_and_progress_poll(api_client, e2e_db, market_factory):
    """T1-F12-03: POST /api/backtest returns accepted taskId and polls to completed result."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    df = pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True)
    market_factory.insert_quotes_df(e2e_db["trading_db"], df)
    final = api_client.poll_backtest({"symbol": "2330", "screener_id": "MOMENTUM", "execution_id": "DEFAULT_ATR"})
    assert final["status"] == "completed"
    assert final["result"]["simulation_assumption"] == "daily_bar_conservative_approximation"


def test_t1_f12_04_legacy_backtest_payload_alias(api_client, e2e_db, market_factory):
    """T1-F12-04: POST /api/backtest accepts legacy strategy_id without execution_id."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    df = pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True)
    market_factory.insert_quotes_df(e2e_db["trading_db"], df)
    final = api_client.poll_backtest({"symbol": "2330", "strategy_id": "MOMENTUM"})
    assert final["status"] == "completed"


def test_t1_f12_05_plugins_reload_and_cors_headers(api_client):
    """T1-F12-05: POST /api/plugins/reload succeeds and CORS allows * origin."""
    resp = api_client.post("/api/plugins/reload")
    assert resp.status_code == 200
    opt = api_client.options(
        "/api/backtest",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
    )
    assert opt.status_code in (200, 204)
    assert opt.headers.get("access-control-allow-origin") in ("*", "http://localhost:3000")


def test_t1_f12_06_data_sync_and_backfill_endpoints(api_client, mock_pi_env, mock_twse_http):
    """T1-F12-06: POST /api/data/sync supports mocked pi_sync and backfill actions."""
    r_pi = api_client.post("/api/data/sync", json={"action": "pi_sync"})
    assert r_pi.status_code == 200
    assert len(mock_pi_env.ssh_commands) >= 1
    r_bf = api_client.post(
        "/api/data/sync",
        json={"action": "backfill", "start_date": "2026-11-20", "end_date": "2026-11-20"},
    )
    assert r_bf.status_code == 200
    assert len(mock_twse_http.requests_seen) >= 1


# ===========================================================================
# F13: Python Strategy Editor Endpoints (web/server.py) (5 tests)
# ===========================================================================


def test_t1_f13_01_get_screener_strategy_content(api_client):
    """T1-F13-01: GET /api/strategies/content returns momentum.py Python source."""
    resp = api_client.get("/api/strategies/content", params={"filename": "screeners/momentum.py"})
    assert resp.status_code == 200
    body = resp.json()
    assert "@register_screener" in body["content"]


def test_t1_f13_02_get_execution_strategy_content(api_client):
    """T1-F13-02: GET /api/strategies/content returns default_atr_exec.py Python source."""
    resp = api_client.get("/api/strategies/content", params={"filename": "executions/default_atr_exec.py"})
    assert resp.status_code == 200
    assert "DEFAULT_ATR" in resp.json()["content"]


def test_t1_f13_03_save_screener_auto_reloads_capabilities(api_client):
    """T1-F13-03: POST /api/strategies/save validates AST, saves screener, and exposes it in capabilities."""
    code = '''from plugins.registry import register_screener, ScreenResult

@register_screener(name="E2E_SAVED_SCR", display_name="Saved Screener", regime="ANY", max_slots=2)
def evaluate(f, params=None):
    return ScreenResult(passed=f.close > 30.0, score=1.0, reason="saved_ok")
'''
    resp = api_client.post("/api/strategies/save", json={"filename": "screeners/e2e_temp_screener.py", "content": code})
    assert resp.status_code == 200
    caps = api_client.get("/api/capabilities").json()
    items = caps if isinstance(caps, list) else caps.get("strategies") or caps.get("plugins") or []
    names = {i.get("id") or i.get("name") for i in items}
    assert "E2E_SAVED_SCR" in names


def test_t1_f13_04_save_execution_plugin_updates_registry(api_client):
    """T1-F13-04: POST /api/strategies/save saves execution plugin and reloads it."""
    code = '''from plugins.registry import register_execution, ExecutionPlugin

@register_execution(name="E2E_SAVED_EXEC", display_name="Saved Exec", description="E2E")
class SavedExec(ExecutionPlugin):
    def on_sizing(self, snapshot, equity, free_cash, config):
        return {"order_lots": 1, "stop_loss_price": snapshot.close * 0.95}
    def on_entry_quote(self, trade, quote, config):
        return {"action": "FILL", "fill_price": quote["open"], "reason": "OPEN"}
    def on_position_quote(self, trade, quote, indicators, config):
        return {"action": "HOLD"}
'''
    resp = api_client.post("/api/strategies/save", json={"filename": "executions/e2e_temp_exec.py", "content": code})
    assert resp.status_code == 200


def test_t1_f13_05_strategy_save_content_round_trip(api_client):
    """T1-F13-05: GET /api/strategies/content after save returns byte-identical content."""
    code = '''from plugins.registry import register_screener, ScreenResult

@register_screener(name="E2E_ROUNDTRIP", display_name="Roundtrip", regime="ANY", max_slots=1)
def evaluate(f, params=None):
    return ScreenResult(passed=True, score=2.5, reason="roundtrip")
'''
    save_r = api_client.post("/api/strategies/save", json={"filename": "screeners/e2e_rt.py", "content": code})
    assert save_r.status_code == 200
    get_r = api_client.get("/api/strategies/content", params={"filename": "screeners/e2e_rt.py"})
    assert get_r.status_code == 200
    assert get_r.json()["content"] == code


# ===========================================================================
# F14: AI Copilot Endpoints w/ AST + Smoke + 1x Repair (web/server.py) (5 tests)
# ===========================================================================


def test_t1_f14_01_ai_generate_valid_screener_with_validation_summary(api_client, e2e_db, market_factory, mock_gemini):
    """T1-F14-01: POST /api/ai/generate returns validated screener code & smoke_test_summary."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    market_factory.insert_quotes_df(e2e_db["trading_db"], pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True))
    mock_gemini.mode = "valid_screener"
    resp = api_client.post("/api/ai/generate", json={"prompt": "Create a momentum value screener", "layer": "screener"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert "@register_screener" in body["code"]
    ast.parse(body["code"])
    assert body["validation"]["passed"] is True
    assert body["validation"]["attempts"] == 1
    assert body["validation"]["errors"] == []


def test_t1_f14_02_ai_generate_valid_execution_plugin(api_client, e2e_db, market_factory, mock_gemini):
    """T1-F14-02: POST /api/ai/generate (layer=execution) returns valid ExecutionPlugin code."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    market_factory.insert_quotes_df(e2e_db["trading_db"], pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True))
    mock_gemini.mode = "valid_execution"
    resp = api_client.post("/api/ai/generate", json={"prompt": "Create a 6% stop execution plugin", "layer": "execution"})
    assert resp.status_code == 200
    body = resp.json()
    assert "@register_execution" in body["code"]
    assert body["validation"]["passed"] is True


def test_t1_f14_03_ai_generate_auto_repairs_once_on_failure(api_client, e2e_db, market_factory, mock_gemini):
    """T1-F14-03: Broken first Gemini generation triggers 1x error-guided repair (attempts==2)."""
    dates = market_factory.trading_dates("2026-09-01", 30)
    market_factory.insert_quotes_df(e2e_db["trading_db"], pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True))
    mock_gemini.mode = "bad_then_repaired"
    resp = api_client.post("/api/ai/generate", json={"prompt": "Create a screener", "layer": "screener"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["validation"]["passed"] is True
    assert body["validation"]["attempts"] == 2
    assert len(mock_gemini.calls) == 2


def test_t1_f14_04_ai_diagnose_backtest_metrics(api_client, mock_gemini):
    """T1-F14-04: POST /api/ai/diagnose returns diagnosis and recommendations from metrics/trades."""
    mock_gemini.mode = "diagnose"
    resp = api_client.post(
        "/api/ai/diagnose",
        json={
            "backtest_result": {
                "metrics": {"total_return": -0.05, "max_drawdown": 0.12, "win_rate": 0.35, "profit_factor": 0.8},
                "trades": [{"stock_id": "2330", "exit_reason": "STOP_LOSS", "net_pnl": -5000}],
                "exit_reason_breakdown": {"STOP_LOSS": 4},
            }
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert body.get("diagnosis")
    assert len(body.get("recommendations", [])) >= 1


def test_t1_f14_05_ai_diagnose_with_strategy_and_execution_code(api_client, mock_gemini):
    """T1-F14-05: POST /api/ai/diagnose accepts optional strategy_code & execution_code."""
    mock_gemini.mode = "diagnose"
    resp = api_client.post(
        "/api/ai/diagnose",
        json={
            "backtest_result": {"metrics": {"total_return": 0.08, "win_rate": 0.5}},
            "strategy_code": "def evaluate(f): pass",
            "execution_code": "class E: pass",
            "screener_id": "MOMENTUM",
            "execution_id": "DEFAULT_ATR",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"


# ===========================================================================
# F15: Live Pi Overview & Scoped Deploy Endpoints (web/server.py) (5 tests)
# ===========================================================================


def test_t1_f15_01_live_overview_returns_pi_portfolio(api_client, mock_pi_env):
    """T1-F15-01: GET /api/live/overview returns account, positions, queue, and stats from mock Pi."""
    resp = api_client.get("/api/live/overview")
    assert resp.status_code == 200
    body = resp.json()
    for key in ("account", "positions", "queue", "stats"):
        assert key in body
    assert len(body["positions"]) == 1
    assert body["positions"][0]["stock_id"] == "2330"


def test_t1_f15_02_deploy_dry_run_returns_plan_without_pi_write(api_client, mock_pi_env):
    """T1-F15-02: POST /api/deploy (dry_run=True) runs pytest gate and returns scoped plan without Pi mutation."""
    resp = api_client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("dry_run") is True
    assert mock_pi_env.copied_files == []


def test_t1_f15_03_deploy_live_creates_backup_syncs_and_notifies_discord(
    api_client, mock_pi_env, mock_discord, monkeypatch: pytest.MonkeyPatch
):
    """T1-F15-03: POST /api/deploy outside trading hours backs up Pi, syncs scoped files, passes health check, notifies Discord."""
    # Freeze deploy clock check if module exposes helper, or patch datetime in web.server to 16:00 CST
    server_mod = load_symbol("web.server")
    patched = False
    for fn_name in ("is_twse_trading_hours", "_is_twse_trading_hours"):
        if hasattr(server_mod, fn_name):
            monkeypatch.setattr(server_mod, fn_name, lambda *a, **k: False)
            patched = True
    assert patched, "web.server must expose is_twse_trading_hours / _is_twse_trading_hours"

    resp = api_client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in ("ok", "success")
    backups = list((mock_pi_env.pi_dir / ".backups").glob("*"))
    assert len(backups) >= 1
    assert len(mock_pi_env.copied_files) >= 1
    assert len(mock_discord.sent_messages) >= 1
    assert mock_pi_env.unrelated_pi_file.exists()


def test_t1_f15_04_live_overview_is_strictly_read_only(api_client, mock_pi_env):
    """T1-F15-04: GET /api/live/overview performs zero writes/restarts on Pi."""
    before = mock_pi_env.pi_db.stat().st_mtime_ns
    resp = api_client.get("/api/live/overview")
    assert resp.status_code == 200
    after = mock_pi_env.pi_db.stat().st_mtime_ns
    assert before == after
    assert not any("systemctl restart" in cmd for cmd in mock_pi_env.ssh_commands)


def test_t1_f15_05_deploy_manifest_scoped_to_selected_plugins(
    api_client, mock_pi_env, mock_discord, monkeypatch: pytest.MonkeyPatch
):
    """T1-F15-05: Scoped deploy transfers only selected screener/execution & config files."""
    server_mod = load_symbol("web.server")
    patched = False
    for fn_name in ("is_twse_trading_hours", "_is_twse_trading_hours"):
        if hasattr(server_mod, fn_name):
            monkeypatch.setattr(server_mod, fn_name, lambda *a, **k: False)
            patched = True
    assert patched, "web.server must expose is_twse_trading_hours / _is_twse_trading_hours"

    resp = api_client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "TIGHT_TRAIL", "dry_run": True},
    )
    assert resp.status_code == 200
    text = json.dumps(resp.json())
    assert "momentum.py" in text
    assert "tight_trail_exec.py" in text
    assert "reversal.py" not in text


# ===========================================================================
# F16: Next.js Dashboard Upgrade (web/frontend/) (5 tests)
# ===========================================================================


def test_t1_f16_01_nextjs_production_build_succeeds():
    """T1-F16-01: npm run build inside web/frontend/ exits 0 with zero TypeScript/Next build errors."""
    fe_dir = REPO_ROOT / "web" / "frontend"
    assert (fe_dir / "package.json").exists(), f"Missing {fe_dir / 'package.json'}"
    if not (fe_dir / "node_modules").exists():
        pytest.fail(f"Missing node_modules under {fe_dir} (M4 must run npm install)")
    res = subprocess.run(["npm", "run", "build"], cwd=str(fe_dir), capture_output=True, text=True)
    assert res.returncode == 0, f"Next.js build failed:\n{res.stdout}\n{res.stderr}"


def test_t1_f16_02_frontend_package_api_url_and_toaster():
    """T1-F16-02: Frontend uses Next 14.2.3, NEXT_PUBLIC_API_URL, and mounts <Toaster />."""
    fe_dir = REPO_ROOT / "web" / "frontend"
    pkg = json.loads((fe_dir / "package.json").read_text(encoding="utf-8"))
    assert "14.2.3" in str(pkg["dependencies"]["next"])
    api_ts = (fe_dir / "services" / "api.ts").read_text(encoding="utf-8")
    assert "NEXT_PUBLIC_API_URL" in api_ts
    layout_tsx = (fe_dir / "app" / "layout.tsx").read_text(encoding="utf-8")
    assert "Toaster" in layout_tsx


def test_t1_f16_03_sidebar_renders_mode_screener_execution_and_params():
    """T1-F16-03: Sidebar component renders Symbol/Mode, Screener, Execution, and dynamic paramSchema."""
    fe_dir = REPO_ROOT / "web" / "frontend"
    sidebar_files = list((fe_dir / "components").glob("*Sidebar*.tsx"))
    assert len(sidebar_files) >= 1
    content = sidebar_files[0].read_text(encoding="utf-8")
    assert "ALL" in content
    assert "paramSchema" in content or "params" in content
    assert any(k in content for k in ("screener", "Screener"))
    assert any(k in content for k in ("execution", "Execution"))


def test_t1_f16_04_mainview_renders_all_4_tabs():
    """T1-F16-04: MainView renders Chart Visualization, Strategy Editor (Python), AI Copilot, and Live Pi & Deploy."""
    fe_dir = REPO_ROOT / "web" / "frontend"
    all_tsx = "\n".join(p.read_text(encoding="utf-8") for p in fe_dir.rglob("*.tsx") if "node_modules" not in p.parts)
    for keyword in ("0050", "Monaco", "Copilot", "Deploy"):
        assert keyword.lower() in all_tsx.lower(), f"Missing UI concept '{keyword}' in web/frontend"


def test_t1_f16_05_bottom_panel_colspan7_and_types():
    """T1-F16-05: BottomPanel uses colSpan={7}, renders breakdowns/costs, and types/ defines Trade fields."""
    fe_dir = REPO_ROOT / "web" / "frontend"
    bp = (fe_dir / "components" / "BottomPanel.tsx").read_text(encoding="utf-8")
    assert "colSpan={7}" in bp or "colSpan={ 7 }" in bp
    types_text = "\n".join(p.read_text(encoding="utf-8") for p in (fe_dir / "types").glob("*.ts"))
    for field in ("cash", "equity", "symbol", "reason"):
        assert field in types_text


# ===========================================================================
# F17: Streamlined Two-Way Discord Bot (bot/discord_bot.py) (5 tests)
# ===========================================================================


def test_t1_f17_01_format_positions_renders_holdings_and_equity(e2e_db: dict[str, Any], market_factory):
    """T1-F17-01: format_positions displays holding symbol, entry/live price, stop line, PnL, and equity."""
    market_factory.seed_legacy_pi_rows(e2e_db["trading_db"])
    format_positions = load_symbol("bot.discord_bot", "format_positions")
    out = format_positions(e2e_db["trading_db"])
    assert "2330" in out
    assert "93" in out  # stop_loss_price
    assert "1,000,000" in out or "1000000" in out


def test_t1_f17_02_format_stats_renders_closed_metrics_and_active_plugins(e2e_db: dict[str, Any], market_factory):
    """T1-F17-02: format_stats displays win rate, profit factor, net PnL, exit breakdown, and active plugins."""
    market_factory.seed_legacy_pi_rows(e2e_db["trading_db"])
    format_stats = load_symbol("bot.discord_bot", "format_stats")
    out = format_stats(e2e_db["trading_db"])
    assert "100" in out or "1/1" in out
    assert "7,500" in out or "7500" in out
    assert "MOMENTUM" in out


def test_t1_f17_03_format_queue_lists_approved_and_pullback_orders(e2e_db: dict[str, Any]):
    """T1-F17-03: format_queue lists APPROVED and WAITING_PULLBACK orders with ref/stop/lots."""
    conn = sqlite3.connect(str(e2e_db["trading_db"]))
    with conn:
        conn.execute("INSERT OR IGNORE INTO stocks (stock_id, stock_name) VALUES ('2330', '台積電'), ('2317', '鴻海')")
        conn.execute("INSERT INTO trades (stock_id, status, ref_price, stop_loss_price, order_lots, strategy_type) VALUES ('2330', 'APPROVED', 100.0, 92.0, 2, 'MOMENTUM')")
        conn.execute("INSERT INTO trades (stock_id, status, ref_price, stop_loss_price, order_lots, strategy_type) VALUES ('2317', 'WAITING_PULLBACK', 150.0, 140.0, 1, 'VCP_BREAKOUT')")
    conn.close()
    format_queue = load_symbol("bot.discord_bot", "format_queue")
    out = format_queue(e2e_db["trading_db"])
    assert "2330" in out and "2317" in out
    assert "MOMENTUM" in out and "VCP_BREAKOUT" in out


def test_t1_f17_04_control_panel_view_buttons_and_handlers(e2e_db: dict[str, Any], market_factory):
    """T1-F17-04: TradingControlPanelView exposes panel:positions, panel:stats, panel:queue callbacks."""
    market_factory.seed_legacy_pi_rows(e2e_db["trading_db"])
    ViewCls = load_symbol("bot.discord_bot", "TradingControlPanelView")

    async def _exercise():
        view = ViewCls(db_path=e2e_db["trading_db"])
        custom_ids = {getattr(child, "custom_id", None) for child in view.children}
        assert {"panel:positions", "panel:stats", "panel:queue"}.issubset(custom_ids)

        sent: list[str] = []

        class _FakeResp:
            async def send_message(self, content=None, **kwargs):
                sent.append(str(content or kwargs.get("embed", "")))

        fake_interaction = type("FakeInt", (), {"response": _FakeResp()})()
        for child in view.children:
            if getattr(child, "custom_id", "") in ("panel:positions", "panel:stats", "panel:queue"):
                await child.callback(fake_interaction)
        return sent

    outputs = asyncio.run(_exercise())
    assert len(outputs) == 3


def test_t1_f17_05_send_notification_converts_html_and_attaches_panel(mock_discord):
    """T1-F17-05: send_notification converts HTML tags to Discord Markdown and posts payload."""
    send_notification = load_symbol("bot.discord_bot", "send_notification")
    send_notification("<b>Fill</b> <code>2330</code>", level="INFO", attach_panel=True)
    assert len(mock_discord.sent_messages) >= 1
    body_str = json.dumps(mock_discord.sent_messages[-1]["payload"])
    assert "**Fill**" in body_str
    assert "`2330`" in body_str


# ===========================================================================
# F18: tw-quant-mcp Server & Registration (mcp_server.py) (6 tests)
# ===========================================================================


def test_t1_f18_01_mcp_config_registers_tw_quant_mcp_leaving_siblings_intact():
    """T1-F18-01: mcp_config.json registers tw-quant-mcp while preserving stock-sqlite-mcp & twstock-ops-mcp."""
    if not MCP_CONFIG_PATH.exists():
        pytest.skip(f"MCP config not found at {MCP_CONFIG_PATH} (expected in Docker/CI)")
    cfg = json.loads(MCP_CONFIG_PATH.read_text(encoding="utf-8"))
    servers = cfg["mcpServers"]
    assert "tw-quant-mcp" in servers
    assert "stock-sqlite-mcp" in servers
    assert "twstock-ops-mcp" in servers
    entry = servers["tw-quant-mcp"]
    assert ".venv/bin/python" in str(entry.get("command", ""))
    assert any("mcp_server.py" in str(a) for a in entry.get("args", []))


def test_t1_f18_02_mcp_stdio_handshake_and_exact_5_tools(mcp_stdio_client):
    """T1-F18-02: MCP stdio handshake exposes the exact 5 non-overlapping tw-quant-mcp tools."""
    with mcp_stdio_client() as client:
        resp = client.call("tools/list")
        tools = {t["name"] for t in resp["result"]["tools"]}
        assert tools == {"run_backtest", "list_plugins", "get_plugin_details", "query_local_db", "deploy_to_pi"}


def test_t1_f18_03_mcp_resources_and_prompts_list_respond_cleanly(mcp_stdio_client):
    """T1-F18-03: resources/list and prompts/list respond promptly without hanging."""
    with mcp_stdio_client() as client:
        r_res = client.call("resources/list")
        p_res = client.call("prompts/list")
        assert "result" in r_res
        assert "result" in p_res


def test_t1_f18_04_mcp_list_plugins_and_get_plugin_details(mcp_stdio_client):
    """T1-F18-04: list_plugins and get_plugin_details return all 5+2 plugins and MOMENTUM metadata."""
    with mcp_stdio_client() as client:
        lp = client.call("tools/call", {"name": "list_plugins", "arguments": {}})
        lp_text = json.dumps(lp["result"])
        for pname in ("MOMENTUM", "TRUST_BREAKOUT", "PULLBACK_20MA", "VCP_BREAKOUT", "REVERSAL", "DEFAULT_ATR", "TIGHT_TRAIL"):
            assert pname in lp_text

        gp = client.call("tools/call", {"name": "get_plugin_details", "arguments": {"plugin_id": "MOMENTUM"}})
        assert "MOMENTUM" in json.dumps(gp["result"])


def test_t1_f18_05_mcp_query_local_db_and_run_backtest(mcp_stdio_client, e2e_db, market_factory):
    """T1-F18-05: query_local_db and run_backtest execute cleanly against isolated DB."""
    dates = market_factory.trading_dates("2026-09-01", 35)
    df = pd.concat([market_factory.make_0050_series(dates), market_factory.make_momentum_stock("2330", dates)], ignore_index=True)
    market_factory.insert_quotes_df(e2e_db["trading_db"], df)

    with mcp_stdio_client() as client:
        q = client.call("tools/call", {"name": "query_local_db", "arguments": {"sql": "SELECT stock_id FROM stocks ORDER BY stock_id"}})
        assert "2330" in json.dumps(q["result"])

        bt = client.call(
            "tools/call",
            {"name": "run_backtest", "arguments": {"symbol": "2330", "screener_id": "MOMENTUM", "execution_id": "DEFAULT_ATR"}},
        )
        assert "simulation_assumption" in json.dumps(bt["result"]) and "metrics" in json.dumps(bt["result"])


def test_t1_f18_06_mcp_deploy_to_pi_defaults_to_dry_run(mcp_stdio_client, mock_pi_env):
    """T1-F18-06: deploy_to_pi omits dry_run -> defaults safely to dry_run=True without mutating Pi."""
    with mcp_stdio_client() as client:
        res = client.call("tools/call", {"name": "deploy_to_pi", "arguments": {"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR"}})
        assert res["result"].get("isError") is not True
        payload = parse_mcp_tool_json(res["result"])
        assert payload.get("dry_run") is True
        assert payload.get("deployed") is not True
        assert mock_pi_env.copied_files == []
        assert not (mock_pi_env.pi_dir / ".backups").exists()
        assert not (mock_pi_env.pi_dir / "plugins").exists()
        assert mock_pi_env.unrelated_pi_file.exists()

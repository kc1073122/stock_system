"""SQLite database management, WAL-safe Pi read-only sync, and TWSE historical backfill."""

from __future__ import annotations

import os
import re
import shlex
import sqlite3
import subprocess
import tempfile
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import twstock

from core.config import Config, get_config

TWSE_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

_NULL_MARKERS = {"", "--", "---", "----", "-", "N/A", "NA", "nan", "NaN", "None", "null"}
_REQUIRED_PI_TABLES = {"stocks", "daily_quotes", "trades", "account"}


def _resolve_target_db(db_path: Path | str | None, cfg: Config) -> Path:
    if db_path is None:
        return cfg.DB_PATH
    if isinstance(db_path, Path):
        return db_path
    return Path(db_path)


def get_connection(
    db_path: Path | str | None = None,
    *,
    readonly: bool = False,
    timeout: float | None = None,
    row_factory: Any = None,
    config: Config | None = None,
) -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL mode and foreign_keys=ON."""
    cfg = config or get_config()
    target = _resolve_target_db(db_path, cfg)
    eff_timeout = cfg.DB_TIMEOUT if timeout is None else timeout

    if str(target) == ":memory:":
        conn = sqlite3.connect(":memory:", timeout=eff_timeout)
    elif readonly:
        resolved = target.resolve()
        conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, timeout=eff_timeout)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target), timeout=eff_timeout)

    if row_factory is not None:
        conn.row_factory = row_factory

    if not readonly:
        if str(target) != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")

    return conn


def ensure_stock_record(
    conn: sqlite3.Connection,
    stock_id: str,
    stock_name: str | None = None,
) -> None:
    """Ensure static stock metadata exists in the `stocks` table."""
    sid = str(stock_id).strip()
    row = conn.execute("SELECT stock_id FROM stocks WHERE stock_id = ?", (sid,)).fetchone()
    if row is not None:
        return

    info = twstock.codes.get(sid)
    name = (stock_name or (info.name if info else sid)).strip() or sid
    market = info.market if info else "上市"
    industry = info.group if info else "其他"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn.execute(
        """
        INSERT OR IGNORE INTO stocks (stock_id, stock_name, market, industry, is_active, updated_at)
        VALUES (?, ?, ?, ?, 1, ?)
        """,
        (sid, name, market, industry, now_str),
    )


def init_db(db_path: Path | str | None = None, *, config: Config | None = None) -> Path:
    """Initialize Pi-compatible SQLite schema (`stocks`, `trades`, `daily_quotes`, `account`)."""
    cfg = config or get_config()
    target = _resolve_target_db(db_path, cfg)
    conn = get_connection(target, config=cfg)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stocks (
                    stock_id TEXT PRIMARY KEY,
                    stock_name TEXT NOT NULL,
                    market TEXT,
                    industry TEXT,
                    is_active BOOLEAN DEFAULT 1,
                    updated_at DATETIME
                );
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    stock_id TEXT NOT NULL REFERENCES stocks(stock_id),
                    status TEXT NOT NULL,
                    status_updated_at DATETIME,
                    -- Stage 1 / quant trigger snapshot
                    trigger_date TEXT,
                    trigger_close REAL,
                    trigger_turnover REAL,
                    trigger_volume_lots INTEGER,
                    support_price REAL,
                    ma20_slope REAL,
                    -- Stage 2 tracking
                    watch_days INTEGER DEFAULT 1,
                    last_check_date TEXT,
                    -- Risk & quant factors
                    ai_score INTEGER,
                    ai_rationale TEXT,
                    quant_score REAL DEFAULT 0.0,
                    factor_details TEXT DEFAULT '',
                    strategy_type TEXT DEFAULT 'MOMENTUM',
                    stop_loss_price REAL,
                    breakeven_threshold REAL DEFAULT 0.05,
                    max_open_gap_pct REAL DEFAULT 0.02,
                    time_stop_days INTEGER DEFAULT 5,
                    ref_price REAL,
                    -- Execution & matching
                    order_lots INTEGER DEFAULT 1,
                    approved_at DATETIME,
                    entry_date TEXT,
                    entry_price REAL,
                    slippage_pts REAL DEFAULT 0.0,
                    -- Holding metrics
                    peak_price REAL,
                    trough_price REAL,
                    is_breakeven_active BOOLEAN DEFAULT 0,
                    -- Exit settlement
                    exit_date TEXT,
                    exit_price REAL,
                    exit_reason TEXT,
                    holding_days INTEGER DEFAULT 0,
                    gross_pnl REAL,
                    fee_and_tax REAL,
                    net_pnl REAL,
                    return_pct REAL
                );
                """
            )

            conn.execute("CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status);")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trades_stock_status ON trades(stock_id, status);"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_trades_exit_date ON trades(exit_date);")

            trades_cols = {
                info[1] for info in conn.execute("PRAGMA table_info(trades)").fetchall()
            }
            if "ref_price" not in trades_cols:
                conn.execute("ALTER TABLE trades ADD COLUMN ref_price REAL;")
            if "quant_score" not in trades_cols:
                conn.execute("ALTER TABLE trades ADD COLUMN quant_score REAL DEFAULT 0.0;")
            if "factor_details" not in trades_cols:
                conn.execute("ALTER TABLE trades ADD COLUMN factor_details TEXT DEFAULT '';")
            if "strategy_type" not in trades_cols:
                conn.execute(
                    "ALTER TABLE trades ADD COLUMN strategy_type TEXT DEFAULT 'MOMENTUM';"
                )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_quotes (
                    date TEXT,
                    stock_id TEXT,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    volume INTEGER,
                    value INTEGER,
                    foreign_buy_shares INTEGER DEFAULT 0,
                    trust_buy_shares INTEGER DEFAULT 0,
                    dealer_buy_shares INTEGER DEFAULT 0,
                    margin_balance INTEGER DEFAULT 0,
                    margin_change INTEGER DEFAULT 0,
                    PRIMARY KEY (date, stock_id)
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_quotes_stock_date ON daily_quotes(stock_id, date DESC);"
            )

            quotes_cols = {
                info[1] for info in conn.execute("PRAGMA table_info(daily_quotes)").fetchall()
            }
            if "foreign_buy_shares" not in quotes_cols:
                conn.execute(
                    "ALTER TABLE daily_quotes ADD COLUMN foreign_buy_shares INTEGER DEFAULT 0;"
                )
            if "trust_buy_shares" not in quotes_cols:
                conn.execute(
                    "ALTER TABLE daily_quotes ADD COLUMN trust_buy_shares INTEGER DEFAULT 0;"
                )
            if "dealer_buy_shares" not in quotes_cols:
                conn.execute(
                    "ALTER TABLE daily_quotes ADD COLUMN dealer_buy_shares INTEGER DEFAULT 0;"
                )
            if "margin_balance" not in quotes_cols:
                conn.execute(
                    "ALTER TABLE daily_quotes ADD COLUMN margin_balance INTEGER DEFAULT 0;"
                )
            if "margin_change" not in quotes_cols:
                conn.execute(
                    "ALTER TABLE daily_quotes ADD COLUMN margin_change INTEGER DEFAULT 0;"
                )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_cash REAL,
                    available_cash REAL,
                    updated_at TEXT
                );
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO account (id, initial_cash, available_cash, updated_at)
                VALUES (1, ?, ?, ?)
                """,
                (cfg.INITIAL_CAPITAL, cfg.INITIAL_CAPITAL, now_str),
            )
    finally:
        conn.close()

    return target if str(target) == ":memory:" else target.resolve()


def init_research_cache_db(
    cache_db_path: Path | str | None = None,
    *,
    config: Config | None = None,
) -> Path:
    """Initialize strictly separate local research/backtest cache SQLite DB."""
    cfg = config or get_config()
    target = Path(cache_db_path) if cache_db_path is not None else cfg.RESEARCH_CACHE_DB_PATH
    conn = get_connection(target, config=cfg)

    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS backtest_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    symbol TEXT,
                    screener_id TEXT,
                    execution_id TEXT,
                    start_date TEXT,
                    end_date TEXT,
                    params_json TEXT,
                    metrics_json TEXT
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feature_cache (
                    cache_key TEXT PRIMARY KEY,
                    date TEXT,
                    stock_id TEXT,
                    payload_json TEXT,
                    updated_at TEXT
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_feature_cache_date_stock ON feature_cache(date, stock_id);"
            )
    finally:
        conn.close()

    return target if str(target) == ":memory:" else target.resolve()


def _validate_sqlite_snapshot(db_file: Path, timeout: float) -> dict[str, Any]:
    conn = sqlite3.connect(
        f"file:{db_file.resolve()}?mode=ro&immutable=1", uri=True, timeout=timeout
    )
    try:
        integrity_row = conn.execute("PRAGMA integrity_check;").fetchone()
        if not integrity_row or str(integrity_row[0]).lower() != "ok":
            raise RuntimeError(f"SQLite integrity check failed: {integrity_row}")

        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        missing = _REQUIRED_PI_TABLES - tables
        if missing:
            raise RuntimeError(f"Synced database missing required tables: {sorted(missing)}")

        stocks_count = int(conn.execute("SELECT COUNT(*) FROM stocks").fetchone()[0])
        quotes_count = int(conn.execute("SELECT COUNT(*) FROM daily_quotes").fetchone()[0])
        trades_count = int(conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0])
        min_date, max_date = conn.execute(
            "SELECT MIN(date), MAX(date) FROM daily_quotes"
        ).fetchone()
        return {
            "stocks": stocks_count,
            "daily_quotes": quotes_count,
            "trades": trades_count,
            "min_date": min_date,
            "max_date": max_date,
        }
    finally:
        conn.close()


def sync_from_pi(
    db_path: Path | str | None = None,
    host: str | None = None,
    user: str | None = None,
    remote_path: str | None = None,
    *,
    remote_python: str | None = None,
    timeout: int = 60,
    config: Config | None = None,
) -> dict[str, Any]:
    """Pull a WAL-safe read-only snapshot of Pi trading.db without mutating remote DB or local research cache."""
    cfg = config or get_config()

    pi_host = cfg.PI_HOST if host is None else str(host)
    pi_user = cfg.PI_USER if user is None else str(user)
    pi_db = cfg.PI_DB_PATH if remote_path is None else str(remote_path)
    pi_py = cfg.PI_PYTHON_BIN if remote_python is None else str(remote_python)

    if not pi_host.strip():
        raise ValueError("host must be a non-empty string")
    if not pi_db.strip():
        raise ValueError("remote_path must be a non-empty string")
    if not pi_user.strip():
        raise ValueError("user must be a non-empty string")
    if not pi_py.strip():
        raise ValueError("remote_python must be a non-empty string")

    pi_host = pi_host.strip()
    pi_user = pi_user.strip()
    pi_db = pi_db.strip()
    pi_py = pi_py.strip()

    if db_path is not None and str(db_path).strip() == ":memory:":
        raise ValueError("sync_from_pi does not support db_path=':memory:'")
    target_db = _resolve_target_db(db_path, cfg)
    if str(target_db).strip() == ":memory:":
        raise ValueError("sync_from_pi does not support ':memory:' target")
    local_path = target_db.resolve()
    local_path.parent.mkdir(parents=True, exist_ok=True)

    remote_script = (
        "import os, sqlite3, sys, tempfile\n"
        f"src_uri = 'file:{pi_db}?mode=ro'\n"
        "fd, tmp_path = tempfile.mkstemp(prefix='tw_sync_', suffix='.db')\n"
        "os.close(fd)\n"
        "src = dst = None\n"
        "try:\n"
        "    src = sqlite3.connect(src_uri, uri=True, timeout=15.0)\n"
        "    dst = sqlite3.connect(tmp_path, timeout=15.0)\n"
        "    src.backup(dst)\n"
        "    dst.commit()\n"
        "    dst.close(); dst = None\n"
        "    src.close(); src = None\n"
        "    with open(tmp_path, 'rb') as f:\n"
        "        while True:\n"
        "            chunk = f.read(65536)\n"
        "            if not chunk:\n"
        "                break\n"
        "            sys.stdout.buffer.write(chunk)\n"
        "    sys.stdout.buffer.flush()\n"
        "finally:\n"
        "    for c in (dst, src):\n"
        "        if c is not None:\n"
        "            try: c.close()\n"
        "            except Exception: pass\n"
        "    if os.path.exists(tmp_path):\n"
        "        os.remove(tmp_path)\n"
    )

    remote_cmd = f"{shlex.quote(pi_py)} -c {shlex.quote(remote_script)}"
    ssh_cmd = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        f"{pi_user}@{pi_host}",
        remote_cmd,
    ]

    fd, tmp_name = tempfile.mkstemp(
        dir=str(local_path.parent), prefix=".sync_", suffix=".db"
    )
    os.close(fd)
    local_tmp = Path(tmp_name)

    try:
        proc = subprocess.run(
            ssh_cmd,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Pi SQLite backup sync failed (exit={proc.returncode}): {err_msg}")

        payload = proc.stdout or b""
        if not payload:
            raise RuntimeError("Pi SQLite backup sync returned empty payload")

        local_tmp.write_bytes(payload)
        stats = _validate_sqlite_snapshot(local_tmp, timeout=cfg.DB_TIMEOUT)
        payload_bytes = local_tmp.stat().st_size

        for suffix in ("-wal", "-shm", "-journal"):
            sidecar = Path(f"{local_path}{suffix}")
            if sidecar.exists():
                sidecar.unlink()

        os.replace(local_tmp, local_path)

        return {
            "status": "success",
            "local_path": str(local_path),
            "bytes": payload_bytes,
            **stats,
        }
    finally:
        for candidate in (
            local_tmp,
            *(Path(f"{local_tmp}{suffix}") for suffix in ("-wal", "-shm", "-journal")),
        ):
            if candidate.exists():
                try:
                    candidate.unlink()
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# TWSE Parsing & Historical Backfill
# ---------------------------------------------------------------------------


def parse_roc_date(roc_str: Any) -> str | None:
    """Convert ROC date ('1151120' or '115/11/20') or ISO date to 'YYYY-MM-DD'."""
    if roc_str is None:
        return None
    s = str(roc_str).strip()
    if not s:
        return None

    m_iso = re.fullmatch(r"(\d{4})[-/](\d{2})[-/](\d{2})", s)
    if m_iso:
        candidate = f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}"
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
            return candidate
        except ValueError:
            return None

    m_iso_compact = re.fullmatch(r"(\d{4})(\d{2})(\d{2})", s)
    if m_iso_compact and int(m_iso_compact.group(1)) >= 1912:
        candidate = f"{m_iso_compact.group(1)}-{m_iso_compact.group(2)}-{m_iso_compact.group(3)}"
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
            return candidate
        except ValueError:
            return None

    m_slash = re.fullmatch(r"(\d{2,3})/(\d{2})/(\d{2})", s)
    if m_slash:
        year = int(m_slash.group(1)) + 1911
        candidate = f"{year:04d}-{m_slash.group(2)}-{m_slash.group(3)}"
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
            return candidate
        except ValueError:
            return None

    m_compact = re.fullmatch(r"(\d{6,7})", s)
    if m_compact:
        digits = m_compact.group(1)
        year = int(digits[:-4]) + 1911
        month = digits[-4:-2]
        day = digits[-2:]
        candidate = f"{year:04d}-{month}-{day}"
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
            return candidate
        except ValueError:
            return None

    return None


def parse_twse_float(val: Any) -> float | None:
    """Parse TWSE numeric string (comma-separated, '--' -> None)."""
    if val is None:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if isinstance(val, float) and np.isnan(val):
            return None
        return float(val)
    s = str(val).strip().replace(",", "")
    if s in _NULL_MARKERS:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_twse_int(val: Any) -> int | None:
    """Parse TWSE integer string (comma-separated, '--' -> None)."""
    fval = parse_twse_float(val)
    if fval is None:
        return None
    return int(round(fval))


def is_valid_stock_code(code: Any) -> bool:
    """Match 4-digit TWSE equity / core ETF symbols (e.g. '2330', '0050')."""
    if code is None:
        return False
    return bool(re.fullmatch(r"\d{4}", str(code).strip()))


def _http_get_json(
    url: str,
    *,
    timeout: int,
    session: requests.Session | None = None,
) -> Any:
    getter = session.get if session is not None else requests.get
    resp = getter(url, headers=TWSE_HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _select_twse_table(
    tables: list[dict[str, Any]],
    *,
    field_hints: tuple[str, ...],
    min_cols: int,
) -> list[list[Any]]:
    if not isinstance(tables, list) or not tables:
        return []

    # Primary TWSE convention: large (>500 row) data table
    for tbl in tables:
        if not isinstance(tbl, dict):
            continue
        rows = tbl.get("data")
        if isinstance(rows, list) and len(rows) > 500:
            return rows

    # Fallback matching header fields (supports small mock tables in tests)
    for tbl in tables:
        if not isinstance(tbl, dict):
            continue
        raw_fields = tbl.get("fields")
        fields = [str(f) for f in raw_fields] if isinstance(raw_fields, (list, tuple)) else []
        rows = tbl.get("data")
        if (
            isinstance(rows, list)
            and rows
            and isinstance(rows[0], (list, tuple))
            and any(any(hint in f for hint in field_hints) for f in fields)
            and len(rows[0]) >= min_cols
        ):
            return rows

    # Last-resort largest table whose rows match code format
    best: list[list[Any]] = []
    for tbl in tables:
        if not isinstance(tbl, dict):
            continue
        rows = tbl.get("data")
        if (
            isinstance(rows, list)
            and len(rows) > len(best)
            and rows
            and isinstance(rows[0], (list, tuple))
            and len(rows[0]) >= min_cols
            and is_valid_stock_code(rows[0][0])
        ):
            best = rows
    return best


def _fetch_mi_index_quotes(
    target_date: str,
    cfg: Config,
    session: requests.Session | None,
) -> list[dict[str, Any]]:
    yyyymmdd = target_date.replace("-", "")
    url = f"{cfg.TWSE_MI_INDEX_URL}?date={yyyymmdd}&type=ALLBUT0999&response=json"
    payload = _http_get_json(url, timeout=cfg.OPENDATA_REQUEST_TIMEOUT, session=session)
    if not isinstance(payload, dict) or payload.get("stat") != "OK":
        return []

    rows = _select_twse_table(
        payload.get("tables", []),
        field_hints=("證券代號", "開盤價", "收盤價"),
        min_cols=9,
    )
    quotes: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 9:
            continue
        code = str(row[0]).strip()
        if not is_valid_stock_code(code):
            continue
        name = str(row[1]).strip() or code
        vol = parse_twse_int(row[2])
        val = parse_twse_int(row[4])
        o = parse_twse_float(row[5])
        h = parse_twse_float(row[6])
        l = parse_twse_float(row[7])
        c = parse_twse_float(row[8])
        if None in (vol, val, o, h, l, c):
            continue
        quotes.append(
            {
                "stock_id": code,
                "stock_name": name,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": vol,
                "value": val,
            }
        )
    return quotes


def _fetch_stock_day_all_quotes(
    target_date: str,
    cfg: Config,
    session: requests.Session | None,
) -> list[dict[str, Any]]:
    payload = _http_get_json(
        cfg.TWSE_OPENDATA_URL, timeout=cfg.OPENDATA_REQUEST_TIMEOUT, session=session
    )
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
        return []

    first_date = parse_roc_date(payload[0].get("Date"))
    if first_date != target_date:
        return []

    quotes: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        code = str(item.get("Code", "")).strip()
        if not is_valid_stock_code(code):
            continue
        name = str(item.get("Name", "")).strip() or code
        vol = parse_twse_int(item.get("TradeVolume"))
        val = parse_twse_int(item.get("TradeValue"))
        o = parse_twse_float(item.get("OpeningPrice"))
        h = parse_twse_float(item.get("HighestPrice"))
        l = parse_twse_float(item.get("LowestPrice"))
        c = parse_twse_float(item.get("ClosingPrice"))
        if None in (vol, val, o, h, l, c):
            continue
        quotes.append(
            {
                "stock_id": code,
                "stock_name": name,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": vol,
                "value": val,
            }
        )
    return quotes


def _is_holiday_duplicate(
    conn: sqlite3.Connection,
    target_date: str,
    quotes: list[dict[str, Any]],
) -> bool:
    quote_map = {q["stock_id"]: q for q in quotes}
    markers = [sid for sid in ("0050", "2330") if sid in quote_map]
    if not markers:
        return False

    prev_row = conn.execute(
        "SELECT MAX(date) FROM daily_quotes WHERE date < ? AND stock_id IN ('0050', '2330')",
        (target_date,),
    ).fetchone()
    if not prev_row or not prev_row[0]:
        return False
    prev_date = prev_row[0]

    matched = 0
    for sid in markers:
        row = conn.execute(
            "SELECT close, volume FROM daily_quotes WHERE date = ? AND stock_id = ?",
            (prev_date, sid),
        ).fetchone()
        if row is None:
            return False
        q = quote_map[sid]
        if (
            row[0] is not None
            and row[1] is not None
            and float(row[0]) == float(q["close"])
            and int(row[1]) == int(q["volume"])
            and int(q["volume"]) > 0
        ):
            matched += 1
        else:
            return False

    return matched == len(markers)


def _fetch_t86_chips(
    target_date: str,
    cfg: Config,
    session: requests.Session | None,
) -> list[tuple[int, int, int, str, str]]:
    yyyymmdd = target_date.replace("-", "")
    url = f"{cfg.TWSE_INSTITUTIONAL_URL}?date={yyyymmdd}&selectType=ALLBUT0999&response=json"
    payload = _http_get_json(url, timeout=cfg.OPENDATA_REQUEST_TIMEOUT, session=session)
    if not isinstance(payload, dict) or payload.get("stat") != "OK":
        return []

    rows = payload.get("data")
    if not isinstance(rows, list):
        return []
    updates: list[tuple[int, int, int, str, str]] = []
    for row in rows:
        if not isinstance(row, list) or len(row) < 12:
            continue
        code = str(row[0]).strip()
        if not is_valid_stock_code(code):
            continue
        f_main = parse_twse_int(row[4]) or 0
        f_dealer = parse_twse_int(row[7]) or 0
        trust = parse_twse_int(row[10]) or 0
        dealer = parse_twse_int(row[11]) or 0
        updates.append((f_main + f_dealer, trust, dealer, target_date, code))
    return updates


def _fetch_mi_margn(
    target_date: str,
    cfg: Config,
    session: requests.Session | None,
) -> list[tuple[int, int, str, str]]:
    yyyymmdd = target_date.replace("-", "")
    url = f"{cfg.TWSE_MARGIN_URL}?date={yyyymmdd}&selectType=ALL&response=json"
    payload = _http_get_json(url, timeout=cfg.OPENDATA_REQUEST_TIMEOUT, session=session)
    if not isinstance(payload, dict) or payload.get("stat") != "OK":
        return []

    rows = _select_twse_table(
        payload.get("tables", []),
        field_hints=("股票代號", "證券代號", "代號"),
        min_cols=7,
    )
    updates: list[tuple[int, int, str, str]] = []
    for row in rows:
        if not isinstance(row, list) or len(row) < 7:
            continue
        code = str(row[0]).strip()
        if not is_valid_stock_code(code):
            continue
        prev_bal = parse_twse_int(row[5])
        curr_bal = parse_twse_int(row[6])
        if prev_bal is None or curr_bal is None:
            continue
        margin_balance = curr_bal
        margin_change = curr_bal - prev_bal
        updates.append((margin_balance, margin_change, target_date, code))
    return updates


def backfill_twse(
    start_date: str,
    end_date: str,
    db_path: Path | str | None = None,
    *,
    sleep_sec: float = 1.5,
    include_chips: bool = True,
    use_opendata_fallback: bool = True,
    skip_existing: bool = False,
    progress_cb: Callable[[str], None] | None = None,
    session: requests.Session | None = None,
    config: Config | None = None,
) -> dict[str, Any]:
    """Backfill historical TWSE OHLCV, T86 institutional shares, and MI_MARGN lots into SQLite."""
    cfg = config or get_config()
    resolved_db = init_db(db_path, config=cfg)

    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
    if end_dt < start_dt:
        raise ValueError(f"end_date ({end_date}) must be >= start_date ({start_date})")

    dates_processed = 0
    dates_skipped = 0
    quotes_upserted = 0
    t86_updated = 0
    margin_updated = 0
    errors: list[str] = []

    weekdays: list[str] = []
    cur = start_dt
    while cur <= end_dt:
        if cur.weekday() < 5:
            weekdays.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)

    conn = get_connection(resolved_db, config=cfg)
    try:
        existing_dates: set[str] = set()
        if skip_existing:
            rows = conn.execute(
                """
                SELECT date
                FROM daily_quotes
                WHERE date >= ? AND date <= ?
                GROUP BY date
                HAVING COUNT(*) >= 500
                """,
                (start_date, end_date),
            ).fetchall()
            existing_dates = {str(r[0]) for r in rows if r and r[0]}

        pending_days = [
            d for d in weekdays if not (skip_existing and d in existing_dates)
        ]
        total_pending = len(pending_days)
        fetched_idx = 0
        for d_str in weekdays:
            if skip_existing and d_str in existing_dates:
                dates_skipped += 1
                continue

            if fetched_idx > 0 and sleep_sec > 0:
                time.sleep(sleep_sec)
            fetched_idx += 1

            if progress_cb is not None:
                progress_cb(
                    f"[TWSE] Fetching market quotes for {d_str} ({fetched_idx}/{total_pending})..."
                )

            quotes: list[dict[str, Any]] = []
            try:
                quotes = _fetch_mi_index_quotes(d_str, cfg, session)
            except Exception as exc:
                errors.append(f"{d_str} MI_INDEX error: {exc}")

            if not quotes and use_opendata_fallback:
                try:
                    quotes = _fetch_stock_day_all_quotes(d_str, cfg, session)
                except Exception as exc:
                    errors.append(f"{d_str} STOCK_DAY_ALL error: {exc}")

            if not quotes:
                dates_skipped += 1
                continue

            if _is_holiday_duplicate(conn, d_str, quotes):
                dates_skipped += 1
                continue

            with conn:
                for q in quotes:
                    ensure_stock_record(conn, q["stock_id"], q["stock_name"])

                conn.executemany(
                    """
                    INSERT INTO daily_quotes (
                        date, stock_id, open, high, low, close, volume, value,
                        foreign_buy_shares, trust_buy_shares, dealer_buy_shares,
                        margin_balance, margin_change
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, NULL, NULL)
                    ON CONFLICT(date, stock_id) DO UPDATE SET
                        open = excluded.open,
                        high = excluded.high,
                        low = excluded.low,
                        close = excluded.close,
                        volume = excluded.volume,
                        value = excluded.value
                    """,
                    [
                        (
                            d_str,
                            q["stock_id"],
                            q["open"],
                            q["high"],
                            q["low"],
                            q["close"],
                            q["volume"],
                            q["value"],
                        )
                        for q in quotes
                    ],
                )
            quotes_upserted += len(quotes)
            dates_processed += 1

            if include_chips:
                try:
                    t86_rows = _fetch_t86_chips(d_str, cfg, session)
                    if t86_rows:
                        with conn:
                            conn.executemany(
                                """
                                UPDATE daily_quotes
                                SET foreign_buy_shares = ?,
                                    trust_buy_shares = ?,
                                    dealer_buy_shares = ?
                                WHERE date = ? AND stock_id = ?
                                """,
                                t86_rows,
                            )
                        t86_updated += len(t86_rows)
                except Exception as exc:
                    errors.append(f"{d_str} T86 error: {exc}")

                try:
                    margn_rows = _fetch_mi_margn(d_str, cfg, session)
                    if margn_rows:
                        with conn:
                            conn.executemany(
                                """
                                UPDATE daily_quotes
                                SET margin_balance = ?,
                                    margin_change = ?
                                WHERE date = ? AND stock_id = ?
                                """,
                                margn_rows,
                            )
                        margin_updated += len(margn_rows)
                except Exception as exc:
                    errors.append(f"{d_str} MI_MARGN error: {exc}")
    finally:
        conn.close()

    return {
        "status": "success",
        "dates_processed": dates_processed,
        "dates_skipped": dates_skipped,
        "quotes_upserted": quotes_upserted,
        "t86_updated": t86_updated,
        "margin_updated": margin_updated,
        "errors": errors,
    }


def _iter_year_months(start_dt: Any, end_dt: Any) -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    y, m = start_dt.year, start_dt.month
    while (y, m) <= (end_dt.year, end_dt.month):
        months.append((y, m))
        if m == 12:
            y += 1
            m = 1
        else:
            m += 1
    return months


def _parse_stock_day_title_name(title: str, fallback: str) -> str:
    # Example: "115年07月 2330 台積電 各日成交資訊"
    parts = str(title or "").strip().split()
    if len(parts) >= 3:
        return parts[2]
    return fallback


def backfill_symbol_twse(
    stock_id: str,
    start_date: str,
    end_date: str,
    db_path: Path | str | None = None,
    *,
    include_benchmark: bool = True,
    sleep_sec: float = 0.25,
    session: requests.Session | None = None,
    progress_cb: Callable[[str], None] | None = None,
    config: Config | None = None,
) -> dict[str, Any]:
    """Fast monthly TWSE STOCK_DAY backfill for a single symbol (plus optional 0050 benchmark)."""
    cfg = config or get_config()
    code_clean = str(stock_id or "").strip().upper()
    if not code_clean or code_clean in ("ALL", "PORTFOLIO"):
        raise ValueError("stock_id must be a single stock symbol")

    resolved_db = init_db(db_path, config=cfg)
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
    if end_dt < start_dt:
        raise ValueError(f"end_date ({end_date}) must be >= start_date ({start_date})")

    today_dt = datetime.now().date()
    eff_end = min(end_dt, today_dt)
    warmup_start = start_dt - timedelta(days=35)
    if eff_end < warmup_start:
        warmup_start = start_dt
    months = _iter_year_months(warmup_start, eff_end)
    current_ym = today_dt.strftime("%Y-%m")

    targets = [code_clean]
    if include_benchmark and cfg.MARKET_REGIME_BENCHMARK and cfg.MARKET_REGIME_BENCHMARK != code_clean:
        targets.append(cfg.MARKET_REGIME_BENCHMARK)

    months_fetched = 0
    months_skipped = 0
    quotes_upserted = 0
    errors: list[str] = []

    conn = get_connection(resolved_db, config=cfg)
    try:
        fetch_plan: list[tuple[str, int, int, str]] = []
        for sym in targets:
            for year, month in months:
                ym_prefix = f"{year:04d}-{month:02d}"
                existing_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM daily_quotes WHERE stock_id = ? AND date LIKE ?",
                        (sym, f"{ym_prefix}-%"),
                    ).fetchone()[0]
                )
                if ym_prefix != current_ym and existing_cnt >= 15:
                    months_skipped += 1
                    continue
                fetch_plan.append((sym, year, month, ym_prefix))

        total_to_fetch = len(fetch_plan)
        for req_count, (sym, year, month, ym_prefix) in enumerate(fetch_plan, start=1):
            if req_count > 1 and sleep_sec > 0:
                time.sleep(sleep_sec)

            if progress_cb is not None:
                progress_cb(
                    f"[TWSE] Fetching {sym} {ym_prefix} ({req_count}/{total_to_fetch})..."
                )

            url = (
                f"https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY"
                f"?date={year:04d}{month:02d}01&stockNo={sym}&response=json"
            )
            try:
                payload = _http_get_json(
                    url, timeout=cfg.OPENDATA_REQUEST_TIMEOUT, session=session
                )
            except Exception as exc:
                errors.append(f"{sym} {ym_prefix} STOCK_DAY error: {exc}")
                continue

            if not isinstance(payload, dict) or payload.get("stat") != "OK":
                continue

            raw_rows = payload.get("data")
            if not isinstance(raw_rows, list) or not raw_rows:
                continue

            stock_name = _parse_stock_day_title_name(
                str(payload.get("title", "")), sym
            )
            parsed_rows: list[tuple[str, str, float, float, float, float, float, float]] = []
            for row in raw_rows:
                if not isinstance(row, list) or len(row) < 7:
                    continue
                d_iso = parse_roc_date(str(row[0]))
                if not d_iso:
                    continue
                vol = parse_twse_int(row[1])
                val = parse_twse_float(row[2])
                opn = parse_twse_float(row[3])
                high = parse_twse_float(row[4])
                low = parse_twse_float(row[5])
                close = parse_twse_float(row[6])
                if close is None or close <= 0 or vol is None or vol <= 0:
                    continue
                parsed_rows.append(
                    (
                        d_iso,
                        sym,
                        float(opn if opn is not None and opn > 0 else close),
                        float(high if high is not None and high > 0 else close),
                        float(low if low is not None and low > 0 else close),
                        float(close),
                        float(vol),
                        float(val if val is not None and val >= 0 else close * vol),
                    )
                )

            if not parsed_rows:
                continue

            with conn:
                ensure_stock_record(conn, sym, stock_name)
                conn.executemany(
                    """
                    INSERT INTO daily_quotes (
                        date, stock_id, open, high, low, close, volume, value,
                        foreign_buy_shares, trust_buy_shares, dealer_buy_shares,
                        margin_balance, margin_change
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, NULL, NULL)
                    ON CONFLICT(date, stock_id) DO UPDATE SET
                        open = excluded.open,
                        high = excluded.high,
                        low = excluded.low,
                        close = excluded.close,
                        volume = excluded.volume,
                        value = excluded.value
                    """,
                    parsed_rows,
                )

            months_fetched += 1
            quotes_upserted += len(parsed_rows)
            if progress_cb is not None:
                progress_cb(
                    f"[TWSE] Fetched {sym} {ym_prefix} ({req_count}/{total_to_fetch}, +{len(parsed_rows)} bars)"
                )
    finally:
        conn.close()

    return {
        "status": "success",
        "symbol": code_clean,
        "months_fetched": months_fetched,
        "months_skipped": months_skipped,
        "quotes_upserted": quotes_upserted,
        "errors": errors,
    }


def get_data_date_range(
    db_path: Path | str | None = None,
    stock_id: str | None = None,
    *,
    config: Config | None = None,
) -> dict[str, Any]:
    """Return min/max date coverage in daily_quotes (overall and optional single stock)."""
    cfg = config or get_config()
    target = _resolve_target_db(db_path, cfg)
    empty = {
        "min_date": None,
        "max_date": None,
        "total_dates": 0,
        "symbol_min_date": None,
        "symbol_max_date": None,
        "symbol_dates": 0,
    }
    if str(target) != ":memory:" and not target.exists():
        return empty

    conn = get_connection(db_path, readonly=True, config=cfg)
    try:
        row = conn.execute(
            "SELECT MIN(date), MAX(date), COUNT(DISTINCT date) FROM daily_quotes"
        ).fetchone()
        out = {
            "min_date": row[0] if row else None,
            "max_date": row[1] if row else None,
            "total_dates": int(row[2] or 0) if row else 0,
            "symbol_min_date": None,
            "symbol_max_date": None,
            "symbol_dates": 0,
        }
        sym = str(stock_id or "").strip().upper()
        if sym and sym not in ("ALL", "PORTFOLIO"):
            s_row = conn.execute(
                "SELECT MIN(date), MAX(date), COUNT(DISTINCT date) FROM daily_quotes WHERE stock_id = ?",
                (sym,),
            ).fetchone()
            if s_row:
                out["symbol_min_date"] = s_row[0]
                out["symbol_max_date"] = s_row[1]
                out["symbol_dates"] = int(s_row[2] or 0)
        return out
    except sqlite3.OperationalError:
        return empty
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Query Helpers
# ---------------------------------------------------------------------------

_QUOTE_COLUMNS = (
    "date, stock_id, open, high, low, close, volume, value, "
    "foreign_buy_shares, trust_buy_shares, dealer_buy_shares, "
    "margin_balance, margin_change"
)


def get_symbols(
    db_path: Path | str | None = None,
    *,
    include_all: bool = False,
    config: Config | None = None,
) -> list[str]:
    """Return sorted distinct stock_ids present in daily_quotes (fallback active stocks)."""
    cfg = config or get_config()
    conn = get_connection(db_path, readonly=True, config=cfg)
    try:
        rows = conn.execute(
            "SELECT DISTINCT stock_id FROM daily_quotes ORDER BY stock_id ASC"
        ).fetchall()
        symbols = [str(r[0]) for r in rows if r and r[0]]
        if not symbols:
            rows = conn.execute(
                "SELECT stock_id FROM stocks WHERE is_active = 1 ORDER BY stock_id ASC"
            ).fetchall()
            symbols = [str(r[0]) for r in rows if r and r[0]]
    finally:
        conn.close()

    if include_all:
        return ["ALL", *symbols]
    return symbols


def get_quotes(
    stock_id: str,
    start_date: str | None = None,
    end_date: str | None = None,
    db_path: Path | str | None = None,
    *,
    config: Config | None = None,
) -> pd.DataFrame:
    """Fetch OHLCV + chip + margin DataFrame for a single stock_id ordered by date ASC."""
    cfg = config or get_config()
    clauses = ["stock_id = ?"]
    params: list[Any] = [str(stock_id).strip()]
    if start_date is not None:
        clauses.append("date >= ?")
        params.append(start_date)
    if end_date is not None:
        clauses.append("date <= ?")
        params.append(end_date)

    sql = f"SELECT {_QUOTE_COLUMNS} FROM daily_quotes WHERE {' AND '.join(clauses)} ORDER BY date ASC"
    conn = get_connection(db_path, readonly=True, config=cfg)
    try:
        df = pd.read_sql_query(sql, conn, params=params)
    finally:
        conn.close()
    return df


def get_universe_quotes(
    start_date: str | None = None,
    end_date: str | None = None,
    db_path: Path | str | None = None,
    *,
    config: Config | None = None,
) -> pd.DataFrame:
    """Fetch all daily_quotes across the universe ordered by date ASC, stock_id ASC."""
    cfg = config or get_config()
    clauses: list[str] = []
    params: list[Any] = []
    if start_date is not None:
        clauses.append("date >= ?")
        params.append(start_date)
    if end_date is not None:
        clauses.append("date <= ?")
        params.append(end_date)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT {_QUOTE_COLUMNS} FROM daily_quotes {where_sql} ORDER BY date ASC, stock_id ASC"
    conn = get_connection(db_path, readonly=True, config=cfg)
    try:
        df = pd.read_sql_query(sql, conn, params=params)
    finally:
        conn.close()
    return df

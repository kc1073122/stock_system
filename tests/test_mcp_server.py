"""Unit and live stdio JSON-RPC integration tests for `mcp_server.py` (`tw-quant-mcp`)."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

import mcp_server
from core.backtest_engine import run_backtest as direct_run_backtest
from core.config import Config, reload_config
from core.data_manager import get_connection


def _insert_quotes_df(db_path: Path, df: pd.DataFrame, cfg: Config) -> None:
    conn = get_connection(db_path, config=cfg)
    try:
        with conn:
            for sid in df["stock_id"].unique():
                conn.execute(
                    "INSERT OR IGNORE INTO stocks (stock_id, stock_name, is_active) VALUES (?, ?, 1)",
                    (str(sid), f"Stock_{sid}"),
                )
            for row in df.to_dict("records"):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO daily_quotes (
                        date, stock_id, open, high, low, close, volume, value,
                        foreign_buy_shares, trust_buy_shares, dealer_buy_shares,
                        margin_balance, margin_change
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["date"],
                        row["stock_id"],
                        row["open"],
                        row["high"],
                        row["low"],
                        row["close"],
                        int(row["volume"]),
                        int(row["value"]),
                        int(row["foreign_buy_shares"]),
                        int(row["trust_buy_shares"]),
                        int(row["dealer_buy_shares"]),
                        None if pd.isna(row["margin_balance"]) else row["margin_balance"],
                        None if pd.isna(row["margin_change"]) else row["margin_change"],
                    ),
                )
    finally:
        conn.close()

REPO_ROOT = Path(__file__).resolve().parent.parent
MCP_CONFIG_PATH = Path(
    os.getenv("MCP_CONFIG_PATH")
    or (Path.home() / ".gemini" / "config" / "mcp_config.json")
)
MCP_SCHEMA_DIR = Path(
    os.getenv("MCP_SCHEMA_DIR")
    or (Path.home() / ".gemini" / "antigravity-cli" / "mcp" / "tw-quant-mcp")
)
TAIPEI_TZ = ZoneInfo("Asia/Taipei")


@contextmanager
def _stdio_mcp_client(db_path: Path, extra_env: dict[str, str] | None = None):
    env = os.environ.copy()
    env["DB_PATH"] = str(db_path)
    env["PYTHONUNBUFFERED"] = "1"
    if extra_env:
        env.update(extra_env)

    proc = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "mcp_server.py")],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    req_id = 0

    def call(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal req_id
        req_id += 1
        assert proc.stdin is not None and proc.stdout is not None
        frame: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            frame["params"] = params
        proc.stdin.write(json.dumps(frame) + "\n")
        proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            assert line, f"EOF on stdout; stderr={proc.stderr.read() if proc.stderr else ''}"
            msg = json.loads(line)
            if msg.get("id") == req_id:
                return msg

    def notify(method: str, params: dict[str, Any] | None = None) -> None:
        assert proc.stdin is not None
        frame: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            frame["params"] = params
        proc.stdin.write(json.dumps(frame) + "\n")
        proc.stdin.flush()

    try:
        init_resp = call(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "unit-test", "version": "1.0.0"},
            },
        )
        assert "result" in init_resp
        notify("notifications/initialized")
        yield call
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=5)


def test_mcp_server_import_safe_and_standalone_from_web(tmp_path: Path) -> None:
    """Importing mcp_server from /tmp without .env must succeed and never import web.server."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "import mcp_server; "
                "assert 'web' not in sys.modules and 'web.server' not in sys.modules; "
                "print('OK')"
            ),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_mcp_config_and_schema_files_registered() -> None:
    if not MCP_CONFIG_PATH.exists() or not MCP_SCHEMA_DIR.exists():
        pytest.skip("Local ~/.gemini MCP config/schema files not present in this environment")
    cfg = json.loads(MCP_CONFIG_PATH.read_text(encoding="utf-8"))
    servers = cfg["mcpServers"]
    assert {"stock-sqlite-mcp", "twstock-ops-mcp", "tw-quant-mcp"}.issubset(servers.keys())
    expected_tools = {
        "run_backtest",
        "list_plugins",
        "get_plugin_details",
        "query_local_db",
        "deploy_to_pi",
    }
    schema_files = {p.stem for p in MCP_SCHEMA_DIR.glob("*.json")}
    assert schema_files == expected_tools
    for p in MCP_SCHEMA_DIR.glob("*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["name"] == p.stem
        assert "parameters" in data and data["parameters"]["type"] == "object"


def test_list_plugins_and_get_plugin_details() -> None:
    all_res = json.loads(mcp_server.list_plugins())
    assert all_res["status"] == "success"
    assert len(all_res["screeners"]) >= 5
    assert len(all_res["executions"]) >= 2

    scr_only = json.loads(mcp_server.list_plugins("screener"))
    assert len(scr_only["executions"]) == 0 and len(scr_only["screeners"]) >= 5

    bad_type = json.loads(mcp_server.list_plugins("invalid_type"))
    assert bad_type["status"] == "error"

    mom = json.loads(mcp_server.get_plugin_details("MOMENTUM"))
    assert mom["status"] == "success"
    assert mom["plugin"]["name"] == "MOMENTUM"
    assert "def " in mom["source_code"]

    atr = json.loads(mcp_server.get_plugin_details("DEFAULT_ATR", plugin_type="execution"))
    assert atr["status"] == "success"
    assert atr["plugin"]["type"] == "execution"

    unknown = json.loads(mcp_server.get_plugin_details("NO_SUCH_PLUGIN"))
    assert unknown["status"] == "error"


def test_query_local_db_readonly_security_and_missing_db(
    tmp_db_path: Path, tmp_path: Path, isolated_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seed a stock row
    conn = sqlite3.connect(str(tmp_db_path))
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO stocks (stock_id, stock_name) VALUES ('2330', '台積電')"
        )
    conn.close()

    ok = json.loads(mcp_server.query_local_db("SELECT stock_id, stock_name FROM stocks"))
    assert ok["status"] == "success"
    assert ok["row_count"] == 1
    assert ok["rows"][0]["stock_id"] == "2330"

    # CTE + EXPLAIN + safe inspection PRAGMA work; trailing semicolon allowed
    cte = json.loads(mcp_server.query_local_db("WITH s AS (SELECT stock_id FROM stocks) SELECT * FROM s;"))
    assert cte["status"] == "success" and cte["row_count"] == 1

    pragma_ok = json.loads(mcp_server.query_local_db("PRAGMA table_info(stocks)"))
    assert pragma_ok["status"] == "success" and pragma_ok["row_count"] >= 4

    # Block mutations, stacked SQL, comment-obfuscated mutations, and assignment PRAGMAs
    for bad_sql in (
        "DELETE FROM account",
        "INSERT INTO stocks (stock_id, stock_name) VALUES ('9999', 'Bad')",
        "UPDATE account SET available_cash = 0",
        "DROP TABLE trades",
        "ATTACH DATABASE '/tmp/x.db' AS x",
        "SELECT * FROM stocks; DROP TABLE trades;--",
        "/* hi */ DELETE FROM stocks",
        "PRAGMA writable_schema=ON",
        "PRAGMA journal_mode = DELETE",
        "WITH d AS (DELETE FROM stocks) SELECT 1",
    ):
        res = json.loads(mcp_server.query_local_db(bad_sql))
        assert res["status"] == "error", f"Expected rejection for {bad_sql!r}, got {res}"

    # Missing DB must NOT be auto-created
    missing_db = tmp_path / "missing_local.db"
    monkeypatch.setenv("DB_PATH", str(missing_db))
    reload_config(env_path=tmp_path / ".noenv")
    res_missing = json.loads(mcp_server.query_local_db("SELECT 1"))
    assert res_missing["status"] == "error"
    assert not missing_db.exists()


def test_run_backtest_tool_parity_and_error_handling(
    tmp_db_path: Path, sample_quotes_df: pd.DataFrame, isolated_config: Config
) -> None:
    _insert_quotes_df(tmp_db_path, sample_quotes_df, isolated_config)

    direct = direct_run_backtest(
        symbol="2330",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        db_path=tmp_db_path,
        config=isolated_config,
    )
    via_mcp = json.loads(
        mcp_server.run_backtest(
            symbol="2330",
            screener_id="MOMENTUM",
            execution_id="DEFAULT_ATR",
        )
    )
    assert via_mcp["status"] == "success"
    assert via_mcp["simulation_assumption"] == "daily_bar_conservative_approximation"
    assert via_mcp["metrics"]["total_trades"] == direct["metrics"]["total_trades"]
    assert via_mcp["metrics"]["final_equity"] == pytest.approx(direct["metrics"]["final_equity"])

    err = json.loads(mcp_server.run_backtest(symbol=""))
    assert err["status"] == "error"


def test_is_twse_trading_hours_boundaries() -> None:
    assert mcp_server.is_twse_trading_hours(datetime(2026, 11, 23, 8, 49, tzinfo=TAIPEI_TZ)) is False
    assert mcp_server.is_twse_trading_hours(datetime(2026, 11, 23, 8, 50, tzinfo=TAIPEI_TZ)) is True
    assert mcp_server.is_twse_trading_hours(datetime(2026, 11, 23, 13, 35, tzinfo=TAIPEI_TZ)) is True
    assert mcp_server.is_twse_trading_hours(datetime(2026, 11, 23, 13, 36, tzinfo=TAIPEI_TZ)) is False
    # Weekend
    assert mcp_server.is_twse_trading_hours(datetime(2026, 11, 21, 10, 30, tzinfo=TAIPEI_TZ)) is False


def test_deploy_to_pi_dry_run_guard_and_rollback(
    tmp_path: Path, isolated_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    pi_dir = tmp_path / "pi_home" / "stock_system"
    (pi_dir / "plugins" / "screeners").mkdir(parents=True)
    mom_file = pi_dir / "plugins" / "screeners" / "momentum.py"
    mom_file.write_text("# ORIGINAL_PI_MOMENTUM\n", encoding="utf-8")
    unrelated = pi_dir / "unrelated_pi.py"
    unrelated.write_text("# KEEP_ME\n", encoding="utf-8")

    monkeypatch.setenv("PI_HOST", "127.0.0.1")
    monkeypatch.setenv("PI_USER", "bot")
    monkeypatch.setenv("PI_STOCK_DIR", str(pi_dir))
    reload_config(env_path=tmp_path / ".noenv")

    # 1. Unknown plugin fails before touching anything
    bad_plugin = json.loads(mcp_server.deploy_to_pi(screener_ids=["NO_SUCH"], dry_run=False))
    assert bad_plugin["status"] == "error"
    assert bad_plugin["deployed"] is False

    # 2. dry_run=True default returns plan without subprocess calls
    dry_res = json.loads(mcp_server.deploy_to_pi())
    assert dry_res["dry_run"] is True
    assert dry_res["deployed"] is False
    assert "plugins/screeners/momentum.py" in dry_res["manifest"]
    assert not (pi_dir / ".backups").exists()

    # 3. Trading-hours guard blocks dry_run=False, force_restart=False
    monkeypatch.setattr(mcp_server, "is_twse_trading_hours", lambda *a, **k: True)
    blocked = json.loads(mcp_server.deploy_to_pi(dry_run=False, force_restart=False))
    assert blocked["blocked"] is True
    assert blocked["deployed"] is False

    # 4. Mock subprocess for live deploy + health-check rollback verification
    orig_run = subprocess.run
    health_should_pass = True
    ssh_calls: list[str] = []

    def _mock_run(cmd: Any, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        exe = Path(str(cmd_list[0])).name
        if len(cmd_list) >= 3 and cmd_list[1] == "-m" and cmd_list[2] == "pytest":
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if exe == "scp":
            src = Path(cmd_list[-2])
            remote_dst = Path(str(cmd_list[-1]).split(":", 1)[1])
            remote_dst.parent.mkdir(parents=True, exist_ok=True)
            remote_dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if exe == "ssh":
            remote_cmd = str(cmd_list[-1])
            ssh_calls.append(remote_cmd)
            if "systemctl" in remote_cmd:
                return subprocess.CompletedProcess(
                    cmd,
                    0 if health_should_pass else 1,
                    stdout="active" if health_should_pass else "inactive",
                    stderr="" if health_should_pass else "health failed",
                )
            return orig_run(["bash", "-lc", remote_cmd], capture_output=True, text=True)
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _mock_run)

    # 4a. Failed health check triggers rollback restoring original momentum.py
    health_should_pass = False
    rb = json.loads(
        mcp_server.deploy_to_pi(
            screener_ids=["MOMENTUM"],
            execution_id="DEFAULT_ATR",
            dry_run=False,
            force_restart=True,
        )
    )
    assert rb["status"] == "error"
    assert rb["deployed"] is False
    assert rb["rolled_back"] is True
    assert mom_file.read_text(encoding="utf-8") == "# ORIGINAL_PI_MOMENTUM\n"
    assert unrelated.read_text(encoding="utf-8") == "# KEEP_ME\n"

    # 4b. Passing health check completes deploy cleanly with separate health check SSH call
    health_should_pass = True
    ssh_calls.clear()
    ok = json.loads(
        mcp_server.deploy_to_pi(
            screener_ids=["MOMENTUM"],
            execution_id="DEFAULT_ATR",
            dry_run=False,
            force_restart=True,
        )
    )
    assert ok["status"] == "success"
    assert ok["deployed"] is True
    assert "plugins/screeners/momentum.py" in ok["copied_files"]
    assert any("systemctl" in c for c in ssh_calls)
    assert "MOMENTUM" in mom_file.read_text(encoding="utf-8")
    assert unrelated.read_text(encoding="utf-8") == "# KEEP_ME\n"


def test_live_stdio_subprocess_jsonrpc_lifecycle(
    tmp_db_path: Path, sample_quotes_df: pd.DataFrame, isolated_config: Config
) -> None:
    """Exercise full live stdio JSON-RPC session across all 5 tw-quant-mcp tools."""
    _insert_quotes_df(tmp_db_path, sample_quotes_df, isolated_config)

    with _stdio_mcp_client(tmp_db_path) as call:
        tools_resp = call("tools/list")
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        assert tool_names == {
            "run_backtest",
            "list_plugins",
            "get_plugin_details",
            "query_local_db",
            "deploy_to_pi",
        }

        assert "result" in call("resources/list")
        assert "result" in call("prompts/list")

        lp = json.loads(call("tools/call", {"name": "list_plugins", "arguments": {}})["result"]["content"][0]["text"])
        assert lp["status"] == "success"

        gp = json.loads(call("tools/call", {"name": "get_plugin_details", "arguments": {"plugin_id": "MOMENTUM"}})["result"]["content"][0]["text"])
        assert gp["plugin"]["name"] == "MOMENTUM"

        q = json.loads(call("tools/call", {"name": "query_local_db", "arguments": {"sql": "SELECT COUNT(*) AS cnt FROM stocks"}})["result"]["content"][0]["text"])
        assert q["rows"][0]["cnt"] >= 1

        bt = json.loads(
            call(
                "tools/call",
                {"name": "run_backtest", "arguments": {"symbol": "2330", "screener_id": "MOMENTUM", "execution_id": "DEFAULT_ATR"}},
            )["result"]["content"][0]["text"]
        )
        assert bt["status"] == "success"
        assert "simulation_assumption" in bt

        dep = json.loads(
            call("tools/call", {"name": "deploy_to_pi", "arguments": {"screener_ids": ["MOMENTUM"]}})["result"]["content"][0]["text"]
        )
        assert dep["dry_run"] is True and dep["deployed"] is False

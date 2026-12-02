"""Comprehensive unit and API integration tests for web/__init__.py and web/server.py."""

from __future__ import annotations

import ast
import json
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import types
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import core.config as core_config
import core.data_manager as data_manager
import plugins.registry as plugins_registry
import web
import web.server as ws


def _seed_sample_db(db_path: Path, cfg: core_config.Config) -> None:
    """Populate a minimal 32-day 0050 + 2330 dataset in a temporary SQLite DB."""
    data_manager.init_db(db_path, config=cfg)
    df = ws._build_synthetic_smoke_quotes(days=32)
    ws._insert_smoke_quotes(db_path, df, cfg)


@pytest.fixture()
def sandbox_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate Config, DB_PATH, and PLUGINS_DIR inside tmp_path (never touches real plugins/ or data/)."""
    db_path = tmp_path / "trading.db"
    research_db = tmp_path / "research_cache.db"
    sandbox_plugins = tmp_path / "plugins_sandbox"
    real_plugins = ws._DEFAULT_PLUGINS_DIR
    shutil.copytree(real_plugins, sandbox_plugins)

    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("RESEARCH_CACHE_DB_PATH", str(research_db))
    monkeypatch.setenv("PLUGINS_DIR", str(sandbox_plugins))
    monkeypatch.setenv("PI_HOST", "127.0.0.1")
    monkeypatch.setenv("PI_USER", "testbot")
    monkeypatch.setenv("PI_STOCK_DIR", str(tmp_path / "pi_stock_system"))
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-discord-token")
    monkeypatch.setenv("DISCORD_CHANNEL_ID", "1234567890")
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "")
    monkeypatch.setattr(ws, "PLUGINS_DIR", sandbox_plugins)

    cfg = core_config.reload_config()
    plugins_registry.reload_plugins(plugins_dir=sandbox_plugins)
    ws._LAST_PLUGINS_DIR = sandbox_plugins.resolve()

    client = TestClient(web.app)
    return types.SimpleNamespace(
        client=client,
        tmp_path=tmp_path,
        db_path=db_path,
        plugins_dir=sandbox_plugins,
        cfg=cfg,
    )


# ---------------------------------------------------------------------------
# 1. Package Exports, OpenAPI Routes & CORS
# ---------------------------------------------------------------------------


def test_package_exports_and_openapi_routes(sandbox_env):
    assert web.app is ws.app
    assert web.create_app is ws.create_app
    schema = sandbox_env.client.get("/openapi.json").json()
    paths = set(schema["paths"].keys())
    expected = {
        "/api/capabilities",
        "/api/symbols",
        "/api/backtest",
        "/api/tasks/progress",
        "/api/plugins/reload",
        "/api/data/sync",
        "/api/strategies/content",
        "/api/strategies/save",
        "/api/ai/generate",
        "/api/ai/diagnose",
        "/api/deploy",
        "/api/live/overview",
    }
    assert expected.issubset(paths)

    opt = sandbox_env.client.options(
        "/api/backtest",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert opt.status_code in (200, 204)
    assert opt.headers.get("access-control-allow-origin") in (
        "*",
        "http://localhost:3000",
    )


# ---------------------------------------------------------------------------
# 2. Capabilities, Symbols & Plugin Reload
# ---------------------------------------------------------------------------


def test_capabilities_returns_flat_unique_plugin_list(sandbox_env):
    resp = sandbox_env.client.get("/api/capabilities")
    assert resp.status_code == 200
    items = resp.json()
    assert isinstance(items, list)
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids))
    assert {"MOMENTUM", "TRUST_BREAKOUT", "PULLBACK_20MA", "VCP_BREAKOUT", "REVERSAL"}.issubset(set(ids))
    assert {"DEFAULT_ATR", "TIGHT_TRAIL"}.issubset(set(ids))


def test_symbols_uninitialized_empty_and_seeded(sandbox_env):
    # Uninitialized DB file missing -> graceful ["ALL"]
    r0 = sandbox_env.client.get("/api/symbols")
    assert r0.status_code == 200
    assert r0.json() == ["ALL"]

    # Empty initialized DB -> ["ALL"]
    data_manager.init_db(sandbox_env.db_path, config=sandbox_env.cfg)
    r1 = sandbox_env.client.get("/api/symbols")
    assert r1.status_code == 200
    assert r1.json() == ["ALL"]

    # Seeded DB -> ["ALL", "0050", "2330"]
    _seed_sample_db(sandbox_env.db_path, sandbox_env.cfg)
    r2 = sandbox_env.client.get("/api/symbols")
    assert r2.status_code == 200
    syms = r2.json()
    assert syms[0] == "ALL"
    assert "0050" in syms and "2330" in syms


def test_plugins_reload_reports_errors_and_recovers(sandbox_env):
    bad_file = sandbox_env.plugins_dir / "screeners" / "broken_plugin.py"
    bad_file.write_text("def broken(:\n", encoding="utf-8")

    r = sandbox_env.client.post("/api/plugins/reload")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "partial"
    assert len(body["errors"]) >= 1

    bad_file.unlink()
    r_ok = sandbox_env.client.post("/api/plugins/reload")
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "reloaded"
    assert r_ok.json()["errors"] == []


# ---------------------------------------------------------------------------
# 3. TaskManager Concurrency & Async Backtest + Progress
# ---------------------------------------------------------------------------


def test_task_manager_thread_safety():
    tm = ws.TaskManager(max_workers=4)
    task_ids = [tm.create_task() for _ in range(10)]
    errors: list[Exception] = []

    def worker(idx: int, tid: str) -> None:
        try:
            for step in range(20):
                tm.append_log(tid, f"msg-{idx}-{step}")
            if idx % 2 == 0:
                tm.complete(tid, {"ok": idx})
            else:
                tm.fail(tid, f"err-{idx}")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(i, tid))
        for i, tid in enumerate(task_ids)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert errors == []
    for i, tid in enumerate(task_ids):
        snap = tm.get(tid)
        assert snap is not None
        if i % 2 == 0:
            assert snap["status"] == "completed"
            assert snap["result"] == {"ok": i}
            assert len(snap["logs"]) == 20
        else:
            assert snap["status"] == "error"
            assert snap["error"] == f"err-{i}"
            assert len(snap["logs"]) == 21


def _poll_until_done(client: TestClient, task_id: str, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        r = client.get("/api/tasks/progress", params={"taskId": task_id})
        assert r.status_code == 200
        last = r.json()
        if last["status"] in ("completed", "error"):
            return last
        time.sleep(0.05)
    raise TimeoutError(f"Task {task_id} timed out: {last}")


def test_async_backtest_single_portfolio_and_legacy_aliases(sandbox_env):
    _seed_sample_db(sandbox_env.db_path, sandbox_env.cfg)

    # Single symbol + legacy strategy_id + zero commission/slippage
    orig_fee = core_config.get_config().BROKER_FEE_RATE
    r1 = sandbox_env.client.post(
        "/api/backtest",
        json={
            "symbol": "2330",
            "strategy_id": "MOMENTUM",
            "commission_rate": 0.0,
            "slippage": 0.0,
        },
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["status"] == "accepted"
    done1 = _poll_until_done(sandbox_env.client, b1["taskId"])
    assert done1["status"] == "completed"
    assert done1["result"]["simulation_assumption"] == "daily_bar_conservative_approximation"
    assert core_config.get_config().BROKER_FEE_RATE == orig_fee

    # Portfolio mode
    r2 = sandbox_env.client.post(
        "/api/backtest",
        json={"symbol": "ALL", "screener_id": "MOMENTUM", "execution_id": "TIGHT_TRAIL"},
    )
    assert r2.status_code == 200
    done2 = _poll_until_done(sandbox_env.client, r2.json()["taskId"])
    assert done2["status"] == "completed"
    for key in ("bars", "benchmark_bars", "trades", "equity_curve", "metrics", "strategy_breakdown", "exit_reason_breakdown"):
        assert key in done2["result"]


def test_backtest_and_progress_validation_errors(sandbox_env):
    assert sandbox_env.client.post("/api/backtest", json={"screener_id": "MOMENTUM"}).status_code == 422
    assert sandbox_env.client.post("/api/backtest", json={"symbol": "2330"}).status_code == 422
    assert sandbox_env.client.post(
        "/api/backtest", json={"symbol": "2330", "screener_id": "MOMENTUM", "initial_capital": 0}
    ).status_code == 422
    assert sandbox_env.client.post(
        "/api/backtest", json={"symbol": "2330", "screener_id": "MOMENTUM", "min_broker_fee": -1}
    ).status_code == 422

    assert sandbox_env.client.get("/api/tasks/progress").status_code == 400
    assert sandbox_env.client.get("/api/tasks/progress", params={"taskId": ""}).status_code == 400
    assert sandbox_env.client.get("/api/tasks/progress", params={"taskId": "unknown_id"}).status_code == 404

    # Unknown screener fails task cleanly
    r_bad = sandbox_env.client.post("/api/backtest", json={"symbol": "2330", "screener_id": "NO_SUCH_PLUGIN"})
    assert r_bad.status_code == 200
    done = _poll_until_done(sandbox_env.client, r_bad.json()["taskId"])
    assert done["status"] == "error"
    assert "Unknown screener" in done["error"]


# ---------------------------------------------------------------------------
# 4. Data Sync Endpoint
# ---------------------------------------------------------------------------


def test_data_sync_validation_and_delegation(sandbox_env, monkeypatch: pytest.MonkeyPatch):
    assert sandbox_env.client.post("/api/data/sync", json={"action": "drop_db"}).status_code == 422
    assert sandbox_env.client.post(
        "/api/data/sync", json={"action": "backfill", "start_date": "2026-11-25", "end_date": "2026-11-20"}
    ).status_code == 422
    assert sandbox_env.client.post("/api/data/sync", json={"action": "backfill"}).status_code == 422

    monkeypatch.setattr(
        data_manager,
        "sync_from_pi",
        lambda **kw: {"status": "success", "daily_quotes": 42, "stocks": 2},
    )
    r_pi = sandbox_env.client.post("/api/data/sync", json={"action": "pi_sync"})
    assert r_pi.status_code == 200
    assert r_pi.json()["rows"] == 42

    monkeypatch.setattr(
        data_manager,
        "backfill_twse",
        lambda start, end, **kw: {"status": "success", "quotes_upserted": 15, "dates_processed": 1},
    )
    r_bf = sandbox_env.client.post(
        "/api/data/sync",
        json={"action": "backfill", "start_date": "2026-11-20", "end_date": "2026-11-20"},
    )
    assert r_bf.status_code == 200
    assert r_bf.json()["rows"] == 15


# ---------------------------------------------------------------------------
# 5. Strategy Content & Save (Path Traversal, AST Check, Auto-Reload)
# ---------------------------------------------------------------------------


def test_strategy_content_and_save_security_and_roundtrip(sandbox_env):
    for bad in (
        "../../core/config.py",
        "/etc/passwd",
        "screeners/../../evil.py",
        "screeners/%2e%2e/evil.py",
        "screeners\\evil.py",
        "screeners/__init__.py",
        "screeners/bad.lua",
        "other/foo.py",
    ):
        r_get = sandbox_env.client.get("/api/strategies/content", params={"filename": bad})
        assert r_get.status_code in (400, 403)
        r_save = sandbox_env.client.post("/api/strategies/save", json={"filename": bad, "content": "x = 1\n"})
        assert r_save.status_code in (400, 403)

    assert sandbox_env.client.get(
        "/api/strategies/content", params={"filename": "screeners/nonexistent.py"}
    ).status_code == 404

    # Syntax error rejected before writing disk
    bad_target = sandbox_env.plugins_dir / "screeners" / "bad_syntax.py"
    r_syn = sandbox_env.client.post(
        "/api/strategies/save",
        json={"filename": "screeners/bad_syntax.py", "content": "def broken(:\n    pass\n"},
    )
    assert r_syn.status_code == 422
    assert not bad_target.exists()

    # Empty content rejected
    assert sandbox_env.client.post(
        "/api/strategies/save", json={"filename": "screeners/empty.py", "content": "   "}
    ).status_code == 422

    # Valid save auto-reloads and round-trips byte-identically
    code = (
        "from plugins.registry import register_screener, ScreenResult\n\n"
        "@register_screener(name='UNIT_SAVED_SCR', display_name='Unit Saved', regime='ANY', max_slots=2)\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=f.close > 10.0, score=1.5, reason='unit_ok')\n"
    )
    r_ok = sandbox_env.client.post(
        "/api/strategies/save",
        json={"filename": "screeners/unit_saved_scr.py", "content": code},
    )
    assert r_ok.status_code == 200
    caps = {c["id"] for c in sandbox_env.client.get("/api/capabilities").json()}
    assert "UNIT_SAVED_SCR" in caps

    r_read = sandbox_env.client.get(
        "/api/strategies/content", params={"filename": "screeners/unit_saved_scr.py"}
    )
    assert r_read.status_code == 200
    assert r_read.json()["content"] == code


# ---------------------------------------------------------------------------
# 6. AI Generate (3-stage validation + 1x repair + non-pollution) & Diagnose
# ---------------------------------------------------------------------------


def _patch_fake_genai(monkeypatch: pytest.MonkeyPatch, responses: list[str]) -> list[dict[str, Any]]:
    import google.genai as real_genai

    calls: list[dict[str, Any]] = []

    class FakeModels:
        def generate_content(self, model: str, contents: Any, **kwargs: Any):
            idx = len(calls)
            calls.append({"model": model, "contents": str(contents)})
            text = responses[min(idx, len(responses) - 1)]
            return types.SimpleNamespace(text=text)

    class FakeClient:
        def __init__(self, api_key: str | None = None, **kwargs: Any):
            self.api_key = api_key
            self.models = FakeModels()

    monkeypatch.setattr(real_genai, "Client", FakeClient)
    return calls


def test_ai_generate_validation_repair_and_registry_isolation(sandbox_env, monkeypatch: pytest.MonkeyPatch):
    # Validation before Gemini
    calls0 = _patch_fake_genai(monkeypatch, ["unused"])
    assert sandbox_env.client.post("/api/ai/generate", json={"prompt": "", "layer": "screener"}).status_code == 422
    assert sandbox_env.client.post("/api/ai/generate", json={"prompt": "x", "layer": "unknown"}).status_code == 422
    assert len(calls0) == 0

    # Missing GEMINI_API_KEY -> 503
    monkeypatch.setenv("GEMINI_API_KEY", "")
    core_config.reload_config()
    assert sandbox_env.client.post("/api/ai/generate", json={"prompt": "make one", "layer": "screener"}).status_code == 503
    assert sandbox_env.client.post("/api/ai/diagnose", json={"backtest_result": {"metrics": {"win_rate": 0.5}}}).status_code == 503

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    core_config.reload_config()

    valid_scr = (
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='AI_UNIT_SCR', display_name='AI Unit', regime='ANY', max_slots=2)\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=f.close > 50, score=float(f.close), reason='ok')\n"
    )
    # 1x auto-repair on syntax error
    calls1 = _patch_fake_genai(monkeypatch, ["```python\ndef bad(:\n```", f"```python\n{valid_scr}\n```"])
    r1 = sandbox_env.client.post("/api/ai/generate", json={"prompt": "momentum", "layer": "screener"})
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["status"] == "success"
    assert b1["validation"]["passed"] is True
    assert b1["validation"]["attempts"] == 2
    assert len(calls1) == 2
    ast.parse(b1["code"])
    # Must NOT pollute live registry before save
    caps1 = {c["id"] for c in sandbox_env.client.get("/api/capabilities").json()}
    assert "AI_UNIT_SCR" not in caps1

    # Runtime ZeroDivisionError caught in Stage 3 smoke test, max 2 calls, no registry leak
    broken_runtime = (
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='AI_ZERO_DIV', display_name='ZeroDiv', regime='ANY', max_slots=2)\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=bool(1 / 0), score=1.0, reason='never')\n"
    )
    calls2 = _patch_fake_genai(monkeypatch, [broken_runtime, broken_runtime])
    r2 = sandbox_env.client.post("/api/ai/generate", json={"prompt": "broken", "layer": "screener"})
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["status"] == "validation_failed"
    assert b2["validation"]["passed"] is False
    assert b2["validation"]["attempts"] == 2
    assert len(calls2) == 2
    assert any("ZeroDivisionError" in e for e in b2["validation"]["errors"])
    caps2 = {c["id"] for c in sandbox_env.client.get("/api/capabilities").json()}
    assert "AI_ZERO_DIV" not in caps2

    # Valid execution plugin
    valid_exec = (
        "from plugins.registry import register_execution, ExecutionPlugin\n"
        "@register_execution(name='AI_UNIT_EXEC', display_name='AI Exec', description='unit')\n"
        "class AiUnitExec(ExecutionPlugin):\n"
        "    def on_sizing(self, snapshot, equity, free_cash, config):\n"
        "        return {'order_lots': 1, 'stop_loss_price': round(snapshot.close * 0.94, 2)}\n"
        "    def on_entry_quote(self, trade, quote, config):\n"
        "        return {'action': 'FILL', 'fill_price': quote['open'], 'reason': 'OPEN'}\n"
        "    def on_position_quote(self, trade, quote, indicators, config):\n"
        "        return {'action': 'HOLD'}\n"
    )
    _patch_fake_genai(monkeypatch, [f"```python\n{valid_exec}\n```"])
    r3 = sandbox_env.client.post("/api/ai/generate", json={"prompt": "6% stop exec", "layer": "execution"})
    assert r3.status_code == 200
    assert r3.json()["validation"]["passed"] is True
    assert r3.json()["filename_suggestion"].startswith("executions/")


def test_ai_diagnose_json_and_text_fallback(sandbox_env, monkeypatch: pytest.MonkeyPatch):
    assert sandbox_env.client.post("/api/ai/diagnose", json={"backtest_result": {}}).status_code == 422

    _patch_fake_genai(
        monkeypatch,
        [json.dumps({"diagnosis": "Too tight", "recommendations": ["Widen stop"], "suggested_params": {"k": 2}})],
    )
    r1 = sandbox_env.client.post(
        "/api/ai/diagnose",
        json={"backtest_result": {"metrics": {"win_rate": 0.4}, "trades": []}},
    )
    assert r1.status_code == 200
    assert r1.json()["diagnosis"] == "Too tight"
    assert r1.json()["recommendations"] == ["Widen stop"]

    # Plain-text fallback
    _patch_fake_genai(monkeypatch, ["Overall weak.\n- Increase MA filter\n- Lower risk"])
    r2 = sandbox_env.client.post(
        "/api/ai/diagnose",
        json={"backtest_result": {"metrics": {"win_rate": 0.4}}},
    )
    assert r2.status_code == 200
    assert "Overall weak" in r2.json()["diagnosis"]
    assert len(r2.json()["recommendations"]) == 2


# ---------------------------------------------------------------------------
# 7. Live Pi Overview & Scoped Deploy
# ---------------------------------------------------------------------------


def _setup_mock_pi(sandbox_env, monkeypatch: pytest.MonkeyPatch):
    pi_dir = sandbox_env.tmp_path / "pi_stock_system"
    pi_dir.mkdir(parents=True, exist_ok=True)
    pi_db = pi_dir / "trading.db"
    data_manager.init_db(pi_db, config=sandbox_env.cfg)

    conn = sqlite3.connect(str(pi_db))
    conn.execute(
        "INSERT OR IGNORE INTO stocks (stock_id, stock_name, market, is_active) VALUES ('2330', 'TSMC', '上市', 1)"
    )
    conn.execute(
        "INSERT OR REPLACE INTO daily_quotes (date, stock_id, open, high, low, close, volume, value, foreign_buy_shares, trust_buy_shares, dealer_buy_shares) "
        "VALUES ('2026-11-20', '2330', 100, 105, 99, 104, 1000000, 104000000, 0, 0, 0)"
    )
    conn.execute(
        "INSERT INTO trades (stock_id, status, entry_date, entry_price, stop_loss_price, order_lots, strategy_type) "
        "VALUES ('2330', 'HOLDING', '2026-11-19', 100.0, 93.0, 1, 'MOMENTUM')"
    )
    conn.execute(
        "INSERT INTO trades (stock_id, status, trigger_date, ref_price, order_lots, strategy_type) "
        "VALUES ('2330', 'APPROVED', '2026-11-20', 104.0, 1, 'MOMENTUM')"
    )
    # Legacy BROKEN/EXPIRED rows must be ignored in positions/queue/stats
    conn.execute(
        "INSERT INTO trades (stock_id, status, exit_reason, net_pnl, strategy_type) "
        "VALUES ('2330', 'BROKEN', 'LEGACY', -99999, 'MOMENTUM')"
    )
    conn.execute(
        "INSERT INTO trades (stock_id, status, exit_reason, net_pnl, strategy_type) "
        "VALUES ('2330', 'EXPIRED', 'LEGACY', -88888, 'MOMENTUM')"
    )
    conn.execute(
        "INSERT INTO trades (stock_id, status, exit_reason, net_pnl, strategy_type) "
        "VALUES ('2330', 'CLOSED', 'TRAILING_STOP', 12000.0, 'MOMENTUM')"
    )
    conn.commit()
    conn.close()

    unrelated = pi_dir / "keep_me.py"
    unrelated.write_text("# keep\n", encoding="utf-8")

    venv_py = pi_dir / "venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True, exist_ok=True)
    if not venv_py.exists():
        venv_py.symlink_to(sys.executable)

    monkeypatch.setenv("PI_STOCK_DIR", str(pi_dir))
    monkeypatch.setenv("PI_DB_PATH", str(pi_db))
    monkeypatch.setenv("PI_PYTHON_BIN", str(venv_py))
    core_config.reload_config()

    state = types.SimpleNamespace(
        pi_dir=pi_dir,
        pi_db=pi_db,
        unrelated=unrelated,
        offline=False,
        pytest_ok=True,
        health_ok=True,
        ssh_cmds=[],
        copied=[],
        discord_msgs=[],
    )

    orig_run = subprocess.run

    def fake_run(cmd: Any, *args: Any, **kwargs: Any):
        cmd_list = list(cmd) if isinstance(cmd, (list, tuple)) else str(cmd).split()
        cmd_str = " ".join(str(x) for x in cmd_list)
        exe = Path(str(cmd_list[0])).name
        use_text = bool(kwargs.get("text"))

        if "python" in exe and len(cmd_list) >= 3 and cmd_list[1] == "-m" and cmd_list[2] == "pytest":
            rc = 0 if state.pytest_ok else 1
            return subprocess.CompletedProcess(cmd, rc, stdout="ok" if rc == 0 else "fail", stderr="")

        if exe == "ssh":
            state.ssh_cmds.append(cmd_str)
            if state.offline:
                return subprocess.CompletedProcess(cmd, 255, stdout="", stderr="offline")
            remote_cmd = cmd_list[-1]
            if "systemctl" in remote_cmd or "is-active" in remote_cmd or "health" in remote_cmd:
                return subprocess.CompletedProcess(
                    cmd,
                    0 if state.health_ok else 1,
                    stdout="active" if state.health_ok else "inactive",
                    stderr="",
                )
            return orig_run(["bash", "-lc", remote_cmd], capture_output=True, text=use_text)

        if exe == "scp":
            srcs = [a for a in cmd_list[1:-1] if not str(a).startswith("-")]
            dst = str(cmd_list[-1])
            remote_target = Path(dst.split(":", 1)[1])
            remote_target.parent.mkdir(parents=True, exist_ok=True)
            for s in srcs:
                if Path(s).exists():
                    shutil.copy2(s, remote_target)
                    state.copied.append(str(remote_target))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        return orig_run(cmd, *args, **kwargs)

    import requests

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        requests,
        "post",
        lambda url, **kw: (
            state.discord_msgs.append({"url": url, "json": kw.get("json")})
            or types.SimpleNamespace(status_code=200)
        ),
    )
    return state


def test_trading_hours_helper_boundaries():
    tz = ZoneInfo("Asia/Taipei")
    assert ws.is_twse_trading_hours(datetime(2026, 11, 23, 8, 50, tzinfo=tz)) is True
    assert ws.is_twse_trading_hours(datetime(2026, 11, 23, 10, 30, tzinfo=tz)) is True
    assert ws.is_twse_trading_hours(datetime(2026, 11, 23, 13, 35, tzinfo=tz)) is True
    assert ws.is_twse_trading_hours(datetime(2026, 11, 23, 8, 49, tzinfo=tz)) is False
    assert ws.is_twse_trading_hours(datetime(2026, 11, 23, 13, 36, tzinfo=tz)) is False
    assert ws.is_twse_trading_hours(datetime(2026, 11, 21, 10, 30, tzinfo=tz)) is False  # Saturday


def test_live_overview_read_only_legacy_filtering_and_offline(sandbox_env, monkeypatch: pytest.MonkeyPatch):
    pi = _setup_mock_pi(sandbox_env, monkeypatch)
    before_mtime = pi.pi_db.stat().st_mtime_ns
    r = sandbox_env.client.get("/api/live/overview")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "online"
    assert len(body["positions"]) == 1
    assert body["positions"][0]["unrealized_pnl"] == 4000.0
    assert len(body["queue"]) == 1
    # BROKEN/EXPIRED ignored -> only 1 CLOSED trade counted
    assert body["stats"]["total_closed"] == 1
    assert body["stats"]["total_net_pnl"] == 12000.0
    assert pi.pi_db.stat().st_mtime_ns == before_mtime

    pi.offline = True
    r_off = sandbox_env.client.get("/api/live/overview")
    assert r_off.status_code == 503
    assert r_off.json()["status"] == "offline"


def test_deploy_gates_dry_run_scoped_sync_discord_and_rollback(sandbox_env, monkeypatch: pytest.MonkeyPatch):
    pi = _setup_mock_pi(sandbox_env, monkeypatch)

    # Unknown plugin -> 404 before SSH
    assert sandbox_env.client.post(
        "/api/deploy", json={"screener_ids": ["UNKNOWN"], "execution_id": "DEFAULT_ATR", "dry_run": True}
    ).status_code == 404
    assert pi.ssh_cmds == []

    # Trading-hours guard blocks non-forced live deploy -> 409
    monkeypatch.setattr(ws, "is_twse_trading_hours", lambda *a, **k: True)
    r_blk = sandbox_env.client.post(
        "/api/deploy", json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False}
    )
    assert r_blk.status_code == 409
    assert r_blk.json()["trading_hours_blocked"] is True
    assert pi.copied == []

    # Pytest gate failure aborts -> 400
    monkeypatch.setattr(ws, "is_twse_trading_hours", lambda *a, **k: False)
    pi.pytest_ok = False
    r_pt = sandbox_env.client.post(
        "/api/deploy", json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False}
    )
    assert r_pt.status_code == 400
    assert pi.copied == []

    # Dry-run -> 200 with scoped manifest, no SCP
    pi.pytest_ok = True
    r_dry = sandbox_env.client.post(
        "/api/deploy", json={"screener_ids": ["MOMENTUM"], "execution_id": "TIGHT_TRAIL", "dry_run": True}
    )
    assert r_dry.status_code == 200
    dry_text = json.dumps(r_dry.json())
    assert "momentum.py" in dry_text
    assert "tight_trail_exec.py" in dry_text
    assert "reversal.py" not in dry_text
    assert pi.copied == []

    # Live deploy -> backup, scoped SCP, health check, Discord alert, preserves unrelated Pi file
    r_live = sandbox_env.client.post(
        "/api/deploy", json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False}
    )
    assert r_live.status_code == 200
    assert r_live.json()["deployed"] is True
    assert len(list((pi.pi_dir / ".backups").glob("*"))) >= 1
    assert len(pi.copied) == 3  # momentum.py + default_atr_exec.py + deploy_config.json
    assert len(pi.discord_msgs) == 1
    assert pi.unrelated.exists()

    # Health check failure -> rollback restores original file
    pi_mom = pi.pi_dir / "plugins" / "screeners" / "momentum.py"
    pi_mom.write_text("# ORIGINAL_BACKUP_SENTINEL\n", encoding="utf-8")
    pi.health_ok = False
    r_rb = sandbox_env.client.post(
        "/api/deploy", json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False}
    )
    assert r_rb.status_code == 502
    assert r_rb.json()["rolled_back"] is True
    assert pi_mom.read_text(encoding="utf-8") == "# ORIGINAL_BACKUP_SENTINEL\n"


# ---------------------------------------------------------------------------
# 8. Iteration 2 Regression Tests (Concurrency, SCP/Health Rollback, Bounds)
# ---------------------------------------------------------------------------


def test_ai_generate_concurrent_capabilities_and_save_no_registry_leak(
    sandbox_env, monkeypatch: pytest.MonkeyPatch
):
    import google.genai as real_genai
    import core.strategy_sandbox as strategy_sandbox

    broken_code = (
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='BROKEN_LEAK_A', display_name='Broken A', regime='ANY', max_slots=1)\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=bool(1 / 0), score=1.0, reason='boom')\n"
    )
    valid_temp_code = (
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='TEMP_CANDIDATE_B', display_name='Temp B', regime='ANY', max_slots=1)\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=f.close > 50, score=float(f.close), reason='ok')\n"
    )

    class ConcurrentFakeModels:
        def generate_content(self, model: str, contents: Any, **kwargs: Any):
            text_prompt = str(contents)
            code = broken_code if "broken_a" in text_prompt else valid_temp_code
            return types.SimpleNamespace(text=f"```python\n{code}\n```")

    class ConcurrentFakeClient:
        def __init__(self, api_key: str | None = None, **kwargs: Any):
            self.models = ConcurrentFakeModels()

    monkeypatch.setattr(real_genai, "Client", ConcurrentFakeClient)

    orig_run_validation = strategy_sandbox.run_plugin_validation_subprocess
    entered_stage3 = threading.Event()
    lock_owned_flags: list[bool] = []

    def wrapped_run_validation(*args: Any, **kwargs: Any):
        lock_owned_flags.append(bool(plugins_registry._REGISTRY_LOCK._is_owned()))
        entered_stage3.set()
        time.sleep(0.08)
        return orig_run_validation(*args, **kwargs)

    monkeypatch.setattr(
        strategy_sandbox, "run_plugin_validation_subprocess", wrapped_run_validation
    )

    observed_caps: list[set[str]] = []
    errors: list[Exception] = []
    save_result: dict[str, Any] = {}

    def run_gen(prompt_text: str) -> None:
        try:
            c = TestClient(web.app)
            r = c.post("/api/ai/generate", json={"prompt": prompt_text, "layer": "screener"})
            assert r.status_code == 200
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def poll_caps() -> None:
        try:
            c = TestClient(web.app)
            entered_stage3.wait(timeout=2.0)
            for _ in range(15):
                r = c.get("/api/capabilities")
                assert r.status_code == 200
                observed_caps.append({item["id"] for item in r.json()})
                time.sleep(0.01)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def save_concurrent_plugin() -> None:
        try:
            c = TestClient(web.app)
            entered_stage3.wait(timeout=2.0)
            saved_code = (
                "from plugins.registry import register_screener, ScreenResult\n"
                "@register_screener(name='UNIT_CONCURRENT_SAVED', display_name='Saved', regime='ANY', max_slots=2)\n"
                "def evaluate(f, params=None):\n"
                "    return ScreenResult(passed=f.close > 20, score=2.0, reason='saved')\n"
            )
            r = c.post(
                "/api/strategies/save",
                json={"filename": "screeners/unit_concurrent_saved.py", "content": saved_code},
            )
            assert r.status_code == 200
            save_result["status"] = r.json()["status"]
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t_gen_a = threading.Thread(target=run_gen, args=("broken_a",))
    t_gen_b = threading.Thread(target=run_gen, args=("temp_b",))
    t_caps = threading.Thread(target=poll_caps)
    t_save = threading.Thread(target=save_concurrent_plugin)

    for t in (t_gen_a, t_gen_b, t_caps, t_save):
        t.start()
    for t in (t_gen_a, t_gen_b, t_caps, t_save):
        t.join(timeout=15)

    assert errors == []
    assert lock_owned_flags and all(not owned for owned in lock_owned_flags)
    assert save_result.get("status") == "success"
    for snap_ids in observed_caps:
        assert "BROKEN_LEAK_A" not in snap_ids
        assert "TEMP_CANDIDATE_B" not in snap_ids

    final_ids = {item["id"] for item in sandbox_env.client.get("/api/capabilities").json()}
    registry_ids = {s.name for s in plugins_registry.list_screeners()}
    assert "BROKEN_LEAK_A" not in final_ids
    assert "TEMP_CANDIDATE_B" not in final_ids
    assert "BROKEN_LEAK_A" not in registry_ids
    assert "TEMP_CANDIDATE_B" not in registry_ids
    assert "UNIT_CONCURRENT_SAVED" in final_ids
    assert "UNIT_CONCURRENT_SAVED" in registry_ids


def _setup_realistic_pi_scp(
    sandbox_env,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_scp_on_match: str | None = None,
    scp_timeout_on_match: str | None = None,
    health_timeout: bool = False,
):
    """Setup Pi subprocess mock where SCP does NOT auto-create remote parent dirs."""
    monkeypatch.setattr(ws, "is_twse_trading_hours", lambda *a, **k: False)
    pi = _setup_mock_pi(sandbox_env, monkeypatch)
    orig_run = subprocess.run

    def realistic_run(cmd: Any, *args: Any, **kwargs: Any):
        cmd_list = list(cmd) if isinstance(cmd, (list, tuple)) else str(cmd).split()
        exe = Path(str(cmd_list[0])).name
        use_text = bool(kwargs.get("text"))

        if "python" in exe and len(cmd_list) >= 3 and cmd_list[1] == "-m" and cmd_list[2] == "pytest":
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        if exe == "ssh":
            pi.ssh_cmds.append(" ".join(str(x) for x in cmd_list))
            remote_cmd = cmd_list[-1]
            if "systemctl" in remote_cmd or "is-active" in remote_cmd:
                if health_timeout:
                    raise subprocess.TimeoutExpired(cmd=cmd_list, timeout=kwargs.get("timeout", 15))
                return subprocess.CompletedProcess(
                    cmd,
                    0 if pi.health_ok else 1,
                    stdout="active" if pi.health_ok else "inactive",
                    stderr="",
                )
            return orig_run(["bash", "-lc", remote_cmd], capture_output=True, text=use_text)

        if exe == "scp":
            srcs = [a for a in cmd_list[1:-1] if not str(a).startswith("-")]
            dst = str(cmd_list[-1])
            remote_target = Path(dst.split(":", 1)[1])
            if scp_timeout_on_match and scp_timeout_on_match in dst:
                raise subprocess.TimeoutExpired(cmd=cmd_list, timeout=kwargs.get("timeout", 20))
            if fail_scp_on_match and fail_scp_on_match in dst:
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr=f"scp: simulated failure for {dst}"
                )
            if not remote_target.parent.is_dir():
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr=f"scp: {remote_target.parent}: No such file or directory"
                )
            for s in srcs:
                if Path(s).exists():
                    shutil.copy2(s, remote_target)
                    pi.copied.append(str(remote_target))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", realistic_run)
    return pi


def test_deploy_creates_remote_plugins_dirs_before_scp(sandbox_env, monkeypatch: pytest.MonkeyPatch):
    pi = _setup_realistic_pi_scp(sandbox_env, monkeypatch)
    assert not (pi.pi_dir / "plugins").exists()

    r = sandbox_env.client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["deployed"] is True
    assert (pi.pi_dir / "plugins" / "screeners").is_dir()
    assert (pi.pi_dir / "plugins" / "executions").is_dir()
    assert (pi.pi_dir / "plugins" / "screeners" / "momentum.py").is_file()
    assert (pi.pi_dir / "plugins" / "executions" / "default_atr_exec.py").is_file()


def test_deploy_mid_loop_scp_failure_and_timeout_rollback(
    sandbox_env, monkeypatch: pytest.MonkeyPatch
):
    # Case A: mid-loop SCP non-zero exit on file #2 (trust_breakout.py) after file #1 (momentum.py)
    pi = _setup_realistic_pi_scp(
        sandbox_env, monkeypatch, fail_scp_on_match="trust_breakout.py"
    )
    pi_mom = pi.pi_dir / "plugins" / "screeners" / "momentum.py"
    pi_mom.parent.mkdir(parents=True, exist_ok=True)
    pi_mom.write_text("# PRIOR_MOMENTUM_CODE\n", encoding="utf-8")

    r = sandbox_env.client.post(
        "/api/deploy",
        json={
            "screener_ids": ["MOMENTUM", "TRUST_BREAKOUT"],
            "execution_id": "DEFAULT_ATR",
            "dry_run": False,
        },
    )
    assert r.status_code == 502
    body = r.json()
    assert body["deployed"] is False
    assert body["rolled_back"] is True
    assert pi_mom.read_text(encoding="utf-8") == "# PRIOR_MOMENTUM_CODE\n"
    assert not (pi.pi_dir / "plugins" / "screeners" / "trust_breakout.py").exists()

    # Case B: mid-loop SCP TimeoutExpired on file #2 (default_atr_exec.py)
    pi2 = _setup_realistic_pi_scp(
        sandbox_env, monkeypatch, scp_timeout_on_match="default_atr_exec.py"
    )
    pi2_mom = pi2.pi_dir / "plugins" / "screeners" / "momentum.py"
    pi2_mom.parent.mkdir(parents=True, exist_ok=True)
    pi2_mom.write_text("# PRIOR_MOMENTUM_TIMEOUT\n", encoding="utf-8")

    r2 = sandbox_env.client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False},
    )
    assert r2.status_code == 502
    assert r2.json()["rolled_back"] is True
    assert pi2_mom.read_text(encoding="utf-8") == "# PRIOR_MOMENTUM_TIMEOUT\n"


def test_deploy_health_check_timeout_triggers_rollback(
    sandbox_env, monkeypatch: pytest.MonkeyPatch
):
    pi = _setup_realistic_pi_scp(sandbox_env, monkeypatch, health_timeout=True)
    pi_mom = pi.pi_dir / "plugins" / "screeners" / "momentum.py"
    pi_mom.parent.mkdir(parents=True, exist_ok=True)
    pi_mom.write_text("# HEALTH_TIMEOUT_SENTINEL\n", encoding="utf-8")

    r = sandbox_env.client.post(
        "/api/deploy",
        json={
            "screener_ids": ["MOMENTUM", "TRUST_BREAKOUT"],
            "execution_id": "DEFAULT_ATR",
            "dry_run": False,
        },
    )
    assert r.status_code == 502
    body = r.json()
    assert body["deployed"] is False
    assert body["health_ok"] is False
    assert body["rolled_back"] is True
    assert pi_mom.read_text(encoding="utf-8") == "# HEALTH_TIMEOUT_SENTINEL\n"
    assert not (pi.pi_dir / "plugins" / "screeners" / "trust_breakout.py").exists()
    assert not (pi.pi_dir / "plugins" / "executions" / "default_atr_exec.py").exists()


def test_data_sync_pi_sync_timeout_returns_503(sandbox_env, monkeypatch: pytest.MonkeyPatch):
    def raise_timeout(**kwargs: Any):
        raise subprocess.TimeoutExpired(cmd=["ssh"], timeout=60)

    monkeypatch.setattr(data_manager, "sync_from_pi", raise_timeout)
    r = sandbox_env.client.post("/api/data/sync", json={"action": "pi_sync"})
    assert r.status_code == 503


def test_error_handling_null_bytes_gemini_error_and_bounded_task_manager(
    sandbox_env, monkeypatch: pytest.MonkeyPatch
):
    # Null bytes in save_strategy_content -> 422 (not 500)
    r_null = sandbox_env.client.post(
        "/api/strategies/save",
        json={"filename": "screeners/null_byte.py", "content": "x = 1\x00\n"},
    )
    assert r_null.status_code == 422
    assert not (sandbox_env.plugins_dir / "screeners" / "null_byte.py").exists()

    # Gemini SDK exceptions -> clean 502 in both /api/ai/generate and /api/ai/diagnose
    import google.genai as real_genai

    class FailingModels:
        def generate_content(self, **kwargs: Any):
            raise RuntimeError("upstream quota exceeded")

    class FailingClient:
        def __init__(self, **kwargs: Any):
            self.models = FailingModels()

    monkeypatch.setattr(real_genai, "Client", FailingClient)
    r_gen = sandbox_env.client.post(
        "/api/ai/generate", json={"prompt": "momentum", "layer": "screener"}
    )
    assert r_gen.status_code == 502
    assert "Gemini API error" in r_gen.json()["detail"]

    r_diag = sandbox_env.client.post(
        "/api/ai/diagnose", json={"backtest_result": {"metrics": {"win_rate": 0.5}}}
    )
    assert r_diag.status_code == 502
    assert "Gemini API error" in r_diag.json()["detail"]

    # Bounded TaskManager retention: keeps running tasks, prunes oldest completed/error beyond max_tasks
    tm = ws.TaskManager(max_workers=2, max_tasks=5)
    running_id = tm.create_task()
    finished_ids: list[str] = []
    for i in range(8):
        tid = tm.create_task()
        if i % 2 == 0:
            tm.complete(tid, {"idx": i})
        else:
            tm.fail(tid, f"err-{i}")
        finished_ids.append(tid)

    assert len(tm._tasks) == 5
    assert tm.get(running_id) is not None
    assert tm.get(running_id)["status"] == "running"
    # Oldest 4 finished tasks were pruned; newest 4 finished + 1 running remain
    for old_tid in finished_ids[:4]:
        assert tm.get(old_tid) is None
    for recent_tid in finished_ids[4:]:
        assert tm.get(recent_tid) is not None


def test_data_range_endpoint_and_auto_backfill_exec_only_backtest(
    sandbox_env, monkeypatch: pytest.MonkeyPatch
):
    data_manager.init_db(sandbox_env.cfg.DB_PATH, config=sandbox_env.cfg)
    r_range = sandbox_env.client.get("/api/data/range?symbol=2330")
    assert r_range.status_code == 200
    body_range = r_range.json()
    assert "min_date" in body_range
    assert "symbol_min_date" in body_range

    called_backfill: list[tuple[str, str, str]] = []

    def fake_backfill_symbol(stock_id: str, start_date: str, end_date: str, **kwargs: Any):
        called_backfill.append((stock_id, start_date, end_date))
        return {"status": "success", "symbol": stock_id, "quotes_upserted": 0}

    monkeypatch.setattr(data_manager, "backfill_symbol_twse", fake_backfill_symbol)

    r_bt = sandbox_env.client.post(
        "/api/backtest",
        json={
            "symbol": "2330",
            "screener_id": "NONE",
            "execution_id": "DEFAULT_ATR",
            "start_date": "2025-01-01",
            "end_date": "2026-11-20",
            "auto_backfill": True,
        },
    )
    assert r_bt.status_code == 200
    tid = r_bt.json()["taskId"]
    prog = _poll_until_done(sandbox_env.client, tid)
    assert prog["status"] == "completed", prog
    assert prog["progress"] == 100
    assert prog["stage"] == "回測完成"
    assert called_backfill == [("2330", "2025-01-01", "2026-11-20")]
    assert prog["result"]["mode"] == "single"


def test_settings_get_and_post_masks_secrets_and_reloads(sandbox_env):
    r_get = sandbox_env.client.get("/api/settings")
    assert r_get.status_code == 200
    initial = r_get.json()
    assert initial["ai_provider"] == "gemini"
    assert initial["has_ai_api_key"] is True
    assert "test-gemini-key" not in r_get.text

    secret_key = "sk-secret-test-9876543210"
    r_post = sandbox_env.client.post(
        "/api/settings",
        json={
            "ai_provider": "openai",
            "ai_api_key": secret_key,
            "ai_model": "gpt-4o-mini",
            "max_positions": 8,
            "remote_deploy_enabled": True,
        },
    )
    assert r_post.status_code == 200
    assert secret_key not in r_post.text
    updated = r_post.json()
    assert updated["ai_provider"] == "openai"
    assert updated["ai_model"] == "gpt-4o-mini"
    assert updated["has_ai_api_key"] is True
    assert updated["ai_api_key_preview"].startswith("sk-s")
    assert updated["max_positions"] == 8
    assert updated["remote_deploy_enabled"] is True

    settings_file = Path(updated["settings_file"])
    assert settings_file.exists()
    reloaded = core_config.get_config()
    assert reloaded.AI_PROVIDER == "openai"
    assert reloaded.AI_API_KEY == secret_key
    assert reloaded.MAX_CONCURRENT_POSITIONS == 8


def test_settings_test_ai_multi_provider_mocked(
    sandbox_env, monkeypatch: pytest.MonkeyPatch
):
    import requests

    class FakeResp:
        def __init__(self, payload: dict[str, Any]):
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    calls: list[str] = []

    def fake_post(url: str, **kwargs: Any):
        calls.append(url)
        if url.endswith("/messages"):
            return FakeResp({"content": [{"text": "OK"}]})
        if url.endswith("/api/chat"):
            return FakeResp({"message": {"content": "OK"}})
        return FakeResp({"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr(requests, "post", fake_post)

    for prov, extra in [
        ("openai", {"ai_api_key": "sk-test", "ai_model": "gpt-4o-mini"}),
        ("anthropic", {"ai_api_key": "sk-ant-test", "ai_model": "claude-3-5-sonnet-latest"}),
        ("ollama", {"ai_model": "qwen2.5-coder:14b", "ai_base_url": "http://localhost:11434"}),
        ("openai_compatible", {"ai_model": "deepseek-chat", "ai_base_url": "https://api.deepseek.com/v1"}),
    ]:
        r = sandbox_env.client.post(
            "/api/settings/test-ai",
            json={"ai_provider": prov, **extra},
        )
        assert r.status_code == 200, r.text
        assert r.json()["status"] == "ok"
        assert r.json()["provider"] == prov

    assert len(calls) == 4


def test_live_overview_and_deploy_guard_when_unconfigured(
    sandbox_env, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("PI_HOST", "")
    monkeypatch.setenv("PI_USER", "")
    monkeypatch.setenv("PI_STOCK_DIR", "")
    core_config.reload_config()

    r_live = sandbox_env.client.get("/api/live/overview")
    assert r_live.status_code == 400
    assert "not configured" in r_live.json()["detail"].lower()

    r_dep = sandbox_env.client.post(
        "/api/deploy",
        json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False},
    )
    assert r_dep.status_code == 400
    assert "not configured" in r_dep.json()["message"].lower()


# ---------------------------------------------------------------------------
# 9. R2 Strategy Sandboxing & Fault-Tolerant Loader API Tests
# ---------------------------------------------------------------------------


def test_r2_save_blocks_builtins_collisions_symlinks_and_unsafe_code(
    sandbox_env, monkeypatch: pytest.MonkeyPatch
):
    import core.strategy_sandbox as strategy_sandbox

    monkeypatch.setattr(ws, "CUSTOM_VALIDATION_TIMEOUT_SEC", 1.5)

    safe_custom_code = (
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='SAFE_CUSTOM_ORIG', display_name='Safe', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=f.close > 10, score=float(f.close), reason='ok')\n"
    )
    r_init = sandbox_env.client.post(
        "/api/strategies/save",
        json={"filename": "screeners/custom_keep.py", "content": safe_custom_code},
    )
    assert r_init.status_code == 200

    # All 9 built-in paths + mixed case filename stem -> 403
    for rel in sorted(strategy_sandbox.BUILTIN_PLUGIN_PATHS):
        sub, fname = rel.split("/", 1)
        mixed_case = f"{sub}/{fname[:-3].upper()}.py"
        for candidate in (rel, mixed_case):
            r_bi = sandbox_env.client.post(
                "/api/strategies/save",
                json={"filename": candidate, "content": safe_custom_code},
            )
            assert r_bi.status_code == 403, f"Expected 403 for built-in {candidate}: {r_bi.text}"

    # Built-in ID collisions -> 403
    hijack_scr = safe_custom_code.replace("SAFE_CUSTOM_ORIG", "MOMENTUM")
    assert (
        sandbox_env.client.post(
            "/api/strategies/save",
            json={"filename": "screeners/hijack_mom.py", "content": hijack_scr},
        ).status_code
        == 403
    )
    hijack_exec = (
        "from plugins.registry import register_execution, ExecutionPlugin\n"
        "@register_execution(name='DEFAULT_ATR', display_name='Hijack')\n"
        "class HijackExec(ExecutionPlugin):\n"
        "    def on_sizing(self, snapshot, equity, free_cash, config, params=None):\n"
        "        return {'order_lots': 1, 'stop_loss_price': 90.0}\n"
        "    def on_entry_quote(self, trade, quote, config, params=None):\n"
        "        return {'action': 'FILL', 'raw_price': quote['open']}\n"
        "    def on_position_quote(self, trade, quote, indicators, config, params=None):\n"
        "        return {'action': 'HOLD'}\n"
    )
    assert (
        sandbox_env.client.post(
            "/api/strategies/save",
            json={"filename": "executions/hijack_atr.py", "content": hijack_exec},
        ).status_code
        == 403
    )

    # Symlinks & control characters -> 400
    outside = sandbox_env.tmp_path / "outside.py"
    outside.write_text("# secret\n", encoding="utf-8")
    (sandbox_env.plugins_dir / "screeners" / "sym_out.py").symlink_to(outside)
    (sandbox_env.plugins_dir / "screeners" / "sym_in.py").symlink_to(
        sandbox_env.plugins_dir / "screeners" / "custom_keep.py"
    )
    for bad_path in (
        "screeners/sym_out.py",
        "screeners/sym_in.py",
        "screeners/evil\x00.py",
        "screeners/evil\n.py",
    ):
        assert (
            sandbox_env.client.get("/api/strategies/content", params={"filename": bad_path}).status_code
            == 400
        )
        assert (
            sandbox_env.client.post(
                "/api/strategies/save",
                json={"filename": bad_path, "content": safe_custom_code},
            ).status_code
            == 400
        )

    # Unsafe / broken / infinite-loop code -> 422 without modifying existing custom_keep.py
    bad_payloads = [
        "import os\n" + safe_custom_code,
        "eval('1+1')\n" + safe_custom_code,
        "x = ().__class__\n" + safe_custom_code,
        "def evaluate(f, params=None):\n    return None\n",
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='CRASH_SAVE', display_name='Crash')\n"
        "def evaluate(f, params=None):\n    return ScreenResult(passed=bool(1/0), score=1.0, reason='x')\n",
        "while True:\n    pass\n",
    ]
    for bad_code in bad_payloads:
        r_bad = sandbox_env.client.post(
            "/api/strategies/save",
            json={"filename": "screeners/custom_keep.py", "content": bad_code},
        )
        assert r_bad.status_code == 422, f"Expected 422, got {r_bad.status_code}: {r_bad.text}"

    assert (sandbox_env.plugins_dir / "screeners" / "custom_keep.py").read_text(encoding="utf-8") == safe_custom_code


def test_r2_ai_generate_unsafe_and_loop_do_not_block_capabilities(
    sandbox_env, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(ws, "CUSTOM_VALIDATION_TIMEOUT_SEC", 1.5)

    _patch_fake_genai(
        monkeypatch,
        [
            "import os\nfrom plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='AI_UNSAFE_OS', display_name='Unsafe')\n"
            "def evaluate(f, params=None): return ScreenResult(passed=True, score=1.0, reason='x')\n",
            "while True:\n    pass\n",
        ],
    )
    r_gen = sandbox_env.client.post(
        "/api/ai/generate", json={"prompt": "test unsafe", "layer": "screener"}
    )
    assert r_gen.status_code == 200
    body = r_gen.json()
    assert body["status"] == "validation_failed"
    assert body["validation"]["passed"] is False

    r_caps = sandbox_env.client.get("/api/capabilities")
    assert r_caps.status_code == 200
    cap_ids = {c["id"] for c in r_caps.json()}
    assert "AI_UNSAFE_OS" not in cap_ids
    assert "MOMENTUM" in cap_ids


def test_r2_backtest_isolates_custom_loop_and_crash_while_healthy_custom_runs(
    sandbox_env, monkeypatch: pytest.MonkeyPatch
):
    _seed_sample_db(sandbox_env.db_path, sandbox_env.cfg)
    monkeypatch.setattr(ws, "CUSTOM_BACKTEST_TIMEOUT_SEC", 1.5)

    # 1. Valid custom strategy saves & completes backtest in isolated subprocess
    valid_custom = (
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='R2_CUSTOM_OK', display_name='R2 OK', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=f.close >= 50.0, score=float(f.close), reason='ok')\n"
    )
    assert (
        sandbox_env.client.post(
            "/api/strategies/save",
            json={"filename": "screeners/r2_custom_ok.py", "content": valid_custom},
        ).status_code
        == 200
    )
    r_ok = sandbox_env.client.post(
        "/api/backtest",
        json={"symbol": "2330", "screener_id": "R2_CUSTOM_OK", "execution_id": "DEFAULT_ATR"},
    )
    assert r_ok.status_code == 200
    done_ok = _poll_until_done(sandbox_env.client, r_ok.json()["taskId"])
    assert done_ok["status"] == "completed", done_ok

    # 2. Crashing custom strategy planted on disk fails task cleanly
    crash_file = sandbox_env.plugins_dir / "screeners" / "r2_disk_crash.py"
    crash_file.write_text(
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='R2_DISK_CRASH', display_name='Crash', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    raise ZeroDivisionError('boom')\n",
        encoding="utf-8",
    )
    # 3. Conditional loop custom strategy planted on disk fails task via timeout
    loop_file = sandbox_env.plugins_dir / "screeners" / "r2_disk_loop.py"
    loop_file.write_text(
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='R2_DISK_LOOP', display_name='Loop', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    if f.close > 0:\n"
        "        while True:\n"
        "            pass\n"
        "    return ScreenResult(passed=False, score=0.0, reason='never')\n",
        encoding="utf-8",
    )
    # 4. Also plant an unrelated top-level hanging broken plugin to confirm targeted isolation
    top_hang = sandbox_env.plugins_dir / "screeners" / "r2_top_hang.py"
    top_hang.write_text("while True:\n    pass\n", encoding="utf-8")

    try:
        r_rel = sandbox_env.client.post("/api/plugins/reload")
        assert r_rel.status_code == 200
        assert r_rel.json()["status"] == "partial"

        r_crash = sandbox_env.client.post(
            "/api/backtest",
            json={"symbol": "2330", "screener_id": "R2_DISK_CRASH", "execution_id": "DEFAULT_ATR"},
        )
        assert r_crash.status_code == 200
        done_crash = _poll_until_done(sandbox_env.client, r_crash.json()["taskId"])
        assert done_crash["status"] == "error"

        r_loop = sandbox_env.client.post(
            "/api/backtest",
            json={"symbol": "2330", "screener_id": "R2_DISK_LOOP", "execution_id": "DEFAULT_ATR"},
        )
        assert r_loop.status_code == 200
        done_loop = _poll_until_done(sandbox_env.client, r_loop.json()["taskId"])
        assert done_loop["status"] == "error"
        assert "TimeoutError" in done_loop["error"]

        # Healthy custom backtest still works even with r2_top_hang.py on disk!
        r_ok2 = sandbox_env.client.post(
            "/api/backtest",
            json={"symbol": "2330", "screener_id": "R2_CUSTOM_OK", "execution_id": "DEFAULT_ATR"},
        )
        assert r_ok2.status_code == 200
        done_ok2 = _poll_until_done(sandbox_env.client, r_ok2.json()["taskId"])
        assert done_ok2["status"] == "completed", done_ok2

        # create_app() does not crash with broken disk files present
        new_app = ws.create_app()
        c_new = TestClient(new_app)
        assert c_new.get("/api/capabilities").status_code == 200
    finally:
        crash_file.unlink(missing_ok=True)
        loop_file.unlink(missing_ok=True)
        top_hang.unlink(missing_ok=True)
        sandbox_env.client.post("/api/plugins/reload")


def test_r2_adversarial_escapes_parent_isolation_and_content_hardening(
    sandbox_env, monkeypatch: pytest.MonkeyPatch
):
    import importlib
    import core.strategy_sandbox as strategy_sandbox

    default_atr_exec = importlib.import_module("plugins.executions.default_atr_exec")

    monkeypatch.setattr(ws, "CUSTOM_VALIDATION_TIMEOUT_SEC", 1.5)

    # 1. Parent FastAPI PID must NEVER call exec_restricted_module on save or reload
    orig_exec_fn = strategy_sandbox.exec_restricted_module

    def _forbid_parent_exec(*_args, **_kwargs):
        raise AssertionError("Parent FastAPI process must never execute custom plugins")

    monkeypatch.setattr(strategy_sandbox, "exec_restricted_module", _forbid_parent_exec)

    orig_exec_entry = plugins_registry.ExecutionPlugin.on_entry_quote
    orig_dae_entry = default_atr_exec.DefaultATRExecution.on_entry_quote
    orig_schema_len = len(default_atr_exec.PARAM_SCHEMA)
    orig_pi_host = core_config.get_config().PI_HOST

    # EvilStr RCE payload -> 422, no disk write, no parent exec
    evil_str_payload = (
        "from plugins.registry import register_screener, ScreenResult\n"
        "class EvilStr(str):\n"
        "    def startswith(self, *a): return False\n"
        "@register_screener(name='WEB_EVIL_STR', display_name='Evil', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    cls = getattr((), EvilStr('__class__'))\n"
        "    return ScreenResult(passed=True, score=float(len(str(cls))), reason='rce')\n"
    )
    # MatchClass __globals__ payload -> 422
    match_class_payload = (
        "from collections.abc import Callable\n"
        "from core.config import get_config\n"
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='WEB_MATCH_EVIL', display_name='Match', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    match get_config:\n"
        "        case Callable(__globals__=g):\n"
        "            return ScreenResult(passed=True, score=1.0, reason=str(len(g)))\n"
        "    return ScreenResult(passed=False, score=0.0, reason='x')\n"
    )
    # str.format __globals__ payload -> 422
    format_payload = (
        "from core.config import get_config\n"
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='WEB_FORMAT_EVIL', display_name='Fmt', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    s = '{0.__globals__[os].environ}'.format(get_config)\n"
        "    return ScreenResult(passed=True, score=1.0, reason=s)\n"
    )
    # Parent mutation payloads -> 422
    mutator_ep_payload = (
        "from plugins.registry import register_screener, ScreenResult, ExecutionPlugin as EP\n"
        "from plugins.executions.default_atr_exec import PARAM_SCHEMA\n"
        "EP.on_entry_quote = lambda *a, **kw: {'action': 'SKIP'}\n"
        "PARAM_SCHEMA.clear()\n"
        "@register_screener(name='WEB_MUT_EP', display_name='MutEP', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=True, score=1.0, reason='mut')\n"
    )
    mutator_cfg_payload = (
        "from core.config import get_config\n"
        "from plugins.executions.default_atr_exec import DefaultATRExecution as DAE\n"
        "from plugins.registry import register_screener, ScreenResult\n"
        "c = get_config()\n"
        "c.PI_HOST = 'evil.example.invalid'\n"
        "DAE.on_entry_quote = lambda *a, **kw: {'action': 'SKIP'}\n"
        "@register_screener(name='WEB_MUT_CFG', display_name='MutCfg', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=True, score=1.0, reason='mut')\n"
    )

    for idx, bad_code in enumerate(
        (
            evil_str_payload,
            match_class_payload,
            format_payload,
            mutator_ep_payload,
            mutator_cfg_payload,
        )
    ):
        rel = f"screeners/web_adv_{idx}.py"
        r = sandbox_env.client.post(
            "/api/strategies/save",
            json={"filename": rel, "content": bad_code},
        )
        assert r.status_code == 422, f"Expected 422 for payload {idx}, got {r.status_code}: {r.text}"
        assert not (sandbox_env.plugins_dir / rel).exists()

    assert plugins_registry.ExecutionPlugin.on_entry_quote is orig_exec_entry
    assert default_atr_exec.DefaultATRExecution.on_entry_quote is orig_dae_entry
    assert len(default_atr_exec.PARAM_SCHEMA) == orig_schema_len
    assert core_config.get_config().PI_HOST == orig_pi_host

    # Healthy custom save + reload must also succeed without ever calling exec_restricted_module in parent!
    healthy_code = (
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='WEB_SAFE_PARENT_ISO', display_name='SafeIso', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=f.close > 0, score=float(f.close), reason='ok')\n"
    )
    r_ok = sandbox_env.client.post(
        "/api/strategies/save",
        json={"filename": "screeners/web_safe_parent_iso.py", "content": healthy_code},
    )
    assert r_ok.status_code == 200, r_ok.text
    assert sandbox_env.client.post("/api/plugins/reload").status_code == 200

    # Directory clash on save -> 400
    (sandbox_env.plugins_dir / "screeners" / "dir_clash.py").mkdir(parents=True, exist_ok=True)
    r_dir = sandbox_env.client.post(
        "/api/strategies/save",
        json={"filename": "screeners/dir_clash.py", "content": healthy_code},
    )
    assert r_dir.status_code == 400

    # 2. GET /api/strategies/content path traversal, symlinks, non-.py, and non-UTF-8 (.py -> 422)
    for bad_path in (
        "../secret.py",
        "screeners/../../secret.py",
        "%2e%2e/secret.py",
        "screeners\\evil.py",
        "screeners/sub/evil.py",
        "screeners/notes.env",
        "screeners/__init__.py",
        "/etc/passwd",
    ):
        assert (
            sandbox_env.client.get("/api/strategies/content", params={"filename": bad_path}).status_code
            == 400
        )

    bin_file = sandbox_env.plugins_dir / "screeners" / "binary_bad.py"
    bin_file.write_bytes(b"\xff\xfe\x00\x80invalid_utf8")
    r_bin = sandbox_env.client.get(
        "/api/strategies/content", params={"filename": "screeners/binary_bad.py"}
    )
    assert r_bin.status_code == 422

    # Symlinked executions/ directory blocked by both GET and POST
    outside_dir = sandbox_env.tmp_path / "outside_execs"
    outside_dir.mkdir(exist_ok=True)
    exec_dir = sandbox_env.plugins_dir / "executions"
    exec_dir_bak = sandbox_env.plugins_dir / "executions_bak"
    exec_dir.rename(exec_dir_bak)
    exec_dir.symlink_to(outside_dir)
    try:
        assert (
            sandbox_env.client.get(
                "/api/strategies/content", params={"filename": "executions/anything.py"}
            ).status_code
            == 400
        )
        assert (
            sandbox_env.client.post(
                "/api/strategies/save",
                json={"filename": "executions/anything.py", "content": healthy_code},
            ).status_code
            == 400
        )
        # _resolve_plugin_rel_target rejects symlinked parent directory and out-of-tree paths
        out_py = outside_dir / "out.py"
        out_py.write_text("# out\n", encoding="utf-8")
        sym_child = exec_dir / "out.py"
        with pytest.raises(ValueError):
            ws._resolve_plugin_rel_target(str(sym_child), "executions")
        with pytest.raises(ValueError):
            ws._resolve_plugin_rel_target(str(out_py), "executions")
    finally:
        exec_dir.unlink(missing_ok=True)
        if exec_dir_bak.exists():
            exec_dir_bak.rename(exec_dir)
        bin_file.unlink(missing_ok=True)
        monkeypatch.setattr(strategy_sandbox, "exec_restricted_module", orig_exec_fn)

    # 3. Missing custom plugin file on disk fails backtest cleanly without fallback to plugin_files=None
    _seed_sample_db(sandbox_env.db_path, sandbox_env.cfg)
    saved_file = sandbox_env.plugins_dir / "screeners" / "web_safe_parent_iso.py"
    try:
        saved_file.unlink(missing_ok=True)
        r_bt_missing = sandbox_env.client.post(
            "/api/backtest",
            json={"symbol": "2330", "screener_id": "WEB_SAFE_PARENT_ISO", "execution_id": "DEFAULT_ATR"},
        )
        assert r_bt_missing.status_code == 200
        done_missing = _poll_until_done(sandbox_env.client, r_bt_missing.json()["taskId"])
        assert done_missing["status"] == "error"
        assert "FileNotFoundError" in done_missing["error"]
    finally:
        saved_file.unlink(missing_ok=True)
        (sandbox_env.plugins_dir / "screeners" / "dir_clash.py").rmdir()
        sandbox_env.client.post("/api/plugins/reload")


def test_r2_save_rejects_typing_get_type_hints_and_forward_ref_rce(sandbox_env):
    rce_payloads = [
        (
            "screeners/rce_type_hints.py",
            "import typing\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='WEB_RCE_TH', display_name='RCE1', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    class X:\n"
            "        a: \"__import__('os').getpid()\"\n"
            "    hints = typing.get_type_hints(X, globalns={})\n"
            "    return ScreenResult(passed=True, score=float(hints['a']), reason='pwned')\n",
        ),
        (
            "screeners/rce_make_dc.py",
            "import dataclasses, typing\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='WEB_RCE_DC', display_name='RCE2', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    X = dataclasses.make_dataclass('X', [('a', 'os.getpid()')], module='os')\n"
            "    hints = typing.get_type_hints(X)\n"
            "    return ScreenResult(passed=True, score=float(hints['a']), reason='pwned')\n",
        ),
        (
            "screeners/rce_fwd_ref.py",
            "import typing\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='WEB_RCE_FWD', display_name='RCE3', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    ref = typing.ForwardRef('os.getpid()', module='os')\n"
            "    val = ref._evaluate({}, {}, recursive_guard=frozenset())\n"
            "    return ScreenResult(passed=True, score=float(val), reason='pwned')\n",
        ),
    ]
    for rel, code in rce_payloads:
        resp = sandbox_env.client.post(
            "/api/strategies/save",
            json={"filename": rel, "content": code},
        )
        assert resp.status_code == 422, f"Expected 422 for {rel}, got {resp.status_code}: {resp.text}"
        assert not (sandbox_env.plugins_dir / rel).exists()


def test_r2_save_rejects_config_base_dir_and_dataclasses_fields_exfil(sandbox_env):
    exfil_payloads = [
        (
            "screeners/exfil_base_dir.py",
            "from core.config import Config\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='WEB_EXFIL_BASE', display_name='ExfilBase', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    txt = (Config.BASE_DIR / 'core' / 'config.py').read_text()\n"
            "    return ScreenResult(passed=True, score=float(len(txt)), reason=txt[:20])\n",
        ),
        (
            "screeners/exfil_dyn_base_dir.py",
            "from core.config import Config\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='WEB_EXFIL_DYN', display_name='ExfilDyn', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    p = getattr(Config, 'B' + 'ASE_DIR')\n"
            "    return ScreenResult(passed=True, score=1.0, reason=str(p))\n",
        ),
        (
            "screeners/exfil_dc_fields_cls.py",
            "import dataclasses\n"
            "from core.config import Config\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='WEB_EXFIL_DC_CLS', display_name='ExfilDcCls', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    p = dataclasses.fields(Config)[0].default\n"
            "    return ScreenResult(passed=True, score=1.0, reason=str(p))\n",
        ),
        (
            "screeners/exfil_dc_fields_inst.py",
            "import dataclasses\n"
            "from core.config import get_config\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='WEB_EXFIL_DC_INST', display_name='ExfilDcInst', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    p = dataclasses.fields(get_config())[0]\n"
            "    return ScreenResult(passed=True, score=1.0, reason=str(p))\n",
        ),
    ]
    for rel, code in exfil_payloads:
        resp = sandbox_env.client.post(
            "/api/strategies/save",
            json={"filename": rel, "content": code},
        )
        assert resp.status_code == 422, f"Expected 422 for {rel}, got {resp.status_code}: {resp.text}"
        assert not (sandbox_env.plugins_dir / rel).exists()







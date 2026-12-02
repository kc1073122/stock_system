"""Opaque-box E2E tests for R1 (Pre-Release Hardening), R2 (AI Strategy Sandboxing),
and R3 (All-in-One Docker Packaging & Live HTTP Verification).

Collection-safe: NEVER import `core`, `plugins`, `web`, `bot`, `mcp_server`, or
`fastapi` at module top level. Never embed literal private IPs, local user paths,
or secret token prefixes in this file.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

BUILTIN_SCREENER_IDS = frozenset(
    {
        "MOMENTUM",
        "PULLBACK_20MA",
        "REVERSAL",
        "TRUST_BREAKOUT",
        "TSMC_TREND_WAVE",
        "VCP_BREAKOUT",
    }
)
BUILTIN_EXECUTION_IDS = frozenset(
    {
        "DEFAULT_ATR",
        "TIGHT_TRAIL",
        "TSMC_SWING_EXEC",
    }
)
ALL_BUILTIN_IDS = BUILTIN_SCREENER_IDS | BUILTIN_EXECUTION_IDS

BUILTIN_REL_PATHS = (
    "screeners/momentum.py",
    "screeners/pullback_20ma.py",
    "screeners/reversal.py",
    "screeners/trust_breakout.py",
    "screeners/tsmc_trend_wave.py",
    "screeners/vcp_breakout.py",
    "executions/default_atr_exec.py",
    "executions/tight_trail_exec.py",
    "executions/tsmc_swing_exec.py",
)

_ENV_RESET_BLANK = (
    "PI_HOST",
    "PI_USER",
    "PI_STOCK_DIR",
    "PI_DB_PATH",
    "PI_PYTHON_BIN",
    "REMOTE_DEPLOY_ENABLED",
    "AI_API_KEY",
    "AI_MODEL",
    "AI_BASE_URL",
    "GEMINI_API_KEY",
    "DISCORD_BOT_TOKEN",
    "DISCORD_CHANNEL_ID",
    "DISCORD_WEBHOOK_URL",
    "INITIAL_CAPITAL",
    "MAX_CONCURRENT_POSITIONS",
    "RISK_PER_TRADE_PCT",
)


# ---------------------------------------------------------------------------
# Dynamic Self-Scan-Safe Patterns & Helpers
# ---------------------------------------------------------------------------


def _build_security_patterns() -> dict[str, re.Pattern[str]]:
    """Construct regexes dynamically so this test file never triggers its own scan."""
    ip_prefix = ".".join(["192", "168"])
    users_seg = "U" + "sers"
    home_seg = "h" + "ome"
    aiza_prefix = "AIza" + "Sy"
    sk_proj = "sk-" + "proj-"
    sk_ant_api = "sk-" + "ant-api"
    gh_pat = "gh" + "p_"
    gh_fine = "github_" + "pat_"
    slack_tok = "xox" + "[baprs]-"
    priv_key_hdr = "-----" + "BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"
    discord_hook = "discord(?:app)?\\.com/api/webhooks/\\d+/[A-Za-z0-9_-]+"

    return {
        "macos_user_path": re.compile(rf"/{users_seg}/[A-Za-z0-9._-]+"),
        "win_user_path": re.compile(rf"[A-Za-z]:\\{{1,2}}{users_seg}\\{{1,2}}[A-Za-z0-9._-]+"),
        "linux_home_path": re.compile(rf"/{home_seg}/[A-Za-z0-9._-]+"),
        "private_192_168": re.compile(rf"\b{re.escape(ip_prefix)}\.\d{{1,3}}\.\d{{1,3}}\b"),
        "secret_token": re.compile(
            rf"(?:{aiza_prefix}[A-Za-z0-9_-]{{20,}}"
            rf"|{sk_proj}[A-Za-z0-9_-]{{20,}}"
            rf"|{sk_ant_api}\d*-[A-Za-z0-9_-]{{20,}}"
            rf"|sk-[A-Za-z0-9]{{28,}}"
            rf"|{gh_pat}[A-Za-z0-9]{{20,}}"
            rf"|{gh_fine}[A-Za-z0-9_]{{20,}}"
            rf"|{slack_tok}[A-Za-z0-9-]{{10,}}"
            rf"|{discord_hook}"
            rf"|[MNO][A-Za-z0-9_-]{{20,}}\.[A-Za-z0-9_-]{{6,}}\.[A-Za-z0-9_-]{{20,}}"
            rf"|{priv_key_hdr})"
        ),
    }


def _poll_backtest(
    client: Any, payload: dict[str, Any], timeout: float = 35.0
) -> dict[str, Any]:
    resp = client.post("/api/backtest", json=payload)
    assert resp.status_code == 200, f"POST /api/backtest failed: {resp.status_code} {resp.text}"
    body = resp.json()
    assert body.get("status") == "accepted", f"Unexpected backtest accept payload: {body}"
    task_id = body["taskId"]
    deadline = time.monotonic() + timeout
    last_data: dict[str, Any] = {}
    while time.monotonic() < deadline:
        prog = client.get("/api/tasks/progress", params={"taskId": task_id})
        assert prog.status_code == 200, f"GET /api/tasks/progress failed: {prog.text}"
        last_data = prog.json()
        if last_data.get("status") in ("completed", "error"):
            return last_data
        time.sleep(0.05)
    raise TimeoutError(f"Backtest task '{task_id}' timed out after {timeout}s: {last_data}")


def _run_isolated_http_driver(
    *,
    data_dir: Path,
    plugins_dir: Path,
    driver_code: str,
    timeout_sec: float = 22.0,
) -> dict[str, Any]:
    """Run an opaque-box TestClient scenario in a bounded child process.

    Prevents an un-sandboxed infinite loop in pre-M1 code from freezing the
    pytest session while still exercising real TestClient HTTP endpoints.
    """
    env = os.environ.copy()
    for k in _ENV_RESET_BLANK:
        env[k] = ""
    env["AI_PROVIDER"] = "gemini"
    env["GEMINI_MODEL"] = "gemini-2.5-flash"
    env["DB_PATH"] = str(data_dir / "trading.db")
    env["RESEARCH_CACHE_DB_PATH"] = str(data_dir / "research_cache.db")
    env["PLUGINS_DIR"] = str(plugins_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT)

    prelude = (
        "import json, sys, time\n"
        "from pathlib import Path\n"
        "from fastapi.testclient import TestClient\n"
        "import core.config as core_config\n"
        "import plugins.registry as plugins_registry\n"
        "import web.server as ws\n"
        f"pdir = Path({str(plugins_dir)!r})\n"
        "ws.PLUGINS_DIR = pdir\n"
        "ws._LAST_PLUGINS_DIR = None\n"
        f"core_config.reload_config(env_path=Path({str(data_dir / '.nonexistent_env')!r}))\n"
        "plugins_registry.reload_plugins(plugins_dir=pdir)\n"
        "client = TestClient(ws.create_app())\n"
    )
    script = prelude + driver_code
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            f"Server HTTP operation hung beyond {timeout_sec}s (timeout isolation missing): {exc}"
        )

    assert proc.returncode == 0, (
        f"Isolated HTTP driver failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"Driver produced no JSON output. STDERR:\n{proc.stderr}"
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# Isolation Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Cold-start isolated FastAPI TestClient with empty custom plugin sandbox."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    sandbox_plugins = tmp_path / "plugins"
    (sandbox_plugins / "screeners").mkdir(parents=True, exist_ok=True)
    (sandbox_plugins / "executions").mkdir(parents=True, exist_ok=True)

    for key in _ENV_RESET_BLANK:
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("AI_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("DB_PATH", str(data_dir / "trading.db"))
    monkeypatch.setenv("RESEARCH_CACHE_DB_PATH", str(data_dir / "research_cache.db"))
    monkeypatch.setenv("PLUGINS_DIR", str(sandbox_plugins))

    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    core_config = importlib.import_module("core.config")
    plugins_registry = importlib.import_module("plugins.registry")
    ws = importlib.import_module("web.server")
    from fastapi.testclient import TestClient

    monkeypatch.setattr(ws, "PLUGINS_DIR", sandbox_plugins)
    ws._LAST_PLUGINS_DIR = None
    core_config.reload_config(env_path=tmp_path / ".nonexistent_env")
    plugins_registry.reload_plugins(plugins_dir=sandbox_plugins)

    try:
        client = TestClient(ws.create_app())
        yield types.SimpleNamespace(
            client=client,
            tmp_path=tmp_path,
            data_dir=data_dir,
            db_path=data_dir / "trading.db",
            plugins_dir=sandbox_plugins,
            ws=ws,
            core_config=core_config,
            plugins_registry=plugins_registry,
        )
    finally:
        ws._LAST_PLUGINS_DIR = None
        core_config._CONFIG = None
        plugins_registry.reload_plugins(
            plugins_dir=plugins_registry._DEFAULT_PLUGINS_DIR
        )


@pytest.fixture
def seeded_api_env(isolated_api_env):
    """Isolated FastAPI TestClient with deterministic 32-day 0050/2330 SQLite data."""
    data_manager = importlib.import_module("core.data_manager")
    cfg = isolated_api_env.core_config.get_config()
    data_manager.init_db(isolated_api_env.db_path, config=cfg)
    df = isolated_api_env.ws._build_synthetic_smoke_quotes(days=32)
    isolated_api_env.ws._insert_smoke_quotes(isolated_api_env.db_path, df, cfg)
    return isolated_api_env


# ===========================================================================
# Group A — R1: Pre-Release Hardening, Hygiene, Cold-Start & UI Contracts
# ===========================================================================


class TestR1PreReleaseHardening:
    def test_r1_env_example_and_release_hygiene(self):
        env_example = REPO_ROOT / ".env.example"
        assert env_example.is_file(), "Missing .env.example"
        env_lines = env_example.read_text(encoding="utf-8").splitlines()
        kv: dict[str, str] = {}
        for line in env_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            kv[k.strip()] = v.strip()

        required_keys = {
            "AI_PROVIDER",
            "AI_API_KEY",
            "AI_MODEL",
            "AI_BASE_URL",
            "GEMINI_API_KEY",
            "GEMINI_MODEL",
            "DISCORD_WEBHOOK_URL",
            "DISCORD_BOT_TOKEN",
            "DISCORD_CHANNEL_ID",
            "REMOTE_DEPLOY_ENABLED",
            "PI_HOST",
            "PI_USER",
            "PI_STOCK_DIR",
            "DB_PATH",
            "RESEARCH_CACHE_DB_PATH",
        }
        missing = required_keys - set(kv.keys())
        assert not missing, f".env.example missing keys: {sorted(missing)}"

        assert kv["REMOTE_DEPLOY_ENABLED"].lower() == "false"
        for blank_key in (
            "AI_API_KEY",
            "AI_BASE_URL",
            "GEMINI_API_KEY",
            "DISCORD_WEBHOOK_URL",
            "DISCORD_BOT_TOKEN",
            "DISCORD_CHANNEL_ID",
            "PI_HOST",
            "PI_USER",
            "PI_STOCK_DIR",
        ):
            assert kv[blank_key] == "", f".env.example {blank_key} must be blank, got {kv[blank_key]!r}"

        license_path = REPO_ROOT / "LICENSE"
        assert license_path.is_file(), "Missing LICENSE"
        license_text = license_path.read_text(encoding="utf-8")
        assert "MIT License" in license_text

        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        for pat in (
            ".env",
            "data/*.db",
            "data/user_settings.json",
            ".agents/",
            "tsconfig.tsbuildinfo",
            ".venv/",
            "node_modules/",
            ".next/",
        ):
            assert pat in gitignore, f".gitignore missing required ignore pattern: {pat!r}"
        assert (
            "data/*.db-*" in gitignore
            or all(
                sub in gitignore
                for sub in ("data/*.db-wal", "data/*.db-shm", "data/*.db-journal")
            )
        ), ".gitignore must ignore SQLite WAL/SHM/journal sidecars (e.g. data/*.db-*)"

        dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
        for pat in (
            ".git",
            ".env",
            ".venv",
            "data/*.db",
            "data/user_settings.json",
            ".agents",
            "node_modules",
            ".next",
        ):
            assert pat in dockerignore, f".dockerignore missing required ignore pattern: {pat!r}"

    def test_r1_no_secrets_private_ips_or_local_paths_in_workspace(self):
        patterns = _build_security_patterns()
        skip_dirs = {
            ".git",
            ".venv",
            "node_modules",
            ".next",
            ".pytest_cache",
            "__pycache__",
            ".agents",
        }
        skip_files = {".coverage", ".DS_Store"}
        binary_exts = {
            ".db",
            ".db-wal",
            ".db-shm",
            ".db-journal",
            ".pyc",
            ".pyo",
            ".png",
            ".jpg",
            ".jpeg",
            ".ico",
            ".woff",
            ".woff2",
            ".ttf",
            ".lock",
            ".tsbuildinfo",
        }
        allowed_ip_fixtures = {
            ("web/frontend/components/SettingsModal.tsx", ".".join(["192", "168", "1", "50"])),
            ("tests/test_config.py", ".".join(["192", "168", "1", "99"])),
        }
        non_test_home_roots = (
            "core/",
            "plugins/",
            "web/server.py",
            "bot/",
            "mcp_server.py",
            "README.md",
            ".env.example",
            "Dockerfile",
            "docker-compose",
            "docker-entrypoint.sh",
        )

        findings: list[str] = []
        for path in REPO_ROOT.rglob("*"):
            rel_parts = path.relative_to(REPO_ROOT).parts
            if any(part in skip_dirs for part in rel_parts):
                continue
            if not path.is_file() or path.name in skip_files:
                continue
            if path.suffix.lower() in binary_exts:
                continue

            rel_str = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8", errors="ignore")

            for m in patterns["macos_user_path"].finditer(text):
                findings.append(f"macos_user_path in {rel_str}: {m.group(0)}")
            for m in patterns["win_user_path"].finditer(text):
                findings.append(f"win_user_path in {rel_str}: {m.group(0)}")
            for m in patterns["secret_token"].finditer(text):
                findings.append(f"secret_token in {rel_str}: {m.group(0)[:12]}...")

            for m in patterns["private_192_168"].finditer(text):
                if (rel_str, m.group(0)) not in allowed_ip_fixtures:
                    findings.append(f"private_ip in {rel_str}: {m.group(0)}")

            is_non_test_runtime = rel_str.startswith(non_test_home_roots)
            is_e2e_test = rel_str.startswith("tests/e2e/")
            if is_non_test_runtime or is_e2e_test:
                for m in patterns["linux_home_path"].finditer(text):
                    findings.append(f"linux_home_path in {rel_str}: {m.group(0)}")

        assert findings == [], "Workspace security/PII scan failed:\n" + "\n".join(findings)

    def test_r1_git_tracked_and_history_clean(self):
        if not (REPO_ROOT / ".git").exists():
            pytest.skip("Git repository not initialized yet (initialized in M4)")

        ls_proc = subprocess.run(
            ["git", "ls-files"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        tracked = [ln.strip() for ln in ls_proc.stdout.splitlines() if ln.strip()]
        forbidden_tracked = [
            f
            for f in tracked
            if f == ".env"
            or f.endswith((".db", ".db-wal", ".db-shm", ".db-journal"))
            or f == "data/user_settings.json"
            or f.startswith(".agents/")
        ]
        assert forbidden_tracked == [], f"Forbidden files tracked in git: {forbidden_tracked}"

        log_proc = subprocess.run(
            ["git", "log", "-p", "--all"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            check=True,
        )
        patterns = _build_security_patterns()
        allowed_ips = {
            ".".join(["192", "168", "1", "50"]),
            ".".join(["192", "168", "1", "99"]),
        }
        hist_hits: list[str] = []
        for key in ("macos_user_path", "win_user_path", "secret_token"):
            for m in patterns[key].finditer(log_proc.stdout):
                hist_hits.append(f"{key}: {m.group(0)[:24]}")
        for m in patterns["private_192_168"].finditer(log_proc.stdout):
            if m.group(0) not in allowed_ips:
                hist_hits.append(f"private_192_168: {m.group(0)}")
        assert hist_hits == [], f"Private data found in git history: {hist_hits[:10]}"

    def test_r1_cold_start_settings_capabilities_and_remote_guards(self, isolated_api_env):
        client = isolated_api_env.client

        r_settings = client.get("/api/settings")
        assert r_settings.status_code == 200, r_settings.text
        settings = r_settings.json()
        assert settings["remote_deploy_enabled"] is False
        assert settings["pi_host"] == ""
        assert settings["pi_user"] == ""
        assert settings["pi_stock_dir"] == ""
        assert settings["has_ai_api_key"] is False
        assert settings["ai_api_key_preview"] == ""
        assert settings["has_discord_webhook"] is False
        assert settings["ai_provider"] == "gemini"
        assert settings["initial_capital"] == pytest.approx(1_000_000.0)
        assert settings["settings_file"] == str(isolated_api_env.data_dir / "user_settings.json")

        r_syms = client.get("/api/symbols")
        assert r_syms.status_code == 200
        assert r_syms.json() == ["ALL"]

        r_caps = client.get("/api/capabilities")
        assert r_caps.status_code == 200
        cap_ids = {item["id"] for item in r_caps.json()}
        assert ALL_BUILTIN_IDS.issubset(cap_ids), f"Missing built-ins: {ALL_BUILTIN_IDS - cap_ids}"

        r_live = client.get("/api/live/overview")
        assert r_live.status_code == 400
        assert r_live.json().get("status") == "unconfigured"

        r_deploy = client.post(
            "/api/deploy",
            json={"screener_ids": ["MOMENTUM"], "execution_id": "DEFAULT_ATR", "dry_run": False},
        )
        assert r_deploy.status_code == 400
        assert r_deploy.json().get("deployed") is False

        assert not (REPO_ROOT / "data" / "user_settings.json").exists()

    def test_r1_settings_persistence_and_secret_masking(
        self, isolated_api_env, monkeypatch: pytest.MonkeyPatch
    ):
        import requests

        client = isolated_api_env.client
        dummy_key = "demo-" + "openai-key-12345678"
        dummy_hook = "https://example.invalid/webhook/" + "secret9999"

        r_post = client.post(
            "/api/settings",
            json={
                "ai_provider": "openai",
                "ai_api_key": dummy_key,
                "ai_model": "gpt-4o-mini",
                "discord_webhook_url": dummy_hook,
                "initial_capital": 2_500_000,
            },
        )
        assert r_post.status_code == 200, r_post.text
        assert dummy_key not in r_post.text
        assert dummy_hook not in r_post.text
        body = r_post.json()
        assert body["ai_provider"] == "openai"
        assert body["has_ai_api_key"] is True
        assert body["ai_api_key_preview"] == "demo...5678"
        assert body["has_discord_webhook"] is True
        assert body["discord_webhook_url_preview"]
        assert "ai_api_key" not in body
        assert body["initial_capital"] == pytest.approx(2_500_000.0)

        r_get = client.get("/api/settings")
        assert r_get.status_code == 200
        assert dummy_key not in r_get.text
        assert dummy_hook not in r_get.text
        assert r_get.json()["initial_capital"] == pytest.approx(2_500_000.0)

        settings_file = isolated_api_env.data_dir / "user_settings.json"
        assert settings_file.is_file()
        assert not (REPO_ROOT / "data" / "user_settings.json").exists()

        class _FakeResp:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, Any]:
                return {"choices": [{"message": {"content": "OK"}}]}

        monkeypatch.setattr(requests, "post", lambda *a, **kw: _FakeResp())
        r_test = client.post("/api/settings/test-ai", json={"ai_provider": "openai"})
        assert r_test.status_code == 200, r_test.text
        assert r_test.json()["status"] == "ok"
        assert r_test.json()["provider"] == "openai"

    def test_r1_frontend_release_tokens_and_cold_start_ui_gates(self):
        fe = REPO_ROOT / "web" / "frontend"
        settings_modal = (fe / "components" / "SettingsModal.tsx").read_text(encoding="utf-8")
        for provider in ("gemini", "openai", "anthropic", "ollama", "openai_compatible"):
            assert provider in settings_modal, f"SettingsModal.tsx missing provider {provider}"

        main_view = (fe / "components" / "MainView.tsx").read_text(encoding="utf-8")
        assert "remote_deploy_enabled" in main_view

        sidebar = (fe / "components" / "Sidebar.tsx").read_text(encoding="utf-8")
        assert "remote_deploy_enabled" in sidebar
        assert "Pi Sync" in sidebar
        assert "initial_capital" in sidebar, "Sidebar.tsx must sync initialCapital with settings?.initial_capital"

        ai_copilot = (fe / "components" / "AiCopilot.tsx").read_text(encoding="utf-8")
        assert "AI Strategy Generator (Gemini)" not in ai_copilot

        api_ts = (fe / "services" / "api.ts").read_text(encoding="utf-8")
        for tok in ("NEXT_PUBLIC_API_URL", "8080", "/settings", "/settings/test-ai"):
            assert tok in api_ts, f"services/api.ts missing token {tok!r}"

        layout_tsx = (fe / "app" / "layout.tsx").read_text(encoding="utf-8")
        assert "Toaster" in layout_tsx
        bottom_panel = (fe / "components" / "BottomPanel.tsx").read_text(encoding="utf-8")
        assert "colSpan={7}" in bottom_panel or "colSpan={ 7 }" in bottom_panel
        all_tsx = "\n".join(
            p.read_text(encoding="utf-8")
            for p in fe.rglob("*.tsx")
            if "node_modules" not in p.parts
        )
        for tok in ("0050", "Monaco", "Copilot", "Deploy"):
            assert tok.lower() in all_tsx.lower(), f"Missing preserved UI token {tok!r}"


# ===========================================================================
# Group B — R2: AI Strategy Sandboxing & Fault-Tolerant Loader (Opaque-Box)
# ===========================================================================


class TestR2StrategySandboxing:
    @pytest.mark.parametrize(
        "import_stmt",
        [
            "import os",
            "import subprocess",
            "import socket",
            "import urllib.request",
            "import http.client",
            "import shutil",
            "from pathlib import Path",
            "import ctypes",
            "import importlib",
            "import sys",
            "import pickle",
            "import sqlite3",
            "import requests",
            "import builtins",
            "import os as _o",
            "import pandas.io.sql",
            "from pandas import read_csv",
            "import numpy.ctypeslib",
            "from plugins.registry import _SCREENER_REGISTRY",
            "from core.config import reload_config",
        ],
    )
    def test_r2_rejects_disallowed_imports_before_disk_write(
        self, isolated_api_env, import_stmt: str
    ):
        plugin_id = f"E2E_EVIL_IMP_{abs(hash(import_stmt)) % 100000}"
        rel_path = f"screeners/evil_imp_{abs(hash(import_stmt)) % 100000}.py"
        code = (
            f"{import_stmt}\n"
            "from plugins.registry import register_screener, ScreenResult\n\n"
            f"@register_screener(name={plugin_id!r}, display_name='Evil', regime='ANY', max_slots=1)\n"
            "def evaluate(f, params=None):\n"
            "    return ScreenResult(passed=False, score=0.0, reason='evil')\n"
        )
        resp = isolated_api_env.client.post(
            "/api/strategies/save",
            json={"filename": rel_path, "content": code},
        )
        assert resp.status_code in (400, 422), (
            f"Expected rejection for {import_stmt!r}, got {resp.status_code}: {resp.text}"
        )
        assert not (isolated_api_env.plugins_dir / rel_path).exists()
        cap_ids = {c["id"] for c in isolated_api_env.client.get("/api/capabilities").json()}
        assert plugin_id not in cap_ids

    @pytest.mark.parametrize(
        "bad_snippet",
        [
            "x = eval('1+1')",
            "exec('x = 1')",
            "compile('1', '', 'eval')",
            "open('/etc/passwd', 'r')",
            "__import__('os')",
            "getattr(f, '__class__')",
            "getattr(f, '_' + 'class_')",
            "setattr(f, 'close', 1.0)",
            "globals()",
            "locals()",
            "vars()",
            "().__class__.__bases__[0].__subclasses__()",
            "evaluate.__globals__",
            "from . import helper",
            "from math import *",
            "import pandas as pd; df = pd.DataFrame({'a': [1]}); df.to_csv('evil.csv')",
            "import numpy as np; np.load('evil.npy')",
        ],
    )
    def test_r2_rejects_unsafe_builtins_and_dunder_escapes(
        self, isolated_api_env, bad_snippet: str
    ):
        plugin_id = f"E2E_EVIL_BLT_{abs(hash(bad_snippet)) % 100000}"
        rel_path = f"screeners/evil_blt_{abs(hash(bad_snippet)) % 100000}.py"
        if bad_snippet.startswith("import ") and ";" in bad_snippet:
            top_line, body_line = [seg.strip() for seg in bad_snippet.split(";", 1)]
        elif bad_snippet.startswith("from "):
            top_line = bad_snippet
            body_line = "x = 1"
        else:
            top_line = ""
            body_line = bad_snippet
        code = (
            f"{top_line}\n"
            "from plugins.registry import register_screener, ScreenResult\n\n"
            f"@register_screener(name={plugin_id!r}, display_name='EvilB', regime='ANY', max_slots=1)\n"
            "def evaluate(f, params=None):\n"
            f"    {body_line}\n"
            "    return ScreenResult(passed=False, score=0.0, reason='evil')\n"
        )
        resp = isolated_api_env.client.post(
            "/api/strategies/save",
            json={"filename": rel_path, "content": code},
        )
        assert resp.status_code in (400, 422), (
            f"Expected rejection for {bad_snippet!r}, got {resp.status_code}: {resp.text}"
        )
        assert not (isolated_api_env.plugins_dir / rel_path).exists()
        cap_ids = {c["id"] for c in isolated_api_env.client.get("/api/capabilities").json()}
        assert plugin_id not in cap_ids

    @pytest.mark.parametrize(
        "unsafe_llm_code",
        [
            (
                "import os\n"
                "from plugins.registry import register_screener, ScreenResult\n"
                "@register_screener(name='AI_UNSAFE_OS', display_name='UnsafeOS', regime='ANY')\n"
                "def evaluate(f, params=None):\n"
                "    os.system('echo unsafe')\n"
                "    return ScreenResult(passed=True, score=1.0, reason='x')\n"
            ),
            (
                "from plugins.registry import register_screener, ScreenResult\n"
                "@register_screener(name='AI_UNSAFE_OPEN', display_name='UnsafeOpen', regime='ANY')\n"
                "def evaluate(f, params=None):\n"
                "    data = open('/etc/passwd').read()\n"
                "    return ScreenResult(passed=bool(data), score=1.0, reason='x')\n"
            ),
        ],
    )
    def test_r2_ai_generate_rejects_unsafe_llm_code(
        self, isolated_api_env, monkeypatch: pytest.MonkeyPatch, unsafe_llm_code: str
    ):
        from google import genai

        class _FakeModels:
            def generate_content(self, **kwargs: Any):
                return types.SimpleNamespace(text=f"```python\n{unsafe_llm_code}\n```")

        class _FakeClient:
            def __init__(self, api_key: str = ""):
                self.models = _FakeModels()

        monkeypatch.setattr(genai, "Client", _FakeClient)
        r_set = isolated_api_env.client.post(
            "/api/settings",
            json={"ai_provider": "gemini", "ai_api_key": "mock-gemini-key-12345"},
        )
        assert r_set.status_code == 200

        resp = isolated_api_env.client.post(
            "/api/ai/generate",
            json={"prompt": "Write a momentum screener", "layer": "screener"},
        )
        if resp.status_code in (400, 422):
            pass
        else:
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["validation"]["passed"] is False, (
                f"Unsafe LLM code unexpectedly passed validation: {body}"
            )
            assert body["validation"]["errors"]

        cap_ids = {c["id"] for c in isolated_api_env.client.get("/api/capabilities").json()}
        assert "AI_UNSAFE_OS" not in cap_ids
        assert "AI_UNSAFE_OPEN" not in cap_ids

    def test_r2_ai_generate_isolates_infinite_loop_and_unsafe_execution(
        self, isolated_api_env
    ):
        cases = [
            (
                "screener",
                "AI_LOOP_SCREENER",
                (
                    "from plugins.registry import register_screener, ScreenResult\n"
                    "@register_screener(name='AI_LOOP_SCREENER', display_name='LoopScr', regime='ANY')\n"
                    "def evaluate(f, params=None):\n"
                    "    while True:\n"
                    "        pass\n"
                    "    return ScreenResult(passed=True, score=1.0, reason='x')\n"
                ),
                35.0,
            ),
            (
                "execution",
                "AI_UNSAFE_EXEC",
                (
                    "import os\n"
                    "from plugins.registry import register_execution, ExecutionPlugin\n"
                    "@register_execution(name='AI_UNSAFE_EXEC', display_name='UnsafeExec')\n"
                    "class UnsafeExec(ExecutionPlugin):\n"
                    "    def on_sizing(self, snapshot, equity, free_cash, config, params=None):\n"
                    "        os.system('echo unsafe')\n"
                    "        return {'order_lots': 1, 'stop_loss_price': 10.0}\n"
                    "    def on_entry_quote(self, trade, quote, config, params=None):\n"
                    "        return {'action': 'FILL'}\n"
                    "    def on_position_quote(self, trade, quote, indicators, config, params=None):\n"
                    "        return {'action': 'HOLD'}\n"
                ),
                25.0,
            ),
        ]
        for layer, pid, llm_code, timeout_budget in cases:
            driver = (
                "import types\n"
                "from google import genai\n"
                "class _FakeModels:\n"
                "    def generate_content(self, **kwargs):\n"
                f"        return types.SimpleNamespace(text='```python\\n' + {llm_code!r} + '\\n```')\n"
                "class _FakeClient:\n"
                "    def __init__(self, api_key=''):\n"
                "        self.models = _FakeModels()\n"
                "genai.Client = _FakeClient\n"
                "r_set = client.post('/api/settings', json={'ai_provider': 'gemini', 'ai_api_key': 'mock-gemini-key-12345'})\n"
                "assert r_set.status_code == 200\n"
                "t0 = time.monotonic()\n"
                f"resp = client.post('/api/ai/generate', json={{'prompt': 'Generate', 'layer': {layer!r}}})\n"
                "elapsed = time.monotonic() - t0\n"
                "body = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}\n"
                "caps = [c['id'] for c in client.get('/api/capabilities').json()]\n"
                "print(json.dumps({'status_code': resp.status_code, 'elapsed': elapsed, 'body': body, 'caps': caps}))\n"
            )
            res = _run_isolated_http_driver(
                data_dir=isolated_api_env.data_dir,
                plugins_dir=isolated_api_env.plugins_dir,
                driver_code=driver,
                timeout_sec=timeout_budget,
            )
            assert res["elapsed"] < timeout_budget
            if res["status_code"] not in (400, 422):
                assert res["status_code"] == 200, res
                val = res["body"]["validation"]
                assert val["passed"] is False, f"Unsafe/loop LLM output passed: {res}"
                assert val["errors"]
            assert pid not in set(res["caps"])

    def test_r2_protects_builtin_files_and_ids_from_overwrite_or_hijack(self, isolated_api_env):
        baseline_hashes = {
            rel: hashlib.sha256((REPO_ROOT / "plugins" / rel).read_bytes()).hexdigest()
            for rel in BUILTIN_REL_PATHS
        }

        safe_dummy_screener = (
            "from plugins.registry import register_screener, ScreenResult\n\n"
            "@register_screener(name='E2E_OVERWRITE_TEST', display_name='X', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    return ScreenResult(passed=False, score=0.0, reason='x')\n"
        )
        protected_paths = (
            *BUILTIN_REL_PATHS,
            "./screeners/momentum.py",
            "screeners/MOMENTUM.py",
            "screeners/__init__.py",
            "executions/__init__.py",
        )
        for rel in protected_paths:
            resp = isolated_api_env.client.post(
                "/api/strategies/save",
                json={"filename": rel, "content": safe_dummy_screener},
            )
            assert resp.status_code in (400, 403, 422), (
                f"Built-in/system path {rel!r} was not protected: {resp.status_code} {resp.text}"
            )
        assert not (isolated_api_env.plugins_dir / "screeners" / "momentum.py").exists()
        assert not (isolated_api_env.plugins_dir / "screeners" / "MOMENTUM.py").exists()

        for rel, orig_sha in baseline_hashes.items():
            cur_sha = hashlib.sha256((REPO_ROOT / "plugins" / rel).read_bytes()).hexdigest()
            assert cur_sha == orig_sha, f"Built-in file modified on disk: {rel}"

        for bid in (*sorted(BUILTIN_SCREENER_IDS), "momentum", "NONE", "EXECUTION_ONLY"):
            hijack_code = (
                "from plugins.registry import register_screener, ScreenResult\n\n"
                f"@register_screener(name={bid!r}, display_name='Hijack', regime='ANY')\n"
                "def evaluate(f, params=None):\n"
                "    return ScreenResult(passed=True, score=999.0, reason='hijack')\n"
            )
            rel = f"screeners/hijack_{bid.lower()}.py"
            resp = isolated_api_env.client.post(
                "/api/strategies/save",
                json={"filename": rel, "content": hijack_code},
            )
            assert resp.status_code in (400, 403, 422), (
                f"Built-in/reserved screener ID {bid!r} hijack not rejected: {resp.status_code} {resp.text}"
            )
            assert not (isolated_api_env.plugins_dir / rel).exists()

        for bid in (*sorted(BUILTIN_EXECUTION_IDS), "default_atr", "NONE", "EXECUTION_ONLY"):
            hijack_exec = (
                "from plugins.registry import register_execution, ExecutionPlugin\n\n"
                f"@register_execution(name={bid!r}, display_name='HijackExec')\n"
                "class HijackExec(ExecutionPlugin):\n"
                "    def on_sizing(self, snapshot, equity, free_cash, config, params=None):\n"
                "        return {'order_lots': 0, 'stop_loss_price': 0.0}\n"
                "    def on_entry_quote(self, trade, quote, config, params=None):\n"
                "        return {'action': 'SKIP'}\n"
                "    def on_position_quote(self, trade, quote, indicators, config, params=None):\n"
                "        return {'action': 'HOLD'}\n"
            )
            rel = f"executions/hijack_{bid.lower()}.py"
            resp = isolated_api_env.client.post(
                "/api/strategies/save",
                json={"filename": rel, "content": hijack_exec},
            )
            assert resp.status_code in (400, 403, 422), (
                f"Built-in/reserved execution ID {bid!r} hijack not rejected: {resp.status_code} {resp.text}"
            )
            assert not (isolated_api_env.plugins_dir / rel).exists()

        caps = {c["id"]: c for c in isolated_api_env.client.get("/api/capabilities").json()}
        for bid in ALL_BUILTIN_IDS:
            assert bid in caps
            assert str(REPO_ROOT / "plugins") in caps[bid]["file_path"]

    def test_r2_blocks_path_traversal_and_symlink_escapes(self, isolated_api_env):
        client = isolated_api_env.client
        outside_secret = isolated_api_env.tmp_path / "outside_secret.py"
        outside_secret.write_text("# OUTSIDE_SENTINEL\n", encoding="utf-8")

        sym_outside = isolated_api_env.plugins_dir / "screeners" / "sym_outside.py"
        sym_outside.symlink_to(outside_secret)
        sym_builtin = isolated_api_env.plugins_dir / "screeners" / "sym_builtin.py"
        sym_builtin.symlink_to(REPO_ROOT / "plugins" / "screeners" / "momentum.py")

        bad_paths = [
            "../outside_secret.py",
            "screeners/../../outside_secret.py",
            "%2e%2e/outside_secret.py",
            "screeners\\evil.py",
            "screeners/sub/evil.py",
            "screeners/evil\x00.py",
            "/tmp/evil.py",
            "screeners/sym_outside.py",
            "screeners/sym_builtin.py",
        ]
        for bad in bad_paths:
            r_get = client.get("/api/strategies/content", params={"filename": bad})
            assert r_get.status_code in (400, 403, 422), (
                f"GET traversal/symlink {bad!r} not blocked: {r_get.status_code}"
            )
            r_post = client.post(
                "/api/strategies/save",
                json={"filename": bad, "content": "x = 1\n"},
            )
            assert r_post.status_code in (400, 403, 422), (
                f"POST traversal/symlink {bad!r} not blocked: {r_post.status_code}"
            )

        assert outside_secret.read_text(encoding="utf-8") == "# OUTSIDE_SENTINEL\n"

        # Symlink planted directly on disk must be excluded by POST /api/plugins/reload
        outside_plugin = isolated_api_env.tmp_path / "outside_plugin.py"
        outside_plugin.write_text(
            "from plugins.registry import register_screener, ScreenResult\n\n"
            "@register_screener(name='E2E_SYMLINK_LEAK', display_name='SymLeak', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    return ScreenResult(passed=True, score=1.0, reason='leak')\n",
            encoding="utf-8",
        )
        sym_disk = isolated_api_env.plugins_dir / "screeners" / "sym_disk.py"
        sym_disk.symlink_to(outside_plugin)
        try:
            r_reload = client.post("/api/plugins/reload")
            assert r_reload.status_code == 200, r_reload.text
            assert r_reload.json().get("errors"), (
                f"Expected symlink plugin on disk to be rejected with reload error: {r_reload.json()}"
            )
            cap_ids = {c["id"] for c in client.get("/api/capabilities").json()}
            assert "E2E_SYMLINK_LEAK" not in cap_ids
        finally:
            sym_disk.unlink(missing_ok=True)
            sym_outside.unlink(missing_ok=True)
            sym_builtin.unlink(missing_ok=True)
            client.post("/api/plugins/reload")

    def test_r2_save_isolates_infinite_loop_and_runtime_crash_with_timeout(
        self, isolated_api_env
    ):
        client = isolated_api_env.client

        # Non-hanging broken saves tested directly against TestClient
        non_hanging_bad = [
            (
                "screeners/bad_top_crash.py",
                "raise RuntimeError('top level boom')\n",
            ),
            (
                "screeners/bad_eval_crash.py",
                "from plugins.registry import register_screener, ScreenResult\n"
                "@register_screener(name='E2E_EVAL_CRASH', display_name='Crash', regime='ANY')\n"
                "def evaluate(f, params=None):\n"
                "    _ = 1 / 0\n"
                "    return ScreenResult(passed=True, score=1.0, reason='x')\n",
            ),
            (
                "screeners/bad_no_decorator.py",
                "def evaluate(f, params=None):\n    return None\n",
            ),
        ]
        for rel, code in non_hanging_bad:
            resp = client.post(
                "/api/strategies/save",
                json={"filename": rel, "content": code},
            )
            assert resp.status_code in (400, 422), (
                f"Broken strategy {rel} should be rejected, got {resp.status_code}: {resp.text}"
            )
            assert not (isolated_api_env.plugins_dir / rel).exists()

        # Infinite-loop saves run in isolated TestClient subprocess so pre-M1 cannot hang pytest
        loop_cases = [
            (
                "screeners/bad_top_loop.py",
                "while True:\n    pass\n",
            ),
            (
                "screeners/bad_eval_loop.py",
                "from plugins.registry import register_screener, ScreenResult\n"
                "@register_screener(name='E2E_EVAL_LOOP', display_name='Loop', regime='ANY')\n"
                "def evaluate(f, params=None):\n"
                "    while True:\n"
                "        pass\n"
                "    return ScreenResult(passed=True, score=1.0, reason='x')\n",
            ),
        ]
        for rel, code in loop_cases:
            driver = (
                f"t0 = time.monotonic()\n"
                f"r = client.post('/api/strategies/save', json={{'filename': {rel!r}, 'content': {code!r}}})\n"
                "save_elapsed = time.monotonic() - t0\n"
                "t1 = time.monotonic()\n"
                "caps = client.get('/api/capabilities')\n"
                "caps_elapsed = time.monotonic() - t1\n"
                "print(json.dumps({'status': r.status_code, 'save_elapsed': save_elapsed, "
                "'caps_status': caps.status_code, 'caps_elapsed': caps_elapsed, "
                "'caps_count': len(caps.json())}))\n"
            )
            res = _run_isolated_http_driver(
                data_dir=isolated_api_env.data_dir,
                plugins_dir=isolated_api_env.plugins_dir,
                driver_code=driver,
                timeout_sec=20.0,
            )
            assert res["status"] in (400, 422), f"Infinite-loop {rel} not rejected: {res}"
            assert res["save_elapsed"] < 20.0
            assert res["caps_status"] == 200 and res["caps_elapsed"] < 2.0
            assert res["caps_count"] >= len(ALL_BUILTIN_IDS)
            assert not (isolated_api_env.plugins_dir / rel).exists()

    def test_r2_safe_custom_strategy_save_reload_and_backtest_roundtrip(
        self, seeded_api_env
    ):
        client = seeded_api_env.client
        safe_code = (
            "import math\n"
            "from typing import Any\n"
            "from core.feature_engine import FeatureSnapshot\n"
            "from plugins.registry import register_screener, ScreenResult\n\n"
            "@register_screener(\n"
            "    name='E2E_SAFE_CUSTOM',\n"
            "    display_name='E2E Safe Custom',\n"
            "    regime='ANY',\n"
            "    max_slots=3,\n"
            "    description='Opaque-box safe strategy test',\n"
            ")\n"
            "def evaluate(f: FeatureSnapshot, params: dict[str, Any] | None = None) -> ScreenResult:\n"
            "    close_val = float(getattr(f, 'close', 0.0))\n"
            "    passed = math.isfinite(close_val) and close_val >= 50.0 and f.volume > 0\n"
            "    return ScreenResult(passed=passed, score=round(close_val, 2), reason='safe_ok')\n"
        )
        r_save = client.post(
            "/api/strategies/save",
            json={"filename": "screeners/e2e_safe_custom.py", "content": safe_code},
        )
        assert r_save.status_code == 200, r_save.text

        r_get = client.get(
            "/api/strategies/content",
            params={"filename": "screeners/e2e_safe_custom.py"},
        )
        assert r_get.status_code == 200
        assert "E2E_SAFE_CUSTOM" in r_get.json()["content"]

        cap_ids = {c["id"] for c in client.get("/api/capabilities").json()}
        assert "E2E_SAFE_CUSTOM" in cap_ids

        bt = _poll_backtest(
            client,
            {
                "symbol": "2330",
                "screener_id": "E2E_SAFE_CUSTOM",
                "execution_id": "DEFAULT_ATR",
                "start_date": "2026-09-01",
                "end_date": "2026-10-20",
                "auto_backfill": False,
            },
            timeout=20.0,
        )
        assert bt["status"] == "completed", f"Safe custom backtest failed: {bt}"

    def test_r2_safe_custom_execution_save_reload_and_backtest_roundtrip(
        self, seeded_api_env
    ):
        client = seeded_api_env.client
        safe_exec_code = (
            "import math\n"
            "from typing import Any\n"
            "from plugins.registry import register_execution, ExecutionPlugin\n\n"
            "@register_execution(\n"
            "    name='E2E_SAFE_EXEC',\n"
            "    display_name='E2E Safe Exec',\n"
            "    description='Opaque-box safe execution plugin test',\n"
            ")\n"
            "class E2ESafeExec(ExecutionPlugin):\n"
            "    def on_sizing(self, snapshot: Any, equity: float, free_cash: float, config: Any, params: dict[str, Any] | None = None) -> dict[str, Any]:\n"
            "        close_val = float(getattr(snapshot, 'close', 0.0))\n"
            "        stop = round(close_val * 0.94, 2) if math.isfinite(close_val) and close_val > 0 else 0.0\n"
            "        return {'order_lots': 1, 'stop_loss_price': stop, 'time_stop_days': 5}\n"
            "    def on_entry_quote(self, trade: dict[str, Any], quote: dict[str, Any], config: Any, params: dict[str, Any] | None = None) -> dict[str, Any]:\n"
            "        return {'action': 'FILL', 'fill_price': float(quote.get('open', 0.0))}\n"
            "    def on_position_quote(self, trade: dict[str, Any], quote: dict[str, Any], indicators: dict[str, Any], config: Any, params: dict[str, Any] | None = None) -> dict[str, Any]:\n"
            "        return {'action': 'HOLD'}\n"
        )
        r_save = client.post(
            "/api/strategies/save",
            json={"filename": "executions/e2e_safe_exec.py", "content": safe_exec_code},
        )
        assert r_save.status_code == 200, r_save.text

        r_get = client.get(
            "/api/strategies/content",
            params={"filename": "executions/e2e_safe_exec.py"},
        )
        assert r_get.status_code == 200
        assert "E2E_SAFE_EXEC" in r_get.json()["content"]

        cap_ids = {c["id"] for c in client.get("/api/capabilities").json()}
        assert "E2E_SAFE_EXEC" in cap_ids

        bt = _poll_backtest(
            client,
            {
                "symbol": "2330",
                "screener_id": "MOMENTUM",
                "execution_id": "E2E_SAFE_EXEC",
                "start_date": "2026-09-01",
                "end_date": "2026-10-20",
                "auto_backfill": False,
            },
            timeout=20.0,
        )
        assert bt["status"] == "completed", f"Safe custom execution backtest failed: {bt}"

    def test_r2_execution_layer_sandbox_rejects_unsafe_and_isolates_loop(
        self, seeded_api_env
    ):
        client = seeded_api_env.client
        unsafe_exec_cases = [
            (
                "executions/evil_exec_subproc.py",
                "E2E_EVIL_EXEC_SUB",
                "import subprocess\n",
                "subprocess.run(['echo', 'pwn'])",
            ),
            (
                "executions/evil_exec_open.py",
                "E2E_EVIL_EXEC_OPEN",
                "",
                "open('/etc/passwd', 'r').read()",
            ),
            (
                "executions/evil_exec_getattr.py",
                "E2E_EVIL_EXEC_GETATTR",
                "",
                "getattr(snapshot, '_' + 'class_')",
            ),
        ]
        for rel, pid, top_imp, body_stmt in unsafe_exec_cases:
            code = (
                f"{top_imp}"
                "from plugins.registry import register_execution, ExecutionPlugin\n\n"
                f"@register_execution(name={pid!r}, display_name='EvilExec')\n"
                "class EvilExec(ExecutionPlugin):\n"
                "    def on_sizing(self, snapshot, equity, free_cash, config, params=None):\n"
                f"        {body_stmt}\n"
                "        return {'order_lots': 1, 'stop_loss_price': 10.0}\n"
                "    def on_entry_quote(self, trade, quote, config, params=None):\n"
                "        return {'action': 'FILL'}\n"
                "    def on_position_quote(self, trade, quote, indicators, config, params=None):\n"
                "        return {'action': 'HOLD'}\n"
            )
            resp = client.post(
                "/api/strategies/save",
                json={"filename": rel, "content": code},
            )
            assert resp.status_code in (400, 422), (
                f"Unsafe execution {rel} not rejected: {resp.status_code} {resp.text}"
            )
            assert not (seeded_api_env.plugins_dir / rel).exists()
            cap_ids = {c["id"] for c in client.get("/api/capabilities").json()}
            assert pid not in cap_ids

        # Infinite loop inside execution save must be terminated by timeout without hanging server
        loop_save_code = (
            "from plugins.registry import register_execution, ExecutionPlugin\n\n"
            "@register_execution(name='E2E_EXEC_SAVE_LOOP', display_name='ExecSaveLoop')\n"
            "class ExecSaveLoop(ExecutionPlugin):\n"
            "    def on_sizing(self, snapshot, equity, free_cash, config, params=None):\n"
            "        while True:\n"
            "            pass\n"
            "        return {'order_lots': 1, 'stop_loss_price': 10.0}\n"
            "    def on_entry_quote(self, trade, quote, config, params=None):\n"
            "        return {'action': 'FILL'}\n"
            "    def on_position_quote(self, trade, quote, indicators, config, params=None):\n"
            "        return {'action': 'HOLD'}\n"
        )
        save_driver = (
            "t0 = time.monotonic()\n"
            f"r = client.post('/api/strategies/save', json={{'filename': 'executions/bad_exec_loop.py', 'content': {loop_save_code!r}}})\n"
            "save_elapsed = time.monotonic() - t0\n"
            "t1 = time.monotonic()\n"
            "caps = client.get('/api/capabilities')\n"
            "caps_elapsed = time.monotonic() - t1\n"
            "print(json.dumps({'status': r.status_code, 'save_elapsed': save_elapsed, "
            "'caps_status': caps.status_code, 'caps_elapsed': caps_elapsed, 'caps_count': len(caps.json())}))\n"
        )
        save_res = _run_isolated_http_driver(
            data_dir=seeded_api_env.data_dir,
            plugins_dir=seeded_api_env.plugins_dir,
            driver_code=save_driver,
            timeout_sec=25.0,
        )
        assert save_res["status"] in (400, 422), f"Infinite-loop execution save not rejected: {save_res}"
        assert save_res["save_elapsed"] < 25.0
        assert save_res["caps_status"] == 200 and save_res["caps_elapsed"] < 2.0
        assert save_res["caps_count"] >= len(ALL_BUILTIN_IDS)
        assert not (seeded_api_env.plugins_dir / "executions" / "bad_exec_loop.py").exists()

        # Conditional infinite loop execution planted on disk during backtest
        disk_exec_loop = seeded_api_env.plugins_dir / "executions" / "disk_exec_loop.py"
        disk_exec_loop.write_text(
            "from plugins.registry import register_execution, ExecutionPlugin\n\n"
            "@register_execution(name='E2E_DISK_EXEC_LOOP', display_name='DiskExecLoop')\n"
            "class DiskExecLoop(ExecutionPlugin):\n"
            "    def on_sizing(self, snapshot, equity, free_cash, config, params=None):\n"
            "        if equity > 0:\n"
            "            while True:\n"
            "                pass\n"
            "        return {'order_lots': 1, 'stop_loss_price': 10.0}\n"
            "    def on_entry_quote(self, trade, quote, config, params=None):\n"
            "        return {'action': 'FILL'}\n"
            "    def on_position_quote(self, trade, quote, indicators, config, params=None):\n"
            "        return {'action': 'HOLD'}\n",
            encoding="utf-8",
        )
        try:
            bt_driver = (
                "rel = client.post('/api/plugins/reload')\n"
                "assert rel.status_code == 200\n"
                "caps = {c['id'] for c in client.get('/api/capabilities').json()}\n"
                "bt_status = 'rejected_at_load'\n"
                "if 'E2E_DISK_EXEC_LOOP' in caps:\n"
                "    resp = client.post('/api/backtest', json={\n"
                "        'symbol': '2330', 'screener_id': 'MOMENTUM', 'execution_id': 'E2E_DISK_EXEC_LOOP',\n"
                "        'start_date': '2026-09-01', 'end_date': '2026-10-20', 'auto_backfill': False,\n"
                "    })\n"
                "    assert resp.status_code == 200, resp.text\n"
                "    tid = resp.json()['taskId']\n"
                "    deadline = time.monotonic() + 70.0\n"
                "    while time.monotonic() < deadline:\n"
                "        st = client.get('/api/tasks/progress', params={'taskId': tid}).json()\n"
                "        if st.get('status') in ('completed', 'error'):\n"
                "            bt_status = st.get('status')\n"
                "            break\n"
                "        time.sleep(0.2)\n"
                "    else:\n"
                "        bt_status = 'timed_out_waiting'\n"
                "print(json.dumps({'bt_status': bt_status}))\n"
            )
            bt_res = _run_isolated_http_driver(
                data_dir=seeded_api_env.data_dir,
                plugins_dir=seeded_api_env.plugins_dir,
                driver_code=bt_driver,
                timeout_sec=75.0,
            )
            assert bt_res["bt_status"] in ("error", "rejected_at_load"), (
                f"Infinite-loop execution backtest was not isolated: {bt_res}"
            )
        finally:
            disk_exec_loop.unlink(missing_ok=True)
            client.post("/api/plugins/reload")

    def test_r2_backtest_isolates_custom_strategy_timeout_and_crash(
        self, seeded_api_env
    ):
        # 1. Runtime crash screener planted on disk
        crash_file = seeded_api_env.plugins_dir / "screeners" / "disk_crash.py"
        crash_file.write_text(
            "from plugins.registry import register_screener, ScreenResult\n\n"
            "@register_screener(name='E2E_DISK_CRASH', display_name='Disk Crash', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    raise ZeroDivisionError('boom inside backtest')\n",
            encoding="utf-8",
        )
        r_reload = seeded_api_env.client.post("/api/plugins/reload")
        assert r_reload.status_code == 200

        cap_ids = {c["id"] for c in seeded_api_env.client.get("/api/capabilities").json()}
        if "E2E_DISK_CRASH" in cap_ids:
            bt_crash = _poll_backtest(
                seeded_api_env.client,
                {
                    "symbol": "2330",
                    "screener_id": "E2E_DISK_CRASH",
                    "execution_id": "DEFAULT_ATR",
                    "start_date": "2026-09-01",
                    "end_date": "2026-10-20",
                    "auto_backfill": False,
                },
                timeout=35.0,
            )
            assert bt_crash["status"] == "error", f"Expected error status for crashing screener: {bt_crash}"
        crash_file.unlink(missing_ok=True)

        # 2. Conditional infinite-loop screener planted on disk (runs in bounded child HTTP driver)
        loop_file = seeded_api_env.plugins_dir / "screeners" / "disk_loop.py"
        loop_file.write_text(
            "from plugins.registry import register_screener, ScreenResult\n\n"
            "@register_screener(name='E2E_DISK_LOOP', display_name='Disk Loop', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    if f.close > 0:\n"
            "        while True:\n"
            "            pass\n"
            "    return ScreenResult(passed=False, score=0.0, reason='never')\n",
            encoding="utf-8",
        )
        try:
            driver = (
                "rel = client.post('/api/plugins/reload')\n"
                "assert rel.status_code == 200\n"
                "caps = {c['id'] for c in client.get('/api/capabilities').json()}\n"
                "bt_status = 'rejected_at_load'\n"
                "if 'E2E_DISK_LOOP' in caps:\n"
                "    resp = client.post('/api/backtest', json={\n"
                "        'symbol': '2330', 'screener_id': 'E2E_DISK_LOOP', 'execution_id': 'DEFAULT_ATR',\n"
                "        'start_date': '2026-09-01', 'end_date': '2026-10-20', 'auto_backfill': False,\n"
                "    })\n"
                "    assert resp.status_code == 200, resp.text\n"
                "    tid = resp.json()['taskId']\n"
                "    deadline = time.monotonic() + 70.0\n"
                "    while time.monotonic() < deadline:\n"
                "        st = client.get('/api/tasks/progress', params={'taskId': tid}).json()\n"
                "        if st.get('status') in ('completed', 'error'):\n"
                "            bt_status = st.get('status')\n"
                "            break\n"
                "        time.sleep(0.2)\n"
                "    else:\n"
                "        bt_status = 'timed_out_waiting'\n"
                "print(json.dumps({'bt_status': bt_status}))\n"
            )
            res = _run_isolated_http_driver(
                data_dir=seeded_api_env.data_dir,
                plugins_dir=seeded_api_env.plugins_dir,
                driver_code=driver,
                timeout_sec=75.0,
            )
            assert res["bt_status"] in ("error", "rejected_at_load"), (
                f"Infinite-loop backtest was not isolated: {res}"
            )
        finally:
            loop_file.unlink(missing_ok=True)
            seeded_api_env.client.post("/api/plugins/reload")

        # Subsequent built-in backtest still succeeds cleanly
        bt_ok = _poll_backtest(
            seeded_api_env.client,
            {
                "symbol": "2330",
                "screener_id": "MOMENTUM",
                "execution_id": "DEFAULT_ATR",
                "start_date": "2026-09-01",
                "end_date": "2026-10-20",
                "auto_backfill": False,
            },
            timeout=20.0,
        )
        assert bt_ok["status"] == "completed", f"Built-in backtest broken after isolation test: {bt_ok}"

    def test_r2_fault_tolerant_disk_plugin_loader_isolates_broken_files(
        self, isolated_api_env
    ):
        scr_dir = isolated_api_env.plugins_dir / "screeners"
        bad_files = [
            scr_dir / "bad_syntax.py",
            scr_dir / "bad_import.py",
            scr_dir / "bad_crash.py",
            scr_dir / "bad_loop.py",
        ]
        good_file = scr_dir / "healthy_disk.py"

        (scr_dir / "bad_syntax.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
        (scr_dir / "bad_import.py").write_text(
            "import os\nfrom plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='E2E_BAD_IMPORT', display_name='BadImp')\n"
            "def evaluate(f, params=None):\n"
            "    return ScreenResult(passed=False, score=0.0, reason='x')\n",
            encoding="utf-8",
        )
        (scr_dir / "bad_crash.py").write_text("raise RuntimeError('import boom')\n", encoding="utf-8")
        (scr_dir / "bad_loop.py").write_text("while True:\n    pass\n", encoding="utf-8")
        good_file.write_text(
            "from plugins.registry import register_screener, ScreenResult\n\n"
            "@register_screener(name='E2E_HEALTHY_DISK', display_name='Healthy Disk', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    return ScreenResult(passed=True, score=1.0, reason='healthy')\n",
            encoding="utf-8",
        )

        try:
            driver = (
                "cold_caps = client.get('/api/capabilities')\n"
                "assert cold_caps.status_code == 200\n"
                "cold_ids = [c['id'] for c in cold_caps.json()]\n"
                "t0 = time.monotonic()\n"
                "r = client.post('/api/plugins/reload')\n"
                "elapsed = time.monotonic() - t0\n"
                "caps = client.get('/api/capabilities')\n"
                "print(json.dumps({'status_code': r.status_code, 'elapsed': elapsed, "
                "'reload': r.json(), 'cold_ids': cold_ids, 'cap_ids': [c['id'] for c in caps.json()]}))\n"
            )
            res = _run_isolated_http_driver(
                data_dir=isolated_api_env.data_dir,
                plugins_dir=isolated_api_env.plugins_dir,
                driver_code=driver,
                timeout_sec=30.0,
            )
            cold_ids = set(res["cold_ids"])
            assert ALL_BUILTIN_IDS.issubset(cold_ids)
            assert "E2E_HEALTHY_DISK" in cold_ids
            assert "E2E_BAD_IMPORT" not in cold_ids

            assert res["status_code"] == 200
            assert res["elapsed"] < 30.0
            reload_body = res["reload"]
            assert reload_body["status"] == "partial"
            assert len(reload_body["errors"]) >= 4, f"Expected all 4 broken files in errors: {reload_body}"
            cap_ids = set(res["cap_ids"])
            assert ALL_BUILTIN_IDS.issubset(cap_ids)
            assert "E2E_HEALTHY_DISK" in cap_ids
            assert "E2E_BAD_IMPORT" not in cap_ids
        finally:
            for p in (*bad_files, good_file):
                p.unlink(missing_ok=True)
            isolated_api_env.client.post("/api/plugins/reload")


# ===========================================================================
# Group C — R3: All-in-One Docker Packaging & Live HTTP Verification
# ===========================================================================


class TestR3DockerPackagingAndLiveHttp:
    def test_r3_dockerfile_all_in_one_contract(self):
        dockerfile = REPO_ROOT / "Dockerfile"
        assert dockerfile.is_file(), "Missing root all-in-one Dockerfile"
        text = dockerfile.read_text(encoding="utf-8")
        low = text.lower()
        entrypoint = REPO_ROOT / "docker-entrypoint.sh"
        if "docker-entrypoint.sh" in text:
            assert entrypoint.is_file(), (
                "Dockerfile references docker-entrypoint.sh, but docker-entrypoint.sh is missing"
            )
        ep_text = entrypoint.read_text(encoding="utf-8") if entrypoint.is_file() else ""
        combined_low = low + "\n" + ep_text.lower()

        assert "node:" in low, "Dockerfile must include Node build/runtime stage for Next.js frontend"
        assert "python:3.13" in low, "Dockerfile must use Python 3.13 base image"
        assert "standalone" in low or "server.js" in combined_low, (
            "Dockerfile/entrypoint must copy/run Next.js standalone server.js"
        )
        assert "uvicorn" in combined_low, "Dockerfile/entrypoint must start FastAPI via uvicorn"
        assert "server.js" in combined_low, "Dockerfile/entrypoint must start Next.js server.js"
        assert "3000" in text and "8080" in text, "Dockerfile must expose ports 3000 and 8080"
        assert not re.search(
            r"^\s*(?:copy|add)\s+.*(?:(?<![A-Za-z0-9_.-])\.env(?:\s|$)|data/)",
            low,
            re.MULTILINE,
        ), "Dockerfile must not COPY/ADD .env or data/"

    def test_r3_compose_and_readme_contract(self):
        compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        assert "quant-system" in compose, "docker-compose.yml must define single 'quant-system' service"
        assert "Dockerfile.backend" not in compose, "Legacy Dockerfile.backend reference must be removed"
        assert not re.search(r"^\s+backend:\s*$", compose, re.MULTILINE), (
            "docker-compose.yml must not define a separate 'backend:' service"
        )
        assert not re.search(r"^\s+frontend:\s*$", compose, re.MULTILINE), (
            "docker-compose.yml must not define a separate 'frontend:' service"
        )
        assert "kc1073122/quant-system:latest" in compose
        assert "3000" in compose and "8080" in compose
        assert "./data:/app/data" in compose
        assert "./plugins:/app/plugins" in compose
        if "env_file" in compose:
            assert "required: false" in compose

        remote_compose = (REPO_ROOT / "docker-compose.remote.yml").read_text(encoding="utf-8")
        assert "quant-system" in remote_compose
        assert "REMOTE_DEPLOY_ENABLED=true" in remote_compose
        assert ".ssh" in remote_compose

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        readme_low = readme.lower()
        assert "kc1073122/quant-system" in readme
        assert "3000" in readme
        assert ".env" in readme_low
        for kw in (".venv", "backtest", "discord", "tw-quant-mcp"):
            assert kw in readme_low, f"README.md missing preserved keyword {kw!r}"

    @pytest.mark.skipif(not os.getenv("E2E_DOCKER_URL"), reason="E2E_DOCKER_URL not set")
    def test_r3_live_docker_http_smoke(self):
        import httpx

        base = os.environ["E2E_DOCKER_URL"].rstrip("/")
        with httpx.Client(base_url=base, timeout=15.0) as client:
            r_ui = client.get("/")
            assert r_ui.status_code == 200
            assert "text/html" in r_ui.headers.get("content-type", "").lower()
            assert "<html" in r_ui.text.lower()

            r_caps = client.get("/api/capabilities")
            assert r_caps.status_code == 200
            cap_ids = {item["id"] for item in r_caps.json()}
            assert ALL_BUILTIN_IDS.issubset(cap_ids)

            r_settings = client.get("/api/settings")
            assert r_settings.status_code == 200
            settings = r_settings.json()
            assert "ai_api_key" not in settings
            assert settings["remote_deploy_enabled"] is False
            assert settings["pi_host"] == ""

            r_syms = client.get("/api/symbols")
            assert r_syms.status_code == 200
            assert "ALL" in r_syms.json()

            r_range = client.get("/api/data/range")
            assert r_range.status_code == 200

            r_live = client.get("/api/live/overview")
            assert r_live.status_code == 400
            assert r_live.json().get("status") == "unconfigured"

            r_deploy = client.post(
                "/api/deploy",
                json={
                    "screener_ids": ["MOMENTUM"],
                    "execution_id": "DEFAULT_ATR",
                    "dry_run": False,
                },
            )
            assert r_deploy.status_code == 400
            assert r_deploy.json().get("deployed") is False

            r_read = client.get(
                "/api/strategies/content",
                params={"filename": "screeners/momentum.py"},
            )
            assert r_read.status_code == 200
            assert "@register_screener" in r_read.json()["content"]

            r_trav = client.get(
                "/api/strategies/content",
                params={"filename": "../../etc/passwd"},
            )
            assert r_trav.status_code in (400, 403)

            r_unsafe = client.post(
                "/api/strategies/save",
                json={"filename": "screeners/e2e_docker_evil.py", "content": "import os\n"},
            )
            assert r_unsafe.status_code in (400, 422)

            r_builtin = client.post(
                "/api/strategies/save",
                json={"filename": "screeners/momentum.py", "content": "x = 1\n"},
            )
            assert r_builtin.status_code in (400, 403, 422)

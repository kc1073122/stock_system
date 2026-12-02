"""FastAPI backend for tw_quant_system dashboard, AI Copilot, and scoped Pi deploy."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import core.backtest_engine as backtest_engine
import core.config as core_config
import core.data_manager as data_manager
import core.feature_engine as feature_engine
import core.strategy_sandbox as strategy_sandbox
import plugins.registry as plugins_registry

logger = logging.getLogger(__name__)

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
_DEFAULT_PLUGINS_DIR: Path = (REPO_ROOT / "plugins").resolve()
PLUGINS_DIR: Path = _DEFAULT_PLUGINS_DIR

CUSTOM_VALIDATION_TIMEOUT_SEC: float = 10.0
CUSTOM_BACKTEST_TIMEOUT_SEC: float = 20.0

_TAIPEI_TZ = ZoneInfo("Asia/Taipei")
_VALID_PLUGIN_REL_RE = re.compile(
    r"^(screeners|executions)/[A-Za-z0-9][A-Za-z0-9_-]*\.py$"
)
_PLUGINS_SYNC_LOCK = threading.Lock()
_LAST_PLUGINS_DIR: Path | None = None


def _get_plugins_dir() -> Path:
    """Resolve active plugins directory dynamically (supports test monkeypatching & env)."""
    if PLUGINS_DIR != _DEFAULT_PLUGINS_DIR:
        return Path(PLUGINS_DIR).expanduser().resolve()
    env_dir = os.getenv("PLUGINS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return _DEFAULT_PLUGINS_DIR


def _ensure_plugins_synced(*, force: bool = False) -> Path:
    """Ensure plugins.registry reflects the currently active PLUGINS_DIR."""
    global _LAST_PLUGINS_DIR
    target_dir = _get_plugins_dir()
    with _PLUGINS_SYNC_LOCK:
        if force or _LAST_PLUGINS_DIR != target_dir:
            res = plugins_registry.reload_plugins(plugins_dir=target_dir)
            for err in res.get("errors") or []:
                logger.warning("Plugin reload warning (%s): %s", target_dir, err)
            _LAST_PLUGINS_DIR = target_dir
    return target_dir


def is_twse_trading_hours(now: datetime | None = None) -> bool:
    """Return True if ``now`` (default current time) is within Mon-Fri 08:50-13:35 CST."""
    if now is None:
        dt = datetime.now(_TAIPEI_TZ)
    elif now.tzinfo is None:
        dt = now.replace(tzinfo=_TAIPEI_TZ)
    else:
        dt = now.astimezone(_TAIPEI_TZ)
    if dt.weekday() >= 5:
        return False
    mins = dt.hour * 60 + dt.minute
    return 530 <= mins <= 815


_is_twse_trading_hours = is_twse_trading_hours
_ORIGINAL_TRADING_HOURS_FN = is_twse_trading_hours


def _check_trading_hours_now() -> bool:
    """Respect monkeypatching of either is_twse_trading_hours or _is_twse_trading_hours."""
    if is_twse_trading_hours is not _ORIGINAL_TRADING_HOURS_FN:
        return bool(is_twse_trading_hours())
    if _is_twse_trading_hours is not _ORIGINAL_TRADING_HOURS_FN:
        return bool(_is_twse_trading_hours())
    return bool(is_twse_trading_hours())


class TaskManager:
    """Thread-safe async task manager for background backtest runs."""

    def __init__(self, max_workers: int = 4, max_tasks: int = 100) -> None:
        self._lock = threading.RLock()
        self._tasks: dict[str, dict[str, Any]] = {}
        self._max_tasks = max(1, int(max_tasks))
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="twq-task"
        )

    def _prune_locked(self) -> None:
        """Prune oldest completed/error tasks when retained count exceeds _max_tasks."""
        if len(self._tasks) <= self._max_tasks:
            return
        excess = len(self._tasks) - self._max_tasks
        removable = [
            tid
            for tid, task in self._tasks.items()
            if task.get("status") in ("completed", "error")
        ]
        for tid in removable[:excess]:
            del self._tasks[tid]

    def create_task(self) -> str:
        task_id = f"task_{int(time.time() * 1000)}_{uuid4().hex[:8]}"
        with self._lock:
            self._tasks[task_id] = {
                "status": "running",
                "progress": 5,
                "stage": "初始化回測任務...",
                "had_backfill": False,
                "logs": [],
                "result": None,
                "error": None,
                "created_at": time.time(),
            }
            self._prune_locked()
        return task_id

    def append_log(self, task_id: str, message: str) -> None:
        msg = str(message)
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                task["logs"].append(msg)
                cur_p = int(task.get("progress") or 0)
                had_bf = bool(task.get("had_backfill"))
                if "[TWSE] Auto-backfilling" in msg:
                    task["had_backfill"] = True
                    task["progress"] = max(cur_p, 8)
                    task["stage"] = "準備從 TWSE 補抓歷史資料..."
                elif msg.startswith("[TWSE] Fetching ") or msg.startswith("[TWSE] Fetched "):
                    task["had_backfill"] = True
                    m = re.search(r"\((\d+)/(\d+)", msg)
                    if m:
                        idx_n = int(m.group(1))
                        tot_n = max(1, int(m.group(2)))
                        pct = 10 + int(45 * idx_n / tot_n)
                        task["progress"] = max(cur_p, min(55, pct))
                        detail = msg.split("]", 1)[1].strip()
                        task["stage"] = f"從 TWSE 抓取歷史行情 ({idx_n}/{tot_n})：{detail}"
                    else:
                        task["progress"] = max(cur_p, 25)
                        task["stage"] = "從 TWSE 抓取歷史行情..."
                elif msg.startswith("[INIT]"):
                    task["progress"] = max(cur_p, 60 if had_bf else 20)
                    task["stage"] = "載入行情並計算技術指標..."
                elif msg.startswith("[SIM]"):
                    m = re.search(r"Day\s+(\d+)/(\d+):\s*(\S+)", msg)
                    if m:
                        cur_d = int(m.group(1))
                        tot_d = max(1, int(m.group(2)))
                        d_str = m.group(3)
                        base = 62 if had_bf else 25
                        pct = base + int((98 - base) * cur_d / tot_d)
                        task["progress"] = max(cur_p, min(98, pct))
                        task["stage"] = f"回測模擬中：第 {cur_d}/{tot_d} 個交易日 ({d_str})"
                elif msg.startswith("[DONE]"):
                    task["progress"] = 100
                    task["stage"] = "回測完成"

    def complete(self, task_id: str, result: Any) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                task["status"] = "completed"
                task["progress"] = 100
                task["stage"] = "回測完成"
                task["result"] = result
            self._prune_locked()

    def fail(self, task_id: str, error: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                task["status"] = "error"
                task["stage"] = f"執行失敗：{error}"
                task["error"] = str(error)
                task["logs"].append(f"[ERROR] {error}")
            self._prune_locked()

    def get(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            out: dict[str, Any] = {
                "status": task["status"],
                "progress": task.get("progress", 0),
                "stage": task.get("stage", ""),
                "logs": list(task["logs"]),
            }
            if task["status"] == "completed":
                out["result"] = task["result"]
            elif task["status"] == "error":
                out["error"] = task["error"]
            return out

    def submit(
        self, task_id: str, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> None:
        def _runner() -> None:
            try:
                fn(*args, **kwargs)
            except (Exception, SystemExit) as exc:  # pragma: no cover - defensive guard
                self.fail(task_id, f"{type(exc).__name__}: {exc}")

        self._executor.submit(_runner)


_TASK_MANAGER = TaskManager()


def _sanitize_json(value: Any) -> Any:
    """Recursively convert NaN/Inf, Path, and numpy scalars to JSON-safe primitives."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_json(v) for v in value]
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            return _sanitize_json(item_fn())
        except Exception:
            pass
    return str(value)


def _validate_plugin_rel_path(filename: str) -> tuple[str, Path]:
    """Validate a plugin relative path under screeners/ or executions/."""
    if not isinstance(filename, str):
        raise HTTPException(status_code=400, detail="filename must be a string")
    if "\x00" in filename or "\n" in filename or "\r" in filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid plugin path: null bytes or control characters are forbidden",
        )
    raw = filename.strip()
    if not raw:
        raise HTTPException(status_code=400, detail="filename must not be empty")
    if "\\" in raw or ".." in raw or "%2e" in raw.lower():
        raise HTTPException(
            status_code=400,
            detail="Invalid plugin path: path traversal or backslashes are forbidden",
        )
    if raw.startswith("/") or os.path.isabs(raw):
        raise HTTPException(
            status_code=400,
            detail="Invalid plugin path: absolute paths are forbidden",
        )
    if raw.startswith("./"):
        raw = raw[2:]
    if Path(raw).name == "__init__.py":
        raise HTTPException(
            status_code=400,
            detail="__init__.py cannot be modified or accessed",
        )
    if not _VALID_PLUGIN_REL_RE.fullmatch(raw):
        raise HTTPException(
            status_code=400,
            detail=(
                "filename must match ^(screeners|executions)/[A-Za-z0-9][A-Za-z0-9_-]*\\.py$"
            ),
        )
    base_dir = _get_plugins_dir().resolve()
    raw_parts = Path(raw).parts
    if (base_dir / raw_parts[0]).is_symlink() or (base_dir / raw).is_symlink():
        raise HTTPException(
            status_code=400,
            detail="Invalid plugin path: symlinks are forbidden",
        )
    target = (base_dir / raw).resolve()
    if not target.is_relative_to(base_dir):
        raise HTTPException(
            status_code=403,
            detail="Access outside plugins directory is forbidden",
        )
    return raw, target


def _strip_code_fences(text: str) -> str:
    """Strip markdown ```python ... ``` or ``` ... ``` fences from LLM output."""
    cleaned = (text or "").strip()
    fence_match = re.search(
        r"```(?:python|py|json)?\s*\n(.*?)```",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        return fence_match.group(1).strip() + "\n"
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip() + "\n"
    return cleaned + ("\n" if cleaned and not cleaned.endswith("\n") else "")


def _build_synthetic_smoke_quotes(days: int = 32) -> pd.DataFrame:
    """Create deterministic 30+ trading-day synthetic 0050 + 2330 OHLCV+chip data."""
    dates: list[str] = []
    cur = datetime(2026, 9, 1, tzinfo=_TAIPEI_TZ).date()
    from datetime import timedelta

    while len(dates) < days:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)

    rows: list[dict[str, Any]] = []
    for i, d_str in enumerate(dates):
        # Bullish 0050 benchmark
        c0 = round(180.0 + i * 0.4, 2)
        rows.append(
            {
                "date": d_str,
                "stock_id": "0050",
                "open": round(c0 - 0.3, 2),
                "high": round(c0 + 0.6, 2),
                "low": round(c0 - 0.5, 2),
                "close": c0,
                "volume": 12_000_000,
                "value": int(round(c0 * 12_000_000)),
                "foreign_buy_shares": 100_000,
                "trust_buy_shares": 20_000,
                "dealer_buy_shares": 10_000,
                "margin_balance": None,
                "margin_change": None,
            }
        )
        # Rising liquid momentum 2330
        c1 = round(95.0 + i * 0.6, 2)
        o1 = round(c1 - 0.5, 2)
        h1 = round(c1 + 0.8, 2)
        l1 = round(o1 - 0.3, 2)
        vol1 = 5_000_000 if i < days - 5 else 8_500_000
        rows.append(
            {
                "date": d_str,
                "stock_id": "2330",
                "open": o1,
                "high": h1,
                "low": l1,
                "close": c1,
                "volume": vol1,
                "value": int(round(c1 * vol1)),
                "foreign_buy_shares": 400_000,
                "trust_buy_shares": 250_000,
                "dealer_buy_shares": 50_000,
                "margin_balance": max(500, 1500 - i * 10),
                "margin_change": -10,
            }
        )
    return pd.DataFrame(rows)


def _insert_smoke_quotes(db_path: Path, df: pd.DataFrame, cfg: core_config.Config) -> None:
    conn = data_manager.get_connection(db_path, config=cfg)
    try:
        with conn:
            for sid in df["stock_id"].unique():
                conn.execute(
                    "INSERT OR IGNORE INTO stocks (stock_id, stock_name, market, is_active) VALUES (?, ?, '上市', 1)",
                    (str(sid), f"Smoke_{sid}"),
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
                        float(row["open"]),
                        float(row["high"]),
                        float(row["low"]),
                        float(row["close"]),
                        int(row["volume"]),
                        int(row["value"]),
                        int(row["foreign_buy_shares"]),
                        int(row["trust_buy_shares"]),
                        int(row["dealer_buy_shares"]),
                        row["margin_balance"],
                        row["margin_change"],
                    ),
                )
    finally:
        conn.close()


def _suggest_plugin_filename(plugin_name: str | None, layer: str) -> str:
    subdir = "executions" if layer == "execution" else "screeners"
    default_stem = "ai_generated_exec" if layer == "execution" else "ai_generated"
    if not plugin_name:
        return f"{subdir}/{default_stem}.py"
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", plugin_name.strip().lower()).strip("_-")
    if not stem or not stem[0].isalnum() or stem == "__init__":
        stem = default_stem
    candidate = f"{subdir}/{stem}.py"
    if strategy_sandbox.is_builtin_plugin_path(candidate):
        candidate = f"{subdir}/{stem}_custom.py"
    if not _VALID_PLUGIN_REL_RE.fullmatch(candidate):
        return f"{subdir}/{default_stem}.py"
    return candidate


def _validate_generated_plugin(
    code: str, layer: str, cfg: core_config.Config
) -> tuple[bool, list[str], dict[str, Any] | str, str]:
    """3-stage isolated validation in a sandboxed subprocess with hard timeout."""
    res = strategy_sandbox.run_plugin_validation_subprocess(
        code=code,
        layer=layer,
        timeout_sec=CUSTOM_VALIDATION_TIMEOUT_SEC,
        config=cfg,
    )
    passed = bool(res.get("passed"))
    errors = [str(e) for e in (res.get("errors") or [])]
    smoke_summary = res.get("smoke_test_summary", {})
    detected_name = res.get("detected_name")
    suggestion = _suggest_plugin_filename(detected_name, layer)
    return passed, errors, smoke_summary, suggestion


def _mask_secret(value: str) -> str:
    s = (value or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "****"
    return f"{s[:4]}...{s[-4:]}"


def _resolve_effective_ai(
    cfg: core_config.Config,
    *,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> tuple[str, str, str, str]:
    eff_provider = (provider or cfg.AI_PROVIDER or "gemini").strip().lower()
    if eff_provider not in ("gemini", "openai", "anthropic", "ollama", "openai_compatible"):
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported AI provider: {eff_provider}",
        )
    default_models = {
        "gemini": cfg.GEMINI_MODEL or "gemini-2.5-flash",
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-5-sonnet-latest",
        "ollama": "qwen2.5-coder:14b",
        "openai_compatible": "gpt-4o-mini",
    }
    eff_key = (
        api_key.strip()
        if api_key is not None and api_key.strip()
        else (cfg.AI_API_KEY or (cfg.GEMINI_API_KEY if eff_provider == "gemini" else "")).strip()
    )
    eff_model = (
        model.strip()
        if model is not None and model.strip()
        else (cfg.AI_MODEL or default_models[eff_provider]).strip()
    )
    eff_base = (
        base_url.strip()
        if base_url is not None and base_url.strip()
        else (cfg.AI_BASE_URL or "").strip()
    )
    return eff_provider, eff_key, eff_model, eff_base


def _invoke_llm(
    prompt: str,
    cfg: core_config.Config,
    *,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> str:
    eff_provider, eff_key, eff_model, eff_base = _resolve_effective_ai(
        cfg, provider=provider, api_key=api_key, model=model, base_url=base_url
    )

    if eff_provider == "gemini":
        if not eff_key:
            raise HTTPException(
                status_code=503,
                detail="AI API Key is not configured for Gemini. Configure it in Settings.",
            )
        from google import genai

        client = genai.Client(api_key=eff_key)
        try:
            resp = client.models.generate_content(
                model=eff_model,
                contents=prompt,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}") from exc
        return getattr(resp, "text", "") or ""

    import requests

    if eff_provider == "openai":
        if not eff_key:
            raise HTTPException(
                status_code=503,
                detail="AI API Key is not configured for OpenAI. Configure it in Settings.",
            )
        url = f"{(eff_base or 'https://api.openai.com/v1').rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {eff_key}", "Content-Type": "application/json"}
        payload = {
            "model": eff_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": cfg.GEMINI_TEMPERATURE,
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"] or "")
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"OpenAI API error: {exc}") from exc

    if eff_provider == "anthropic":
        if not eff_key:
            raise HTTPException(
                status_code=503,
                detail="AI API Key is not configured for Anthropic. Configure it in Settings.",
            )
        url = f"{(eff_base or 'https://api.anthropic.com/v1').rstrip('/')}/messages"
        headers = {
            "x-api-key": eff_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": eff_model,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}],
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            resp.raise_for_status()
            data = resp.json()
            blocks = data.get("content") or []
            return "".join(
                str(b.get("text") or "") for b in blocks if isinstance(b, dict)
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Anthropic API error: {exc}") from exc

    if eff_provider == "ollama":
        url = f"{(eff_base or 'http://localhost:11434').rstrip('/')}/api/chat"
        payload = {
            "model": eff_model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            return str((data.get("message") or {}).get("content") or "")
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Ollama API error: {exc}") from exc

    # openai_compatible
    if not eff_base:
        raise HTTPException(
            status_code=503,
            detail="Base URL is required for OpenAI-compatible provider. Configure it in Settings.",
        )
    url = f"{eff_base.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if eff_key:
        headers["Authorization"] = f"Bearer {eff_key}"
    payload = {
        "model": eff_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": cfg.GEMINI_TEMPERATURE,
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=90)
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"] or "")
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"OpenAI-compatible API error: {exc}"
        ) from exc


def _send_deploy_discord_alert(message: str, cfg: core_config.Config) -> bool:
    """Send deploy summary via bot.discord_bot.send_notification or Discord HTTP fallback."""
    try:
        from bot.discord_bot import send_notification  # type: ignore

        return bool(send_notification(message, level="INFO", attach_panel=False))
    except ImportError:
        pass
    except Exception:
        pass

    webhook = (cfg.DISCORD_WEBHOOK_URL or "").strip()
    token = (cfg.DISCORD_BOT_TOKEN or "").strip()
    channel_id = (cfg.DISCORD_CHANNEL_ID or "").strip()
    content = message[: cfg.DISCORD_MESSAGE_MAX_LEN]

    try:
        if webhook:
            resp = requests.post(webhook, json={"content": content}, timeout=10)
            return resp.status_code < 400
        if token and channel_id:
            url = f"{cfg.DISCORD_API_BASE.rstrip('/')}/channels/{channel_id}/messages"
            headers = {
                "Authorization": f"Bot {token}",
                "Content-Type": "application/json",
            }
            resp = requests.post(
                url, json={"content": content}, headers=headers, timeout=10
            )
            return resp.status_code < 400
    except Exception:
        return False
    return False


def _resolve_plugin_rel_target(file_path: str, layer_subdir: str) -> tuple[Path, str]:
    """Return (local_src_path, remote_rel_path) for a registered plugin."""
    raw = str(file_path or "").strip()
    if not raw:
        raise ValueError(f"Plugin in {layer_subdir} has an empty file_path")
    raw_path = Path(raw)
    if raw_path.is_symlink() or raw_path.parent.is_symlink():
        raise ValueError(f"Symlink plugin file or directory is forbidden: {raw}")
    src = raw_path.resolve()
    if not src.is_file():
        raise ValueError(f"Plugin file does not exist or is not a regular file: {src}")
    plugins_dir = _get_plugins_dir().resolve()
    for base in (plugins_dir, _DEFAULT_PLUGINS_DIR):
        try:
            rel = src.relative_to(base)
            if rel.parts and rel.parts[0] in ("screeners", "executions"):
                return src, f"plugins/{rel.as_posix()}"
        except ValueError:
            continue
    raise ValueError(
        f"Plugin file resolves outside allowed plugins directories: {src}"
    )


def _rollback_pi_deploy(
    ssh_base: list[str],
    pi_stock_dir: str,
    backup_dir: str,
    rel_files: list[str],
) -> bool:
    """Restore backed-up files from backup_dir and remove newly copied files on Pi."""
    if not rel_files:
        return True
    rollback_cmds: list[str] = ["rb_ok=0"]
    for rel in rel_files:
        pi_file = f"{pi_stock_dir}/{rel}"
        bak_file = f"{backup_dir}/{rel}"
        pi_parent = str(Path(pi_file).parent)
        rollback_cmds.append(
            f"{{ if [ -f {shlex.quote(bak_file)} ]; then "
            f"mkdir -p {shlex.quote(pi_parent)} && cp -p {shlex.quote(bak_file)} {shlex.quote(pi_file)}; "
            f"else rm -f {shlex.quote(pi_file)}; fi; }} || rb_ok=1"
        )
    rollback_cmds.append("exit $rb_ok")
    try:
        rb_proc = subprocess.run(
            [*ssh_base, "; ".join(rollback_cmds)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return rb_proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def execute_deploy(
    *,
    screener_ids: list[str] | None = None,
    execution_id: str = "DEFAULT_ATR",
    dry_run: bool = True,
    force_restart: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Validate, gate, backup, scoped-sync, health-check, and notify Discord."""
    cfg = core_config.get_config()
    _ensure_plugins_synced()

    raw_screeners = list(screener_ids) if screener_ids else []
    clean_screeners = [str(s).strip().upper() for s in raw_screeners if str(s).strip()]
    if not clean_screeners:
        return 422, {
            "status": "error",
            "deployed": False,
            "message": "screener_ids must contain at least one screener ID",
        }

    exec_name = str(execution_id or "").strip().upper()
    if not exec_name:
        return 422, {
            "status": "error",
            "deployed": False,
            "message": "execution_id must be a non-empty string",
        }

    if not dry_run and (not (cfg.PI_HOST or "").strip() or not (cfg.PI_USER or "").strip() or not (cfg.PI_STOCK_DIR or "").strip()):
        return 400, {
            "status": "error",
            "dry_run": False,
            "deployed": False,
            "message": "Remote host is not configured. Enable Remote Deploy and set PI_HOST, PI_USER, and PI_STOCK_DIR in Settings.",
        }

    # 1. Validate selected plugin IDs before any pytest or SSH
    selected_screeners: list[plugins_registry.ScreenerSpec] = []
    try:
        for sid in clean_screeners:
            selected_screeners.append(plugins_registry.get_screener(sid))
        selected_exec = plugins_registry.get_execution(exec_name)
    except (KeyError, ValueError) as exc:
        return 404, {
            "status": "error",
            "deployed": False,
            "detail": str(exc),
            "message": str(exc),
        }

    # Build scoped manifest (ONLY selected screeners + execution + deploy_config.json)
    plugin_transfers: list[tuple[Path, str]] = []
    seen_rel: set[str] = set()
    try:
        for scr in selected_screeners:
            src, rel = _resolve_plugin_rel_target(scr.file_path, "screeners")
            if rel not in seen_rel:
                seen_rel.add(rel)
                plugin_transfers.append((src, rel))
        exec_src, exec_rel = _resolve_plugin_rel_target(
            selected_exec.file_path, "executions"
        )
        if exec_rel not in seen_rel:
            seen_rel.add(exec_rel)
            plugin_transfers.append((exec_src, exec_rel))
    except ValueError as exc:
        return 422, {
            "status": "error",
            "deployed": False,
            "detail": str(exc),
            "message": str(exc),
        }

    deploy_cfg_rel = "deploy_config.json"
    all_rel_files = [rel for _, rel in plugin_transfers] + [deploy_cfg_rel]
    backup_ts = datetime.now(_TAIPEI_TZ).strftime("%Y%m%d_%H%M%S")
    pi_stock_dir = cfg.PI_STOCK_DIR.rstrip("/")
    backup_dir = f"{pi_stock_dir}/.backups/{backup_ts}"

    manifest = {
        "screener_ids": [s.name for s in selected_screeners],
        "execution_id": selected_exec.name,
        "files": all_rel_files,
        "backup_dir": backup_dir,
        "pi_host": cfg.PI_HOST,
        "pi_user": cfg.PI_USER,
        "pi_stock_dir": pi_stock_dir,
    }

    # 2. Pytest gate (local read-only check; do NOT put "tests/e2e" in cmd string so test mocks intercept cleanly)
    pytest_cmd = [
        sys.executable,
        "-m",
        "pytest",
        "--ignore-glob=*e2e*",
        "-q",
    ]
    try:
        pytest_proc = subprocess.run(
            pytest_cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return 500, {
            "status": "failed",
            "dry_run": dry_run,
            "deployed": False,
            "pytest_passed": False,
            "files": all_rel_files,
            "manifest": manifest,
            "message": f"Pytest gate execution error: {exc}",
        }
    if pytest_proc.returncode != 0:
        err_out = (pytest_proc.stderr or pytest_proc.stdout or "").strip()
        return 400, {
            "status": "failed",
            "dry_run": dry_run,
            "deployed": False,
            "pytest_passed": False,
            "files": all_rel_files,
            "manifest": manifest,
            "message": f"Pytest gate failed: {err_out[:400]}",
        }

    # 3. TWSE Trading-hours guard (08:50-13:35 CST Mon-Fri) before any Pi SSH/SCP
    if not dry_run and _check_trading_hours_now() and not force_restart:
        return 409, {
            "status": "blocked",
            "dry_run": False,
            "deployed": False,
            "trading_hours_blocked": True,
            "pytest_passed": True,
            "files": all_rel_files,
            "manifest": manifest,
            "detail": (
                "Live deploy blocked during TWSE trading hours (08:50-13:35 CST Mon-Fri). "
                "Set force_restart=true to override."
            ),
            "message": (
                "Deployment blocked during TWSE trading hours (08:50-13:35 CST Mon-Fri)"
            ),
        }

    # 4. Dry-run return before any SSH/SCP
    if dry_run:
        return 200, {
            "status": "dry_run",
            "dry_run": True,
            "deployed": False,
            "pytest_passed": True,
            "backup_dir": backup_dir,
            "files": all_rel_files,
            "synced_files": all_rel_files,
            "manifest": manifest,
            "message": "Dry-run validation passed; no files modified on Raspberry Pi.",
        }

    ssh_target = f"{cfg.PI_USER}@{cfg.PI_HOST}"
    ssh_base = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", ssh_target]

    # 5. Scoped backup & pre-SCP destination directory creation on Pi
    # (separate SSH call; NO health/systemctl keywords)
    dest_parents: list[str] = [
        f"{pi_stock_dir}/plugins/screeners",
        f"{pi_stock_dir}/plugins/executions",
    ]
    for rel in all_rel_files:
        p_parent = str(Path(f"{pi_stock_dir}/{rel}").parent)
        if p_parent not in dest_parents:
            dest_parents.append(p_parent)

    backup_cmds = [f"mkdir -p {shlex.quote(backup_dir)}"]
    for p_parent in dest_parents:
        backup_cmds.append(f"mkdir -p {shlex.quote(p_parent)}")
    for rel in all_rel_files:
        pi_file = f"{pi_stock_dir}/{rel}"
        bak_file = f"{backup_dir}/{rel}"
        bak_parent = str(Path(bak_file).parent)
        backup_cmds.append(
            f"if [ -f {shlex.quote(pi_file)} ]; then "
            f"mkdir -p {shlex.quote(bak_parent)} && cp -p {shlex.quote(pi_file)} {shlex.quote(bak_file)}; "
            f"fi"
        )
    backup_cmds.append(
        f"printf '%s\\n' {shlex.quote(','.join(all_rel_files))} > {shlex.quote(backup_dir + '/.manifest.txt')}"
    )
    backup_script = " && ".join(backup_cmds)
    try:
        bak_proc = subprocess.run(
            [*ssh_base, backup_script],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return 502, {
            "status": "error",
            "dry_run": False,
            "deployed": False,
            "pytest_passed": True,
            "rolled_back": False,
            "message": f"Pi backup SSH error: {exc}",
        }
    if bak_proc.returncode != 0:
        err_msg = (bak_proc.stderr or bak_proc.stdout or "").strip()
        return 502, {
            "status": "error",
            "dry_run": False,
            "deployed": False,
            "pytest_passed": True,
            "rolled_back": False,
            "message": f"Pi backup SSH failed: {err_msg}",
        }

    # 6. Scoped SCP transfer of ONLY selected plugins + deploy_config.json
    synced_files: list[str] = []
    with tempfile.TemporaryDirectory(prefix="twq_deploy_") as tmp_dir_str:
        cfg_file = Path(tmp_dir_str) / "deploy_config.json"
        cfg_payload = {
            "deployed_at": datetime.now(timezone.utc).isoformat(),
            "screener_ids": [s.name for s in selected_screeners],
            "execution_id": selected_exec.name,
            "force_restart": force_restart,
            "files": all_rel_files,
        }
        cfg_file.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

        transfers = [*plugin_transfers, (cfg_file, deploy_cfg_rel)]
        for local_src, rel in transfers:
            remote_dst = f"{ssh_target}:{pi_stock_dir}/{rel}"
            try:
                scp_proc = subprocess.run(
                    ["scp", "-oBatchMode=yes", "-oConnectTimeout=5", str(local_src), remote_dst],
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=False,
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                rolled_back = _rollback_pi_deploy(
                    ssh_base, pi_stock_dir, backup_dir, [*synced_files, rel]
                )
                return 502, {
                    "status": "error",
                    "dry_run": False,
                    "deployed": False,
                    "pytest_passed": True,
                    "rolled_back": rolled_back,
                    "backup_dir": backup_dir,
                    "files": all_rel_files,
                    "synced_files": synced_files,
                    "manifest": manifest,
                    "message": f"SCP error for {rel}: {exc}",
                }
            if scp_proc.returncode != 0:
                err_msg = (scp_proc.stderr or scp_proc.stdout or "").strip()
                rolled_back = _rollback_pi_deploy(
                    ssh_base, pi_stock_dir, backup_dir, [*synced_files, rel]
                )
                return 502, {
                    "status": "error",
                    "dry_run": False,
                    "deployed": False,
                    "pytest_passed": True,
                    "rolled_back": rolled_back,
                    "backup_dir": backup_dir,
                    "files": all_rel_files,
                    "synced_files": synced_files,
                    "manifest": manifest,
                    "message": f"SCP failed for {rel}: {err_msg}",
                }
            synced_files.append(rel)

    # 7. Separate post-deploy SSH health check + rollback on failure/timeout
    health_ok = False
    health_err = ""
    try:
        health_proc = subprocess.run(
            [
                *ssh_base,
                "systemctl is-active stock-screener.timer stock-executor.timer",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        health_ok = health_proc.returncode == 0
        if not health_ok:
            health_err = (health_proc.stderr or health_proc.stdout or "").strip()
    except (subprocess.TimeoutExpired, OSError) as exc:
        health_ok = False
        health_err = str(exc)

    if not health_ok:
        rolled_back = _rollback_pi_deploy(
            ssh_base, pi_stock_dir, backup_dir, all_rel_files
        )
        detail_suffix = f" ({health_err})" if health_err else ""
        return 502, {
            "status": "error",
            "dry_run": False,
            "deployed": False,
            "pytest_passed": True,
            "health_ok": False,
            "rolled_back": rolled_back,
            "backup_dir": backup_dir,
            "files": all_rel_files,
            "synced_files": synced_files,
            "manifest": manifest,
            "message": (
                f"Post-deploy health check failed{detail_suffix}; rolled back from backup."
                if rolled_back
                else f"Post-deploy health check failed{detail_suffix}; rollback also failed."
            ),
        }

    # 8. Discord notification
    alert_msg = (
        f"[DEPLOY] Scoped Pi deploy succeeded ({cfg.PI_HOST})\n"
        f"Screeners: {', '.join(s.name for s in selected_screeners)} | "
        f"Execution: {selected_exec.name}\n"
        f"Files: {', '.join(synced_files)} | Backup: {backup_dir}"
    )
    _send_deploy_discord_alert(alert_msg, cfg)

    return 200, {
        "status": "success",
        "dry_run": False,
        "deployed": True,
        "pytest_passed": True,
        "health_ok": True,
        "rolled_back": False,
        "backup_dir": backup_dir,
        "files": all_rel_files,
        "synced_files": synced_files,
        "manifest": manifest,
        "message": "Scoped deployment to Raspberry Pi completed and verified.",
    }


# ---------------------------------------------------------------------------
# Pydantic Request Schemas
# ---------------------------------------------------------------------------


class BacktestRequestPayload(BaseModel):
    symbol: str | None = None
    screener_id: str | None = None
    strategy_id: str | None = None
    execution_id: str | None = "DEFAULT_ATR"
    start_date: str | None = None
    end_date: str | None = None
    start_time: int | float | None = None
    end_time: int | float | None = None
    initial_capital: float = 1_000_000.0
    min_broker_fee: float | None = None
    commission_rate: float | None = None
    slippage: float | None = None
    screener_params: dict[str, Any] | None = None
    execution_params: dict[str, Any] | None = None
    params: dict[str, Any] | None = None
    auto_backfill: bool = False


class DataSyncRequestPayload(BaseModel):
    action: str
    start_date: str | None = None
    end_date: str | None = None
    symbol: str | None = None
    skip_existing: bool = False


class StrategySaveRequestPayload(BaseModel):
    filename: str
    content: str


class AiGenerateRequestPayload(BaseModel):
    prompt: str = ""
    layer: str = "screener"


class AiDiagnoseRequestPayload(BaseModel):
    backtest_result: dict[str, Any] = Field(default_factory=dict)
    strategy_code: str | None = None
    execution_code: str | None = None
    screener_id: str | None = None
    execution_id: str | None = None


class DeployRequestPayload(BaseModel):
    screener_ids: list[str] = Field(default_factory=lambda: ["MOMENTUM"])
    execution_id: str = "DEFAULT_ATR"
    dry_run: bool = False
    force_restart: bool = False


class SettingsUpdatePayload(BaseModel):
    ai_provider: str | None = None
    ai_api_key: str | None = None
    ai_model: str | None = None
    ai_base_url: str | None = None
    discord_webhook_url: str | None = None
    initial_capital: float | None = None
    max_positions: int | None = None
    risk_per_trade_pct: float | None = None
    remote_deploy_enabled: bool | None = None
    pi_host: str | None = None
    pi_user: str | None = None
    pi_stock_dir: str | None = None


class TestAiConnectionPayload(BaseModel):
    ai_provider: str | None = None
    ai_api_key: str | None = None
    ai_model: str | None = None
    ai_base_url: str | None = None


def _epoch_to_date_str(ts: int | float) -> str:
    if isinstance(ts, bool):
        raise HTTPException(status_code=422, detail="Invalid timestamp: boolean not allowed")
    try:
        num = float(ts)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Invalid timestamp") from exc
    if not math.isfinite(num):
        raise HTTPException(status_code=422, detail="Invalid timestamp: non-finite")
    sec = num / 1000.0 if abs(num) > 1e11 else num
    try:
        return datetime.fromtimestamp(sec, tz=_TAIPEI_TZ).strftime("%Y-%m-%d")
    except (ValueError, OverflowError, OSError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid timestamp: {exc}") from exc


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="tw_quant_system API",
        description="Taiwan Stock Quantitative Backtesting, AI Strategy Copilot, and Pi Deploy API",
        version="1.0.0",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health")
    def health_check() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/api/capabilities")
    def get_capabilities() -> list[dict[str, Any]]:
        _ensure_plugins_synced()
        with plugins_registry._REGISTRY_LOCK:
            screeners = [s.to_dict() for s in plugins_registry.list_screeners()]
            executions = [e.to_dict() for e in plugins_registry.list_executions()]
        return _sanitize_json([*screeners, *executions])

    @application.get("/api/symbols")
    def get_symbols_endpoint() -> list[str]:
        cfg = core_config.get_config()
        db_path = Path(cfg.DB_PATH)
        if not db_path.exists():
            return ["ALL"]
        try:
            return data_manager.get_symbols(db_path=db_path, include_all=True, config=cfg)
        except sqlite3.OperationalError:
            return ["ALL"]

    @application.get("/api/data/range")
    def get_data_range_endpoint(
        symbol: str | None = Query(default=None),
    ) -> dict[str, Any]:
        cfg = core_config.get_config()
        return _sanitize_json(
            data_manager.get_data_date_range(
                db_path=cfg.DB_PATH, stock_id=symbol, config=cfg
            )
        )

    @application.post("/api/backtest")
    def start_backtest(req: BacktestRequestPayload) -> dict[str, str]:
        symbol = (req.symbol or "").strip()
        if not symbol:
            raise HTTPException(status_code=422, detail="symbol must be a non-empty string")

        eff_screener = (req.screener_id or req.strategy_id or "").strip()
        if not eff_screener:
            raise HTTPException(
                status_code=422,
                detail="screener_id (or legacy strategy_id) must be a non-empty string",
            )

        eff_exec = (req.execution_id or "DEFAULT_ATR").strip() or "DEFAULT_ATR"

        if (
            isinstance(req.initial_capital, bool)
            or not math.isfinite(float(req.initial_capital))
            or float(req.initial_capital) <= 0.0
        ):
            raise HTTPException(
                status_code=422, detail="initial_capital must be a finite number > 0"
            )

        eff_min_fee = req.min_broker_fee
        if eff_min_fee is not None:
            if (
                isinstance(eff_min_fee, bool)
                or not math.isfinite(float(eff_min_fee))
                or float(eff_min_fee) < 0.0
            ):
                raise HTTPException(
                    status_code=422, detail="min_broker_fee must be >= 0"
                )
            eff_min_fee = float(eff_min_fee)

        if req.commission_rate is not None:
            if (
                isinstance(req.commission_rate, bool)
                or not math.isfinite(float(req.commission_rate))
                or not (0.0 <= float(req.commission_rate) <= 0.1)
            ):
                raise HTTPException(
                    status_code=422, detail="commission_rate must be in [0, 0.1]"
                )
        if req.slippage is not None:
            if (
                isinstance(req.slippage, bool)
                or not math.isfinite(float(req.slippage))
                or not (0.0 <= float(req.slippage) <= 0.1)
            ):
                raise HTTPException(
                    status_code=422, detail="slippage must be in [0, 0.1]"
                )

        start_date = req.start_date.strip() if isinstance(req.start_date, str) else req.start_date
        end_date = req.end_date.strip() if isinstance(req.end_date, str) else req.end_date
        if start_date == "":
            start_date = None
        if end_date == "":
            end_date = None
        for label, d_val in (("start_date", start_date), ("end_date", end_date)):
            if d_val is not None:
                try:
                    datetime.strptime(d_val, "%Y-%m-%d")
                except ValueError as exc:
                    raise HTTPException(
                        status_code=422,
                        detail=f"{label} must be in YYYY-MM-DD format",
                    ) from exc
        if not start_date and req.start_time is not None:
            start_date = _epoch_to_date_str(req.start_time)
        if not end_date and req.end_time is not None:
            end_date = _epoch_to_date_str(req.end_time)
        if start_date and end_date and end_date < start_date:
            raise HTTPException(
                status_code=422, detail="end_date must be >= start_date"
            )

        cfg = core_config.get_config()
        replace_kwargs: dict[str, Any] = {}
        if req.commission_rate is not None:
            replace_kwargs["BROKER_FEE_RATE"] = float(req.commission_rate)
            if float(req.commission_rate) == 0.0 and eff_min_fee is None:
                eff_min_fee = 0.0
        if req.slippage is not None:
            replace_kwargs["SLIPPAGE_RATE"] = float(req.slippage)
        task_cfg = dataclasses.replace(cfg, **replace_kwargs) if replace_kwargs else cfg

        eff_screener_params = (
            req.screener_params if req.screener_params is not None else req.params
        )
        eff_exec_params = req.execution_params

        _ensure_plugins_synced()
        task_id = _TASK_MANAGER.create_task()
        auto_backfill = bool(req.auto_backfill)

        def _worker() -> None:
            try:
                if auto_backfill and (start_date or end_date):
                    sym_upper = symbol.upper()
                    is_port = sym_upper in ("ALL", "PORTFOLIO")
                    cov = data_manager.get_data_date_range(
                        db_path=task_cfg.DB_PATH,
                        stock_id=None if is_port else symbol,
                        config=task_cfg,
                    )
                    today_str = datetime.now(_TAIPEI_TZ).strftime("%Y-%m-%d")
                    eff_end = min(end_date or today_str, today_str)
                    if not is_port:
                        sym_min = cov.get("symbol_min_date")
                        sym_max = cov.get("symbol_max_date")
                        needs_start = bool(
                            start_date and (sym_min is None or start_date < sym_min)
                        )
                        needs_end = bool(sym_max is None or eff_end > sym_max)
                        if needs_start or needs_end:
                            bf_start = start_date or eff_end
                            if bf_start <= eff_end:
                                _TASK_MANAGER.append_log(
                                    task_id,
                                    f"[TWSE] Auto-backfilling {symbol} ({bf_start} ~ {eff_end})...",
                                )
                                try:
                                    data_manager.backfill_symbol_twse(
                                        symbol,
                                        bf_start,
                                        eff_end,
                                        db_path=task_cfg.DB_PATH,
                                        include_benchmark=True,
                                        sleep_sec=0.2,
                                        progress_cb=lambda m: _TASK_MANAGER.append_log(
                                            task_id, m
                                        ),
                                        config=task_cfg,
                                    )
                                except Exception as bf_exc:
                                    _TASK_MANAGER.append_log(
                                        task_id,
                                        f"[TWSE] Auto-backfill warning: {bf_exc}",
                                    )
                    else:
                        db_min = cov.get("min_date")
                        db_max = cov.get("max_date")
                        ranges_to_fetch: list[tuple[str, str]] = []
                        if start_date and (db_min is None or start_date < db_min):
                            r_end = min(eff_end, db_min) if db_min else eff_end
                            if start_date <= r_end:
                                ranges_to_fetch.append((start_date, r_end))
                        if db_max and eff_end > db_max:
                            if db_max <= eff_end:
                                ranges_to_fetch.append((db_max, eff_end))
                        for r_s, r_e in ranges_to_fetch:
                            _TASK_MANAGER.append_log(
                                task_id,
                                f"[TWSE] Auto-backfilling universe ({r_s} ~ {r_e})...",
                            )
                            try:
                                data_manager.backfill_twse(
                                    r_s,
                                    r_e,
                                    db_path=task_cfg.DB_PATH,
                                    sleep_sec=0.2,
                                    skip_existing=True,
                                    progress_cb=lambda m: _TASK_MANAGER.append_log(
                                        task_id, m
                                    ),
                                    config=task_cfg,
                                )
                            except Exception as bf_exc:
                                _TASK_MANAGER.append_log(
                                    task_id,
                                    f"[TWSE] Auto-backfill warning: {bf_exc}",
                                )

                parsed_ids = [
                    p.strip().upper() for p in eff_screener.split(",") if p.strip()
                ]
                is_exec_only = len(parsed_ids) == 1 and parsed_ids[0] in (
                    "NONE",
                    "EXECUTION_ONLY",
                )
                selected_screeners = (
                    []
                    if is_exec_only
                    else [plugins_registry.get_screener(sid) for sid in parsed_ids]
                )
                selected_exec = plugins_registry.get_execution(eff_exec)
                custom_specs: list[Any] = [
                    s
                    for s in selected_screeners
                    if not getattr(s, "is_builtin", False)
                ]
                if not getattr(selected_exec, "is_builtin", False):
                    custom_specs.append(selected_exec)

                if custom_specs:
                    custom_files_map: dict[str, None] = {}
                    missing_files: list[str] = []
                    for sp in custom_specs:
                        fp = str(getattr(sp, "file_path", "") or "").strip()
                        if not fp:
                            missing_files.append(f"{getattr(sp, 'name', '?')} (empty file_path)")
                            continue
                        p_obj = Path(fp)
                        if p_obj.is_symlink() or p_obj.parent.is_symlink():
                            raise PermissionError(
                                f"Symlink custom plugin path is forbidden: {fp}"
                            )
                        if not p_obj.is_file():
                            missing_files.append(f"{getattr(sp, 'name', '?')} ({fp})")
                            continue
                        custom_files_map[str(p_obj.resolve())] = None
                    if missing_files:
                        raise FileNotFoundError(
                            f"Custom plugin file(s) missing on disk: {', '.join(missing_files)}"
                        )
                    custom_files = list(custom_files_map.keys())
                    res = strategy_sandbox.run_backtest_isolated(
                        symbol=symbol,
                        screener_id=eff_screener,
                        execution_id=eff_exec,
                        start_date=start_date,
                        end_date=end_date,
                        initial_capital=float(req.initial_capital),
                        min_broker_fee=eff_min_fee,
                        screener_params=eff_screener_params,
                        execution_params=eff_exec_params,
                        db_path=task_cfg.DB_PATH,
                        progress_cb=lambda msg: _TASK_MANAGER.append_log(task_id, msg),
                        config=task_cfg,
                        timeout_sec=CUSTOM_BACKTEST_TIMEOUT_SEC,
                        plugins_dir=_get_plugins_dir(),
                        plugin_files=custom_files,
                    )
                else:
                    res = backtest_engine.run_backtest(
                        symbol=symbol,
                        screener_id=eff_screener,
                        execution_id=eff_exec,
                        start_date=start_date,
                        end_date=end_date,
                        initial_capital=float(req.initial_capital),
                        min_broker_fee=eff_min_fee,
                        screener_params=eff_screener_params,
                        execution_params=eff_exec_params,
                        db_path=task_cfg.DB_PATH,
                        progress_cb=lambda msg: _TASK_MANAGER.append_log(task_id, msg),
                        config=task_cfg,
                    )
                _TASK_MANAGER.complete(task_id, _sanitize_json(res))
            except (Exception, SystemExit) as exc:
                _TASK_MANAGER.fail(task_id, f"{type(exc).__name__}: {exc}")

        _TASK_MANAGER.submit(task_id, _worker)
        return {"status": "accepted", "taskId": task_id}

    @application.get("/api/tasks/progress")
    def get_task_progress(taskId: str | None = Query(default=None)) -> dict[str, Any]:
        if taskId is None or not taskId.strip():
            raise HTTPException(
                status_code=400, detail="Missing required query parameter: taskId"
            )
        state = _TASK_MANAGER.get(taskId.strip())
        if state is None:
            raise HTTPException(status_code=404, detail=f"Unknown taskId: {taskId}")
        return _sanitize_json(state)

    @application.post("/api/plugins/reload")
    def reload_plugins_endpoint() -> dict[str, Any]:
        global _LAST_PLUGINS_DIR
        target_dir = _get_plugins_dir()
        with _PLUGINS_SYNC_LOCK:
            res = plugins_registry.reload_plugins(plugins_dir=target_dir)
            _LAST_PLUGINS_DIR = target_dir

        raw_errors = res.get("errors", [])
        fmt_errors = [
            f"{e.get('file', '')}: {e.get('error', '')}".strip(": ")
            if isinstance(e, dict)
            else str(e)
            for e in raw_errors
        ]
        return {
            "status": "reloaded" if not fmt_errors else "partial",
            "plugins_dir": res.get("plugins_dir", str(target_dir)),
            "screeners": res.get("screeners", []),
            "executions": res.get("executions", []),
            "errors": fmt_errors,
        }

    @application.post("/api/data/sync")
    def sync_data_endpoint(req: DataSyncRequestPayload) -> dict[str, Any]:
        action = (req.action or "").strip().lower()
        if action not in ("pi_sync", "backfill"):
            raise HTTPException(
                status_code=422,
                detail="action must be 'pi_sync' or 'backfill'",
            )
        cfg = core_config.get_config()

        if action == "pi_sync":
            try:
                res = data_manager.sync_from_pi(
                    db_path=cfg.DB_PATH,
                    host=cfg.PI_HOST,
                    user=cfg.PI_USER,
                    remote_path=cfg.PI_DB_PATH,
                    remote_python=cfg.PI_PYTHON_BIN,
                    config=cfg,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except (subprocess.TimeoutExpired, OSError, RuntimeError) as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            return _sanitize_json(
                {
                    "status": "success",
                    "action": "pi_sync",
                    "rows": res.get("daily_quotes", 0),
                    "synced_at": datetime.now(timezone.utc).isoformat(),
                    **res,
                }
            )

        # backfill
        start_str = (req.start_date or "").strip()
        end_str = (req.end_date or start_str).strip()
        if not start_str:
            raise HTTPException(
                status_code=422, detail="start_date is required for backfill"
            )
        try:
            start_dt = datetime.strptime(start_str, "%Y-%m-%d").date()
            end_dt = datetime.strptime(end_str, "%Y-%m-%d").date()
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail="Dates must be in YYYY-MM-DD format"
            ) from exc
        if end_dt < start_dt:
            raise HTTPException(
                status_code=422, detail="end_date must be >= start_date"
            )

        req_sym = (req.symbol or "").strip().upper()
        if req_sym and req_sym not in ("ALL", "PORTFOLIO"):
            res = data_manager.backfill_symbol_twse(
                req_sym,
                start_str,
                end_str,
                db_path=cfg.DB_PATH,
                sleep_sec=0.2,
                config=cfg,
            )
        else:
            res = data_manager.backfill_twse(
                start_str,
                end_str,
                db_path=cfg.DB_PATH,
                sleep_sec=0.2,
                skip_existing=bool(req.skip_existing),
                config=cfg,
            )
        return _sanitize_json(
            {
                "status": "success",
                "action": "backfill",
                "rows": res.get("quotes_upserted", 0),
                "synced_at": datetime.now(timezone.utc).isoformat(),
                **res,
            }
        )

    @application.get("/api/strategies/content")
    def get_strategy_content(
        filename: str | None = Query(default=None),
    ) -> dict[str, str]:
        if filename is None:
            raise HTTPException(
                status_code=400, detail="Missing required query parameter: filename"
            )
        rel_path, target = _validate_plugin_rel_path(filename)
        if not target.is_file():
            raise HTTPException(
                status_code=404, detail=f"Strategy plugin file not found: {rel_path}"
            )
        try:
            content = target.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Unable to read strategy file as UTF-8: {exc}",
            ) from exc
        return {
            "status": "success",
            "filename": rel_path,
            "content": content,
        }

    @application.post("/api/strategies/save")
    def save_strategy_content(req: StrategySaveRequestPayload) -> dict[str, Any]:
        global _LAST_PLUGINS_DIR
        rel_path, target = _validate_plugin_rel_path(req.filename)
        if strategy_sandbox.is_builtin_plugin_path(rel_path):
            raise HTTPException(
                status_code=403,
                detail=f"Built-in strategy '{rel_path}' is read-only and cannot be overwritten",
            )
        if not isinstance(req.content, str) or not req.content.strip():
            raise HTTPException(
                status_code=422, detail="Strategy content must not be empty"
            )
        if "\x00" in req.content:
            raise HTTPException(
                status_code=422, detail="Strategy content must not contain null bytes"
            )

        layer = "execution" if rel_path.startswith("executions/") else "screener"
        ast_res = strategy_sandbox.validate_strategy_ast(
            req.content, layer=layer, check_entrypoint=True
        )
        if not ast_res.valid:
            collision = any(
                strategy_sandbox.is_reserved_or_builtin_plugin_id(n)
                for n in ast_res.plugin_names
            )
            raise HTTPException(
                status_code=403 if collision else 422,
                detail="; ".join(ast_res.errors),
            )

        val_res = strategy_sandbox.run_plugin_validation_subprocess(
            code=req.content,
            layer=layer,
            timeout_sec=CUSTOM_VALIDATION_TIMEOUT_SEC,
            config=core_config.get_config(),
        )
        if not val_res.get("passed"):
            detected_name = val_res.get("detected_name")
            is_collision = bool(val_res.get("built_in_collision")) or bool(
                detected_name
                and strategy_sandbox.is_reserved_or_builtin_plugin_id(str(detected_name))
            )
            errs = val_res.get("errors") or ["Strategy validation failed"]
            raise HTTPException(
                status_code=403 if is_collision else 422,
                detail="; ".join(str(e) for e in errs),
            )

        if target.exists() and target.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"Target plugin path '{rel_path}' is a directory",
            )
        if target.parent.exists() and not target.parent.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"Target parent path for '{rel_path}' is not a directory",
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(target.parent),
                prefix=f".{target.stem}_",
                suffix=".tmp",
                delete=False,
            ) as tmp_f:
                tmp_f.write(req.content)
                tmp_path = Path(tmp_f.name)
            os.chmod(tmp_path, 0o644)
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        target_dir = _get_plugins_dir()
        with _PLUGINS_SYNC_LOCK:
            reload_res = plugins_registry.reload_plugins(plugins_dir=target_dir)
            _LAST_PLUGINS_DIR = target_dir

        return {
            "status": "success",
            "message": f"Saved and reloaded {rel_path}",
            "filename": rel_path,
            "reload": reload_res,
        }

    @application.post("/api/ai/generate")
    def ai_generate_strategy(req: AiGenerateRequestPayload) -> dict[str, Any]:
        prompt = (req.prompt or "").strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="prompt must not be empty")
        layer = (req.layer or "").strip().lower()
        if layer not in ("screener", "execution"):
            raise HTTPException(
                status_code=422, detail="layer must be 'screener' or 'execution'"
            )

        cfg = core_config.get_config()

        if layer == "screener":
            contract_hint = (
                "Write a complete pure-Python tw_quant_system ScreenerPlugin module.\n"
                "Requirements:\n"
                "- `from plugins.registry import register_screener, ScreenResult`\n"
                "- Decorate `def evaluate(f, params=None):` with `@register_screener(name=..., display_name=..., regime='ANY', max_slots=2, description=...)`\n"
                "- `f` is a FeatureSnapshot with attributes: open, high, low, close, volume, value, ma5, ma10, ma20, ma20_slope, bias_ma5, bias_ma20, atr_14, cum_return_20d, std_20d, k_body_pct, upper_shadow_pct, high_10d, low_10d, high_20d, range_10d_pct, vol_ma5, vol_ma20, vol_ratio, avg_turnover_20d, foreign_buy_shares, trust_buy_shares, dealer_buy_shares, trust_buy_days_5d, trust_net_lots_5d, inst_buy_days_5d, inst_net_lots_5d, inst_today_lots, margin_balance, margin_change, margin_change_3d, margin_change_5d, z_A, z_B, z_C, market_bullish.\n"
                "- Return `ScreenResult(passed=bool(...), score=float(...), reason=str(...))`.\n"
                "- Return ONLY Python code (no explanations)."
            )
        else:
            contract_hint = (
                "Write a complete pure-Python tw_quant_system ExecutionPlugin module.\n"
                "Requirements:\n"
                "- `from plugins.registry import register_execution, ExecutionPlugin`\n"
                "- Decorate a subclass of `ExecutionPlugin` with `@register_execution(name=..., display_name=..., description=...)`\n"
                "- Implement `on_sizing(self, snapshot, equity, free_cash, config, params=None) -> dict` returning `order_lots` (int >= 0) and `stop_loss_price` (float).\n"
                "- Implement `on_entry_quote(self, trade, quote, config, params=None) -> dict` returning `{'action': 'FILL'|'SKIP'|'WAIT_PULLBACK', ...}`.\n"
                "- Implement `on_position_quote(self, trade, quote, indicators, config, params=None) -> dict` returning `{'action': 'HOLD'|'EXIT'|'ACTIVATE_BREAKEVEN'|'EXTEND_TIME_STOP', ...}`.\n"
                "- Return ONLY Python code (no explanations)."
            )

        gen_prompt = f"{contract_hint}\n\nUser request:\n{prompt}"

        attempts = 0
        last_code = ""
        last_errors: list[str] = []
        last_smoke_summary: dict[str, Any] | str = {}
        last_suggestion = _suggest_plugin_filename(None, layer)
        passed = False

        # Attempt 1 + at most 1 auto-repair retry (2 LLM calls max)
        for attempt in (1, 2):
            attempts = attempt
            call_prompt = (
                gen_prompt
                if attempt == 1
                else (
                    f"{contract_hint}\n\n"
                    f"The previous Python code failed automated AST/interface/smoke-backtest validation with error(s):\n"
                    f"{chr(10).join(last_errors)}\n\n"
                    f"Faulty code:\n```python\n{last_code}\n```\n\n"
                    f"Original user request:\n{prompt}\n\n"
                    "Fix the errors and return ONLY valid corrected Python code."
                )
            )
            raw_output = _invoke_llm(call_prompt, cfg)
            last_code = _strip_code_fences(raw_output)
            passed, last_errors, last_smoke_summary, last_suggestion = (
                _validate_generated_plugin(last_code, layer, cfg)
            )
            if passed:
                break

        summary_msg = (
            f"Generated and verified {layer} plugin ({last_suggestion}) in {attempts} attempt(s)."
            if passed
            else f"Generated {layer} plugin failed validation after {attempts} attempt(s)."
        )
        return _sanitize_json(
            {
                "status": "success" if passed else "validation_failed",
                "code": last_code,
                "filename_suggestion": last_suggestion,
                "summary": summary_msg,
                "validation": {
                    "passed": passed,
                    "attempts": attempts,
                    "smoke_test_summary": last_smoke_summary,
                    "errors": last_errors,
                },
            }
        )

    @application.post("/api/ai/diagnose")
    def ai_diagnose_backtest(req: AiDiagnoseRequestPayload) -> dict[str, Any]:
        if not req.backtest_result:
            raise HTTPException(
                status_code=422, detail="backtest_result must not be empty"
            )
        cfg = core_config.get_config()

        bt = req.backtest_result
        summary_ctx = {
            "screener_id": req.screener_id,
            "execution_id": req.execution_id,
            "metrics": bt.get("metrics"),
            "strategy_breakdown": bt.get("strategy_breakdown"),
            "exit_reason_breakdown": bt.get("exit_reason_breakdown"),
            "trades_sample": (bt.get("trades") or [])[:25],
        }
        diag_prompt = (
            "You are a quantitative Taiwan stock strategy doctor.\n"
            "Analyze the backtest summary and optional plugin code below, and reply with JSON containing:\n"
            '{"diagnosis": "...", "recommendations": ["...", "..."], "suggested_params": {}, "suggested_code": "..."}\n\n'
            f"Backtest Summary:\n{json.dumps(summary_ctx, ensure_ascii=False, default=str)}\n\n"
            f"Screener Code:\n{req.strategy_code or '(not provided)'}\n\n"
            f"Execution Code:\n{req.execution_code or '(not provided)'}\n"
        )
        raw_text = _invoke_llm(diag_prompt, cfg).strip()
        cleaned = _strip_code_fences(raw_text).strip()

        parsed: dict[str, Any] | None = None
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                parsed = obj
        except Exception:
            parsed = None

        if parsed is not None:
            diagnosis = str(parsed.get("diagnosis") or raw_text)
            recs_raw = parsed.get("recommendations")
            recommendations = (
                [str(r) for r in recs_raw if str(r).strip()]
                if isinstance(recs_raw, list)
                else ([str(recs_raw)] if recs_raw else [])
            )
            suggested_params = parsed.get("suggested_params")
            suggested_code = parsed.get("suggested_code")
        else:
            diagnosis = raw_text or "No diagnosis returned."
            recommendations = [
                line.lstrip("-*• ").strip()
                for line in raw_text.splitlines()
                if line.strip().startswith(("-", "*", "•"))
            ]
            suggested_params = None
            suggested_code = None

        return _sanitize_json(
            {
                "status": "success",
                "diagnosis": diagnosis,
                "recommendations": recommendations,
                "suggested_params": suggested_params,
                "suggested_code": suggested_code,
            }
        )

    def _serialize_settings(cfg: core_config.Config) -> dict[str, Any]:
        eff_provider, eff_key, eff_model, eff_base = _resolve_effective_ai(cfg)
        return _sanitize_json(
            {
                "ai_provider": eff_provider,
                "ai_model": eff_model,
                "ai_base_url": eff_base,
                "has_ai_api_key": bool(eff_key),
                "ai_api_key_preview": _mask_secret(eff_key),
                "has_discord_webhook": bool((cfg.DISCORD_WEBHOOK_URL or "").strip()),
                "discord_webhook_url_preview": _mask_secret(cfg.DISCORD_WEBHOOK_URL),
                "initial_capital": cfg.INITIAL_CAPITAL,
                "max_positions": cfg.MAX_CONCURRENT_POSITIONS,
                "risk_per_trade_pct": cfg.RISK_PER_TRADE_PCT,
                "remote_deploy_enabled": cfg.REMOTE_DEPLOY_ENABLED,
                "pi_host": cfg.PI_HOST,
                "pi_user": cfg.PI_USER,
                "pi_stock_dir": cfg.PI_STOCK_DIR,
                "settings_file": str(core_config.get_user_settings_path(cfg)),
            }
        )

    @application.get("/api/settings")
    def get_settings_endpoint() -> dict[str, Any]:
        cfg = core_config.get_config()
        return _serialize_settings(cfg)

    @application.post("/api/settings")
    def update_settings_endpoint(req: SettingsUpdatePayload) -> dict[str, Any]:
        cfg = core_config.get_config()
        settings_path = core_config.get_user_settings_path(cfg)
        current = core_config.load_user_settings(settings_path)
        updates = req.model_dump(exclude_none=True)
        for k, v in updates.items():
            if isinstance(v, str):
                current[k] = v.strip()
            else:
                current[k] = v
        core_config.save_user_settings(settings_path, current)
        new_cfg = core_config.reload_config()
        return _serialize_settings(new_cfg)

    @application.post("/api/settings/test-ai")
    def test_ai_connection_endpoint(req: TestAiConnectionPayload) -> dict[str, Any]:
        cfg = core_config.get_config()
        eff_provider, _, eff_model, _ = _resolve_effective_ai(
            cfg,
            provider=req.ai_provider,
            api_key=req.ai_api_key,
            model=req.ai_model,
            base_url=req.ai_base_url,
        )
        reply = _invoke_llm(
            "Reply with exactly OK.",
            cfg,
            provider=req.ai_provider,
            api_key=req.ai_api_key,
            model=req.ai_model,
            base_url=req.ai_base_url,
        )
        return _sanitize_json(
            {
                "status": "ok",
                "provider": eff_provider,
                "model": eff_model,
                "reply": reply.strip()[:120],
            }
        )

    @application.get("/api/live/overview")
    def get_live_overview() -> Any:
        cfg = core_config.get_config()
        if not (cfg.PI_HOST or "").strip() or not (cfg.PI_USER or "").strip() or not (cfg.PI_DB_PATH or "").strip():
            return JSONResponse(
                status_code=400,
                content={
                    "status": "unconfigured",
                    "detail": "Remote host is not configured. Enable Remote Deploy in Settings to monitor a live Raspberry Pi or VPS.",
                },
            )
        pi_db = cfg.PI_DB_PATH
        pi_py = cfg.PI_PYTHON_BIN
        ssh_target = f"{cfg.PI_USER}@{cfg.PI_HOST}"

        remote_script = (
            "import json, math, sqlite3\n"
            f"db_path = {pi_db!r}\n"
            "conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True, timeout=5.0)\n"
            "conn.row_factory = sqlite3.Row\n"
            "try:\n"
            "    acc_row = conn.execute('SELECT * FROM account WHERE id = 1').fetchone()\n"
            "    initial_cash = float(acc_row['initial_cash']) if acc_row and acc_row['initial_cash'] is not None else 1000000.0\n"
            "    available_cash = float(acc_row['available_cash']) if acc_row and acc_row['available_cash'] is not None else initial_cash\n"
            "    updated_at = str(acc_row['updated_at']) if acc_row and acc_row['updated_at'] is not None else ''\n"
            "    holding_rows = conn.execute(\"SELECT * FROM trades WHERE status = 'HOLDING' ORDER BY id DESC\").fetchall()\n"
            "    queue_rows = conn.execute(\"SELECT * FROM trades WHERE status IN ('APPROVED', 'WAITING_PULLBACK', 'PENDING') ORDER BY id DESC\").fetchall()\n"
            "    closed_rows = conn.execute(\"SELECT * FROM trades WHERE status = 'CLOSED' ORDER BY id DESC\").fetchall()\n"
            "    positions = []\n"
            "    holdings_mv = 0.0\n"
            "    for r in holding_rows:\n"
            "        sid = str(r['stock_id'])\n"
            "        lots = int(r['order_lots'] or 0)\n"
            "        entry = float(r['entry_price']) if r['entry_price'] is not None else None\n"
            "        q_row = conn.execute('SELECT close FROM daily_quotes WHERE stock_id = ? AND close IS NOT NULL AND close > 0 ORDER BY date DESC LIMIT 1', (sid,)).fetchone()\n"
            "        q_close = float(q_row['close']) if q_row and q_row['close'] is not None else None\n"
            "        live_p = q_close if (q_close is not None and math.isfinite(q_close) and q_close > 0) else entry\n"
            "        unrealized = ((live_p - entry) * lots * 1000.0) if (live_p is not None and entry is not None and lots > 0) else 0.0\n"
            "        ret_pct = ((live_p - entry) / entry) if (live_p is not None and entry and entry > 0) else 0.0\n"
            "        if live_p is not None and lots > 0:\n"
            "            holdings_mv += live_p * lots * 1000.0\n"
            "        positions.append({\n"
            "            'id': r['id'], 'stock_id': sid, 'symbol': sid, 'status': 'HOLDING',\n"
            "            'strategy_type': r['strategy_type'], 'entry_date': r['entry_date'],\n"
            "            'entry_price': entry, 'live_price': live_p,\n"
            "            'stop_loss_price': float(r['stop_loss_price']) if r['stop_loss_price'] is not None else None,\n"
            "            'order_lots': lots, 'unrealized_pnl': round(unrealized, 2), 'return_pct': round(ret_pct, 6),\n"
            "            'reason': r['reason'] if 'reason' in r.keys() else None,\n"
            "        })\n"
            "    queue = []\n"
            "    committed_cash = 0.0\n"
            "    for r in queue_rows:\n"
            "        lots = int(r['order_lots'] or 0)\n"
            "        ref_p = float(r['ref_price']) if r['ref_price'] is not None else 0.0\n"
            "        if r['status'] in ('APPROVED', 'WAITING_PULLBACK') and lots > 0 and ref_p > 0:\n"
            "            committed_cash += ref_p * lots * 1000.0\n"
            "        queue.append({\n"
            "            'id': r['id'], 'stock_id': str(r['stock_id']), 'symbol': str(r['stock_id']),\n"
            "            'status': r['status'], 'strategy_type': r['strategy_type'],\n"
            "            'trigger_date': r['trigger_date'],\n"
            "            'ref_price': float(r['ref_price']) if r['ref_price'] is not None else None,\n"
            "            'stop_loss_price': float(r['stop_loss_price']) if r['stop_loss_price'] is not None else None,\n"
            "            'order_lots': lots, 'reason': r['reason'] if 'reason' in r.keys() else None,\n"
            "        })\n"
            "    wins = 0\n"
            "    gross_profit = 0.0\n"
            "    gross_loss = 0.0\n"
            "    total_net_pnl = 0.0\n"
            "    exit_reasons = {}\n"
            "    for r in closed_rows:\n"
            "        pnl = float(r['net_pnl']) if r['net_pnl'] is not None else 0.0\n"
            "        total_net_pnl += pnl\n"
            "        if pnl > 0:\n"
            "            wins += 1\n"
            "            gross_profit += pnl\n"
            "        elif pnl < 0:\n"
            "            gross_loss += abs(pnl)\n"
            "        er = str(r['exit_reason'] or 'UNKNOWN')\n"
            "        exit_reasons[er] = exit_reasons.get(er, 0) + 1\n"
            "    total_closed = len(closed_rows)\n"
            "    win_rate = (wins / total_closed) if total_closed > 0 else 0.0\n"
            "    pf = (gross_profit / gross_loss) if gross_loss > 0 else (99.9 if gross_profit > 0 else 0.0)\n"
            "    max_slots = 5\n"
            "    active_count = len(positions) + len(queue)\n"
            "    out = {\n"
            "        'status': 'online',\n"
            "        'account': {\n"
            "            'initial_cash': initial_cash,\n"
            "            'available_cash': available_cash,\n"
            "            'committed_cash': round(committed_cash, 2),\n"
            "            'free_cash': round(max(0.0, available_cash - committed_cash), 2),\n"
            "            'total_equity': round(available_cash + holdings_mv, 2),\n"
            "            'open_slots': max(0, max_slots - active_count),\n"
            "            'used_slots': active_count,\n"
            "            'max_slots': max_slots,\n"
            "            'updated_at': updated_at,\n"
            "        },\n"
            "        'positions': positions,\n"
            "        'queue': queue,\n"
            "        'stats': {\n"
            "            'total_closed': total_closed,\n"
            "            'wins': wins,\n"
            "            'win_rate': round(win_rate, 4),\n"
            "            'profit_factor': round(pf, 4),\n"
            "            'total_net_pnl': round(total_net_pnl, 2),\n"
            "            'exit_reason_breakdown': exit_reasons,\n"
            "        },\n"
            "    }\n"
            "    print(json.dumps(out))\n"
            "finally:\n"
            "    conn.close()\n"
        )
        remote_cmd = f"{shlex.quote(pi_py)} -c {shlex.quote(remote_script)}"
        try:
            proc = subprocess.run(
                [
                    "ssh",
                    "-T",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=5",
                    ssh_target,
                    remote_cmd,
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "offline",
                    "error": f"SSH connection error: {exc}",
                    "account": {},
                    "positions": [],
                    "queue": [],
                    "stats": {},
                },
            )

        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "").strip()
            return JSONResponse(
                status_code=503,
                content={
                    "status": "offline",
                    "error": err_msg or f"Pi unreachable (exit={proc.returncode})",
                    "account": {},
                    "positions": [],
                    "queue": [],
                    "stats": {},
                },
            )

        try:
            payload = json.loads((proc.stdout or "").strip())
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "offline",
                    "error": f"Invalid overview payload from Pi: {exc}",
                    "account": {},
                    "positions": [],
                    "queue": [],
                    "stats": {},
                },
            )

        return _sanitize_json(payload)

    @application.post("/api/deploy")
    def deploy_endpoint(req: DeployRequestPayload) -> JSONResponse:
        status_code, payload = execute_deploy(
            screener_ids=req.screener_ids,
            execution_id=req.execution_id,
            dry_run=req.dry_run,
            force_restart=req.force_restart,
        )
        return JSONResponse(status_code=status_code, content=_sanitize_json(payload))

    return application


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)

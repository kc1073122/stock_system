"""Standalone `tw-quant-mcp` stdio MCP server for tw_quant_system.

Design invariants:
- Official `mcp` SDK (`MCPServer("tw-quant-mcp")` with `FastMCP` fallback) over `stdio`.
- Zero `web` or `web.server` imports; zero `.env`, DB, or SSH side effects on import.
- Wraps core/plugin/deploy execution in `contextlib.redirect_stdout(sys.stderr)` so
  `stdout` emits strictly valid JSON-RPC frames.
- Exposes strictly 5 non-overlapping tools:
  `run_backtest`, `list_plugins`, `get_plugin_details`, `query_local_db`, `deploy_to_pi`.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
import shlex
import sqlite3
import subprocess
import sys
from datetime import datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

REPO_ROOT: Path = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover
    from mcp.server.fastmcp import FastMCP as MCPServer

from core.backtest_engine import run_backtest as _core_run_backtest
from core.config import Config, reload_config
from plugins.registry import (
    get_execution,
    get_screener,
    list_executions,
    list_screeners,
)

mcp = MCPServer("tw-quant-mcp")

_TAIPEI_TZ = ZoneInfo("Asia/Taipei")
_ALLOWED_PRAGMAS = frozenset(
    {
        "table_info",
        "index_list",
        "index_info",
        "foreign_key_list",
        "table_list",
        "database_list",
    }
)
_FORBIDDEN_WRITE_KW_RE = re.compile(
    r"\b(?:DELETE|INSERT|UPDATE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|"
    r"VACUUM|REINDEX|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE)\b",
    re.IGNORECASE,
)


def _get_runtime_config() -> Config:
    """Resolve current configuration dynamically so env overrides always take effect."""
    return reload_config()


def is_twse_trading_hours(now: datetime | None = None) -> bool:
    """Return True if `now` falls within TWSE trading hours (08:50-13:35 Asia/Taipei Mon-Fri)."""
    if now is None:
        dt = datetime.now(_TAIPEI_TZ)
    elif now.tzinfo is None:
        dt = now.replace(tzinfo=_TAIPEI_TZ)
    else:
        dt = now.astimezone(_TAIPEI_TZ)

    if dt.weekday() >= 5:
        return False
    current_t = dt.time()
    return time(8, 50) <= current_t <= time(13, 35)


_is_twse_trading_hours = is_twse_trading_hours
_ORIG_TRADING_HOURS_FN = is_twse_trading_hours


def _check_trading_hours() -> bool:
    """Check either public or private trading-hours hook so monkeypatching either works."""
    if _is_twse_trading_hours is not _ORIG_TRADING_HOURS_FN:
        return bool(_is_twse_trading_hours())
    return bool(is_twse_trading_hours())


def _strip_comments_and_quotes(sql: str) -> tuple[str, str]:
    """Strip SQL comments outside string literals and return `(clean_sql, outside_quote_sql)`."""
    n = len(sql)
    i = 0
    clean_chars: list[str] = []
    outside_chars: list[str] = []

    while i < n:
        ch = sql[i]
        # Single-quoted or double-quoted SQL literal/identifier
        if ch in ("'", '"'):
            quote = ch
            clean_chars.append(ch)
            outside_chars.append(" ")
            i += 1
            closed = False
            while i < n:
                c = sql[i]
                clean_chars.append(c)
                if c == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        clean_chars.append(sql[i + 1])
                        i += 2
                        continue
                    closed = True
                    i += 1
                    break
                i += 1
            if not closed:
                raise ValueError("Unclosed SQL quote literal")
            continue

        # Line comment: -- ... \n
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            clean_chars.append(" ")
            outside_chars.append(" ")
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end_idx = sql.find("*/", i + 2)
            if end_idx == -1:
                raise ValueError("Unclosed SQL block comment")
            i = end_idx + 2
            clean_chars.append(" ")
            outside_chars.append(" ")
            continue

        clean_chars.append(ch)
        outside_chars.append(ch)
        i += 1

    return "".join(clean_chars).strip(), "".join(outside_chars).strip()


def _validate_readonly_sql(sql: str) -> str:
    """Validate SQL is a single read-only SELECT/WITH/EXPLAIN or safe inspection PRAGMA."""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL query must be a non-empty string")

    clean_sql, outside_sql = _strip_comments_and_quotes(sql)
    if clean_sql.endswith(";"):
        clean_sql = clean_sql[:-1].strip()
    if outside_sql.endswith(";"):
        outside_sql = outside_sql[:-1].strip()

    if ";" in outside_sql:
        raise ValueError("Multiple SQL statements are forbidden")

    if not clean_sql:
        raise ValueError("Empty SQL query after stripping comments")

    first_match = re.match(r"^([A-Za-z_]+)\b", clean_sql)
    if not first_match:
        raise ValueError("Invalid SQL statement")

    kw = first_match.group(1).upper()
    if kw == "PRAGMA":
        if "=" in outside_sql:
            raise ValueError("Forbidden PRAGMA assignment; read-only queries only")
        pragma_match = re.match(r"^PRAGMA\s+([A-Za-z_]+)\b", clean_sql, re.IGNORECASE)
        if not pragma_match or pragma_match.group(1).lower() not in _ALLOWED_PRAGMAS:
            raise ValueError(
                "Forbidden PRAGMA operation; only read-only inspection PRAGMAs are allowed"
            )
        return clean_sql

    if kw not in ("SELECT", "WITH", "EXPLAIN"):
        raise ValueError(f"Only read-only SELECT/WITH/EXPLAIN queries are allowed (got {kw})")

    if _FORBIDDEN_WRITE_KW_RE.search(outside_sql):
        raise ValueError("Forbidden write or transaction keyword in read-only SQL query")

    return clean_sql


def _sanitize_json(value: Any) -> Any:
    """Recursively convert NaN/Inf, Path, and numpy scalars to RFC-8259 JSON-safe primitives."""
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


def _err_json(message: str, **extra: Any) -> str:
    payload: dict[str, Any] = {"status": "error", "error": message}
    payload.update(extra)
    return json.dumps(_sanitize_json(payload), ensure_ascii=False, allow_nan=False, indent=2)


@mcp.tool()
def run_backtest(
    symbol: str = "ALL",
    screener_id: str = "MOMENTUM",
    execution_id: str = "DEFAULT_ATR",
    start_date: str | None = None,
    end_date: str | None = None,
    initial_capital: float = 1_000_000.0,
    min_broker_fee: float | None = None,
    screener_params: dict[str, Any] | None = None,
    execution_params: dict[str, Any] | None = None,
) -> str:
    """Run a strict T+1 single-symbol or cross-sectional portfolio backtest in tw_quant_system."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            cfg = _get_runtime_config()
            result = _core_run_backtest(
                symbol=symbol,
                screener_id=screener_id,
                execution_id=execution_id,
                start_date=start_date,
                end_date=end_date,
                initial_capital=initial_capital,
                min_broker_fee=min_broker_fee,
                screener_params=screener_params,
                execution_params=execution_params,
                db_path=cfg.DB_PATH,
                config=cfg,
            )
            return json.dumps(
                _sanitize_json(result),
                ensure_ascii=False,
                allow_nan=False,
                default=str,
            )
    except Exception as exc:
        return _err_json(f"{type(exc).__name__}: {exc}")


@mcp.tool()
def list_plugins(plugin_type: str | None = None) -> str:
    """List available Screener and Execution plugins with metadata and parameter schemas."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            pt = plugin_type.strip().lower() if isinstance(plugin_type, str) and plugin_type.strip() else None
            if pt not in (None, "screener", "screeners", "execution", "executions"):
                return _err_json(
                    f"Invalid plugin_type {plugin_type!r}; expected 'screener', 'execution', or None"
                )

            screeners = (
                [s.to_dict() for s in list_screeners()]
                if pt in (None, "screener", "screeners")
                else []
            )
            executions = (
                [e.to_dict() for e in list_executions()]
                if pt in (None, "execution", "executions")
                else []
            )
            return json.dumps(
                _sanitize_json(
                    {
                        "status": "success",
                        "screeners": screeners,
                        "executions": executions,
                        "total": len(screeners) + len(executions),
                    }
                ),
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
    except Exception as exc:
        return _err_json(f"{type(exc).__name__}: {exc}")


@mcp.tool()
def get_plugin_details(plugin_id: str, plugin_type: str | None = None) -> str:
    """Inspect metadata, parameter schema, and Python source code for a screener or execution plugin."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if not isinstance(plugin_id, str) or not plugin_id.strip():
                return _err_json("plugin_id must be a non-empty string")

            pt = plugin_type.strip().lower() if isinstance(plugin_type, str) and plugin_type.strip() else None
            if pt not in (None, "screener", "screeners", "execution", "executions"):
                return _err_json(
                    f"Invalid plugin_type {plugin_type!r}; expected 'screener', 'execution', or None"
                )

            spec: Any = None
            if pt in (None, "screener", "screeners"):
                try:
                    spec = get_screener(plugin_id)
                except KeyError:
                    if pt in ("screener", "screeners"):
                        raise

            if spec is None and pt in (None, "execution", "executions"):
                spec = get_execution(plugin_id)

            spec_dict = spec.to_dict()
            source_code = ""
            file_path = spec_dict.get("file_path")
            if file_path and Path(file_path).is_file():
                source_code = Path(file_path).read_text(encoding="utf-8")

            return json.dumps(
                _sanitize_json(
                    {
                        "status": "success",
                        "plugin": spec_dict,
                        "source_code": source_code,
                    }
                ),
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
    except Exception as exc:
        return _err_json(f"{type(exc).__name__}: {exc}")


@mcp.tool()
def query_local_db(sql: str, limit: int = 100) -> str:
    """Execute a strictly read-only SQL query against the local tw_quant_system SQLite database."""
    conn: sqlite3.Connection | None = None
    try:
        with contextlib.redirect_stdout(sys.stderr):
            clean_sql = _validate_readonly_sql(sql)
            cfg = _get_runtime_config()
            db_path = Path(cfg.DB_PATH)
            if not db_path.exists():
                return _err_json(f"Local database does not exist: {db_path}")

            eff_limit = max(1, min(int(limit), 1000))
            conn = sqlite3.connect(
                f"file:{db_path.resolve()}?mode=ro",
                uri=True,
                timeout=cfg.DB_TIMEOUT,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON;")
            cur = conn.execute(clean_sql)
            raw_rows = cur.fetchmany(eff_limit)
            rows = [dict(r) for r in raw_rows]
            return json.dumps(
                _sanitize_json(
                    {
                        "status": "success",
                        "db_path": str(db_path),
                        "row_count": len(rows),
                        "rows": rows,
                    }
                ),
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
                default=str,
            )
    except Exception as exc:
        return _err_json(f"{type(exc).__name__}: {exc}")
    finally:
        if conn is not None:
            conn.close()


def _normalize_screener_list(screener_ids: list[str] | str | None) -> list[str]:
    if screener_ids is None:
        return ["MOMENTUM"]
    if isinstance(screener_ids, str):
        items = [part.strip() for part in screener_ids.split(",") if part.strip()]
    else:
        items = [str(part).strip() for part in screener_ids if str(part).strip()]
    if not items:
        raise ValueError("screener_ids must contain at least one screener ID")
    return items


def _validate_plugin_source_path(spec: Any, layer: str) -> Path:
    fp = str(getattr(spec, "file_path", "") or "").strip()
    if not fp:
        raise ValueError(f"{layer} plugin {getattr(spec, 'name', '')!r} has an empty file_path")
    p = Path(fp).resolve()
    if not p.is_file():
        raise ValueError(
            f"{layer} plugin {getattr(spec, 'name', '')!r} source file does not exist or is not a regular file: {p}"
        )
    return p


def _build_scoped_manifest(screener_specs: list[Any], exec_spec: Any) -> list[str]:
    rel_paths: list[str] = []

    core_dir = REPO_ROOT / "core"
    for py_file in sorted(core_dir.glob("*.py")):
        rel_paths.append(py_file.relative_to(REPO_ROOT).as_posix())

    for fixed in (
        REPO_ROOT / "plugins" / "__init__.py",
        REPO_ROOT / "plugins" / "registry.py",
        REPO_ROOT / "plugins" / "screeners" / "__init__.py",
        REPO_ROOT / "plugins" / "executions" / "__init__.py",
    ):
        if fixed.is_file():
            rel_paths.append(fixed.relative_to(REPO_ROOT).as_posix())

    tagged_specs: list[tuple[Any, str]] = [
        *[(s, "screener") for s in screener_specs],
        (exec_spec, "execution"),
    ]
    for spec, layer in tagged_specs:
        p = _validate_plugin_source_path(spec, layer)
        try:
            rel_paths.append(p.relative_to(REPO_ROOT).as_posix())
        except ValueError:
            # External custom plugin outside REPO_ROOT; stage into plugins/ subpackage
            sub = "screeners" if layer == "screener" else "executions"
            rel_paths.append(f"plugins/{sub}/{p.name}")

    # Deduplicate preserving order
    return list(dict.fromkeys(rel_paths))


def _resolve_local_source_map(
    screener_specs: list[Any], exec_spec: Any, rel_manifest: list[str]
) -> dict[str, Path]:
    src_map: dict[str, Path] = {}
    for rel in rel_manifest:
        candidate = REPO_ROOT / rel
        if candidate.is_file():
            src_map[rel] = candidate

    tagged_specs: list[tuple[Any, str]] = [
        *[(s, "screener") for s in screener_specs],
        (exec_spec, "execution"),
    ]
    for spec, layer in tagged_specs:
        p = _validate_plugin_source_path(spec, layer)
        try:
            rel = p.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            sub = "screeners" if layer == "screener" else "executions"
            rel = f"plugins/{sub}/{p.name}"
        src_map[rel] = p
    return src_map


def _run_ssh(ssh_target: str, remote_cmd: str, *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", ssh_target, remote_cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _rollback_from_backup(
    ssh_target: str,
    pi_dir: str,
    backup_dir: str,
    rel_manifest: list[str],
) -> bool:
    if not rel_manifest:
        return True
    quoted_files = " ".join(shlex.quote(rel) for rel in rel_manifest)
    restore_cmd = (
        f"rb_ok=0; "
        f"for f in {quoted_files}; do "
        f"if [ -f {shlex.quote(backup_dir)}/\"$f\" ]; then "
        f"mkdir -p {shlex.quote(pi_dir)}/\"$(dirname \"$f\")\" && "
        f"cp -p {shlex.quote(backup_dir)}/\"$f\" {shlex.quote(pi_dir)}/\"$f\" || rb_ok=1; "
        f"else rm -f {shlex.quote(pi_dir)}/\"$f\" || rb_ok=1; fi; "
        f"done; exit $rb_ok"
    )
    try:
        rb_res = _run_ssh(ssh_target, restore_cmd, timeout=30)
        return rb_res.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


@mcp.tool()
def deploy_to_pi(
    screener_ids: list[str] | None = None,
    execution_id: str = "DEFAULT_ATR",
    dry_run: bool = True,
    force_restart: bool = False,
) -> str:
    """Safely validate and deploy selected screener/execution plugins to Raspberry Pi (dry_run=True by default)."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            cfg = _get_runtime_config()
            norm_screeners = _normalize_screener_list(screener_ids)
            screener_specs = [get_screener(sid) for sid in norm_screeners]
            exec_spec = get_execution(execution_id)

            canonical_screeners = [s.name for s in screener_specs]
            canonical_exec = exec_spec.name
            rel_manifest = _build_scoped_manifest(screener_specs, exec_spec)
            in_trading_hours = _check_trading_hours()

            pi_target = f"{cfg.PI_USER}@{cfg.PI_HOST}"
            pi_dir = cfg.PI_STOCK_DIR.rstrip("/")

            if dry_run:
                return json.dumps(
                    {
                        "status": "dry_run",
                        "dry_run": True,
                        "deployed": False,
                        "trading_hours_active": in_trading_hours,
                        "force_restart": bool(force_restart),
                        "pi_target": f"{pi_target}:{pi_dir}",
                        "screener_ids": canonical_screeners,
                        "execution_id": canonical_exec,
                        "manifest": rel_manifest,
                    },
                    ensure_ascii=False,
                    indent=2,
                )

            if in_trading_hours and not force_restart:
                return json.dumps(
                    {
                        "status": "blocked",
                        "blocked": True,
                        "deployed": False,
                        "dry_run": False,
                        "trading_hours_active": True,
                        "reason": (
                            "Deployment blocked during TWSE trading hours "
                            "(08:50-13:35 Asia/Taipei Mon-Fri). Set force_restart=True to override."
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                )

            # 1. Pre-deploy pytest gate (use --ignore-glob=*/e2e so mock_pi_env intercepts cleanly)
            pytest_res = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--ignore-glob=*/e2e"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            if pytest_res.returncode != 0:
                return _err_json(
                    "Pre-deploy pytest gate failed",
                    deployed=False,
                    output=(pytest_res.stdout + "\n" + pytest_res.stderr).strip()[-1000:],
                )

            # 2. Timestamped backup on Pi
            ts = datetime.now(_TAIPEI_TZ).strftime("%Y%m%d_%H%M%S")
            backup_dir = f"{pi_dir}/.backups/{ts}"
            quoted_files = " ".join(shlex.quote(rel) for rel in rel_manifest)
            backup_cmd = (
                f"mkdir -p {shlex.quote(backup_dir)} && "
                f"for f in {quoted_files}; do "
                f"if [ -f {shlex.quote(pi_dir)}/\"$f\" ]; then "
                f"mkdir -p {shlex.quote(backup_dir)}/\"$(dirname \"$f\")\" && "
                f"cp -p {shlex.quote(pi_dir)}/\"$f\" {shlex.quote(backup_dir)}/\"$f\"; "
                f"fi; done"
            )
            bkp_res = _run_ssh(pi_target, backup_cmd, timeout=30)
            if bkp_res.returncode != 0:
                return _err_json(
                    f"Failed to create Pi backup directory {backup_dir}: {bkp_res.stderr.strip()}",
                    deployed=False,
                )

            # 3. Scoped SCP transfer
            src_map = _resolve_local_source_map(screener_specs, exec_spec, rel_manifest)
            parent_dirs = sorted(
                {f"{pi_dir}/{Path(rel).parent.as_posix()}" for rel in rel_manifest}
            )
            mkdir_cmd = "mkdir -p " + " ".join(shlex.quote(d) for d in parent_dirs)
            mkdir_res = _run_ssh(pi_target, mkdir_cmd, timeout=30)
            if mkdir_res.returncode != 0:
                rolled_back = _rollback_from_backup(pi_target, pi_dir, backup_dir, rel_manifest)
                return _err_json(
                    f"Failed to prepare Pi directories: {mkdir_res.stderr.strip()}"
                    + ("" if rolled_back else "; rollback also failed"),
                    deployed=False,
                    rolled_back=rolled_back,
                    backup_dir=backup_dir,
                )

            copied_files: list[str] = []
            for rel in rel_manifest:
                local_file = src_map.get(rel)
                if local_file is None or not local_file.is_file():
                    rolled_back = _rollback_from_backup(pi_target, pi_dir, backup_dir, rel_manifest)
                    return _err_json(
                        f"Missing local source file for {rel}"
                        + ("" if rolled_back else "; rollback also failed"),
                        deployed=False,
                        rolled_back=rolled_back,
                        backup_dir=backup_dir,
                    )
                remote_dst = f"{pi_target}:{pi_dir}/{rel}"
                try:
                    scp_res = subprocess.run(
                        ["scp", "-o", "BatchMode=yes", str(local_file), remote_dst],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                except (subprocess.TimeoutExpired, OSError) as exc:
                    rolled_back = _rollback_from_backup(pi_target, pi_dir, backup_dir, rel_manifest)
                    return _err_json(
                        f"SCP error for {rel}: {exc}"
                        + ("" if rolled_back else "; rollback also failed"),
                        deployed=False,
                        rolled_back=rolled_back,
                        backup_dir=backup_dir,
                    )
                if scp_res.returncode != 0:
                    rolled_back = _rollback_from_backup(pi_target, pi_dir, backup_dir, rel_manifest)
                    return _err_json(
                        f"SCP failed for {rel}: {scp_res.stderr.strip()}"
                        + ("" if rolled_back else "; rollback also failed"),
                        deployed=False,
                        rolled_back=rolled_back,
                        backup_dir=backup_dir,
                    )
                copied_files.append(rel)

            # 4. Separate SSH call for post-deploy health check; rollback on failure
            health_cmd = (
                f"systemctl is-active stock-bot.service && "
                f"cd {shlex.quote(pi_dir)} && {shlex.quote(cfg.PI_PYTHON_BIN)} -c 'import core, plugins'"
            )
            try:
                health_res = _run_ssh(pi_target, health_cmd, timeout=30)
            except (subprocess.TimeoutExpired, OSError) as exc:
                rolled_back = _rollback_from_backup(pi_target, pi_dir, backup_dir, rel_manifest)
                msg = (
                    f"Post-deploy health check error ({exc}); rolled back from {backup_dir}"
                    if rolled_back
                    else f"Post-deploy health check error ({exc}); rollback from {backup_dir} also failed"
                )
                return _err_json(
                    msg,
                    deployed=False,
                    rolled_back=rolled_back,
                    backup_dir=backup_dir,
                )
            if health_res.returncode != 0:
                rolled_back = _rollback_from_backup(pi_target, pi_dir, backup_dir, rel_manifest)
                msg = (
                    f"Post-deploy health check failed; rolled back from {backup_dir}"
                    if rolled_back
                    else f"Post-deploy health check failed; rollback from {backup_dir} also failed"
                )
                return _err_json(
                    msg,
                    deployed=False,
                    rolled_back=rolled_back,
                    backup_dir=backup_dir,
                    health_output=(health_res.stdout + "\n" + health_res.stderr).strip(),
                )

            # 5. Best-effort Discord deploy alert (non-fatal)
            try:
                from bot.discord_bot import format_deploy_alert, send_notification

                if (cfg.DISCORD_BOT_TOKEN and cfg.DISCORD_CHANNEL_ID) or cfg.DISCORD_WEBHOOK_URL:
                    msg = format_deploy_alert(
                        canonical_screeners,
                        canonical_exec,
                        status="success",
                        backup_dir=backup_dir,
                    )
                    send_notification(msg, level="INFO", config=cfg)
            except Exception:
                pass

            return json.dumps(
                {
                    "status": "success",
                    "dry_run": False,
                    "deployed": True,
                    "screener_ids": canonical_screeners,
                    "execution_id": canonical_exec,
                    "backup_dir": backup_dir,
                    "copied_files": copied_files,
                },
                ensure_ascii=False,
                indent=2,
            )
    except Exception as exc:
        return _err_json(f"{type(exc).__name__}: {exc}", deployed=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")

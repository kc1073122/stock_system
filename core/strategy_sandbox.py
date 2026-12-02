"""AST allowlist validator, restricted execution, and subprocess isolation for strategy plugins."""

from __future__ import annotations

import argparse
import ast
import builtins
import copy
import dataclasses
import importlib.util
import io
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import types
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
_TAIPEI_TZ = ZoneInfo("Asia/Taipei")

MAX_STRATEGY_CODE_BYTES: int = 131_072
MAX_AST_NODES: int = 10_000
MAX_AST_DEPTH: int = 64
PROGRESS_PREFIX: str = "__TWQ_PROGRESS__:"

BUILTIN_SCREENER_PATHS: frozenset[str] = frozenset(
    {
        "screeners/momentum.py",
        "screeners/pullback_20ma.py",
        "screeners/reversal.py",
        "screeners/trust_breakout.py",
        "screeners/tsmc_trend_wave.py",
        "screeners/vcp_breakout.py",
    }
)
BUILTIN_EXECUTION_PATHS: frozenset[str] = frozenset(
    {
        "executions/default_atr_exec.py",
        "executions/tight_trail_exec.py",
        "executions/tsmc_swing_exec.py",
    }
)
BUILTIN_PLUGIN_PATHS: frozenset[str] = BUILTIN_SCREENER_PATHS | BUILTIN_EXECUTION_PATHS

BUILTIN_SCREENER_IDS: frozenset[str] = frozenset(
    {
        "MOMENTUM",
        "PULLBACK_20MA",
        "REVERSAL",
        "TRUST_BREAKOUT",
        "TSMC_TREND_WAVE",
        "VCP_BREAKOUT",
    }
)
BUILTIN_EXECUTION_IDS: frozenset[str] = frozenset(
    {
        "DEFAULT_ATR",
        "TIGHT_TRAIL",
        "TSMC_SWING_EXEC",
    }
)
BUILTIN_PLUGIN_IDS: frozenset[str] = BUILTIN_SCREENER_IDS | BUILTIN_EXECUTION_IDS
RESERVED_PLUGIN_IDS: frozenset[str] = frozenset({"NONE", "EXECUTION_ONLY"})

ALLOWED_STDLIB_MODULES: frozenset[str] = frozenset(
    {
        "__future__",
        "math",
        "cmath",
        "statistics",
        "decimal",
        "fractions",
        "datetime",
        "re",
        "typing",
        "collections",
        "collections.abc",
        "itertools",
        "dataclasses",
        "enum",
        "numbers",
        "bisect",
        "heapq",
        "copy",
    }
)

RESTRICTED_PROJECT_IMPORTS: dict[str, frozenset[str]] = {
    "plugins.registry": frozenset(
        {"register_screener", "register_execution", "ScreenResult", "ExecutionPlugin"}
    ),
    "core.feature_engine": frozenset({"FeatureSnapshot"}),
    "core.config": frozenset({"Config", "get_config"}),
    "plugins.executions.default_atr_exec": frozenset(
        {"DefaultATRExecution", "PARAM_SCHEMA"}
    ),
}

_PROTECTED_PROJECT_SYMBOLS: frozenset[str] = frozenset(
    {
        sym
        for syms in RESTRICTED_PROJECT_IMPORTS.values()
        for sym in syms
    }
)

BLOCKED_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "__class__",
        "__base__",
        "__bases__",
        "__mro__",
        "__subclasses__",
        "__init__",
        "__new__",
        "__del__",
        "__globals__",
        "__closure__",
        "__code__",
        "__builtins__",
        "__dict__",
        "__weakref__",
        "__qualname__",
        "__module__",
        "__self__",
        "__func__",
        "__wrapped__",
        "__reduce__",
        "__reduce_ex__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__getattr__",
        "__traceback__",
        "__cause__",
        "__context__",
        "__kwdefaults__",
        "__defaults__",
        "__annotations__",
        "__init_subclass__",
        "__setstate__",
        "__getstate__",
        "__getnewargs__",
        "__getnewargs_ex__",
        "__mro_entries__",
        "__prepare__",
        "__format__",
        "__loader__",
        "__spec__",
        "__package__",
        "__file__",
        "__name__",
        "__doc__",
        "__cached__",
        "__import__",
        "__call__",
        "format",
        "format_map",
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "f_back",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_code",
        "f_trace",
        "func_globals",
        "func_code",
        "func_defaults",
        "func_closure",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "ag_await",
        "co_code",
        "co_consts",
        "co_varnames",
        "co_names",
        "co_freevars",
        "co_cellvars",
        "tb_frame",
        "tb_next",
        "mro",
        "subclasses",
        "_getframe",
        "_current_frames",
        "_SCREENER_REGISTRY",
        "_EXECUTION_REGISTRY",
        "_REGISTRY_LOCK",
        "_RELOAD_LOCK",
        "_LOADING_BUILTIN",
        "_STAGING_REGISTRIES",
        "_INITIALIZED",
        "_DEFAULT_PLUGINS_DIR",
        "_CONFIG",
        "_LAST_PLUGINS_DIR",
        "_PLUGINS_SYNC_LOCK",
        "_TASK_MANAGER",
        # Stdlib sub-module & introspection escape attributes
        "sys",
        "os",
        "io",
        "builtins",
        "bltns",
        "inspect",
        "types",
        "operator",
        "importlib",
        "subprocess",
        "ctypes",
        "socket",
        "pathlib",
        "shutil",
        "random",
        "pickle",
        "_sys",
        "_os",
        "_random",
        "_compiler",
        "_parser",
        "_constants",
        "_casefix",
        "_sre",
        "_collections_abc",
        "copyreg",
        "attrgetter",
        "methodcaller",
        "itemgetter",
        "currentframe",
        "ModuleType",
        "CodeType",
        "FunctionType",
        "FrameType",
        "TracebackType",
        "eval",
        "exec",
        "compile",
        "globals",
        "locals",
        "vars",
        "dir",
        "setattr",
        "delattr",
        "functools",
        "get_type_hints",
        "ForwardRef",
        "evaluate_forward_ref",
        "get_overloads",
        "clear_overloads",
        "make_dataclass",
        "dispatch_table",
        "_eval_type",
        "_evaluate",
        # Config infra & pathlib.Path filesystem escape attributes
        "BASE_DIR",
        "DB_PATH",
        "RESEARCH_CACHE_DB_PATH",
        "default_factory",
        "read_text",
        "read_bytes",
        "write_text",
        "write_bytes",
        "unlink",
        "rmdir",
        "mkdir",
        "symlink_to",
        "hardlink_to",
        "touch",
        "chmod",
        "lchmod",
        "iterdir",
        "glob",
        "rglob",
    }
)

BLOCKED_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "memoryview",
        "type",
        "object",
        "classmethod",
        "staticmethod",
        "exit",
        "quit",
        "help",
        "license",
        "credits",
        "copyright",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__package__",
        "__file__",
        "__name__",
        "__doc__",
        "__cached__",
        "get_type_hints",
        "ForwardRef",
        "evaluate_forward_ref",
        "get_overloads",
        "clear_overloads",
        "make_dataclass",
        "dispatch_table",
        "_eval_type",
        "_evaluate",
    }
)

BLOCKED_DUNDER_DEFS: frozenset[str] = frozenset(
    {
        "__del__",
        "__getattribute__",
        "__getattr__",
        "__setattr__",
        "__delattr__",
        "__init_subclass__",
        "__class_getitem__",
        "__reduce__",
        "__reduce_ex__",
        "__setstate__",
        "__getstate__",
        "__getnewargs__",
        "__getnewargs_ex__",
        "__mro_entries__",
        "__prepare__",
        "__format__",
        "__subclasshook__",
        "__instancecheck__",
        "__subclasscheck__",
        "__new__",
    }
)

_MUTATING_METHODS: frozenset[str] = frozenset(
    {
        "clear",
        "append",
        "extend",
        "insert",
        "pop",
        "popitem",
        "remove",
        "sort",
        "reverse",
        "update",
        "setdefault",
    }
)

_CONFIG_ALLOWED_ATTRS: frozenset[str] = frozenset(
    {
        "INITIAL_CAPITAL",
        "MAX_CONCURRENT_POSITIONS",
        "MAX_POSITION_VALUE_PCT",
        "RISK_PER_TRADE_PCT",
        "SHARES_PER_LOT",
        "BROKER_FEE_RATE",
        "MIN_BROKER_FEE",
        "TAX_RATE",
        "SLIPPAGE_RATE",
        "MIN_AVG_TURNOVER_20D",
        "PRICE_MIN",
        "PRICE_MAX",
        "FEATURE_TREND_MA_DAYS",
        "MA_SHORT",
        "MARKET_MA_DAYS",
        "MA5_DAYS",
        "HISTORY_MIN_FETCH_DAYS",
        "HISTORY_RETENTION_DAYS",
        "MAX_MA20_BIAS_PCT",
        "AI_UPPER_SHADOW_WARN_PCT",
        "VOL_RATIO_MIN",
        "VOL_RATIO_MAX",
        "RANK_BUY_TOP_K",
        "RANK_HOLD_BUFFER",
        "FORCE_ALL_STRATEGIES",
        "ENABLED_STRATEGIES",
        "MARKET_REGIME_BENCHMARK",
        "MAX_RISK_DISTANCE_PCT",
        "DEFAULT_MAX_OPEN_GAP_PCT",
        "DEFAULT_MAX_OPEN_DOWN_GAP_PCT",
        "ENABLE_PULLBACK_ENTRY",
        "PULLBACK_ENTRY_MIN_GAIN_PCT",
        "PULLBACK_ENTRY_MAX_GAIN_PCT",
        "DEFAULT_BREAKEVEN_THRESHOLD",
        "BREAKEVEN_BUFFER_PCT",
        "TRAILING_STOP_PROFIT_PCT",
        "TRAILING_MA_DAYS",
        "DEFAULT_TIME_STOP_DAYS",
        "TIME_STOP_EXEMPT_ON_PROFIT",
        "TIME_STOP_EXTEND_DAYS",
        "LIMIT_UP_THRESHOLD_PCT",
        "LIMIT_DOWN_THRESHOLD_PCT",
        "SCREENER_CACHE_MIN_RECORDS",
        "MAX_BIAS_PCT",
        "MAX_OPEN_GAP_PCT",
        "BREAKEVEN_TRIGGER_PCT",
        "MAX_HOLDING_DAYS",
        "AI_IDEAL_VOL_RATIO_MIN",
        "AI_VOLUME_EXPLOSION_RATIO",
    }
)

_SCRUBBED_ENV_VARS: tuple[str, ...] = (
    "AI_API_KEY",
    "GEMINI_API_KEY",
    "DISCORD_BOT_TOKEN",
    "DISCORD_WEBHOOK_URL",
    "DISCORD_CHANNEL_ID",
    "PI_HOST",
    "PI_USER",
    "PI_STOCK_DIR",
    "PI_DB_PATH",
    "PI_PYTHON_BIN",
)

_SCRUBBED_CONFIG_FIELDS: frozenset[str] = frozenset(_SCRUBBED_ENV_VARS)


class StrategySecurityError(ValueError):
    """Raised when strategy code violates AST or sandbox security policy."""


@dataclass(frozen=True)
class SandboxAstResult:
    valid: bool
    errors: tuple[str, ...] = ()
    plugin_names: tuple[str, ...] = ()
    detected_layer: str | None = None
    imports: tuple[str, ...] = ()


def _exact_str_or_empty(value: Any) -> str:
    if value is None:
        return ""
    if builtins.type(value) is builtins.str:
        return value
    if isinstance(value, str):
        # Extract underlying C PyUnicode buffer without invoking subclass overrides
        return builtins.str.strip(value)
    return ""


def normalize_plugin_rel_path(rel_path: str) -> str:
    """Normalize a plugin path into lowercase `<layer>/<file>.py` without leading slashes."""
    raw = _exact_str_or_empty(rel_path)
    norm = builtins.str.replace(builtins.str.strip(raw), "\\", "/")
    while norm.startswith("./") or norm.startswith("/"):
        if norm.startswith("./"):
            norm = norm[2:]
        elif norm.startswith("/"):
            norm = norm[1:]
    while "//" in norm:
        norm = norm.replace("//", "/")
    if norm.lower().startswith("plugins/"):
        norm = norm[len("plugins/") :]
    return norm.lower()


def is_builtin_plugin_path(rel_path: str) -> bool:
    """Case-insensitively check whether rel_path targets one of the 9 built-in plugins."""
    return normalize_plugin_rel_path(rel_path) in BUILTIN_PLUGIN_PATHS


def is_builtin_plugin_id(plugin_id: str) -> bool:
    """Case-insensitively check whether plugin_id is one of the 9 built-in IDs."""
    norm = builtins.str.upper(builtins.str.strip(_exact_str_or_empty(plugin_id)))
    return norm in BUILTIN_PLUGIN_IDS


def is_reserved_or_builtin_plugin_id(plugin_id: str) -> bool:
    norm = builtins.str.upper(builtins.str.strip(_exact_str_or_empty(plugin_id)))
    return norm in BUILTIN_PLUGIN_IDS or norm in RESERVED_PLUGIN_IDS


def _iter_target_nodes(target: ast.AST):
    if isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from _iter_target_nodes(elt)
    else:
        yield target


def _expr_references_protected(expr: ast.AST, protected_aliases: set[str]) -> bool:
    return any(
        isinstance(n, ast.Name) and n.id in protected_aliases
        for n in ast.walk(expr)
    )


def _add_target_names(target: ast.AST, aliases: set[str]) -> bool:
    added = False
    for leaf in _iter_target_nodes(target):
        if isinstance(leaf, ast.Name) and leaf.id not in aliases:
            aliases.add(leaf.id)
            added = True
    return added


def _collect_protected_aliases(tree: ast.AST) -> set[str]:
    aliases = set(_PROTECTED_PROJECT_SYMBOLS)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in RESTRICTED_PROJECT_IMPORTS:
            for alias in node.names:
                local_name = alias.asname or alias.name
                if local_name and local_name != "*":
                    aliases.add(local_name)

    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                if _expr_references_protected(node.value, aliases):
                    for tgt in node.targets:
                        if _add_target_names(tgt, aliases):
                            changed = True
            elif isinstance(node, ast.AnnAssign):
                if node.value is not None and _expr_references_protected(node.value, aliases):
                    if _add_target_names(node.target, aliases):
                        changed = True
            elif isinstance(node, ast.NamedExpr):
                if _expr_references_protected(node.value, aliases):
                    if _add_target_names(node.target, aliases):
                        changed = True
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None and _expr_references_protected(
                        item.context_expr, aliases
                    ):
                        if _add_target_names(item.optional_vars, aliases):
                            changed = True
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                if _expr_references_protected(node.iter, aliases):
                    if _add_target_names(node.target, aliases):
                        changed = True
            elif isinstance(node, ast.comprehension):
                if _expr_references_protected(node.iter, aliases):
                    if _add_target_names(node.target, aliases):
                        changed = True
    return aliases


def _measure_ast_bounds(tree: ast.AST) -> tuple[int, int]:
    count = 0
    max_depth = 0
    stack: list[tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        count += 1
        if depth > max_depth:
            max_depth = depth
        if count > MAX_AST_NODES or max_depth > MAX_AST_DEPTH:
            return count, max_depth
        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))
    return count, max_depth


def _extract_decorator_plugin_name(dec: ast.expr) -> tuple[str | None, str | None]:
    """Return (layer, extracted_name_if_literal) for register_screener/register_execution."""
    if not isinstance(dec, ast.Call):
        return None, None
    func = dec.func
    dec_name: str | None = None
    if isinstance(func, ast.Name):
        dec_name = func.id
    elif isinstance(func, ast.Attribute):
        dec_name = func.attr
    if dec_name == "register_screener":
        layer = "screener"
    elif dec_name == "register_execution":
        layer = "execution"
    else:
        return None, None

    extracted: str | None = None
    for kw in dec.keywords:
        if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            extracted = kw.value.value.strip().upper()
            break
    if extracted is None and dec.args:
        arg0 = dec.args[0]
        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
            extracted = arg0.value.strip().upper()
    return layer, extracted


def validate_strategy_ast(
    code: str,
    layer: str | None = None,
    *,
    check_entrypoint: bool = True,
    raise_on_error: bool = False,
    allow_builtin_ids: bool = False,
) -> SandboxAstResult:
    """Validate strategy Python code against a strict security and interface AST allowlist."""
    errors: list[str] = []
    if not isinstance(code, str) or not code.strip():
        errors.append("Strategy code must be a non-empty string")
        res = SandboxAstResult(valid=False, errors=tuple(errors))
        if raise_on_error:
            raise StrategySecurityError(errors[0])
        return res

    if "\x00" in code:
        errors.append("Strategy code must not contain null bytes")
        res = SandboxAstResult(valid=False, errors=tuple(errors))
        if raise_on_error:
            raise StrategySecurityError(errors[0])
        return res

    if len(code.encode("utf-8", errors="replace")) > MAX_STRATEGY_CODE_BYTES:
        errors.append(
            f"Strategy code exceeds maximum size of {MAX_STRATEGY_CODE_BYTES} bytes"
        )
        res = SandboxAstResult(valid=False, errors=tuple(errors))
        if raise_on_error:
            raise StrategySecurityError(errors[0])
        return res

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        msg = f"SyntaxError at line {exc.lineno}: {exc.msg}"
        res = SandboxAstResult(valid=False, errors=(msg,))
        if raise_on_error:
            raise StrategySecurityError(msg) from exc
        return res
    except (ValueError, RecursionError, MemoryError) as exc:
        msg = f"{type(exc).__name__}: {exc}"
        res = SandboxAstResult(valid=False, errors=(msg,))
        if raise_on_error:
            raise StrategySecurityError(msg) from exc
        return res

    node_count, max_depth = _measure_ast_bounds(tree)
    if node_count > MAX_AST_NODES:
        errors.append(
            f"Strategy AST exceeds node limit ({node_count} > {MAX_AST_NODES})"
        )
    if max_depth > MAX_AST_DEPTH:
        errors.append(
            f"Strategy AST exceeds depth limit ({max_depth} > {MAX_AST_DEPTH})"
        )

    imported_modules: list[str] = []
    plugin_names: list[str] = []
    screener_decs = 0
    execution_decs = 0
    protected_aliases = _collect_protected_aliases(tree)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                imported_modules.append(mod)
                if alias.asname and (alias.asname.startswith("__") or alias.asname in BLOCKED_NAMES):
                    errors.append(f"Disallowed import alias: '{alias.asname}'")
                if mod == "__future__":
                    errors.append("Direct 'import __future__' is not allowed")
                elif mod in RESTRICTED_PROJECT_IMPORTS:
                    errors.append(
                        f"Module '{mod}' must be imported via 'from {mod} import ...'"
                    )
                elif mod in ALLOWED_STDLIB_MODULES:
                    continue
                else:
                    errors.append(f"Disallowed import: '{mod}'")

        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append("Relative imports are forbidden")
                continue
            mod = node.module or ""
            imported_modules.append(mod)
            if any(alias.name == "*" for alias in node.names):
                errors.append(f"Wildcard import from '{mod}' is forbidden")
                continue
            for alias in node.names:
                if alias.asname and (alias.asname.startswith("__") or alias.asname in BLOCKED_NAMES):
                    errors.append(f"Disallowed import alias: '{alias.asname}'")
            if mod == "__future__":
                for alias in node.names:
                    if alias.name != "annotations":
                        errors.append(
                            f"Disallowed __future__ import: '{alias.name}'"
                        )
            elif mod in RESTRICTED_PROJECT_IMPORTS:
                allowed_syms = RESTRICTED_PROJECT_IMPORTS[mod]
                for alias in node.names:
                    if alias.name not in allowed_syms:
                        errors.append(
                            f"Disallowed symbol '{alias.name}' from '{mod}'"
                        )
            elif mod in ALLOWED_STDLIB_MODULES:
                for alias in node.names:
                    if alias.name.startswith("_") or alias.name in BLOCKED_ATTRIBUTES:
                        errors.append(
                            f"Disallowed symbol '{alias.name}' from '{mod}'"
                        )
            else:
                errors.append(f"Disallowed import from: '{mod}'")

        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            raw_targets: list[ast.AST]
            if isinstance(node, ast.Assign):
                raw_targets = list(node.targets)
            elif isinstance(node, ast.Delete):
                raw_targets = list(node.targets)
            elif isinstance(node, ast.AugAssign):
                raw_targets = [node.target]
            else:
                raw_targets = [node.target]
            for tgt in raw_targets:
                for leaf in _iter_target_nodes(tgt):
                    if isinstance(leaf, (ast.Attribute, ast.Subscript)) and _expr_references_protected(
                        leaf.value, protected_aliases
                    ):
                        errors.append(
                            "Mutating or deleting attributes/items on protected project symbol is forbidden"
                        )

        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") or attr in BLOCKED_ATTRIBUTES:
                errors.append(f"Disallowed attribute access: '.{attr}'")
            elif attr.startswith("_"):
                if _expr_references_protected(node.value, protected_aliases):
                    errors.append(
                        f"Disallowed private attribute access on protected symbol: '.{attr}'"
                    )
                elif not (isinstance(node.value, ast.Name) and node.value.id == "self"):
                    errors.append(f"Disallowed private attribute access: '.{attr}'")

        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in BLOCKED_NAMES:
                errors.append(f"Disallowed builtin or identifier: '{node.id}'")

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in BLOCKED_DUNDER_DEFS or node.name.startswith("__") or node.name in BLOCKED_NAMES:
                errors.append(f"Disallowed function or dunder method definition: '{node.name}'")
            for dec in node.decorator_list:
                dec_layer, pname = _extract_decorator_plugin_name(dec)
                if dec_layer == "screener":
                    screener_decs += 1
                elif dec_layer == "execution":
                    execution_decs += 1
                if pname:
                    plugin_names.append(pname)
                    if not allow_builtin_ids and is_reserved_or_builtin_plugin_id(pname):
                        errors.append(
                            f"Built-in or reserved plugin ID '{pname}' cannot be overridden"
                        )

        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("__") or node.name in BLOCKED_NAMES:
                errors.append(f"Disallowed class name: '{node.name}'")
            for kw in node.keywords:
                if kw.arg is None:
                    errors.append(
                        "Class keyword unpacking (**kwargs) is forbidden in strategy sandbox"
                    )
                elif kw.arg == "metaclass":
                    errors.append("Custom metaclasses are forbidden in strategy sandbox")
            for dec in node.decorator_list:
                dec_layer, pname = _extract_decorator_plugin_name(dec)
                if dec_layer == "screener":
                    screener_decs += 1
                elif dec_layer == "execution":
                    execution_decs += 1
                if pname:
                    plugin_names.append(pname)
                    if not allow_builtin_ids and is_reserved_or_builtin_plugin_id(pname):
                        errors.append(
                            f"Built-in or reserved plugin ID '{pname}' cannot be overridden"
                        )

        elif isinstance(node, ast.arg):
            if node.arg.startswith("__") or node.arg in BLOCKED_NAMES:
                errors.append(f"Disallowed parameter identifier: '{node.arg}'")

        elif isinstance(node, ast.ExceptHandler):
            if isinstance(node.name, str) and (
                node.name.startswith("__") or node.name in BLOCKED_NAMES
            ):
                errors.append(f"Disallowed exception handler identifier: '{node.name}'")

        elif isinstance(node, ast.MatchClass):
            for kwd_attr in node.kwd_attrs:
                if kwd_attr.startswith("_") or kwd_attr in BLOCKED_ATTRIBUTES:
                    errors.append(
                        f"Disallowed pattern-match attribute access: '.{kwd_attr}'"
                    )

        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            if isinstance(node.name, str) and (
                node.name.startswith("__") or node.name in BLOCKED_NAMES
            ):
                errors.append(f"Disallowed pattern-match identifier: '{node.name}'")

        elif isinstance(node, ast.MatchMapping):
            if isinstance(node.rest, str) and (
                node.rest.startswith("__") or node.rest in BLOCKED_NAMES
            ):
                errors.append(f"Disallowed pattern-match identifier: '{node.rest}'")

        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for ident in node.names:
                if ident.startswith("__") or ident in BLOCKED_NAMES:
                    errors.append(f"Disallowed scope identifier: '{ident}'")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("getattr", "hasattr"):
                if node.keywords:
                    errors.append(
                        f"Keyword arguments are not allowed in {node.func.id}()"
                    )
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                    attr_val = node.args[1].value
                    if (
                        builtins.type(attr_val) is not builtins.str
                        or attr_val.startswith("_")
                        or attr_val in BLOCKED_ATTRIBUTES
                    ):
                        errors.append(
                            f"Disallowed {node.func.id}() attribute target: {attr_val!r}"
                        )
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in _MUTATING_METHODS
                and _expr_references_protected(node.func.value, protected_aliases)
            ):
                errors.append(
                    f"Calling mutating method '.{node.func.attr}()' on protected project symbol is forbidden"
                )

    detected_layer: str | None = None
    if screener_decs > 0 and execution_decs == 0:
        detected_layer = "screener"
    elif execution_decs > 0 and screener_decs == 0:
        detected_layer = "execution"
    elif screener_decs > 0 and execution_decs > 0:
        detected_layer = "mixed"

    if check_entrypoint:
        norm_layer = layer.strip().lower() if isinstance(layer, str) and layer.strip() else None
        if norm_layer == "screener":
            if screener_decs == 0:
                errors.append(
                    "Screener strategy must define a function decorated with @register_screener"
                )
            if execution_decs > 0:
                errors.append(
                    "Screener strategy cannot register an @register_execution plugin"
                )
        elif norm_layer == "execution":
            if execution_decs == 0:
                errors.append(
                    "Execution strategy must define a class decorated with @register_execution"
                )
            if screener_decs > 0:
                errors.append(
                    "Execution strategy cannot register an @register_screener plugin"
                )
        else:
            if (screener_decs + execution_decs) == 0:
                errors.append(
                    "Strategy must register a plugin with @register_screener or @register_execution"
                )

    dedup_errors = tuple(dict.fromkeys(errors))
    res = SandboxAstResult(
        valid=len(dedup_errors) == 0,
        errors=dedup_errors,
        plugin_names=tuple(dict.fromkeys(plugin_names)),
        detected_layer=detected_layer,
        imports=tuple(dict.fromkeys(imported_modules)),
    )
    if raise_on_error and not res.valid:
        raise StrategySecurityError("; ".join(res.errors))
    return res


def _safe_getattr(obj: Any, name: Any, /, *default: Any) -> Any:
    if len(default) > 1:
        raise TypeError(f"getattr expected at most 3 arguments, got {2 + len(default)}")
    if builtins.type(name) is not builtins.str:
        raise PermissionError(
            f"Attribute name must be an exact str, got {builtins.type(name).__name__}"
        )
    if builtins.str.startswith(name, "_") or name in BLOCKED_ATTRIBUTES:
        raise PermissionError(
            f"Access to private, dunder, or blocked attribute {name!r} is forbidden"
        )
    if default:
        return builtins.getattr(obj, name, default[0])
    return builtins.getattr(obj, name)


def _safe_hasattr(obj: Any, name: Any, /) -> bool:
    if builtins.type(name) is not builtins.str:
        raise PermissionError(
            f"Attribute name must be an exact str, got {builtins.type(name).__name__}"
        )
    if builtins.str.startswith(name, "_") or name in BLOCKED_ATTRIBUTES:
        raise PermissionError(
            f"Access to private, dunder, or blocked attribute {name!r} is forbidden"
        )
    return builtins.hasattr(obj, name)


def _safe_print(*args: Any, **kwargs: Any) -> None:
    """Redirect strategy print() away from stdout IPC channels."""
    kwargs.setdefault("file", sys.stderr)
    builtins.print(*args, **kwargs)


_CONFIG_PROXY_TARGETS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_CALLABLE_PROXY_TARGETS: weakref.WeakKeyDictionary[
    Any, tuple[Callable[..., Any], Callable[[Any], Any] | None, str]
] = weakref.WeakKeyDictionary()
_FROZEN_EXPORT_CLASSES: weakref.WeakSet[type[Any]] = weakref.WeakSet()
_FROZEN_CONFIG_CLASSES: weakref.WeakSet[type[Any]] = weakref.WeakSet()
_FROZEN_ORIGIN_CLASSES: weakref.WeakKeyDictionary[type[Any], type[Any]] = (
    weakref.WeakKeyDictionary()
)
_FROZEN_CLASS_CACHE: dict[int, type[Any]] = {}


class _SafeConfigProxy:
    """Read-only proxy exposing trading/strategy Config fields while hiding secrets/infra."""

    __slots__ = ("__weakref__",)

    def __getattribute__(self, name: str) -> Any:
        if name == "__dataclass_fields__":
            raise AttributeError(name)
        if builtins.type(name) is not builtins.str or builtins.str.startswith(name, "_"):
            raise PermissionError(
                "Access to private or dunder attributes on Config is forbidden"
            )
        if name not in _CONFIG_ALLOWED_ATTRS:
            raise PermissionError(
                f"Access to Config.{name} is forbidden in strategy sandbox"
            )
        cfg = _CONFIG_PROXY_TARGETS.get(self)
        if cfg is None:
            raise RuntimeError("Config proxy target unavailable")
        val = builtins.getattr(cfg, name)
        if name == "ENABLED_STRATEGIES":
            return tuple(val) if val is not None else ()
        return val

    def __setattr__(self, name: str, value: Any) -> None:
        raise PermissionError("Config is read-only in strategy sandbox")

    def __delattr__(self, name: str) -> None:
        raise PermissionError("Config is read-only in strategy sandbox")

    def __repr__(self) -> str:
        return "<SafeConfig>"

    def __str__(self) -> str:
        return "<SafeConfig>"

    def __format__(self, spec: str) -> str:
        return "<SafeConfig>"

    def __dir__(self) -> list[str]:
        return sorted(_CONFIG_ALLOWED_ATTRS)


def make_safe_config_proxy(cfg: Any) -> _SafeConfigProxy:
    if builtins.isinstance(cfg, _SafeConfigProxy):
        return cfg
    proxy = _SafeConfigProxy()
    _CONFIG_PROXY_TARGETS[proxy] = cfg
    return proxy


def _callable_proxy_repr(proxy: Any) -> str:
    entry = _CALLABLE_PROXY_TARGETS.get(proxy)
    label = entry[2] if entry is not None else "callable"
    return f"<SafeCallable {label}>"


class _SafeCallableProxy:
    """Callable wrapper hiding __globals__, __closure__, and private attributes."""

    __slots__ = ("__weakref__",)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        entry = _CALLABLE_PROXY_TARGETS.get(self)
        if entry is None:
            raise RuntimeError("Callable proxy target unavailable")
        fn, wrap_return, _label = entry
        res = fn(*args, **kwargs)
        if wrap_return is not None:
            return wrap_return(res)
        return res

    def __getattribute__(self, name: str) -> Any:
        if (
            builtins.type(name) is not builtins.str
            or builtins.str.startswith(name, "_")
            or name in BLOCKED_ATTRIBUTES
        ):
            raise PermissionError(
                f"Access to private, dunder, or blocked attribute {name!r} is forbidden"
            )
        raise AttributeError(
            f"'{builtins.type(self).__name__}' object has no attribute {name!r}"
        )

    def __setattr__(self, name: str, value: Any) -> None:
        raise PermissionError("Protected callable is immutable in strategy sandbox")

    def __delattr__(self, name: str) -> None:
        raise PermissionError("Protected callable is immutable in strategy sandbox")

    def __repr__(self) -> str:
        return _callable_proxy_repr(self)

    def __str__(self) -> str:
        return _callable_proxy_repr(self)

    def __format__(self, spec: str) -> str:
        return _callable_proxy_repr(self)


def _make_safe_callable_proxy(
    fn: Callable[..., Any],
    *,
    wrap_return: Callable[[Any], Any] | None = None,
    label: str = "callable",
) -> _SafeCallableProxy:
    proxy = _SafeCallableProxy()
    _CALLABLE_PROXY_TARGETS[proxy] = (fn, wrap_return, label)
    return proxy


class _FrozenExportMeta(type):
    def __setattr__(cls, name: str, value: Any) -> None:
        if cls in _FROZEN_EXPORT_CLASSES:
            raise PermissionError(f"Cannot mutate protected class '{cls.__name__}'")
        super().__setattr__(name, value)

    def __delattr__(cls, name: str) -> None:
        if cls in _FROZEN_EXPORT_CLASSES:
            raise PermissionError(
                f"Cannot delete attribute on protected class '{cls.__name__}'"
            )
        super().__delattr__(name)

    def __instancecheck__(cls, instance: Any) -> bool:
        if cls in _FROZEN_CONFIG_CLASSES and builtins.isinstance(instance, _SafeConfigProxy):
            return True
        origin = _FROZEN_ORIGIN_CLASSES.get(cls)
        if origin is not None and builtins.isinstance(instance, origin):
            return True
        return super().__instancecheck__(instance)

    def __subclasscheck__(cls, subclass: type[Any]) -> bool:
        if cls in _FROZEN_CONFIG_CLASSES and builtins.issubclass(subclass, _SafeConfigProxy):
            return True
        origin = _FROZEN_ORIGIN_CLASSES.get(cls)
        if origin is not None and builtins.issubclass(subclass, origin):
            return True
        return super().__subclasscheck__(subclass)


def _make_safe_config_class(real_cls: type[Any]) -> type[Any]:
    """Build a standalone frozen non-dataclass Config proxy class without infra/Path/dataclass attrs."""
    key = id(real_cls)
    cached = _FROZEN_CLASS_CACHE.get(key)
    if cached is not None and _FROZEN_ORIGIN_CLASSES.get(cached) is real_cls:
        return cached

    def _safe_config_new(_cls: type[Any], *args: Any, **kwargs: Any) -> _SafeConfigProxy:
        if args:
            raise PermissionError(
                "Positional arguments to Config() are forbidden in strategy sandbox"
            )
        disallowed = [k for k in kwargs if k not in _CONFIG_ALLOWED_ATTRS]
        if disallowed:
            raise PermissionError(
                f"Setting Config.{disallowed[0]} is forbidden in strategy sandbox"
            )
        return make_safe_config_proxy(real_cls(**kwargs))

    ns: dict[str, Any] = {
        "__module__": real_cls.__module__,
        "__new__": _safe_config_new,
    }
    for attr in sorted(_CONFIG_ALLOWED_ATTRS):
        if hasattr(real_cls, attr):
            val = builtins.getattr(real_cls, attr)
            if builtins.type(val) in (builtins.int, builtins.float, builtins.bool, builtins.str):
                ns[attr] = val

    safe_cls = _FrozenExportMeta("Config", (), ns)
    _FROZEN_EXPORT_CLASSES.add(safe_cls)
    _FROZEN_CONFIG_CLASSES.add(safe_cls)
    _FROZEN_ORIGIN_CLASSES[safe_cls] = real_cls
    _FROZEN_CLASS_CACHE[key] = safe_cls
    return safe_cls


def _freeze_project_class(real_cls: type[Any]) -> type[Any]:
    if real_cls.__name__ == "Config":
        return _make_safe_config_class(real_cls)
    key = id(real_cls)
    cached = _FROZEN_CLASS_CACHE.get(key)
    if cached is not None and _FROZEN_ORIGIN_CLASSES.get(cached) is real_cls:
        return cached
    ns: dict[str, Any] = {"__module__": real_cls.__module__}
    frozen_cls = _FrozenExportMeta(real_cls.__name__, (real_cls,), ns)
    _FROZEN_EXPORT_CLASSES.add(frozen_cls)
    _FROZEN_ORIGIN_CLASSES[frozen_cls] = real_cls
    _FROZEN_CLASS_CACHE[key] = frozen_cls
    return frozen_cls


def _wrap_safe_project_symbol(sym: str, val: Any) -> Any:
    if sym == "get_config":
        return _make_safe_callable_proxy(
            val, wrap_return=make_safe_config_proxy, label="get_config"
        )
    if sym == "Config" and isinstance(val, type):
        return _make_safe_config_class(val)
    if sym in ("register_screener", "register_execution"):
        return _make_safe_callable_proxy(
            val,
            wrap_return=lambda dec, _sym=sym: _make_safe_callable_proxy(
                dec, label=f"{_sym}.decorator"
            ),
            label=sym,
        )
    if sym == "PARAM_SCHEMA":
        return tuple(
            types.MappingProxyType(copy.deepcopy(dict(item)))
            if isinstance(item, Mapping)
            else copy.deepcopy(item)
            for item in val
        )
    if isinstance(val, type):
        return _freeze_project_class(val)
    return val


def _wrap_safe_stdlib_module(name: str, real_mod: types.ModuleType) -> types.ModuleType:
    """Create a shallow ModuleType copy excluding private, blocked, and module-type attrs."""
    safe_mod = types.ModuleType(name)
    for attr_name in dir(real_mod):
        if attr_name.startswith("_") or attr_name in BLOCKED_ATTRIBUTES:
            continue
        try:
            val = builtins.getattr(real_mod, attr_name)
        except Exception:
            continue
        if isinstance(val, types.ModuleType):
            sub_name = f"{name}.{attr_name}"
            if sub_name in ALLOWED_STDLIB_MODULES:
                setattr(safe_mod, attr_name, _wrap_safe_stdlib_module(sub_name, val))
            continue
        setattr(safe_mod, attr_name, val)
    return safe_mod


def _restricted_import(
    name: str,
    globals: dict[str, Any] | None = None,
    locals: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] | list[str] = (),
    level: int = 0,
) -> Any:
    if level != 0:
        raise ImportError("Relative imports are forbidden in strategy sandbox")
    from_items = tuple(fromlist or ())
    if "*" in from_items:
        raise ImportError("Wildcard imports are forbidden in strategy sandbox")

    if name == "__future__":
        if not from_items or any(sym != "annotations" for sym in from_items):
            raise ImportError("Only 'from __future__ import annotations' is allowed")
        return builtins.__import__(name, globals, locals, from_items, 0)

    if name in RESTRICTED_PROJECT_IMPORTS:
        allowed_syms = RESTRICTED_PROJECT_IMPORTS[name]
        if not from_items:
            raise ImportError(f"Direct import of '{name}' is forbidden; import allowed symbols via from-import")
        bad_syms = [s for s in from_items if s not in allowed_syms]
        if bad_syms:
            raise ImportError(f"Disallowed symbol(s) {bad_syms} from '{name}'")
        real_mod = builtins.__import__(name, globals, locals, from_items, 0)
        safe_mod = types.ModuleType(name)
        for sym in allowed_syms:
            if hasattr(real_mod, sym):
                setattr(safe_mod, sym, _wrap_safe_project_symbol(sym, builtins.getattr(real_mod, sym)))
        return safe_mod

    if name in ALLOWED_STDLIB_MODULES:
        for sym in from_items:
            if sym.startswith("_") or sym in BLOCKED_ATTRIBUTES:
                raise ImportError(f"Disallowed symbol '{sym}' from '{name}'")
        real_mod = builtins.__import__(name, globals, locals, from_items, 0)
        mod_label = name.split(".", 1)[0] if ("." in name and not from_items) else name
        return _wrap_safe_stdlib_module(mod_label, real_mod)

    raise ImportError(f"Import of module '{name}' is forbidden in strategy sandbox")


def build_restricted_builtins() -> dict[str, Any]:
    """Return a restricted __builtins__ dictionary safe for strategy execution."""
    return {
        "abs": builtins.abs,
        "all": builtins.all,
        "any": builtins.any,
        "bin": builtins.bin,
        "bool": builtins.bool,
        "bytes": builtins.bytes,
        "bytearray": builtins.bytearray,
        "callable": builtins.callable,
        "chr": builtins.chr,
        "complex": builtins.complex,
        "dict": builtins.dict,
        "divmod": builtins.divmod,
        "enumerate": builtins.enumerate,
        "filter": builtins.filter,
        "float": builtins.float,
        "format": builtins.format,
        "frozenset": builtins.frozenset,
        "getattr": _safe_getattr,
        "hasattr": _safe_hasattr,
        "hash": builtins.hash,
        "hex": builtins.hex,
        "int": builtins.int,
        "isinstance": builtins.isinstance,
        "issubclass": builtins.issubclass,
        "iter": builtins.iter,
        "len": builtins.len,
        "list": builtins.list,
        "map": builtins.map,
        "max": builtins.max,
        "min": builtins.min,
        "next": builtins.next,
        "oct": builtins.oct,
        "ord": builtins.ord,
        "pow": builtins.pow,
        "print": _safe_print,
        "range": builtins.range,
        "repr": builtins.repr,
        "reversed": builtins.reversed,
        "round": builtins.round,
        "set": builtins.set,
        "slice": builtins.slice,
        "sorted": builtins.sorted,
        "str": builtins.str,
        "sum": builtins.sum,
        "super": builtins.super,
        "tuple": builtins.tuple,
        "zip": builtins.zip,
        "Exception": builtins.Exception,
        "ArithmeticError": builtins.ArithmeticError,
        "ZeroDivisionError": builtins.ZeroDivisionError,
        "ValueError": builtins.ValueError,
        "TypeError": builtins.TypeError,
        "KeyError": builtins.KeyError,
        "IndexError": builtins.IndexError,
        "AttributeError": builtins.AttributeError,
        "LookupError": builtins.LookupError,
        "RuntimeError": builtins.RuntimeError,
        "PermissionError": builtins.PermissionError,
        "StopIteration": builtins.StopIteration,
        "NotImplementedError": builtins.NotImplementedError,
        "AssertionError": builtins.AssertionError,
        "OverflowError": builtins.OverflowError,
        "True": True,
        "False": False,
        "None": None,
        "__build_class__": builtins.__build_class__,
        "__import__": _restricted_import,
    }


def exec_restricted_module(py_file: Path, module_name: str) -> types.ModuleType:
    """Execute a validated strategy file with restricted __builtins__."""
    spec = importlib.util.spec_from_file_location(module_name, str(py_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {py_file}")
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = build_restricted_builtins()
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def sanitize_json(value: Any) -> Any:
    """Recursively convert NaN/Inf, Path, and numpy scalars to JSON-safe primitives."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [sanitize_json(v) for v in value]
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            return sanitize_json(item_fn())
        except Exception:
            pass
    return str(value)


def build_synthetic_smoke_quotes(days: int = 32) -> Any:
    """Create deterministic 30+ trading-day synthetic 0050 + 2330 OHLCV+chip DataFrame."""
    import pandas as pd

    dates: list[str] = []
    cur = datetime(2026, 9, 1, tzinfo=_TAIPEI_TZ).date()
    while len(dates) < days:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)

    rows: list[dict[str, Any]] = []
    for i, d_str in enumerate(dates):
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


def insert_smoke_quotes(db_path: Path, df: Any, cfg: Any) -> None:
    """Populate synthetic smoke quotes into a temporary SQLite DB."""
    import core.data_manager as data_manager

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


def _encode_sandbox_json(value: Any) -> Any:
    """Recursively encode values for JSON IPC while preserving NaN/Inf floats."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return {"__twq_float__": "nan"}
        if math.isinf(value):
            return {"__twq_float__": "inf" if value > 0 else "-inf"}
        return value
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _encode_sandbox_json(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _encode_sandbox_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_encode_sandbox_json(v) for v in value]
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            return _encode_sandbox_json(item_fn())
        except Exception:
            pass
    return str(value)


def _decode_sandbox_json(value: Any) -> Any:
    """Restore NaN/Inf floats encoded by _encode_sandbox_json."""
    if isinstance(value, dict):
        if len(value) == 1 and "__twq_float__" in value:
            tag = value["__twq_float__"]
            if tag == "nan":
                return float("nan")
            if tag == "inf":
                return float("inf")
            if tag == "-inf":
                return float("-inf")
        return {k: _decode_sandbox_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_sandbox_json(v) for v in value]
    return value


def _config_to_dict(cfg: Any | None) -> dict[str, Any] | None:
    if cfg is None:
        return None
    target = _CONFIG_PROXY_TARGETS.get(cfg) if isinstance(cfg, _SafeConfigProxy) else cfg
    if target is None:
        return None
    raw = dataclasses.asdict(target)
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k in _SCRUBBED_CONFIG_FIELDS:
            out[k] = ""
        elif isinstance(v, Path):
            out[k] = str(v)
        else:
            out[k] = v
    return out


def _config_from_dict(data: dict[str, Any] | None) -> Any:
    import core.config as core_config

    if not data:
        cfg = core_config.get_config()
        if os.getenv("TWQ_SANDBOX_CHILD") == "1":
            for k in _SCRUBBED_CONFIG_FIELDS:
                if hasattr(cfg, k):
                    setattr(cfg, k, "")
        return cfg
    field_names = {f.name for f in dataclasses.fields(core_config.Config)}
    kwargs: dict[str, Any] = {}
    for k, v in data.items():
        if k not in field_names:
            continue
        if k in _SCRUBBED_CONFIG_FIELDS:
            kwargs[k] = ""
        elif k in ("BASE_DIR", "DB_PATH", "RESEARCH_CACHE_DB_PATH") and v is not None:
            kwargs[k] = Path(str(v))
        else:
            kwargs[k] = v
    cfg = core_config.Config(**kwargs)
    if os.getenv("TWQ_SANDBOX_CHILD") == "1":
        for k in _SCRUBBED_CONFIG_FIELDS:
            if hasattr(cfg, k):
                setattr(cfg, k, "")
    core_config._CONFIG = cfg
    return cfg


def _apply_child_resource_limits(timeout_sec: float, mem_mb: int = 1536) -> None:
    try:
        import resource
    except ImportError:
        return

    cpu_limit = max(2, int(math.ceil(timeout_sec)) + 1)
    try:
        _soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        if hard == resource.RLIM_INFINITY or cpu_limit <= hard:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, hard))
        else:
            resource.setrlimit(resource.RLIMIT_CPU, (hard, hard))
    except (ValueError, OSError, AttributeError):
        pass

    if sys.platform.startswith("linux"):
        mem_bytes = max(1536, int(mem_mb)) * 1024 * 1024
        try:
            _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            if hard == resource.RLIM_INFINITY or mem_bytes <= hard:
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, hard))
        except (ValueError, OSError, AttributeError):
            pass


def _build_child_env(
    *,
    plugins_dir: Path | str | None,
    force_builtin_only: bool,
    no_probe: bool = False,
) -> dict[str, str]:
    env = os.environ.copy()
    for secret_key in _SCRUBBED_ENV_VARS:
        env.pop(secret_key, None)
    env["TWQ_SANDBOX_CHILD"] = "1"
    if no_probe:
        env["TWQ_SANDBOX_NO_PROBE"] = "1"
    else:
        env.pop("TWQ_SANDBOX_NO_PROBE", None)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    repo_str = str(REPO_ROOT)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str
    if force_builtin_only:
        env["PLUGINS_DIR"] = ""
    elif plugins_dir is not None:
        env["PLUGINS_DIR"] = str(plugins_dir)
    return env


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def run_plugin_validation_subprocess(
    code: str,
    layer: str,
    timeout_sec: float = 10.0,
    config: Any | None = None,
) -> dict[str, Any]:
    """Validate candidate strategy code in an isolated subprocess with hard timeout."""
    ast_res = validate_strategy_ast(code, layer=layer, check_entrypoint=True)
    detected_hint = ast_res.plugin_names[0] if ast_res.plugin_names else None
    if not ast_res.valid:
        collision = any(
            is_reserved_or_builtin_plugin_id(name) for name in ast_res.plugin_names
        )
        return {
            "passed": False,
            "errors": list(ast_res.errors),
            "smoke_test_summary": "AST security/syntax check failed",
            "detected_name": detected_hint,
            "built_in_collision": collision,
        }

    with tempfile.TemporaryDirectory(prefix="twq_sbx_val_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        in_path = tmp_dir / "input.json"
        out_path = tmp_dir / "output.json"
        in_payload = {
            "code": code,
            "layer": layer,
            "timeout_sec": float(timeout_sec),
            "config": _config_to_dict(config),
        }
        in_path.write_text(json.dumps(in_payload, ensure_ascii=False), encoding="utf-8")

        env = _build_child_env(plugins_dir=None, force_builtin_only=True)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "core.strategy_sandbox",
                "validate",
                "--input",
                str(in_path),
                "--output",
                str(out_path),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _stdout, stderr = proc.communicate(timeout=float(timeout_sec))
        except subprocess.TimeoutExpired:
            _kill_process_group(proc)
            proc.communicate()
            msg = f"TimeoutError: Strategy validation timed out after {float(timeout_sec):.1f}s"
            return {
                "passed": False,
                "errors": [msg],
                "smoke_test_summary": msg,
                "detected_name": detected_hint,
                "built_in_collision": False,
            }

        if out_path.is_file():
            try:
                return json.loads(out_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass

        err_tail = (stderr or "").strip()[-400:]
        msg = (
            f"SandboxProcessError: Validation subprocess exited abnormally "
            f"(code={proc.returncode})" + (f": {err_tail}" if err_tail else "")
        )
        return {
            "passed": False,
            "errors": [msg],
            "smoke_test_summary": "Validation subprocess crashed",
            "detected_name": detected_hint,
            "built_in_collision": False,
        }


def _raise_mapped_sandbox_error(data: dict[str, Any]) -> None:
    err_type = str(data.get("error_type") or "RuntimeError")
    err_msg = str(data.get("error_message") or "Unknown error")
    exc_map: dict[str, type[Exception]] = {
        "KeyError": KeyError,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "ZeroDivisionError": ZeroDivisionError,
        "PermissionError": PermissionError,
        "TimeoutError": TimeoutError,
        "RuntimeError": RuntimeError,
        "FileNotFoundError": FileNotFoundError,
    }
    exc_cls = exc_map.get(err_type, RuntimeError)
    if exc_cls is RuntimeError and err_type != "RuntimeError":
        raise RuntimeError(f"{err_type}: {err_msg}")
    raise exc_cls(err_msg)


def probe_plugin_file_subprocess(
    py_file: Path,
    layer: str | None = None,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Probe an existing plugin .py file in an isolated child process."""
    if os.getenv("TWQ_SANDBOX_NO_PROBE") == "1":
        return {"ok": True, "errors": [], "plugins": [], "skipped_nested": True}

    if py_file.is_symlink():
        return {
            "ok": False,
            "errors": [f"PermissionError: Symlink plugin file forbidden: {py_file}"],
            "plugins": [],
        }

    try:
        code = py_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"], "plugins": []}

    ast_res = validate_strategy_ast(code, layer=layer, check_entrypoint=True)
    if not ast_res.valid:
        return {"ok": False, "errors": list(ast_res.errors), "plugins": []}

    with tempfile.TemporaryDirectory(prefix="twq_sbx_probe_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        in_path = tmp_dir / "input.json"
        out_path = tmp_dir / "output.json"
        in_payload = {
            "py_file": str(py_file.resolve()),
            "layer": layer,
            "timeout_sec": float(timeout_sec),
        }
        in_path.write_text(json.dumps(in_payload, ensure_ascii=False), encoding="utf-8")

        env = _build_child_env(plugins_dir=None, force_builtin_only=True, no_probe=True)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "core.strategy_sandbox",
                "probe",
                "--input",
                str(in_path),
                "--output",
                str(out_path),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _stdout, stderr = proc.communicate(timeout=float(timeout_sec))
        except subprocess.TimeoutExpired:
            _kill_process_group(proc)
            proc.communicate()
            return {
                "ok": False,
                "errors": [
                    f"TimeoutError: Plugin file probe timed out after {float(timeout_sec):.1f}s"
                ],
                "plugins": [],
            }

        if out_path.is_file():
            try:
                return json.loads(out_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass

        err_tail = (stderr or "").strip()[-400:]
        return {
            "ok": False,
            "errors": [
                f"SandboxProcessError: Plugin probe exited abnormally (code={proc.returncode})"
                + (f": {err_tail}" if err_tail else "")
            ],
            "plugins": [],
        }


def run_custom_screener_subprocess(
    py_file: Path | str,
    plugin_name: str,
    snapshot: Any,
    params: dict[str, Any] | None = None,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Evaluate a custom screener plugin in an isolated subprocess."""
    pf = Path(py_file)
    if pf.is_symlink() or not pf.is_file():
        raise PermissionError(f"Invalid custom screener plugin file: {py_file}")
    with tempfile.TemporaryDirectory(prefix="twq_sbx_escr_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        in_path = tmp_dir / "input.json"
        out_path = tmp_dir / "output.json"
        in_payload = _encode_sandbox_json(
            {
                "py_file": str(pf.resolve()),
                "plugin_name": plugin_name,
                "snapshot": snapshot,
                "params": params,
                "timeout_sec": float(timeout_sec),
            }
        )
        in_path.write_text(
            json.dumps(in_payload, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        env = _build_child_env(plugins_dir=None, force_builtin_only=True, no_probe=True)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "core.strategy_sandbox",
                "eval-screener",
                "--input",
                str(in_path),
                "--output",
                str(out_path),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _stdout, stderr = proc.communicate(timeout=float(timeout_sec))
        except subprocess.TimeoutExpired as exc:
            _kill_process_group(proc)
            proc.communicate()
            raise TimeoutError(
                f"Custom screener '{plugin_name}' evaluation timed out after {float(timeout_sec):.1f}s"
            ) from exc

        if out_path.is_file():
            try:
                data = _decode_sandbox_json(
                    json.loads(out_path.read_text(encoding="utf-8"))
                )
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Failed to read custom screener output: {exc}") from exc
            if data.get("ok"):
                return data
            _raise_mapped_sandbox_error(data)

        err_tail = (stderr or "").strip()[-400:]
        raise RuntimeError(
            f"Isolated screener evaluation crashed (code={proc.returncode})"
            + (f": {err_tail}" if err_tail else "")
        )


def run_custom_execution_hook_subprocess(
    py_file: Path | str,
    plugin_name: str,
    hook: str,
    *,
    snapshot: Any = None,
    equity: float = 0.0,
    free_cash: float = 0.0,
    trade: dict[str, Any] | None = None,
    quote: dict[str, Any] | None = None,
    indicators: dict[str, Any] | None = None,
    config: Any = None,
    params: dict[str, Any] | None = None,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Execute a custom execution plugin hook in an isolated subprocess."""
    pf = Path(py_file)
    if pf.is_symlink() or not pf.is_file():
        raise PermissionError(f"Invalid custom execution plugin file: {py_file}")
    with tempfile.TemporaryDirectory(prefix="twq_sbx_eexec_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        in_path = tmp_dir / "input.json"
        out_path = tmp_dir / "output.json"
        in_payload = _encode_sandbox_json(
            {
                "py_file": str(pf.resolve()),
                "plugin_name": plugin_name,
                "hook": hook,
                "snapshot": snapshot,
                "equity": float(equity),
                "free_cash": float(free_cash),
                "trade": trade,
                "quote": quote,
                "indicators": indicators,
                "config": _config_to_dict(config),
                "params": params,
                "timeout_sec": float(timeout_sec),
            }
        )
        in_path.write_text(
            json.dumps(in_payload, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        env = _build_child_env(plugins_dir=None, force_builtin_only=True, no_probe=True)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "core.strategy_sandbox",
                "eval-exec",
                "--input",
                str(in_path),
                "--output",
                str(out_path),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _stdout, stderr = proc.communicate(timeout=float(timeout_sec))
        except subprocess.TimeoutExpired as exc:
            _kill_process_group(proc)
            proc.communicate()
            raise TimeoutError(
                f"Custom execution '{plugin_name}.{hook}' timed out after {float(timeout_sec):.1f}s"
            ) from exc

        if out_path.is_file():
            try:
                data = _decode_sandbox_json(
                    json.loads(out_path.read_text(encoding="utf-8"))
                )
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Failed to read custom execution output: {exc}") from exc
            if data.get("ok"):
                res = data.get("result")
                if not isinstance(res, dict):
                    raise TypeError(f"{hook}() must return a dict, got {type(res).__name__}")
                return res
            _raise_mapped_sandbox_error(data)

        err_tail = (stderr or "").strip()[-400:]
        raise RuntimeError(
            f"Isolated execution hook crashed (code={proc.returncode})"
            + (f": {err_tail}" if err_tail else "")
        )


def run_backtest_isolated(
    symbol: str,
    screener_id: str,
    execution_id: str = "DEFAULT_ATR",
    start_date: str | None = None,
    end_date: str | None = None,
    initial_capital: float = 1_000_000.0,
    min_broker_fee: float | None = None,
    screener_params: dict[str, Any] | None = None,
    execution_params: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
    progress_cb: Callable[[str], None] | None = None,
    config: Any | None = None,
    timeout_sec: float = 60.0,
    plugins_dir: Path | str | None = None,
    plugin_files: list[str] | None = None,
) -> dict[str, Any]:
    """Execute backtest_engine.run_backtest in an isolated subprocess with wall-clock timeout."""
    with tempfile.TemporaryDirectory(prefix="twq_sbx_bt_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        in_path = tmp_dir / "input.json"
        out_path = tmp_dir / "output.json"

        in_payload = {
            "symbol": symbol,
            "screener_id": screener_id,
            "execution_id": execution_id,
            "start_date": start_date,
            "end_date": end_date,
            "initial_capital": initial_capital,
            "min_broker_fee": min_broker_fee,
            "screener_params": screener_params,
            "execution_params": execution_params,
            "db_path": str(db_path) if db_path is not None else None,
            "config": _config_to_dict(config),
            "plugins_dir": str(plugins_dir) if plugins_dir is not None else None,
            "plugin_files": [str(p) for p in plugin_files] if plugin_files is not None else None,
            "timeout_sec": float(timeout_sec),
        }
        in_path.write_text(json.dumps(in_payload, ensure_ascii=False), encoding="utf-8")

        env = _build_child_env(
            plugins_dir=None,
            force_builtin_only=True,
        )
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "core.strategy_sandbox",
                "backtest",
                "--input",
                str(in_path),
                "--output",
                str(out_path),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

        stderr_chunks: list[str] = []

        def _read_stdout() -> None:
            if proc.stdout is None:
                return
            try:
                for line in proc.stdout:
                    if line.startswith(PROGRESS_PREFIX):
                        raw_msg = line[len(PROGRESS_PREFIX) :].strip()
                        try:
                            msg = json.loads(raw_msg)
                        except ValueError:
                            msg = raw_msg
                        if progress_cb is not None:
                            try:
                                progress_cb(str(msg))
                            except Exception:
                                pass
            except ValueError:
                pass

        def _read_stderr() -> None:
            if proc.stderr is None:
                return
            try:
                stderr_chunks.append(proc.stderr.read())
            except ValueError:
                pass

        t_out = threading.Thread(target=_read_stdout, daemon=True)
        t_err = threading.Thread(target=_read_stderr, daemon=True)
        t_out.start()
        t_err.start()

        try:
            proc.wait(timeout=float(timeout_sec))
        except subprocess.TimeoutExpired as exc:
            _kill_process_group(proc)
            proc.wait()
            t_out.join(timeout=1.0)
            t_err.join(timeout=1.0)
            raise TimeoutError(
                f"Custom strategy backtest timed out after {float(timeout_sec):.1f}s"
            ) from exc

        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

        if out_path.is_file():
            try:
                data = json.loads(out_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Failed to read isolated backtest output: {exc}") from exc
            if data.get("ok"):
                return data["result"]
            err_type = str(data.get("error_type") or "RuntimeError")
            err_msg = str(data.get("error_message") or "Unknown error")
            exc_map: dict[str, type[Exception]] = {
                "KeyError": KeyError,
                "ValueError": ValueError,
                "TypeError": TypeError,
                "ZeroDivisionError": ZeroDivisionError,
                "PermissionError": PermissionError,
                "TimeoutError": TimeoutError,
                "RuntimeError": RuntimeError,
            }
            exc_cls = exc_map.get(err_type, RuntimeError)
            if exc_cls is RuntimeError and err_type != "RuntimeError":
                raise RuntimeError(f"{err_type}: {err_msg}")
            raise exc_cls(err_msg)

        err_tail = "".join(stderr_chunks).strip()[-400:]
        raise RuntimeError(
            f"Isolated backtest subprocess crashed (code={proc.returncode})"
            + (f": {err_tail}" if err_tail else "")
        )


def _child_validate_plugin(payload: dict[str, Any]) -> dict[str, Any]:
    code = str(payload.get("code") or "")
    layer = str(payload.get("layer") or "screener")
    timeout_sec = float(payload.get("timeout_sec") or 10.0)
    _apply_child_resource_limits(timeout_sec)

    ast_res = validate_strategy_ast(code, layer=layer, check_entrypoint=True)
    detected_name: str | None = ast_res.plugin_names[0] if ast_res.plugin_names else None
    if not ast_res.valid:
        return {
            "passed": False,
            "errors": list(ast_res.errors),
            "smoke_test_summary": "AST security/syntax check failed",
            "detected_name": detected_name,
            "built_in_collision": any(
                is_reserved_or_builtin_plugin_id(n) for n in ast_res.plugin_names
            ),
        }

    cfg = _config_from_dict(payload.get("config"))
    import core.backtest_engine as backtest_engine
    import core.data_manager as data_manager
    import core.feature_engine as feature_engine
    import plugins.registry as plugins_registry

    mod_name = f"_twq_ai_smoke_{uuid4().hex[:8]}"
    captured_stdout = io.StringIO()
    old_stdout = sys.stdout
    try:
        with tempfile.TemporaryDirectory(prefix="twq_ai_smoke_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            tmp_py = tmp_dir / "candidate_plugin.py"
            tmp_py.write_text(code, encoding="utf-8")
            resolved_tmp_py = str(tmp_py.resolve())

            sys.stdout = captured_stdout
            try:
                exec_restricted_module(tmp_py, mod_name)
            except PermissionError as exc:
                return {
                    "passed": False,
                    "errors": [f"PermissionError: {exc}"],
                    "smoke_test_summary": f"Built-in collision: {exc}",
                    "detected_name": detected_name,
                    "built_in_collision": True,
                }

            if layer == "screener":
                matched_scr = [
                    s
                    for s in plugins_registry.list_screeners()
                    if s.file_path == resolved_tmp_py
                ]
                if not matched_scr:
                    return {
                        "passed": False,
                        "errors": [
                            "Generated screener code did not register any plugin with @register_screener"
                        ],
                        "smoke_test_summary": "Interface contract failed",
                        "detected_name": detected_name,
                        "built_in_collision": False,
                    }
                cand_scr = matched_scr[-1]
                detected_name = cand_scr.name
            else:
                matched_exec = [
                    e
                    for e in plugins_registry.list_executions()
                    if e.file_path == resolved_tmp_py
                ]
                if not matched_exec:
                    return {
                        "passed": False,
                        "errors": [
                            "Generated execution code did not register any plugin with @register_execution"
                        ],
                        "smoke_test_summary": "Interface contract failed",
                        "detected_name": detected_name,
                        "built_in_collision": False,
                    }
                cand_exec = matched_exec[-1]
                detected_name = cand_exec.name

            if is_reserved_or_builtin_plugin_id(detected_name):
                return {
                    "passed": False,
                    "errors": [
                        f"PermissionError: Cannot override built-in or reserved plugin '{detected_name}'"
                    ],
                    "smoke_test_summary": "Built-in ID collision",
                    "detected_name": detected_name,
                    "built_in_collision": True,
                }

            smoke_db = tmp_dir / "smoke.db"
            data_manager.init_db(smoke_db, config=cfg)
            smoke_df = build_synthetic_smoke_quotes(days=32)
            insert_smoke_quotes(smoke_db, smoke_df, cfg)
            features = feature_engine.compute_features(
                smoke_df, benchmark_id="0050", config=cfg
            )
            last_date = sorted(features.keys())[-1]
            sample_snap = features[last_date]["2330"]

            if layer == "screener":
                res = cand_scr.evaluate(sample_snap)
                if not hasattr(res, "passed") or not hasattr(res, "score"):
                    raise TypeError(
                        "Screener evaluate() must return ScreenResult(passed, score, reason)"
                    )
                bt_res = backtest_engine.run_backtest(
                    symbol="2330",
                    screener_id=cand_scr.name,
                    execution_id="DEFAULT_ATR",
                    db_path=smoke_db,
                    config=cfg,
                )
                smoke_summary = sanitize_json(
                    {
                        "layer": "screener",
                        "plugin_id": cand_scr.name,
                        "sample_passed": bool(res.passed),
                        "sample_score": float(res.score),
                        "total_trades": bt_res["metrics"]["total_trades"],
                        "final_equity": bt_res["metrics"]["final_equity"],
                    }
                )
            else:
                safe_cfg = make_safe_config_proxy(cfg)
                sizing = cand_exec.on_sizing(sample_snap, 1_000_000.0, 1_000_000.0, safe_cfg)
                if not isinstance(sizing, dict):
                    raise TypeError("on_sizing() must return a dict")
                raw_lots = sizing.get("order_lots")
                raw_tstop = sizing.get("time_stop_days")
                fake_trade = {
                    "stock_id": "2330",
                    "ref_price": sample_snap.close,
                    "trigger_close": sample_snap.close,
                    "valid_date": last_date,
                    "entry_price": sample_snap.close,
                    "peak_price": sample_snap.high,
                    "stop_loss_price": round(sample_snap.close * 0.94, 2),
                    "order_lots": max(1, int(1 if raw_lots is None else raw_lots)),
                    "status": "APPROVED",
                    "holding_days": 1,
                    "is_breakeven_active": False,
                    "breakeven_active": False,
                    "max_open_gap_pct": float(cfg.DEFAULT_MAX_OPEN_GAP_PCT),
                    "time_stop_days": int(5 if raw_tstop is None else raw_tstop),
                }
                quote = {
                    "open": sample_snap.open,
                    "high": sample_snap.high,
                    "low": sample_snap.low,
                    "close": sample_snap.close,
                    "volume": sample_snap.volume,
                }
                entry = cand_exec.on_entry_quote(fake_trade, quote, safe_cfg)
                if not isinstance(entry, dict) or "action" not in entry:
                    raise TypeError("on_entry_quote() must return a dict with 'action'")
                pos = cand_exec.on_position_quote(
                    fake_trade,
                    quote,
                    {"ma5": sample_snap.ma5, "ma10": sample_snap.ma10},
                    safe_cfg,
                )
                if not isinstance(pos, dict) or "action" not in pos:
                    raise TypeError(
                        "on_position_quote() must return a dict with 'action'"
                    )
                bt_res = backtest_engine.run_backtest(
                    symbol="2330",
                    screener_id="MOMENTUM",
                    execution_id=cand_exec.name,
                    db_path=smoke_db,
                    config=cfg,
                )
                smoke_summary = sanitize_json(
                    {
                        "layer": "execution",
                        "plugin_id": cand_exec.name,
                        "sample_sizing_lots": sizing.get("order_lots"),
                        "sample_entry_action": entry.get("action"),
                        "sample_position_action": pos.get("action"),
                        "total_trades": bt_res["metrics"]["total_trades"],
                        "final_equity": bt_res["metrics"]["final_equity"],
                    }
                )

            return {
                "passed": True,
                "errors": [],
                "smoke_test_summary": smoke_summary,
                "detected_name": detected_name,
                "built_in_collision": False,
            }
    except BaseException as exc:
        return {
            "passed": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
            "smoke_test_summary": f"Validation failed: {type(exc).__name__}: {exc}",
            "detected_name": detected_name,
            "built_in_collision": isinstance(exc, PermissionError)
            and bool(detected_name and is_reserved_or_builtin_plugin_id(detected_name)),
        }
    finally:
        sys.stdout = old_stdout


def _child_probe_plugin(payload: dict[str, Any]) -> dict[str, Any]:
    py_file = Path(str(payload["py_file"]))
    layer = payload.get("layer")
    timeout_sec = float(payload.get("timeout_sec") or 5.0)
    _apply_child_resource_limits(timeout_sec)

    if py_file.is_symlink():
        return {
            "ok": False,
            "errors": [f"PermissionError: Symlink plugin file forbidden: {py_file}"],
            "plugins": [],
        }
    code = py_file.read_text(encoding="utf-8")
    ast_res = validate_strategy_ast(code, layer=layer, check_entrypoint=True)
    if not ast_res.valid:
        return {"ok": False, "errors": list(ast_res.errors), "plugins": []}

    import plugins.registry as plugins_registry

    mod_name = f"_twq_probe_{uuid4().hex[:8]}"
    resolved = str(py_file.resolve())
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        exec_restricted_module(py_file, mod_name)
    except BaseException as exc:
        return {
            "ok": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
            "plugins": [],
        }
    finally:
        sys.stdout = old_stdout

    found: list[dict[str, Any]] = []
    for s in plugins_registry.list_screeners():
        if s.file_path == resolved:
            if is_reserved_or_builtin_plugin_id(s.name):
                return {
                    "ok": False,
                    "errors": [f"PermissionError: Cannot override built-in plugin '{s.name}'"],
                    "plugins": [],
                }
            meta = s.to_dict()
            meta["layer"] = "screener"
            meta["file_path"] = resolved
            found.append(meta)
    for e in plugins_registry.list_executions():
        if e.file_path == resolved:
            if is_reserved_or_builtin_plugin_id(e.name):
                return {
                    "ok": False,
                    "errors": [f"PermissionError: Cannot override built-in plugin '{e.name}'"],
                    "plugins": [],
                }
            meta = e.to_dict()
            meta["layer"] = "execution"
            meta["file_path"] = resolved
            found.append(meta)

    if not found:
        return {
            "ok": False,
            "errors": ["Plugin file did not register any screener or execution plugin"],
            "plugins": [],
        }
    return {"ok": True, "errors": [], "plugins": found}


def _reconstruct_snapshot(snap_data: Any) -> Any:
    import core.feature_engine as feature_engine

    if not isinstance(snap_data, dict):
        return snap_data
    valid_fields = {f.name for f in dataclasses.fields(feature_engine.FeatureSnapshot)}
    if "date" in snap_data and "stock_id" in snap_data:
        kwargs = {k: v for k, v in snap_data.items() if k in valid_fields}
        return feature_engine.FeatureSnapshot(**kwargs)
    return types.SimpleNamespace(**snap_data)


def _child_eval_screener(payload: dict[str, Any]) -> dict[str, Any]:
    timeout_sec = float(payload.get("timeout_sec") or 5.0)
    _apply_child_resource_limits(timeout_sec)

    py_file = Path(str(payload["py_file"]))
    plugin_name = str(payload["plugin_name"])
    if py_file.is_symlink() or not py_file.is_file():
        return {
            "ok": False,
            "error_type": "PermissionError",
            "error_message": f"Invalid custom screener plugin file: {py_file}",
        }

    import plugins.registry as plugins_registry

    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        plugins_registry.reload_plugins(force_builtin_only=True)
        code = py_file.read_text(encoding="utf-8")
        validate_strategy_ast(code, layer="screener", check_entrypoint=True, raise_on_error=True)
        exec_restricted_module(py_file, f"_twq_eval_scr_{uuid4().hex[:8]}")
        spec = plugins_registry.get_screener(plugin_name)
        snap = _reconstruct_snapshot(payload.get("snapshot"))
        res = spec.evaluate(snap, payload.get("params"))
        if not hasattr(res, "passed") or not hasattr(res, "score"):
            raise TypeError(
                "Screener evaluate() must return ScreenResult(passed, score, reason)"
            )
        return {
            "ok": True,
            "passed": bool(res.passed),
            "score": float(res.score),
            "reason": str(getattr(res, "reason", "")),
        }
    except BaseException as exc:
        return {
            "ok": False,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
    finally:
        sys.stdout = old_stdout


def _child_eval_exec(payload: dict[str, Any]) -> dict[str, Any]:
    timeout_sec = float(payload.get("timeout_sec") or 5.0)
    _apply_child_resource_limits(timeout_sec)

    py_file = Path(str(payload["py_file"]))
    plugin_name = str(payload["plugin_name"])
    hook = str(payload["hook"])
    if py_file.is_symlink() or not py_file.is_file():
        return {
            "ok": False,
            "error_type": "PermissionError",
            "error_message": f"Invalid custom execution plugin file: {py_file}",
        }

    cfg = _config_from_dict(payload.get("config"))
    safe_cfg = make_safe_config_proxy(cfg)
    import plugins.registry as plugins_registry

    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        plugins_registry.reload_plugins(force_builtin_only=True)
        code = py_file.read_text(encoding="utf-8")
        validate_strategy_ast(code, layer="execution", check_entrypoint=True, raise_on_error=True)
        exec_restricted_module(py_file, f"_twq_eval_exec_{uuid4().hex[:8]}")
        spec = plugins_registry.get_execution(plugin_name)
        params = payload.get("params")
        if hook == "on_sizing":
            snap = _reconstruct_snapshot(payload.get("snapshot"))
            res = spec.on_sizing(
                snap,
                float(payload.get("equity") or 0.0),
                float(payload.get("free_cash") or 0.0),
                safe_cfg,
                params=params,
            )
        elif hook == "on_entry_quote":
            res = spec.on_entry_quote(
                dict(payload.get("trade") or {}),
                dict(payload.get("quote") or {}),
                safe_cfg,
                params=params,
            )
        elif hook == "on_position_quote":
            res = spec.on_position_quote(
                dict(payload.get("trade") or {}),
                dict(payload.get("quote") or {}),
                dict(payload.get("indicators") or {}),
                safe_cfg,
                params=params,
            )
        else:
            raise ValueError(f"Unsupported execution hook: {hook!r}")
        if not isinstance(res, dict):
            raise TypeError(f"{hook}() must return a dict, got {type(res).__name__}")
        return {"ok": True, "result": res}
    except BaseException as exc:
        return {
            "ok": False,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
    finally:
        sys.stdout = old_stdout


def _load_targeted_custom_plugins_from_dir(
    *,
    plugins_dir: Path,
    needed_custom: set[str],
    timeout_sec: float,
) -> None:
    if not needed_custom or not plugins_dir.is_dir():
        return
    loaded_idx = 0
    for sub in ("screeners", "executions"):
        sub_dir = plugins_dir / sub
        if sub_dir.is_symlink() or not sub_dir.is_dir():
            continue
        layer = "screener" if sub == "screeners" else "execution"
        for py_file in sorted(sub_dir.glob("*.py")):
            if py_file.name == "__init__.py" or py_file.name.startswith("_"):
                continue
            if py_file.is_symlink():
                continue
            try:
                resolved_file = py_file.resolve()
            except OSError:
                continue
            if not resolved_file.is_relative_to(plugins_dir):
                continue
            if is_builtin_plugin_path(f"{sub}/{py_file.name}"):
                continue
            try:
                code = resolved_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            ast_res = validate_strategy_ast(code, layer=layer, check_entrypoint=True)
            if not ast_res.valid:
                continue
            if ast_res.plugin_names:
                if set(ast_res.plugin_names).isdisjoint(needed_custom):
                    continue
            else:
                probe_res = probe_plugin_file_subprocess(
                    py_file, layer=layer, timeout_sec=min(3.0, float(timeout_sec))
                )
                if not probe_res.get("ok"):
                    continue
                probed_names = {
                    str(p.get("name", "")).strip().upper()
                    for p in (probe_res.get("plugins") or [])
                    if isinstance(p, dict)
                }
                if probed_names.isdisjoint(needed_custom):
                    continue
            loaded_idx += 1
            exec_restricted_module(
                resolved_file, f"_twq_bt_targeted_{sub}_{py_file.stem}_{loaded_idx}"
            )


def _child_run_backtest(payload: dict[str, Any]) -> dict[str, Any]:
    timeout_sec = float(payload.get("timeout_sec") or 60.0)
    _apply_child_resource_limits(timeout_sec)

    cfg = _config_from_dict(payload.get("config"))
    import core.backtest_engine as backtest_engine
    import plugins.registry as plugins_registry

    plugins_registry.reload_plugins(force_builtin_only=True)
    plugin_files = payload.get("plugin_files")
    if plugin_files is not None:
        for idx, pf_raw in enumerate(plugin_files):
            pf = Path(str(pf_raw))
            if not pf.is_file() or pf.is_symlink() or pf.parent.is_symlink():
                raise PermissionError(f"Invalid custom plugin file: {pf_raw}")
            code = pf.read_text(encoding="utf-8")
            layer_hint = (
                "execution"
                if pf.parent.name == "executions"
                else ("screener" if pf.parent.name == "screeners" else None)
            )
            validate_strategy_ast(
                code, layer=layer_hint, check_entrypoint=True, raise_on_error=True
            )
            exec_restricted_module(pf, f"_twq_bt_custom_{idx}_{pf.stem}")
    else:
        plugins_dir_raw = payload.get("plugins_dir")
        if plugins_dir_raw:
            plugins_dir = Path(str(plugins_dir_raw)).expanduser().resolve()
            raw_scr_ids = [
                p.strip().upper()
                for p in str(payload.get("screener_id") or "").split(",")
                if p.strip()
            ]
            needed_ids: set[str] = {
                sid for sid in raw_scr_ids if sid not in RESERVED_PLUGIN_IDS
            }
            exec_id = str(payload.get("execution_id") or "DEFAULT_ATR").strip().upper()
            if exec_id:
                needed_ids.add(exec_id)
            needed_custom = needed_ids - BUILTIN_PLUGIN_IDS
            if needed_custom:
                _load_targeted_custom_plugins_from_dir(
                    plugins_dir=plugins_dir,
                    needed_custom=needed_custom,
                    timeout_sec=timeout_sec,
                )

    real_stdout = sys.stdout

    def _stream_progress(msg: str) -> None:
        real_stdout.write(f"{PROGRESS_PREFIX}{json.dumps(str(msg), ensure_ascii=False)}\n")
        real_stdout.flush()

    sys.stdout = io.StringIO()
    try:
        res = backtest_engine.run_backtest(
            symbol=payload["symbol"],
            screener_id=payload["screener_id"],
            execution_id=payload.get("execution_id") or "DEFAULT_ATR",
            start_date=payload.get("start_date"),
            end_date=payload.get("end_date"),
            initial_capital=float(payload.get("initial_capital") or 1_000_000.0),
            min_broker_fee=payload.get("min_broker_fee"),
            screener_params=payload.get("screener_params"),
            execution_params=payload.get("execution_params"),
            db_path=payload.get("db_path"),
            progress_cb=_stream_progress,
            config=cfg,
        )
        return {"ok": True, "result": sanitize_json(res)}
    except BaseException as exc:
        return {
            "ok": False,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
    finally:
        sys.stdout = real_stdout


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="tw_quant_system strategy sandbox worker")
    parser.add_argument(
        "mode",
        choices=("validate", "probe", "backtest", "eval-screener", "eval-exec"),
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    out_path = Path(args.output)
    raw_payload = json.loads(in_path.read_text(encoding="utf-8"))

    if args.mode == "validate":
        result = _child_validate_plugin(raw_payload)
        encoded = sanitize_json(result)
    elif args.mode == "probe":
        result = _child_probe_plugin(raw_payload)
        encoded = sanitize_json(result)
    elif args.mode == "eval-screener":
        result = _child_eval_screener(_decode_sandbox_json(raw_payload))
        encoded = _encode_sandbox_json(result)
    elif args.mode == "eval-exec":
        result = _child_eval_exec(_decode_sandbox_json(raw_payload))
        encoded = _encode_sandbox_json(result)
    else:
        result = _child_run_backtest(raw_payload)
        encoded = sanitize_json(result)

    out_path.write_text(
        json.dumps(encoded, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())

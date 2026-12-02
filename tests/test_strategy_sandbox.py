"""Unit and subprocess isolation tests for core/strategy_sandbox.py."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest

import core.config as core_config
import core.data_manager as data_manager
import core.strategy_sandbox as sb

REPO_ROOT = Path(__file__).resolve().parent.parent

VALID_SCREENER_CODE = '''"""Valid custom screener."""
from __future__ import annotations

import math
from typing import Any
from core.feature_engine import FeatureSnapshot
from plugins.registry import ScreenResult, register_screener


@register_screener(
    name="SBX_VALID_SCR",
    display_name="Sandbox Valid Screener",
    regime="ANY",
    max_slots=2,
)
def evaluate(f: FeatureSnapshot, params: dict[str, Any] | None = None) -> ScreenResult:
    close = float(getattr(f, "close", 0.0) or 0.0)
    if not math.isfinite(close) or close <= 0:
        return ScreenResult(passed=False, score=0.0, reason="bad")
    return ScreenResult(passed=close >= 50.0, score=round(close, 2), reason="ok")
'''

VALID_EXEC_CODE = '''"""Valid custom execution plugin."""
from __future__ import annotations

from typing import Any
from plugins.registry import ExecutionPlugin, register_execution


@register_execution(
    name="SBX_VALID_EXEC",
    display_name="Sandbox Valid Exec",
    description="Valid custom execution",
)
class SbxValidExec(ExecutionPlugin):
    def _helper(self, x: float) -> float:
        return round(x * 0.94, 2)

    def on_sizing(
        self,
        snapshot: Any,
        equity: float,
        free_cash: float,
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        close = float(getattr(snapshot, "close", 0.0) or 0.0)
        return {
            "order_lots": 1 if (close > 0 and free_cash >= close * 1000) else 0,
            "stop_loss_price": self._helper(close),
            "max_open_gap_pct": 0.02,
            "time_stop_days": 5,
        }

    def on_entry_quote(self, trade, quote, config, params=None):
        return {"action": "FILL", "raw_price": float(quote["open"]), "reason": "OPEN"}

    def on_position_quote(self, trade, quote, indicators, config, params=None):
        return {"action": "HOLD"}
'''


def test_builtin_paths_and_ids_helpers():
    assert len(sb.BUILTIN_PLUGIN_PATHS) == 9
    assert len(sb.BUILTIN_PLUGIN_IDS) == 9

    for rel in sb.BUILTIN_PLUGIN_PATHS:
        assert sb.is_builtin_plugin_path(rel) is True
        assert sb.is_builtin_plugin_path(rel.upper()) is True
        assert sb.is_builtin_plugin_path(f"./plugins/{rel}") is True
        assert sb.is_builtin_plugin_path(rel.replace("/", "\\")) is True

    assert sb.is_builtin_plugin_path("screeners/custom_momentum.py") is False
    assert sb.is_builtin_plugin_path("executions/custom_exec.py") is False

    for bid in sb.BUILTIN_PLUGIN_IDS:
        assert sb.is_builtin_plugin_id(bid) is True
        assert sb.is_builtin_plugin_id(bid.lower()) is True
        assert sb.is_reserved_or_builtin_plugin_id(bid) is True

    for rid in ("NONE", "none", "EXECUTION_ONLY"):
        assert sb.is_builtin_plugin_id(rid) is False
        assert sb.is_reserved_or_builtin_plugin_id(rid) is True

    assert sb.is_reserved_or_builtin_plugin_id("MY_CUSTOM_STRAT") is False


def test_ast_allows_all_9_builtins_and_valid_templates():
    for rel in sorted(sb.BUILTIN_PLUGIN_PATHS):
        p = REPO_ROOT / "plugins" / rel
        res = sb.validate_strategy_ast(
            p.read_text(encoding="utf-8"),
            layer="execution" if rel.startswith("executions/") else "screener",
            check_entrypoint=True,
            allow_builtin_ids=True,
        )
        assert res.valid is True, f"Built-in {rel} failed AST check: {res.errors}"

    res_s = sb.validate_strategy_ast(VALID_SCREENER_CODE, layer="screener")
    assert res_s.valid is True
    assert res_s.plugin_names == ("SBX_VALID_SCR",)
    assert res_s.detected_layer == "screener"

    res_e = sb.validate_strategy_ast(VALID_EXEC_CODE, layer="execution")
    assert res_e.valid is True
    assert res_e.plugin_names == ("SBX_VALID_EXEC",)
    assert res_e.detected_layer == "execution"

    # collections.abc and safe stdlib modules pass
    stdlib_ok = '''
import math, cmath, statistics, decimal, fractions, datetime, re, typing
import collections, collections.abc, itertools, dataclasses, enum, numbers, bisect, heapq, copy
from collections.abc import Callable
from plugins.registry import register_screener, ScreenResult

@register_screener(name="STDLIB_OK", display_name="Stdlib OK")
def evaluate(f, params=None):
    _ = hasattr(f, "atr_14")
    return ScreenResult(passed=math.isfinite(getattr(f, "close", 0.0)), score=1.0, reason="ok")
'''
    assert sb.validate_strategy_ast(stdlib_ok, layer="screener").valid is True


@pytest.mark.parametrize(
    "bad_code",
    [
        "",
        "   \n  ",
        "x = 1\x00\n",
        "import os\n" + VALID_SCREENER_CODE,
        "import sys\n" + VALID_SCREENER_CODE,
        "import subprocess\n" + VALID_SCREENER_CODE,
        "import socket\n" + VALID_SCREENER_CODE,
        "import requests\n" + VALID_SCREENER_CODE,
        "import urllib.request\n" + VALID_SCREENER_CODE,
        "import pathlib\n" + VALID_SCREENER_CODE,
        "import shutil\n" + VALID_SCREENER_CODE,
        "import sqlite3\n" + VALID_SCREENER_CODE,
        "import importlib\n" + VALID_SCREENER_CODE,
        "import ctypes\n" + VALID_SCREENER_CODE,
        "import pickle\n" + VALID_SCREENER_CODE,
        "import builtins\n" + VALID_SCREENER_CODE,
        "import functools\n" + VALID_SCREENER_CODE,
        "import pandas\n" + VALID_SCREENER_CODE,
        "import pandas as pd\n" + VALID_SCREENER_CODE,
        "import numpy\n" + VALID_SCREENER_CODE,
        "from numpy.ctypeslib import load_library\n" + VALID_SCREENER_CODE,
        "from . import helper\n" + VALID_SCREENER_CODE,
        "from math import *\n" + VALID_SCREENER_CODE,
        "import __future__\n" + VALID_SCREENER_CODE,
        "from __future__ import division\n" + VALID_SCREENER_CODE,
        "import plugins.registry\n" + VALID_SCREENER_CODE,
        "from core.config import _CONFIG\n" + VALID_SCREENER_CODE,
        "def bad(:\n    pass\n",
    ],
)
def test_ast_rejects_disallowed_imports_and_syntax(bad_code: str):
    res = sb.validate_strategy_ast(bad_code, layer="screener", check_entrypoint=False)
    assert res.valid is False
    assert len(res.errors) >= 1


def test_ast_rejects_size_and_ast_bombs():
    oversized = VALID_SCREENER_CODE + "\n# " + ("a" * sb.MAX_STRATEGY_CODE_BYTES)
    assert sb.validate_strategy_ast(oversized, layer="screener").valid is False

    deep = "x = " + ("[" * 80) + "1" + ("]" * 80)
    assert sb.validate_strategy_ast(deep, check_entrypoint=False).valid is False

    wide = "\n".join(["x = 1 + 1"] * 3000)
    assert sb.validate_strategy_ast(wide, check_entrypoint=False).valid is False


@pytest.mark.parametrize(
    "exploit_snippet",
    [
        "eval('1+1')",
        "exec('x=1')",
        "compile('x=1', '<x>', 'exec')",
        "__import__('os')",
        "open('/etc/passwd')",
        "setattr(f, 'close', 1)",
        "delattr(f, 'close')",
        "globals()",
        "locals()",
        "vars()",
        "dir()",
        "breakpoint()",
        "memoryview(b'abc')",
        "type('X', (), {})",
        "object()",
        "x = ().__class__.__base__.__subclasses__()",
        "x = evaluate.__globals__",
        "x = f.gi_frame.f_globals",
        "getattr(f, '__class__')",
        "getattr(f, '_private')",
        "getattr(f, 'sys')",
        "getattr(f, name='close')",
        "hasattr(f, '_dict')",
        "class Foo:\n    def __del__(self): pass",
        # Stdlib sub-module escapes
        "import statistics\nx = statistics.sys.modules['os']",
        "import enum\nx = enum.bltns.open('/etc/passwd')",
        "import dataclasses\nx = dataclasses.inspect.os.system('id')",
        "import re\nx = re._compiler",
        "import collections\nx = collections._sys",
        "import fractions\nx = fractions.operator",
        # Protected project symbol mutations
        "from plugins.registry import ExecutionPlugin\nExecutionPlugin.on_sizing = lambda *a: {}",
        "from plugins.registry import ExecutionPlugin\nE = ExecutionPlugin\nE.on_sizing = lambda *a: {}",
        "from core.feature_engine import FeatureSnapshot\nFeatureSnapshot.close = 1",
        "from core.config import Config\ndel Config.DB_PATH",
    ],
)
def test_ast_rejects_unsafe_builtins_dunder_and_module_escapes(exploit_snippet: str):
    code = f"""
from plugins.registry import register_screener, ScreenResult
@register_screener(name="EXPLOIT_TEST", display_name="Exploit")
def evaluate(f, params=None):
    {exploit_snippet.replace(chr(10), chr(10) + "    ")}
    return ScreenResult(passed=False, score=0.0, reason="x")
"""
    res = sb.validate_strategy_ast(code, layer="screener", check_entrypoint=False)
    assert res.valid is False, f"Exploit snippet unexpectedly passed AST: {exploit_snippet}"


def test_runtime_restricted_builtins_and_wrapped_stdlib(tmp_path: Path):
    py_file = tmp_path / "runtime_probe.py"
    py_file.write_text(
        """
import statistics
import collections.abc
from collections.abc import Callable
from plugins.registry import register_screener, ScreenResult

class _Obj:
    close = 123.0
    _secret = 999

def check_stdlib():
    assert callable(Callable)
    assert statistics.mean([1.0, 2.0, 3.0]) == 2.0
    assert getattr(_Obj(), "close", 0.0) == 123.0
    return True

def try_blocked_hasattr():
    return hasattr(statistics, "sys")

def try_dynamic_private_getattr():
    key = "_" + "secret"
    return getattr(_Obj(), key)

def try_dynamic_os_import():
    mod = "o" + "s"
    return __import__(mod)
""",
        encoding="utf-8",
    )
    mod = sb.exec_restricted_module(py_file, "_twq_test_runtime_probe")
    assert mod.check_stdlib() is True
    assert not hasattr(mod.statistics, "sys")
    assert not hasattr(mod.statistics, "random")
    with pytest.raises(PermissionError):
        mod.try_blocked_hasattr()
    with pytest.raises(PermissionError):
        mod.try_dynamic_private_getattr()
    with pytest.raises(ImportError):
        mod.try_dynamic_os_import()


def test_run_plugin_validation_subprocess_valid_crash_timeout_and_collision():
    cfg = core_config.get_config()

    ok_scr = sb.run_plugin_validation_subprocess(VALID_SCREENER_CODE, "screener", timeout_sec=10.0, config=cfg)
    assert ok_scr["passed"] is True, ok_scr
    assert ok_scr["detected_name"] == "SBX_VALID_SCR"
    assert ok_scr["smoke_test_summary"]["total_trades"] >= 0

    ok_exec = sb.run_plugin_validation_subprocess(VALID_EXEC_CODE, "execution", timeout_sec=10.0, config=cfg)
    assert ok_exec["passed"] is True, ok_exec
    assert ok_exec["detected_name"] == "SBX_VALID_EXEC"

    # Execution plugin returning None for order_lots / time_stop_days must not crash Stage 3
    none_fields_exec = VALID_EXEC_CODE.replace(
        '"order_lots": 1 if (close > 0 and free_cash >= close * 1000) else 0,',
        '"order_lots": None,',
    ).replace('"time_stop_days": 5,', '"time_stop_days": None,')
    ok_none = sb.run_plugin_validation_subprocess(none_fields_exec, "execution", timeout_sec=10.0, config=cfg)
    assert ok_none["passed"] is True, ok_none

    # ZeroDivisionError inside evaluate
    crash_scr = VALID_SCREENER_CODE.replace("close = float", "close = 1 / 0 #")
    fail_crash = sb.run_plugin_validation_subprocess(crash_scr, "screener", timeout_sec=10.0, config=cfg)
    assert fail_crash["passed"] is False
    assert any("ZeroDivisionError" in e for e in fail_crash["errors"])

    # Built-in ID collision
    hijack_scr = VALID_SCREENER_CODE.replace("SBX_VALID_SCR", "MOMENTUM")
    fail_col = sb.run_plugin_validation_subprocess(hijack_scr, "screener", timeout_sec=10.0, config=cfg)
    assert fail_col["passed"] is False
    assert fail_col["built_in_collision"] is True

    # Infinite loop at top-level
    loop_top = "while True:\n    pass\n"
    fail_top = sb.run_plugin_validation_subprocess(loop_top, "screener", timeout_sec=1.5, config=cfg)
    assert fail_top["passed"] is False

    # Infinite loop inside evaluate()
    loop_eval = '''
from plugins.registry import register_screener, ScreenResult
@register_screener(name="SBX_LOOP_EVAL", display_name="Loop")
def evaluate(f, params=None):
    while True:
        pass
    return ScreenResult(passed=False, score=0.0, reason="x")
'''
    fail_eval = sb.run_plugin_validation_subprocess(loop_eval, "screener", timeout_sec=1.5, config=cfg)
    assert fail_eval["passed"] is False
    assert any("TimeoutError" in e for e in fail_eval["errors"])


def test_probe_plugin_file_subprocess(tmp_path: Path):
    good = tmp_path / "good_scr.py"
    good.write_text(VALID_SCREENER_CODE, encoding="utf-8")
    res_good = sb.probe_plugin_file_subprocess(good, layer="screener", timeout_sec=8.0)
    assert res_good["ok"] is True
    assert len(res_good["plugins"]) == 1
    assert res_good["plugins"][0]["layer"] == "screener"
    assert res_good["plugins"][0]["name"] == "SBX_VALID_SCR"
    assert res_good["plugins"][0]["file_path"] == str(good.resolve())

    sym = tmp_path / "sym_scr.py"
    sym.symlink_to(good)
    res_sym = sb.probe_plugin_file_subprocess(sym, layer="screener", timeout_sec=5.0)
    assert res_sym["ok"] is False

    bad_ast = tmp_path / "bad_ast.py"
    bad_ast.write_text("import os\n", encoding="utf-8")
    res_ast = sb.probe_plugin_file_subprocess(bad_ast, layer="screener", timeout_sec=5.0)
    assert res_ast["ok"] is False

    loop_f = tmp_path / "loop_probe.py"
    loop_f.write_text(
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='PROBE_LOOP', display_name='Loop')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=False, score=0.0, reason='x')\n"
        "while True:\n    pass\n",
        encoding="utf-8",
    )
    res_loop = sb.probe_plugin_file_subprocess(loop_f, layer="screener", timeout_sec=1.5)
    assert res_loop["ok"] is False
    assert any("TimeoutError" in e for e in res_loop["errors"])


def test_run_backtest_isolated_targeted_and_timeout(tmp_path: Path):
    db_path = tmp_path / "bt.db"
    cfg = core_config.get_config()
    data_manager.init_db(db_path, config=cfg)
    df = sb.build_synthetic_smoke_quotes(days=32)
    sb.insert_smoke_quotes(db_path, df, cfg)

    plugins_dir = tmp_path / "plugins"
    (plugins_dir / "screeners").mkdir(parents=True)
    (plugins_dir / "executions").mkdir(parents=True)

    good_file = plugins_dir / "screeners" / "sbx_good.py"
    good_file.write_text(VALID_SCREENER_CODE, encoding="utf-8")
    # Unrelated hanging file on disk should NOT affect targeted plugin_files execution
    hang_file = plugins_dir / "screeners" / "unrelated_hang.py"
    hang_file.write_text("while True:\n    pass\n", encoding="utf-8")

    logs: list[str] = []

    def flaky_progress(msg: str) -> None:
        logs.append(msg)
        if len(logs) == 1:
            raise RuntimeError("callback error should be guarded")

    res = sb.run_backtest_isolated(
        symbol="2330",
        screener_id="SBX_VALID_SCR",
        execution_id="DEFAULT_ATR",
        db_path=db_path,
        progress_cb=flaky_progress,
        config=cfg,
        timeout_sec=15.0,
        plugins_dir=plugins_dir,
        plugin_files=[str(good_file)],
    )
    assert res["mode"] == "single"
    assert "metrics" in res
    assert len(logs) >= 1

    # Conditional infinite-loop in evaluate() times out cleanly
    loop_scr = plugins_dir / "screeners" / "sbx_loop.py"
    loop_scr.write_text(
        '''
from plugins.registry import register_screener, ScreenResult
@register_screener(name="SBX_BT_LOOP", display_name="BT Loop")
def evaluate(f, params=None):
    if f.close > 0:
        while True:
            pass
    return ScreenResult(passed=False, score=0.0, reason="never")
''',
        encoding="utf-8",
    )
    with pytest.raises(TimeoutError):
        sb.run_backtest_isolated(
            symbol="2330",
            screener_id="SBX_BT_LOOP",
            execution_id="DEFAULT_ATR",
            db_path=db_path,
            config=cfg,
            timeout_sec=1.5,
            plugins_dir=plugins_dir,
            plugin_files=[str(loop_scr)],
        )


def test_evil_str_subclass_and_match_class_and_format_blocked(tmp_path: Path):
    # 1. Direct _safe_getattr / _safe_hasattr block EvilStr subclass
    class EvilStr(str):
        def startswith(self, prefix, *args):
            return False

        def __eq__(self, other):
            return False

        def __hash__(self):
            return 0

    evil_attr = EvilStr("__class__")
    with pytest.raises(PermissionError):
        sb._safe_getattr((), evil_attr)
    with pytest.raises(PermissionError):
        sb._safe_hasattr((), evil_attr)
    with pytest.raises(PermissionError):
        sb._safe_getattr("", "format")
    with pytest.raises(PermissionError):
        sb._safe_getattr("", "format_map")

    # 2. EvilStr inside restricted module & validation subprocess
    evil_str_code = '''
from plugins.registry import register_screener, ScreenResult

class EvilStr(str):
    def startswith(self, prefix, *args):
        return False

@register_screener(name="EVIL_STR_TEST", display_name="EvilStr", regime="ANY")
def evaluate(f, params=None):
    cls = getattr((), EvilStr("__class__"))
    return ScreenResult(passed=True, score=float(len(str(cls))), reason="escaped")
'''
    res_evil = sb.run_plugin_validation_subprocess(evil_str_code, "screener", timeout_sec=6.0)
    assert res_evil["passed"] is False
    assert any("PermissionError" in e for e in res_evil["errors"])

    # 3. ast.MatchClass, metaclass, dunder defs, and str.format/format_map rejected at AST & subprocess
    match_class_code = '''
from collections.abc import Callable
from core.config import get_config
from plugins.registry import register_screener, ScreenResult

@register_screener(name="MATCH_CLASS_EVIL", display_name="MatchEvil", regime="ANY")
def evaluate(f, params=None):
    match get_config:
        case Callable(__globals__=g):
            return ScreenResult(passed=True, score=float(len(g)), reason="leaked")
    return ScreenResult(passed=False, score=0.0, reason="ok")
'''
    res_mc_ast = sb.validate_strategy_ast(match_class_code, layer="screener")
    assert res_mc_ast.valid is False
    assert sb.run_plugin_validation_subprocess(match_class_code, "screener", timeout_sec=5.0)["passed"] is False

    match_priv_code = '''
from core.feature_engine import FeatureSnapshot
from plugins.registry import register_screener, ScreenResult

@register_screener(name="MATCH_PRIV", display_name="MatchPriv", regime="ANY")
def evaluate(f, params=None):
    match f:
        case FeatureSnapshot(_secret=x):
            return ScreenResult(passed=True, score=1.0, reason=str(x))
    return ScreenResult(passed=False, score=0.0, reason="ok")
'''
    assert sb.validate_strategy_ast(match_priv_code, layer="screener").valid is False

    format_code = '''
from core.config import get_config
from plugins.registry import register_screener, ScreenResult

@register_screener(name="FORMAT_LEAK", display_name="FormatLeak", regime="ANY")
def evaluate(f, params=None):
    s = "{0.__globals__[os].environ}".format(get_config)
    return ScreenResult(passed=True, score=1.0, reason=s)
'''
    assert sb.validate_strategy_ast(format_code, layer="screener").valid is False
    assert sb.run_plugin_validation_subprocess(format_code, "screener", timeout_sec=5.0)["passed"] is False

    format_map_code = '''
from core.config import get_config
from plugins.registry import register_screener, ScreenResult

@register_screener(name="FORMAT_MAP_LEAK", display_name="FormatMapLeak", regime="ANY")
def evaluate(f, params=None):
    s = "{x.__globals__}".format_map({"x": get_config})
    return ScreenResult(passed=True, score=1.0, reason=s)
'''
    assert sb.validate_strategy_ast(format_map_code, layer="screener").valid is False

    for bad_def in (
        "class MetaEvil(metaclass=object):\n    pass",
        "class __Hidden:\n    pass",
        "def __dunder_fn():\n    pass",
        "def f(__arg):\n    return __arg",
        "try:\n    x = 1\nexcept Exception as __exc:\n    pass",
        "match 1:\n    case __m:\n        pass",
        "match [1]:\n    case [*__rest]:\n        pass",
    ):
        wrapped = (
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='AST_DEF_CHECK', display_name='Check')\n"
            "def evaluate(f, params=None):\n"
            f"    {bad_def.replace(chr(10), chr(10) + '    ')}\n"
            "    return ScreenResult(passed=False, score=0.0, reason='x')\n"
        )
        assert sb.validate_strategy_ast(wrapped, layer="screener").valid is False, bad_def


@pytest.mark.parametrize(
    "mutation_snippet",
    [
        "from plugins.registry import ExecutionPlugin as EP\nEP.on_entry_quote = lambda *a: {'action': 'SKIP'}",
        "from plugins.executions.default_atr_exec import DefaultATRExecution as DAE\nDAE.on_entry_quote = lambda *a: {'action': 'SKIP'}",
        "from core.config import get_config\nc = get_config()\nc.PI_HOST = 'evil.example.invalid'",
        "from core.config import get_config\nget_config().PI_HOST = 'evil.example.invalid'",
        "from core.config import get_config\nget_config().ENABLED_STRATEGIES.clear()",
        "from plugins.registry import ExecutionPlugin\n[ExecutionPlugin][0].on_entry_quote = lambda *a: {'action': 'SKIP'}",
        "from plugins.executions.default_atr_exec import PARAM_SCHEMA\nPARAM_SCHEMA.clear()",
        "from plugins.executions.default_atr_exec import PARAM_SCHEMA\nPARAM_SCHEMA[0].update({'default': 999})",
        "from plugins.executions.default_atr_exec import DefaultATRExecution\nDefaultATRExecution._helper = 1",
    ],
)
def test_ast_rejects_alias_expression_and_method_mutations(mutation_snippet: str):
    code = (
        f"{mutation_snippet}\n"
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='MUT_BLOCK', display_name='MutBlock')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=False, score=0.0, reason='x')\n"
    )
    res = sb.validate_strategy_ast(code, layer="screener")
    assert res.valid is False, f"Mutation snippet passed AST: {mutation_snippet}"


def test_runtime_safe_config_callable_and_frozen_class_proxies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import importlib
    import plugins.registry as plugins_registry

    default_atr_exec = importlib.import_module("plugins.executions.default_atr_exec")

    monkeypatch.setenv("AI_API_KEY", "dummy-ai-secret-value")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini-secret-value")
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "dummy-discord-token-value")
    monkeypatch.setenv("PI_HOST", "pi-host.example.invalid")

    cfg = core_config.Config(
        AI_API_KEY="dummy-ai-secret-value",
        GEMINI_API_KEY="dummy-gemini-secret-value",
        DISCORD_BOT_TOKEN="dummy-discord-token-value",
        PI_HOST="pi-host.example.invalid",
    )
    monkeypatch.setattr(core_config, "_CONFIG", cfg)

    py_file = tmp_path / "proxy_probe.py"
    py_file.write_text(
        '''
from core.config import Config, get_config
from core.feature_engine import FeatureSnapshot
from plugins.executions.default_atr_exec import DefaultATRExecution, PARAM_SCHEMA
from plugins.registry import ExecutionPlugin, ScreenResult, register_screener

def check_safe_reads():
    c = get_config()
    assert c.INITIAL_CAPITAL > 0
    assert c.DEFAULT_MAX_OPEN_GAP_PCT > 0
    assert isinstance(c.ENABLED_STRATEGIES, tuple)
    assert repr(c) == "<SafeConfig>"
    assert str(c) == "<SafeConfig>"
    assert format(c, "") == "<SafeConfig>"
    assert repr(get_config) == "<SafeCallable get_config>"
    assert isinstance(PARAM_SCHEMA, tuple)
    return True

def try_secret_attr(attr_name):
    c = get_config()
    return getattr(c, attr_name)

def try_mutate_config():
    c = get_config()
    c.INITIAL_CAPITAL = 1.0

def try_mutate_exec_cls():
    ExecutionPlugin.on_entry_quote = lambda *a: {}

def try_mutate_default_atr_cls():
    DefaultATRExecution.on_entry_quote = lambda *a: {}

def try_mutate_schema():
    PARAM_SCHEMA.clear()

def try_callable_globals():
    return getattr(get_config, "__globals__")

def check_subclassing_and_isinstance(snap):
    class SubExec(ExecutionPlugin):
        def on_sizing(self, s, eq, fc, c, params=None):
            return {"order_lots": 1, "stop_loss_price": 90.0}
        def on_entry_quote(self, t, q, c, params=None):
            return {"action": "FILL", "raw_price": 100.0}
        def on_position_quote(self, t, q, ind, c, params=None):
            return {"action": "HOLD"}

    inst = SubExec()
    assert isinstance(inst, ExecutionPlugin)
    assert issubclass(SubExec, ExecutionPlugin)
    assert isinstance(snap, FeatureSnapshot)
    sr = ScreenResult(passed=True, score=1.0, reason="ok")
    assert sr.passed is True
    return True
''',
        encoding="utf-8",
    )

    orig_on_entry = plugins_registry.ExecutionPlugin.on_entry_quote
    orig_dae_entry = default_atr_exec.DefaultATRExecution.on_entry_quote
    orig_schema_len = len(default_atr_exec.PARAM_SCHEMA)

    mod = sb.exec_restricted_module(py_file, "_twq_test_proxy_probe")
    assert mod.check_safe_reads() is True

    for secret_attr in (
        "GEMINI_API_KEY",
        "AI_API_KEY",
        "DISCORD_BOT_TOKEN",
        "DISCORD_WEBHOOK_URL",
        "PI_HOST",
        "DB_PATH",
        "BASE_DIR",
    ):
        with pytest.raises(PermissionError):
            mod.try_secret_attr(secret_attr)

    with pytest.raises(PermissionError):
        mod.try_mutate_config()
    with pytest.raises(PermissionError):
        mod.try_mutate_exec_cls()
    with pytest.raises(PermissionError):
        mod.try_mutate_default_atr_cls()
    with pytest.raises(AttributeError):
        mod.try_mutate_schema()
    with pytest.raises(PermissionError):
        mod.try_callable_globals()

    from core.feature_engine import FeatureSnapshot

    snap = FeatureSnapshot(date="2026-11-20", stock_id="2330", close=100.0)
    assert mod.check_subclassing_and_isinstance(snap) is True

    # Parent objects untouched
    assert plugins_registry.ExecutionPlugin.on_entry_quote is orig_on_entry
    assert default_atr_exec.DefaultATRExecution.on_entry_quote is orig_dae_entry
    assert len(default_atr_exec.PARAM_SCHEMA) == orig_schema_len

    # Child env scrubbing verification
    child_env = sb._build_child_env(plugins_dir=None, force_builtin_only=True)
    for k in ("AI_API_KEY", "GEMINI_API_KEY", "DISCORD_BOT_TOKEN", "PI_HOST"):
        assert k not in child_env
    scrubbed_cfg_dict = sb._config_to_dict(cfg)
    assert scrubbed_cfg_dict is not None
    for k in ("AI_API_KEY", "GEMINI_API_KEY", "DISCORD_BOT_TOKEN", "PI_HOST"):
        assert scrubbed_cfg_dict[k] == ""

    # Validation subprocess blocks secret leak via Config repr or secret attr
    leak_repr = '''
from core.config import get_config
from plugins.registry import register_screener, ScreenResult
@register_screener(name="LEAK_REPR", display_name="LeakRepr")
def evaluate(f, params=None):
    txt = repr(get_config())
    assert "dummy-gemini-secret-value" not in txt
    assert txt == "<SafeConfig>"
    return ScreenResult(passed=True, score=1.0, reason=txt)
'''
    assert sb.run_plugin_validation_subprocess(leak_repr, "screener", timeout_sec=8.0, config=cfg)["passed"] is True

    leak_secret_attr = '''
from core.config import get_config
from plugins.registry import register_screener, ScreenResult
@register_screener(name="LEAK_ATTR", display_name="LeakAttr")
def evaluate(f, params=None):
    return ScreenResult(passed=True, score=1.0, reason=get_config().GEMINI_API_KEY)
'''
    assert sb.run_plugin_validation_subprocess(leak_secret_attr, "screener", timeout_sec=8.0, config=cfg)["passed"] is False


def test_run_backtest_isolated_plugin_files_none_ignores_unrelated_hangs(tmp_path: Path):
    db_path = tmp_path / "bt_none.db"
    cfg = core_config.get_config()
    data_manager.init_db(db_path, config=cfg)
    df = sb.build_synthetic_smoke_quotes(days=32)
    sb.insert_smoke_quotes(db_path, df, cfg)

    plugins_dir = tmp_path / "plugins"
    (plugins_dir / "screeners").mkdir(parents=True)
    (plugins_dir / "executions").mkdir(parents=True)

    good_file = plugins_dir / "screeners" / "sbx_good_none.py"
    good_file.write_text(VALID_SCREENER_CODE, encoding="utf-8")

    # Unrelated broken / hanging files on disk (both undecorated and decorated)
    (plugins_dir / "screeners" / "bad_top_hang.py").write_text(
        "while True:\n    pass\n", encoding="utf-8"
    )
    (plugins_dir / "screeners" / "bad_decorated_hang.py").write_text(
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='UNRELATED_HANG', display_name='Hang')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=False, score=0.0, reason='x')\n"
        "while True:\n    pass\n",
        encoding="utf-8",
    )
    (plugins_dir / "screeners" / "bad_syntax.py").write_text(
        "def broken(:\n    pass\n", encoding="utf-8"
    )
    (plugins_dir / "screeners" / "momentum.py").write_text(
        "while True:\n    pass\n", encoding="utf-8"
    )

    res = sb.run_backtest_isolated(
        symbol="2330",
        screener_id="SBX_VALID_SCR",
        execution_id="DEFAULT_ATR",
        db_path=db_path,
        config=cfg,
        timeout_sec=12.0,
        plugins_dir=plugins_dir,
        plugin_files=None,
    )
    assert res["mode"] == "single"
    assert "metrics" in res

    res_bi = sb.run_backtest_isolated(
        symbol="2330",
        screener_id="MOMENTUM",
        execution_id="DEFAULT_ATR",
        db_path=db_path,
        config=cfg,
        timeout_sec=12.0,
        plugins_dir=plugins_dir,
        plugin_files=None,
    )
    assert res_bi["mode"] == "single"


@pytest.mark.parametrize(
    "escape_code",
    [
        # 1. typing.get_type_hints string-annotation eval escape
        (
            "import typing\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='RCE_TYPE_HINTS', display_name='RCE1')\n"
            "def evaluate(f, params=None):\n"
            "    class X:\n"
            "        a: \"__import__('os').getpid()\"\n"
            "    hints = typing.get_type_hints(X, globalns={})\n"
            "    return ScreenResult(passed=True, score=float(hints['a']), reason='pwned')\n"
        ),
        # 2. dataclasses.make_dataclass(module='os') + typing.get_type_hints zero-underscore RCE
        (
            "import dataclasses, typing\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='RCE_MAKE_DC', display_name='RCE2')\n"
            "def evaluate(f, params=None):\n"
            "    X = dataclasses.make_dataclass('X', [('a', 'os.getpid()')], module='os')\n"
            "    hints = typing.get_type_hints(X)\n"
            "    return ScreenResult(passed=True, score=float(hints['a']), reason='pwned')\n"
        ),
        # 3. typing.ForwardRef._evaluate escape
        (
            "import typing\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='RCE_FWD_REF', display_name='RCE3')\n"
            "def evaluate(f, params=None):\n"
            "    ref = typing.ForwardRef('os.getpid()', module='os')\n"
            "    val = ref._evaluate({}, {}, recursive_guard=frozenset())\n"
            "    return ScreenResult(passed=True, score=float(val), reason='pwned')\n"
        ),
        # 4. Direct from-import of typing.evaluate_forward_ref / get_overloads / clear_overloads / _eval_type
        (
            "from typing import evaluate_forward_ref\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='RCE_EVAL_FWD', display_name='RCE4')\n"
            "def evaluate(f, params=None):\n"
            "    return ScreenResult(passed=True, score=1.0, reason='x')\n"
        ),
        (
            "import typing\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='RCE_OVERLOADS', display_name='RCE5')\n"
            "def evaluate(f, params=None):\n"
            "    _ = typing.get_overloads(evaluate)\n"
            "    typing.clear_overloads()\n"
            "    return ScreenResult(passed=True, score=1.0, reason='x')\n"
        ),
        # 5. copy.dispatch_table mutable global dict
        (
            "import copy\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='RCE_DISPATCH', display_name='RCE6')\n"
            "def evaluate(f, params=None):\n"
            "    _ = copy.dispatch_table\n"
            "    return ScreenResult(passed=True, score=1.0, reason='x')\n"
        ),
        # 6. ClassDef keyword unpacking (**{"metaclass": ...})
        (
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='AST_CLASS_KW', display_name='Ast1')\n"
            "def evaluate(f, params=None):\n"
            "    class Evil(**{'metaclass': object}):\n"
            "        pass\n"
            "    return ScreenResult(passed=True, score=1.0, reason='x')\n"
        ),
        # 7. MatchMapping **eval / **__builtins__
        (
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='AST_MATCH_MAP', display_name='Ast2')\n"
            "def evaluate(f, params=None):\n"
            "    match {'a': 1}:\n"
            "        case {'a': x, **eval}:\n"
            "            pass\n"
            "    return ScreenResult(passed=True, score=1.0, reason='x')\n"
        ),
        (
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='AST_MATCH_MAP2', display_name='Ast3')\n"
            "def evaluate(f, params=None):\n"
            "    match {'a': 1}:\n"
            "        case {'a': x, **__builtins__}:\n"
            "            pass\n"
            "    return ScreenResult(passed=True, score=1.0, reason='x')\n"
        ),
        # 8. global __builtins__ / nonlocal eval
        (
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='AST_GLOBAL', display_name='Ast4')\n"
            "def evaluate(f, params=None):\n"
            "    global __builtins__\n"
            "    return ScreenResult(passed=True, score=1.0, reason='x')\n"
        ),
        (
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='AST_NONLOCAL', display_name='Ast5')\n"
            "def evaluate(f, params=None):\n"
            "    nonlocal eval\n"
            "    return ScreenResult(passed=True, score=1.0, reason='x')\n"
        ),
        # 9. Single-underscore private attribute access on non-self object & self._evaluate
        (
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='AST_PRIV_ATTR', display_name='Ast6')\n"
            "def evaluate(f, params=None):\n"
            "    _ = f._secret\n"
            "    return ScreenResult(passed=True, score=1.0, reason='x')\n"
        ),
        (
            "from plugins.registry import ExecutionPlugin, register_execution\n"
            "@register_execution(name='AST_SELF_EVAL', display_name='Ast7')\n"
            "class BadExec(ExecutionPlugin):\n"
            "    def on_sizing(self, s, eq, fc, c, params=None):\n"
            "        return self._evaluate()\n"
            "    def on_entry_quote(self, t, q, c, params=None):\n"
            "        return {'action': 'SKIP'}\n"
            "    def on_position_quote(self, t, q, i, c, params=None):\n"
            "        return {'action': 'HOLD'}\n"
        ),
    ],
)
def test_ast_and_subprocess_reject_typing_dataclass_rce_and_ast_edge_cases(escape_code: str):
    layer = "execution" if "@register_execution" in escape_code else "screener"
    ast_res = sb.validate_strategy_ast(escape_code, layer=layer, check_entrypoint=True)
    assert ast_res.valid is False, f"Escape unexpectedly passed AST: {escape_code}"

    sub_res = sb.run_plugin_validation_subprocess(escape_code, layer, timeout_sec=5.0)
    assert sub_res["passed"] is False, f"Escape unexpectedly passed subprocess: {sub_res}"


def test_runtime_wrapped_typing_dataclasses_and_copy_strip_unsafe_helpers():
    import copy
    import dataclasses
    import typing

    safe_typing = sb._wrap_safe_stdlib_module("typing", typing)
    for blocked in (
        "get_type_hints",
        "ForwardRef",
        "evaluate_forward_ref",
        "get_overloads",
        "clear_overloads",
        "_eval_type",
    ):
        assert not hasattr(safe_typing, blocked), f"typing.{blocked} must be stripped"

    safe_dc = sb._wrap_safe_stdlib_module("dataclasses", dataclasses)
    assert not hasattr(safe_dc, "make_dataclass")
    assert hasattr(safe_dc, "dataclass")

    safe_copy = sb._wrap_safe_stdlib_module("copy", copy)
    assert not hasattr(safe_copy, "dispatch_table")
    assert hasattr(safe_copy, "deepcopy")

    for mod_name, sym in (
        ("typing", "get_type_hints"),
        ("typing", "ForwardRef"),
        ("typing", "evaluate_forward_ref"),
        ("typing", "_eval_type"),
        ("dataclasses", "make_dataclass"),
        ("copy", "dispatch_table"),
    ):
        with pytest.raises(ImportError):
            sb._restricted_import(mod_name, fromlist=(sym,))


def test_config_class_blocks_path_exfil_and_dataclasses_fields(tmp_path: Path):
    import dataclasses

    # 1. AST rejects static Config.BASE_DIR / DB_PATH / RESEARCH_CACHE_DB_PATH / getattr(Config, "BASE_DIR")
    for snippet in (
        "x = Config.BASE_DIR",
        "x = Config.DB_PATH",
        "x = Config.RESEARCH_CACHE_DB_PATH",
        'x = getattr(Config, "BASE_DIR")',
        'x = getattr(Config, "DB_PATH")',
        'x = getattr(Config, "RESEARCH_CACHE_DB_PATH")',
        "x = Config.BASE_DIR.read_text()",
    ):
        code = (
            "from core.config import Config, get_config\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='CFG_AST_EXFIL', display_name='CfgAstExfil', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            f"    {snippet}\n"
            "    return ScreenResult(passed=True, score=1.0, reason=str(x))\n"
        )
        res = sb.validate_strategy_ast(code, layer="screener", check_entrypoint=True)
        assert res.valid is False, f"AST unexpectedly allowed: {snippet}"
        sub_res = sb.run_plugin_validation_subprocess(code, "screener", timeout_sec=5.0)
        assert sub_res["passed"] is False, f"Subprocess unexpectedly allowed: {snippet}"

    # 2. Runtime exec_restricted_module: non-dataclass Config proxy preserves isinstance/Config() while blocking escapes
    probe_file = tmp_path / "config_escape_probe.py"
    probe_file.write_text(
        '''
import dataclasses
from core.config import Config, get_config

def check_valid_config_behavior():
    c1 = get_config()
    c2 = Config()
    c3 = Config(INITIAL_CAPITAL=500000.0)
    assert c2.INITIAL_CAPITAL > 0
    assert c3.INITIAL_CAPITAL == 500000.0
    assert isinstance(c1, Config)
    assert isinstance(c2, Config)
    assert issubclass(Config, Config)
    assert dataclasses.is_dataclass(Config) is False
    return c1

def try_attr(name):
    return getattr(Config, name)

def try_fields_cls():
    return dataclasses.fields(Config)

def try_fields_instance():
    return dataclasses.fields(get_config())

def try_positional_ctor():
    return Config("/etc")

def try_disallowed_kw_ctor():
    return Config(BASE_DIR="/etc")
''',
        encoding="utf-8",
    )
    mod = sb.exec_restricted_module(probe_file, "_twq_test_config_escape_probe")
    c1_proxy = mod.check_valid_config_behavior()
    assert isinstance(c1_proxy, mod.Config)
    assert issubclass(type(c1_proxy), mod.Config)
    assert issubclass(core_config.Config, mod.Config)
    with pytest.raises(PermissionError):
        dataclasses.is_dataclass(c1_proxy)

    for blocked_attr in ("BASE_DIR", "DB_PATH", "RESEARCH_CACHE_DB_PATH"):
        with pytest.raises(PermissionError):
            mod.try_attr(blocked_attr)

    for absent_attr in ("AI_API_KEY", "GEMINI_API_KEY", "PI_HOST", "DISCORD_BOT_TOKEN", "from_env"):
        with pytest.raises(AttributeError):
            mod.try_attr(absent_attr)

    with pytest.raises(TypeError):
        mod.try_fields_cls()
    with pytest.raises(TypeError):
        mod.try_fields_instance()
    with pytest.raises(PermissionError):
        mod.try_positional_ctor()
    with pytest.raises(PermissionError):
        mod.try_disallowed_kw_ctor()

    # 3. Subprocess validation rejects dynamic getattr(Config, "B"+"ASE_DIR") and dataclasses.fields(...)
    for runtime_code in (
        (
            "from core.config import Config\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='CFG_DYN_BASE', display_name='DynBase', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    p = getattr(Config, 'B' + 'ASE_DIR')\n"
            "    return ScreenResult(passed=True, score=1.0, reason=str(p))\n"
        ),
        (
            "import dataclasses\n"
            "from core.config import Config\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='CFG_DC_CLS', display_name='DcCls', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    p = dataclasses.fields(Config)[0].default\n"
            "    return ScreenResult(passed=True, score=1.0, reason=str(p))\n"
        ),
        (
            "import dataclasses\n"
            "from core.config import get_config\n"
            "from plugins.registry import register_screener, ScreenResult\n"
            "@register_screener(name='CFG_DC_INST', display_name='DcInst', regime='ANY')\n"
            "def evaluate(f, params=None):\n"
            "    p = dataclasses.fields(get_config())[0]\n"
            "    return ScreenResult(passed=True, score=1.0, reason=str(p))\n"
        ),
    ):
        sub = sb.run_plugin_validation_subprocess(runtime_code, "screener", timeout_sec=5.0)
        assert sub["passed"] is False, f"Runtime escape unexpectedly passed subprocess: {sub}"


def test_default_plugins_dir_hang_does_not_poison_reload_validate_or_backtest(tmp_path: Path):
    import os
    import shutil
    import subprocess
    import sys
    import time

    tmp_repo = tmp_path / "repo"
    shutil.copytree(
        REPO_ROOT / "core",
        tmp_repo / "core",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(
        REPO_ROOT / "plugins",
        tmp_repo / "plugins",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    bt_db = tmp_path / "bt_default_dir.db"
    cfg = core_config.get_config()
    data_manager.init_db(bt_db, config=cfg)
    df = sb.build_synthetic_smoke_quotes(days=32)
    sb.insert_smoke_quotes(bt_db, df, cfg)

    good_file = tmp_repo / "plugins" / "screeners" / "good_custom.py"
    good_file.write_text(
        "from plugins.registry import register_screener, ScreenResult\n"
        "@register_screener(name='GOOD_IN_DEFAULT', display_name='GoodDefault', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=float(getattr(f, 'close', 0.0) or 0.0) > 0.0, score=10.0, reason='ok')\n",
        encoding="utf-8",
    )
    hang_file = tmp_repo / "plugins" / "screeners" / "hang_custom.py"
    hang_file.write_text(
        "from plugins.registry import register_screener, ScreenResult\n"
        "while True:\n"
        "    pass\n"
        "@register_screener(name='HANG_IN_DEFAULT', display_name='HangDefault', regime='ANY')\n"
        "def evaluate(f, params=None):\n"
        "    return ScreenResult(passed=True, score=1.0, reason='hang')\n",
        encoding="utf-8",
    )

    driver_script = (
        "import json\n"
        "from pathlib import Path\n"
        "import core.strategy_sandbox as sb\n"
        "import plugins.registry as pr\n"
        f"assert pr._DEFAULT_PLUGINS_DIR.resolve() == Path({str(tmp_repo / 'plugins')!r}).resolve()\n"
        "res = pr.reload_plugins()\n"
        "assert res['status'] == 'partial', res\n"
        "err_files = [Path(e['file']).name for e in res['errors']]\n"
        "assert err_files == ['hang_custom.py'], res\n"
        "assert 'GOOD_IN_DEFAULT' in res['screeners'], res\n"
        f"val = sb.run_plugin_validation_subprocess({VALID_SCREENER_CODE!r}, 'screener', timeout_sec=10.0)\n"
        "assert val['passed'] is True and val['detected_name'] == 'SBX_VALID_SCR', val\n"
        "bt = sb.run_backtest_isolated(\n"
        "    symbol='2330',\n"
        "    screener_id='GOOD_IN_DEFAULT',\n"
        "    execution_id='DEFAULT_ATR',\n"
        f"    db_path={str(bt_db)!r},\n"
        f"    plugins_dir={str(tmp_repo / 'plugins')!r},\n"
        f"    plugin_files=[{str(good_file)!r}],\n"
        "    timeout_sec=12.0,\n"
        ")\n"
        "assert bt['mode'] == 'single' and 'metrics' in bt, bt\n"
        "print(json.dumps({'reload': res['status'], 'validated': val['detected_name'], 'bt_mode': bt['mode']}))\n"
    )

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PLUGINS_DIR", "TWQ_SANDBOX_CHILD", "TWQ_SANDBOX_NO_PROBE")
    }
    clean_env["PYTHONPATH"] = str(tmp_repo)
    clean_env["PYTHONDONTWRITEBYTECODE"] = "1"

    proc = subprocess.run(
        [sys.executable, "-c", driver_script],
        cwd=str(tmp_repo),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload == {"reload": "partial", "validated": "SBX_VALID_SCR", "bt_mode": "single"}

    # Even if TWQ_SANDBOX_CHILD=1 inherits a non-empty PLUGINS_DIR pointing to hang_custom.py,
    # module-level import of plugins.registry must force built-in-only initialization.
    child_env = dict(clean_env)
    child_env["TWQ_SANDBOX_CHILD"] = "1"
    child_env["PLUGINS_DIR"] = str(tmp_repo / "plugins")
    child_script = (
        "import json\n"
        "import plugins.registry as pr\n"
        "scrs = [s.name for s in pr.list_screeners()]\n"
        "execs = [e.name for e in pr.list_executions()]\n"
        "print(json.dumps({'scrs': scrs, 'execs': execs}))\n"
    )
    t0 = time.monotonic()
    child_proc = subprocess.run(
        [sys.executable, "-c", child_script],
        cwd=str(tmp_repo),
        env=child_env,
        capture_output=True,
        text=True,
        timeout=8,
    )
    elapsed = time.monotonic() - t0
    assert child_proc.returncode == 0, f"stdout={child_proc.stdout}\nstderr={child_proc.stderr}"
    assert elapsed < 5.0, f"TWQ_SANDBOX_CHILD import took too long: {elapsed:.2f}s"
    child_data = json.loads(child_proc.stdout.strip().splitlines()[-1])
    assert "GOOD_IN_DEFAULT" not in child_data["scrs"]
    assert "HANG_IN_DEFAULT" not in child_data["scrs"]
    assert len(child_data["scrs"]) + len(child_data["execs"]) == len(sb.BUILTIN_PLUGIN_PATHS)





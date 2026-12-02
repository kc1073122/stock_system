"""Dual-layer plugin registry for Strategy Screeners and Execution Plugins."""

from __future__ import annotations

import builtins
import contextvars
import copy
import hashlib
import importlib.util
import inspect
import logging
import os
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import core.strategy_sandbox as strategy_sandbox

logger = logging.getLogger(__name__)

_DEFAULT_PLUGINS_DIR: Path = Path(__file__).resolve().parent


@dataclass
class ScreenResult:
    """Standardized evaluation result returned by a ScreenerPlugin."""

    passed: bool
    score: float
    reason: str = ""


class ExecutionPlugin:
    """Base interface for event-driven position sizing, entry, and exit plugins."""

    def on_sizing(
        self,
        snapshot: Any,
        equity: float,
        free_cash: float,
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError("ExecutionPlugin subclasses must implement on_sizing")

    def on_entry_quote(
        self,
        trade: dict[str, Any],
        quote: dict[str, Any],
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError("ExecutionPlugin subclasses must implement on_entry_quote")

    def on_position_quote(
        self,
        trade: dict[str, Any],
        quote: dict[str, Any],
        indicators: dict[str, Any],
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError("ExecutionPlugin subclasses must implement on_position_quote")


def _call_with_optional_params(
    fn: Callable[..., Any],
    *base_args: Any,
    params: dict[str, Any] | None = None,
) -> Any:
    """Invoke plugin hook/evaluator respecting KEYWORD_ONLY, POSITIONAL_OR_KEYWORD, VAR_KEYWORD, etc."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*base_args)

    sig_params = sig.parameters
    if "params" in sig_params:
        p_info = sig_params["params"]
        if p_info.kind == inspect.Parameter.POSITIONAL_ONLY:
            return fn(*base_args, params)
        return fn(*base_args, params=params)

    positional = [
        p
        for p in sig_params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) > len(base_args):
        return fn(*base_args, params)

    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig_params.values())
    if has_var_pos:
        return fn(*base_args, params) if params is not None else fn(*base_args)

    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
    if has_var_kw:
        return fn(*base_args, params=params) if params is not None else fn(*base_args)

    return fn(*base_args)


@dataclass
class ScreenerSpec:
    """Registered screener plugin metadata and callable wrapper."""

    name: str
    display_name: str
    regime: str
    max_slots: int
    fn: Callable[..., ScreenResult]
    description: str = ""
    icon: str = ""
    param_schema: list[dict[str, Any]] = field(default_factory=list)
    file_path: str = ""
    is_builtin: bool = False

    def evaluate(
        self, f: Any, params: dict[str, Any] | None = None
    ) -> ScreenResult:
        return _call_with_optional_params(self.fn, f, params=params)

    def __call__(
        self, f: Any, params: dict[str, Any] | None = None
    ) -> ScreenResult:
        return self.evaluate(f, params)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.name,
            "name": self.name,
            "display_name": self.display_name,
            "type": "screener",
            "regime": self.regime,
            "max_slots": self.max_slots,
            "description": self.description,
            "icon": self.icon,
            "param_schema": copy.deepcopy(self.param_schema),
            "file_path": self.file_path,
            "is_builtin": self.is_builtin,
        }


@dataclass
class ExecutionSpec:
    """Registered execution plugin metadata and instance wrapper."""

    name: str
    display_name: str
    plugin_cls: type[Any]
    instance: Any
    description: str = ""
    param_schema: list[dict[str, Any]] = field(default_factory=list)
    file_path: str = ""
    is_builtin: bool = False

    def on_sizing(
        self,
        snapshot: Any,
        equity: float,
        free_cash: float,
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return _call_with_optional_params(
            self.instance.on_sizing, snapshot, equity, free_cash, config, params=params
        )

    def on_entry_quote(
        self,
        trade: dict[str, Any],
        quote: dict[str, Any],
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return _call_with_optional_params(
            self.instance.on_entry_quote, trade, quote, config, params=params
        )

    def on_position_quote(
        self,
        trade: dict[str, Any],
        quote: dict[str, Any],
        indicators: dict[str, Any],
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return _call_with_optional_params(
            self.instance.on_position_quote,
            trade,
            quote,
            indicators,
            config,
            params=params,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.name,
            "name": self.name,
            "display_name": self.display_name,
            "type": "execution",
            "description": self.description,
            "param_schema": copy.deepcopy(self.param_schema),
            "file_path": self.file_path,
            "is_builtin": self.is_builtin,
        }


_SCREENER_REGISTRY: dict[str, ScreenerSpec] = {}
_EXECUTION_REGISTRY: dict[str, ExecutionSpec] = {}
_REGISTRY_LOCK = threading.RLock()
_RELOAD_LOCK = threading.Lock()
_LOADING_BUILTIN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_LOADING_BUILTIN", default=False
)
_STAGING_REGISTRIES: contextvars.ContextVar[
    tuple[dict[str, ScreenerSpec], dict[str, ExecutionSpec]] | None
] = contextvars.ContextVar("_STAGING_REGISTRIES", default=None)
_DYNAMIC_MODULE_COUNTER = 0
_INITIALIZED = False


def _norm_name(name: str) -> str:
    if builtins.type(name) is not builtins.str:
        raise TypeError(
            f"Plugin name must be an exact str, got {builtins.type(name).__name__}"
        )
    norm = builtins.str.upper(builtins.str.strip(name))
    if not norm:
        raise ValueError("Plugin name must be a non-empty string")
    return norm


def _normalize_param_schema(param_schema: Any) -> list[dict[str, Any]]:
    if param_schema is None:
        return []
    normalized = [
        dict(item) if isinstance(item, Mapping) else item
        for item in param_schema
    ]
    return copy.deepcopy(normalized)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _SubprocessScreenerProxy:
    """Subprocess-backed evaluator proxy for custom screeners in the parent process."""

    def __init__(self, py_file: str | Path, plugin_name: str) -> None:
        self.py_file = str(Path(py_file).resolve())
        self.plugin_name = plugin_name

    def __call__(
        self, f: Any, params: dict[str, Any] | None = None
    ) -> ScreenResult:
        res = strategy_sandbox.run_custom_screener_subprocess(
            py_file=self.py_file,
            plugin_name=self.plugin_name,
            snapshot=f,
            params=params,
            timeout_sec=5.0,
        )
        return ScreenResult(
            passed=bool(res["passed"]),
            score=float(res["score"]),
            reason=str(res.get("reason", "")),
        )


class _SubprocessExecutionProxy:
    """Subprocess-backed proxy for custom execution plugins in the parent process."""

    def __init__(self, py_file: str | Path, plugin_name: str) -> None:
        self.py_file = str(Path(py_file).resolve())
        self.plugin_name = plugin_name

    def on_sizing(
        self,
        snapshot: Any,
        equity: float,
        free_cash: float,
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return strategy_sandbox.run_custom_execution_hook_subprocess(
            py_file=self.py_file,
            plugin_name=self.plugin_name,
            hook="on_sizing",
            snapshot=snapshot,
            equity=equity,
            free_cash=free_cash,
            config=config,
            params=params,
            timeout_sec=5.0,
        )

    def on_entry_quote(
        self,
        trade: dict[str, Any],
        quote: dict[str, Any],
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return strategy_sandbox.run_custom_execution_hook_subprocess(
            py_file=self.py_file,
            plugin_name=self.plugin_name,
            hook="on_entry_quote",
            trade=trade,
            quote=quote,
            config=config,
            params=params,
            timeout_sec=5.0,
        )

    def on_position_quote(
        self,
        trade: dict[str, Any],
        quote: dict[str, Any],
        indicators: dict[str, Any],
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return strategy_sandbox.run_custom_execution_hook_subprocess(
            py_file=self.py_file,
            plugin_name=self.plugin_name,
            hook="on_position_quote",
            trade=trade,
            quote=quote,
            indicators=indicators,
            config=config,
            params=params,
            timeout_sec=5.0,
        )


def register_screener(
    name: str,
    display_name: str,
    regime: str = "ANY",
    max_slots: int = 2,
    description: str = "",
    icon: str = "",
    param_schema: list[dict[str, Any]] | None = None,
) -> Callable[[Callable[..., ScreenResult]], Callable[..., ScreenResult]]:
    """Decorator registering a screener evaluation function."""
    norm_name = _norm_name(name)
    norm_regime = str(regime).strip().upper() or "ANY"
    schema_copy = _normalize_param_schema(param_schema)

    def decorator(fn: Callable[..., ScreenResult]) -> Callable[..., ScreenResult]:
        is_builtin = bool(_LOADING_BUILTIN.get())
        if not is_builtin and strategy_sandbox.is_reserved_or_builtin_plugin_id(norm_name):
            raise PermissionError(
                f"Cannot override built-in or reserved screener plugin ID '{norm_name}'"
            )
        if not callable(fn):
            raise TypeError(f"Screener '{norm_name}' must be callable, got {type(fn).__name__}")
        file_path = ""
        try:
            src = inspect.getsourcefile(fn)
            if src:
                file_path = str(Path(src).resolve())
        except (TypeError, OSError):
            pass

        spec = ScreenerSpec(
            name=norm_name,
            display_name=str(display_name),
            regime=norm_regime,
            max_slots=int(max_slots),
            fn=fn,
            description=str(description),
            icon=str(icon),
            param_schema=schema_copy,
            file_path=file_path,
            is_builtin=is_builtin,
        )
        staging = _STAGING_REGISTRIES.get()
        if staging is not None:
            staging[0][norm_name] = spec
        else:
            with _REGISTRY_LOCK:
                _SCREENER_REGISTRY[norm_name] = spec
        return fn

    return decorator


def register_execution(
    name: str,
    display_name: str,
    description: str = "",
    param_schema: list[dict[str, Any]] | None = None,
) -> Callable[[type[Any]], type[Any]]:
    """Decorator registering an ExecutionPlugin implementation class."""
    norm_name = _norm_name(name)
    schema_copy = _normalize_param_schema(param_schema)

    def decorator(cls: type[Any]) -> type[Any]:
        is_builtin = bool(_LOADING_BUILTIN.get())
        if not is_builtin and strategy_sandbox.is_reserved_or_builtin_plugin_id(norm_name):
            raise PermissionError(
                f"Cannot override built-in or reserved execution plugin ID '{norm_name}'"
            )
        if not inspect.isclass(cls):
            raise TypeError(
                f"Execution plugin '{norm_name}' must decorate a class, got {type(cls).__name__}"
            )
        required_hooks = ("on_sizing", "on_entry_quote", "on_position_quote")
        for hook in required_hooks:
            attr = getattr(cls, hook, None)
            if attr is None or not callable(attr):
                raise TypeError(
                    f"Execution plugin '{norm_name}' ({cls.__name__}) must implement {hook}()"
                )
            base_attr = getattr(ExecutionPlugin, hook)
            if attr is base_attr:
                raise TypeError(
                    f"Execution plugin '{norm_name}' ({cls.__name__}) must override {hook}()"
                )

        instance = cls()
        file_path = ""
        try:
            src = inspect.getsourcefile(cls)
            if src:
                file_path = str(Path(src).resolve())
        except (TypeError, OSError):
            pass

        spec = ExecutionSpec(
            name=norm_name,
            display_name=str(display_name),
            plugin_cls=cls,
            instance=instance,
            description=str(description),
            param_schema=schema_copy,
            file_path=file_path,
            is_builtin=is_builtin,
        )
        staging = _STAGING_REGISTRIES.get()
        if staging is not None:
            staging[1][norm_name] = spec
        else:
            with _REGISTRY_LOCK:
                _EXECUTION_REGISTRY[norm_name] = spec
        return cls

    return decorator


def _load_plugin_file(py_file: Path, module_name: str) -> None:
    spec = importlib.util.spec_from_file_location(module_name, str(py_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {py_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise


def _discover_builtin_files() -> list[tuple[str, Path, str]]:
    items: list[tuple[str, Path, str]] = []
    try:
        resolved_default = _DEFAULT_PLUGINS_DIR.resolve()
    except OSError as exc:
        logger.warning("Failed resolving default plugins dir %s: %s", _DEFAULT_PLUGINS_DIR, exc)
        return items

    for sub in ("screeners", "executions"):
        sub_dir = _DEFAULT_PLUGINS_DIR / sub
        if sub_dir.is_symlink():
            logger.warning("Rejected symlink built-in plugin directory: %s", sub_dir)
            continue
        if not sub_dir.is_dir():
            continue
        try:
            resolved_sub = sub_dir.resolve()
        except OSError as exc:
            logger.warning("Failed resolving built-in plugin directory %s: %s", sub_dir, exc)
            continue
        if not resolved_sub.is_relative_to(resolved_default):
            logger.warning("Rejected out-of-tree built-in plugin directory: %s", sub_dir)
            continue

        for py_file in sorted(sub_dir.glob("*.py")):
            if py_file.name == "__init__.py" or py_file.name.startswith("_"):
                continue
            if not strategy_sandbox.is_builtin_plugin_path(f"{sub}/{py_file.name}"):
                continue
            if py_file.is_symlink():
                logger.warning("Rejected symlink built-in plugin file: %s", py_file)
                continue
            try:
                resolved_file = py_file.resolve()
            except OSError as exc:
                logger.warning("Failed resolving built-in plugin file %s: %s", py_file, exc)
                continue
            if not resolved_file.is_relative_to(resolved_default):
                logger.warning("Rejected out-of-tree built-in plugin file: %s", py_file)
                continue
            if not resolved_file.is_file():
                continue
            items.append((sub, py_file, f"plugins.{sub}.{py_file.stem}"))
    return items


def _discover_and_validate_custom_files(
    target_dir: Path,
) -> tuple[list[tuple[str, Path, list[dict[str, Any]]]], list[dict[str, str]]]:
    validated: list[tuple[str, Path, list[dict[str, Any]]]] = []
    errors: list[dict[str, str]] = []
    is_child = os.getenv("TWQ_SANDBOX_CHILD") == "1"
    resolved_target = target_dir.resolve()

    for sub in ("screeners", "executions"):
        sub_dir = target_dir / sub
        if sub_dir.is_symlink():
            msg = f"PermissionError: Symlink plugin directory is forbidden: {sub_dir}"
            logger.warning("Rejected symlink plugin dir %s: %s", sub_dir, msg)
            errors.append({"file": str(sub_dir), "error": msg})
            continue
        if not sub_dir.is_dir():
            continue

        layer = "screener" if sub == "screeners" else "execution"
        for py_file in sorted(sub_dir.glob("*.py")):
            if py_file.name == "__init__.py" or py_file.name.startswith("_"):
                continue

            if py_file.is_symlink():
                msg = f"PermissionError: Symlink plugin file is forbidden: {py_file}"
                logger.warning("Rejected symlink plugin %s: %s", py_file, msg)
                errors.append({"file": str(py_file), "error": msg})
                continue

            try:
                resolved_file = py_file.resolve()
            except OSError as exc:
                msg = f"{type(exc).__name__}: {exc}"
                logger.warning("Failed resolving plugin path %s: %s", py_file, msg)
                errors.append({"file": str(py_file), "error": msg})
                continue

            if not resolved_file.is_relative_to(resolved_target):
                msg = f"PermissionError: Plugin path resolves outside plugins dir: {py_file}"
                logger.warning("Rejected out-of-tree plugin %s: %s", py_file, msg)
                errors.append({"file": str(py_file), "error": msg})
                continue

            rel_path = f"{sub}/{py_file.name}"
            if strategy_sandbox.is_builtin_plugin_path(rel_path):
                canon_file = _DEFAULT_PLUGINS_DIR / sub / py_file.name
                if canon_file.is_file():
                    try:
                        if _sha256_file(resolved_file) == _sha256_file(canon_file):
                            # Byte-identical copy (e.g., shutil.copytree in tests) -> skip silently
                            continue
                    except OSError:
                        pass
                msg = (
                    f"PermissionError: Built-in plugin copy '{rel_path}' "
                    "cannot override or modify canonical built-in"
                )
                logger.warning("Rejected modified built-in copy %s: %s", py_file, msg)
                errors.append({"file": str(py_file), "error": msg})
                continue

            try:
                code = resolved_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                msg = f"{type(exc).__name__}: {exc}"
                logger.warning("Failed reading plugin %s: %s", py_file, msg)
                errors.append({"file": str(py_file), "error": msg})
                continue

            ast_res = strategy_sandbox.validate_strategy_ast(
                code, layer=layer, check_entrypoint=True
            )
            if not ast_res.valid:
                msg = f"StrategySecurityError: {'; '.join(ast_res.errors)}"
                logger.warning("Rejected unsafe plugin %s: %s", py_file, msg)
                errors.append({"file": str(py_file), "error": msg})
                continue

            probed_plugins: list[dict[str, Any]] = []
            if not is_child:
                probe_res = strategy_sandbox.probe_plugin_file_subprocess(
                    py_file, layer=layer, timeout_sec=5.0
                )
                if not probe_res.get("ok"):
                    probe_errs = probe_res.get("errors") or ["Isolated plugin probe failed"]
                    msg = "; ".join(str(e) for e in probe_errs)
                    logger.warning("Isolated probe rejected plugin %s: %s", py_file, msg)
                    errors.append({"file": str(py_file), "error": msg})
                    continue
                probed_plugins = [
                    p for p in (probe_res.get("plugins") or []) if isinstance(p, dict)
                ]

            validated.append((sub, py_file, probed_plugins))

    return validated, errors


def reload_plugins(
    plugins_dir: Path | str | None = None,
    *,
    force_builtin_only: bool = False,
) -> dict[str, Any]:
    """Discover and reload all screener & execution plugins in 3 stages without holding _REGISTRY_LOCK during I/O or execution."""
    global _DYNAMIC_MODULE_COUNTER, _INITIALIZED
    is_child = os.getenv("TWQ_SANDBOX_CHILD") == "1"
    env_dir = os.getenv("PLUGINS_DIR", "").strip()
    effective_builtin_only = force_builtin_only or (
        is_child and plugins_dir is None and not env_dir
    )

    if effective_builtin_only:
        target_dir = _DEFAULT_PLUGINS_DIR.resolve()
    elif plugins_dir is not None:
        target_dir = Path(plugins_dir).expanduser().resolve()
    else:
        target_dir = (
            Path(env_dir).expanduser().resolve()
            if env_dir
            else _DEFAULT_PLUGINS_DIR.resolve()
        )

    with _RELOAD_LOCK:
        # Stage 1 (no _REGISTRY_LOCK): discover & validate
        builtin_files = _discover_builtin_files()
        validated_custom: list[tuple[str, Path, list[dict[str, Any]]]] = []
        errors: list[dict[str, str]] = []
        if not effective_builtin_only:
            validated_custom, custom_errs = _discover_and_validate_custom_files(target_dir)
            errors.extend(custom_errs)

        # Stage 2 (no _REGISTRY_LOCK): load into staging registries
        scr_stage: dict[str, ScreenerSpec] = {}
        exec_stage: dict[str, ExecutionSpec] = {}
        stage_tok = _STAGING_REGISTRIES.set((scr_stage, exec_stage))
        try:
            builtin_tok = _LOADING_BUILTIN.set(True)
            try:
                for _sub, py_file, mod_name in builtin_files:
                    try:
                        _load_plugin_file(py_file, mod_name)
                    except BaseException as exc:
                        msg = f"{type(exc).__name__}: {exc}"
                        logger.error("Failed loading built-in plugin %s: %s", py_file, msg)
                        errors.append({"file": str(py_file), "error": msg})
            finally:
                _LOADING_BUILTIN.reset(builtin_tok)

            for sub, py_file, probed_plugins in validated_custom:
                if is_child:
                    _DYNAMIC_MODULE_COUNTER += 1
                    mod_name = f"_twq_dynamic_{sub}_{py_file.stem}_{_DYNAMIC_MODULE_COUNTER}"
                    try:
                        strategy_sandbox.exec_restricted_module(py_file, mod_name)
                    except BaseException as exc:
                        msg = f"{type(exc).__name__}: {exc}"
                        logger.warning("Failed executing custom plugin %s: %s", py_file, msg)
                        errors.append({"file": str(py_file), "error": msg})
                    continue

                if not probed_plugins:
                    msg = "Isolated probe returned no plugin metadata"
                    logger.warning("Skipped custom plugin %s: %s", py_file, msg)
                    errors.append({"file": str(py_file), "error": msg})
                    continue

                for meta in probed_plugins:
                    try:
                        p_name = _norm_name(str(meta.get("name") or ""))
                        if strategy_sandbox.is_reserved_or_builtin_plugin_id(p_name):
                            msg = f"PermissionError: Cannot override built-in plugin '{p_name}'"
                            logger.warning("Rejected custom plugin %s: %s", py_file, msg)
                            errors.append({"file": str(py_file), "error": msg})
                            continue
                        p_file = str(meta.get("file_path") or py_file.resolve())
                        p_layer = str(meta.get("layer") or "").strip().lower()
                        if not p_layer:
                            p_layer = "execution" if sub == "executions" else "screener"
                        if p_layer == "screener":
                            scr_stage[p_name] = ScreenerSpec(
                                name=p_name,
                                display_name=str(meta.get("display_name") or p_name),
                                regime=str(meta.get("regime") or "ANY").strip().upper() or "ANY",
                                max_slots=int(meta.get("max_slots") or 2),
                                fn=_SubprocessScreenerProxy(p_file, p_name),
                                description=str(meta.get("description") or ""),
                                icon=str(meta.get("icon") or ""),
                                param_schema=_normalize_param_schema(meta.get("param_schema")),
                                file_path=p_file,
                                is_builtin=False,
                            )
                        elif p_layer == "execution":
                            exec_stage[p_name] = ExecutionSpec(
                                name=p_name,
                                display_name=str(meta.get("display_name") or p_name),
                                plugin_cls=_SubprocessExecutionProxy,
                                instance=_SubprocessExecutionProxy(p_file, p_name),
                                description=str(meta.get("description") or ""),
                                param_schema=_normalize_param_schema(meta.get("param_schema")),
                                file_path=p_file,
                                is_builtin=False,
                            )
                    except BaseException as exc:
                        msg = f"{type(exc).__name__}: {exc}"
                        logger.warning("Failed registering probed plugin %s: %s", py_file, msg)
                        errors.append({"file": str(py_file), "error": msg})
        finally:
            _STAGING_REGISTRIES.reset(stage_tok)

        # Stage 3 (microsecond atomic swap under _REGISTRY_LOCK)
        with _REGISTRY_LOCK:
            _SCREENER_REGISTRY.clear()
            _SCREENER_REGISTRY.update(scr_stage)
            _EXECUTION_REGISTRY.clear()
            _EXECUTION_REGISTRY.update(exec_stage)
            _INITIALIZED = True
            return {
                "status": "ok" if not errors else "partial",
                "plugins_dir": str(target_dir),
                "screeners": list(_SCREENER_REGISTRY.keys()),
                "executions": list(_EXECUTION_REGISTRY.keys()),
                "errors": errors,
            }


def _ensure_initialized() -> None:
    if not _INITIALIZED:
        reload_plugins()


def list_screeners() -> list[ScreenerSpec]:
    _ensure_initialized()
    with _REGISTRY_LOCK:
        return list(_SCREENER_REGISTRY.values())


def list_executions() -> list[ExecutionSpec]:
    _ensure_initialized()
    with _REGISTRY_LOCK:
        return list(_EXECUTION_REGISTRY.values())


def get_screener(name: str) -> ScreenerSpec:
    _ensure_initialized()
    norm = _norm_name(name)
    with _REGISTRY_LOCK:
        if norm not in _SCREENER_REGISTRY:
            raise KeyError(f"Unknown screener plugin: {name!r}")
        return _SCREENER_REGISTRY[norm]


def get_execution(name: str) -> ExecutionSpec:
    _ensure_initialized()
    norm = _norm_name(name)
    with _REGISTRY_LOCK:
        if norm not in _EXECUTION_REGISTRY:
            raise KeyError(f"Unknown execution plugin: {name!r}")
        return _EXECUTION_REGISTRY[norm]


# Auto-discover built-in plugins once registry symbols are defined
reload_plugins(force_builtin_only=(os.getenv("TWQ_SANDBOX_CHILD") == "1"))

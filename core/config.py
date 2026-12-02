"""Unified configuration and environment loader for tw_quant_system."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent.parent

_DEFAULT_ENABLED_STRATEGIES: list[str] = [
    "MOMENTUM",
    "TRUST_BREAKOUT",
    "PULLBACK_20MA",
    "VCP_BREAKOUT",
    "REVERSAL",
]


def _get_str_env(key: str, default: str) -> str:
    val = os.getenv(key)
    if val is None:
        return default
    stripped = val.strip()
    return stripped if stripped != "" else default


def _get_float_env(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val.strip())
    except (ValueError, TypeError):
        return default


def _get_int_env(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return int(val.strip())
    except (ValueError, TypeError):
        return default


def _get_bool_env(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    lowered = val.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    return default


def _get_str_list_env(key: str, default: list[str]) -> list[str]:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return list(default)
    items = [item.strip().upper() for item in val.split(",") if item.strip()]
    return items if items else list(default)


def _resolve_db_path(raw: str | None, default_rel: str, base_dir: Path) -> Path:
    if raw is None or raw.strip() == "":
        return (base_dir / default_rel).resolve()
    cleaned = raw.strip()
    if cleaned == ":memory:":
        return Path(":memory:")
    p = Path(cleaned).expanduser()
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def _validate_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _validate_int_ge(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value


@dataclass
class Config:
    """Unified runtime configuration shared across local backtesting and Pi live trading."""

    BASE_DIR: Path = BASE_DIR
    DB_PATH: Path = field(default_factory=lambda: (BASE_DIR / "data" / "trading.db").resolve())
    RESEARCH_CACHE_DB_PATH: Path = field(
        default_factory=lambda: (BASE_DIR / "data" / "research_cache.db").resolve()
    )
    DB_TIMEOUT: float = 15.0

    # Optional Remote / Raspberry Pi SSH target
    REMOTE_DEPLOY_ENABLED: bool = False
    PI_HOST: str = ""
    PI_USER: str = ""
    PI_STOCK_DIR: str = ""
    PI_DB_PATH: str = ""
    PI_PYTHON_BIN: str = ""

    # AI Copilot (supports gemini, openai, anthropic, ollama, openai_compatible)
    AI_PROVIDER: str = "gemini"
    AI_API_KEY: str = ""
    AI_MODEL: str = ""
    AI_BASE_URL: str = ""
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"
    GEMINI_TEMPERATURE: float = 0.1

    # Discord Bot
    DISCORD_BOT_TOKEN: str = ""
    DISCORD_CHANNEL_ID: str = ""
    DISCORD_WEBHOOK_URL: str = ""
    DISCORD_API_BASE: str = "https://discord.com/api/v10"
    DISCORD_MESSAGE_MAX_LEN: int = 1900
    DISCORD_INTERACTIVE_BUTTONS: bool = True

    # Capital & Portfolio Sizing
    INITIAL_CAPITAL: float = 1_000_000.0
    MAX_CONCURRENT_POSITIONS: int = 5
    MAX_POSITION_VALUE_PCT: float = 0.20
    RISK_PER_TRADE_PCT: float = 0.015
    SHARES_PER_LOT: int = 1_000

    # Fees, Tax, Slippage
    BROKER_FEE_RATE: float = 0.000855
    MIN_BROKER_FEE: float = 20.0
    TAX_RATE: float = 0.003
    SLIPPAGE_RATE: float = 0.001

    # Screener & Feature Constants
    MIN_AVG_TURNOVER_20D: float = 150_000_000.0
    PRICE_MIN: float = 25.0
    PRICE_MAX: float = 400.0
    FEATURE_TREND_MA_DAYS: int = 20
    MA_SHORT: int = 20
    MARKET_MA_DAYS: int = 20
    MA5_DAYS: int = 5
    HISTORY_MIN_FETCH_DAYS: int = 25
    HISTORY_RETENTION_DAYS: int = 90
    MAX_MA20_BIAS_PCT: float = 14.0
    AI_UPPER_SHADOW_WARN_PCT: float = 3.0
    VOL_RATIO_MIN: float = 1.5
    VOL_RATIO_MAX: float = 3.5
    RANK_BUY_TOP_K: int = 5
    RANK_HOLD_BUFFER: int = 15
    FORCE_ALL_STRATEGIES: bool = True
    ENABLED_STRATEGIES: list[str] = field(default_factory=lambda: list(_DEFAULT_ENABLED_STRATEGIES))
    MARKET_REGIME_BENCHMARK: str = "0050"

    # Execution & Risk Constants
    MAX_RISK_DISTANCE_PCT: float = 8.5
    DEFAULT_MAX_OPEN_GAP_PCT: float = 0.02
    DEFAULT_MAX_OPEN_DOWN_GAP_PCT: float = 0.035
    ENABLE_PULLBACK_ENTRY: bool = True
    PULLBACK_ENTRY_MIN_GAIN_PCT: float = 0.005
    PULLBACK_ENTRY_MAX_GAIN_PCT: float = 0.015
    DEFAULT_BREAKEVEN_THRESHOLD: float = 0.05
    BREAKEVEN_BUFFER_PCT: float = 0.003
    TRAILING_STOP_PROFIT_PCT: float = 0.08
    TRAILING_MA_DAYS: int = 10
    DEFAULT_TIME_STOP_DAYS: int = 5
    TIME_STOP_EXEMPT_ON_PROFIT: bool = True
    TIME_STOP_EXTEND_DAYS: int = 3
    LIMIT_UP_THRESHOLD_PCT: float = 0.095
    LIMIT_DOWN_THRESHOLD_PCT: float = -0.095

    # TWSE Endpoints & HTTP Timeouts
    TWSE_MI_INDEX_URL: str = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX"
    TWSE_OPENDATA_URL: str = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
    TWSE_INSTITUTIONAL_URL: str = "https://www.twse.com.tw/rwd/zh/fund/T86"
    TWSE_MARGIN_URL: str = "https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN"
    HTTP_REQUEST_TIMEOUT: int = 10
    OPENDATA_REQUEST_TIMEOUT: int = 15
    SCREENER_CACHE_MIN_RECORDS: int = 900

    def __post_init__(self) -> None:
        init_cap = _validate_finite_float("INITIAL_CAPITAL", self.INITIAL_CAPITAL)
        if init_cap <= 0.0:
            raise ValueError(f"INITIAL_CAPITAL must be > 0, got {self.INITIAL_CAPITAL!r}")
        self.INITIAL_CAPITAL = init_cap

        max_pos = _validate_int_ge("MAX_CONCURRENT_POSITIONS", self.MAX_CONCURRENT_POSITIONS, 1)
        self.MAX_CONCURRENT_POSITIONS = max_pos

        max_pos_pct = _validate_finite_float(
            "MAX_POSITION_VALUE_PCT", self.MAX_POSITION_VALUE_PCT
        )
        if not (0.0 < max_pos_pct <= 1.0):
            raise ValueError(
                f"MAX_POSITION_VALUE_PCT must be in (0, 1.0], got {self.MAX_POSITION_VALUE_PCT!r}"
            )
        self.MAX_POSITION_VALUE_PCT = max_pos_pct

        risk_pct = _validate_finite_float("RISK_PER_TRADE_PCT", self.RISK_PER_TRADE_PCT)
        if not (0.0 < risk_pct <= 1.0):
            raise ValueError(
                f"RISK_PER_TRADE_PCT must be in (0, 1.0], got {self.RISK_PER_TRADE_PCT!r}"
            )
        self.RISK_PER_TRADE_PCT = risk_pct

        min_fee = _validate_finite_float("MIN_BROKER_FEE", self.MIN_BROKER_FEE)
        if min_fee < 0.0:
            raise ValueError(f"MIN_BROKER_FEE must be >= 0, got {self.MIN_BROKER_FEE!r}")
        self.MIN_BROKER_FEE = min_fee

        fee_rate = _validate_finite_float("BROKER_FEE_RATE", self.BROKER_FEE_RATE)
        if not (0.0 <= fee_rate <= 0.1):
            raise ValueError(
                f"BROKER_FEE_RATE must be in [0, 0.1], got {self.BROKER_FEE_RATE!r}"
            )
        self.BROKER_FEE_RATE = fee_rate

        tax_rate = _validate_finite_float("TAX_RATE", self.TAX_RATE)
        if not (0.0 <= tax_rate <= 0.1):
            raise ValueError(f"TAX_RATE must be in [0, 0.1], got {self.TAX_RATE!r}")
        self.TAX_RATE = tax_rate

        slippage_rate = _validate_finite_float("SLIPPAGE_RATE", self.SLIPPAGE_RATE)
        if not (0.0 <= slippage_rate <= 0.1):
            raise ValueError(
                f"SLIPPAGE_RATE must be in [0, 0.1], got {self.SLIPPAGE_RATE!r}"
            )
        self.SLIPPAGE_RATE = slippage_rate

        self.SHARES_PER_LOT = _validate_int_ge("SHARES_PER_LOT", self.SHARES_PER_LOT, 1)

    @property
    def MAX_BIAS_PCT(self) -> float:
        return self.MAX_MA20_BIAS_PCT

    @property
    def MAX_OPEN_GAP_PCT(self) -> float:
        return self.DEFAULT_MAX_OPEN_GAP_PCT

    @property
    def BREAKEVEN_TRIGGER_PCT(self) -> float:
        return self.DEFAULT_BREAKEVEN_THRESHOLD

    @property
    def MAX_HOLDING_DAYS(self) -> int:
        return self.DEFAULT_TIME_STOP_DAYS

    @property
    def AI_IDEAL_VOL_RATIO_MIN(self) -> float:
        return self.VOL_RATIO_MIN

    @property
    def AI_VOLUME_EXPLOSION_RATIO(self) -> float:
        return self.VOL_RATIO_MAX

    @classmethod
    def from_env(cls, base_dir: Path = BASE_DIR) -> Config:
        db_path = _resolve_db_path(os.getenv("DB_PATH"), "data/trading.db", base_dir)
        pi_host = _get_str_env("PI_HOST", "")
        pi_user = _get_str_env("PI_USER", "")
        pi_stock_dir = _get_str_env("PI_STOCK_DIR", "")
        default_pi_db = f"{pi_stock_dir.rstrip('/')}/trading.db" if pi_stock_dir else ""
        default_pi_py = f"{pi_stock_dir.rstrip('/')}/venv/bin/python" if pi_stock_dir else ""
        pi_db_path = _get_str_env("PI_DB_PATH", default_pi_db)
        pi_python_bin = _get_str_env("PI_PYTHON_BIN", default_pi_py)

        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        gemini_model = _get_str_env("GEMINI_MODEL", "gemini-2.5-flash")
        ai_provider = _get_str_env("AI_PROVIDER", "gemini").lower()
        ai_api_key = os.getenv("AI_API_KEY", "").strip() or (gemini_key if ai_provider == "gemini" else "")
        ai_model = _get_str_env("AI_MODEL", gemini_model if ai_provider == "gemini" else "")
        ai_base_url = _get_str_env("AI_BASE_URL", "")
        remote_deploy_enabled = _get_bool_env("REMOTE_DEPLOY_ENABLED", bool(pi_host))

        cfg = cls(
            BASE_DIR=base_dir,
            DB_PATH=db_path,
            RESEARCH_CACHE_DB_PATH=_resolve_db_path(
                os.getenv("RESEARCH_CACHE_DB_PATH"), "data/research_cache.db", base_dir
            ),
            DB_TIMEOUT=_get_float_env("DB_TIMEOUT", 15.0),
            REMOTE_DEPLOY_ENABLED=remote_deploy_enabled,
            PI_HOST=pi_host,
            PI_USER=pi_user,
            PI_STOCK_DIR=pi_stock_dir,
            PI_DB_PATH=pi_db_path,
            PI_PYTHON_BIN=pi_python_bin,
            AI_PROVIDER=ai_provider,
            AI_API_KEY=ai_api_key,
            AI_MODEL=ai_model,
            AI_BASE_URL=ai_base_url,
            GEMINI_API_KEY=gemini_key or (ai_api_key if ai_provider == "gemini" else ""),
            GEMINI_MODEL=gemini_model,
            GEMINI_TEMPERATURE=_get_float_env("GEMINI_TEMPERATURE", 0.1),
            DISCORD_BOT_TOKEN=os.getenv("DISCORD_BOT_TOKEN", "").strip(),
            DISCORD_CHANNEL_ID=os.getenv("DISCORD_CHANNEL_ID", "").strip(),
            DISCORD_WEBHOOK_URL=os.getenv("DISCORD_WEBHOOK_URL", "").strip(),
            DISCORD_API_BASE=_get_str_env("DISCORD_API_BASE", "https://discord.com/api/v10"),
            DISCORD_MESSAGE_MAX_LEN=_get_int_env("DISCORD_MESSAGE_MAX_LEN", 1900),
            DISCORD_INTERACTIVE_BUTTONS=_get_bool_env("DISCORD_INTERACTIVE_BUTTONS", True),
            INITIAL_CAPITAL=_get_float_env("INITIAL_CAPITAL", 1_000_000.0),
            MAX_CONCURRENT_POSITIONS=_get_int_env("MAX_CONCURRENT_POSITIONS", 5),
            MAX_POSITION_VALUE_PCT=_get_float_env("MAX_POSITION_VALUE_PCT", 0.20),
            RISK_PER_TRADE_PCT=_get_float_env("RISK_PER_TRADE_PCT", 0.015),
            SHARES_PER_LOT=_get_int_env("SHARES_PER_LOT", 1_000),
            BROKER_FEE_RATE=_get_float_env("BROKER_FEE_RATE", 0.000855),
            MIN_BROKER_FEE=_get_float_env("MIN_BROKER_FEE", 20.0),
            TAX_RATE=_get_float_env("TAX_RATE", 0.003),
            SLIPPAGE_RATE=_get_float_env("SLIPPAGE_RATE", 0.001),
            MIN_AVG_TURNOVER_20D=_get_float_env("MIN_AVG_TURNOVER_20D", 150_000_000.0),
            PRICE_MIN=_get_float_env("PRICE_MIN", 25.0),
            PRICE_MAX=_get_float_env("PRICE_MAX", 400.0),
            FEATURE_TREND_MA_DAYS=_get_int_env("FEATURE_TREND_MA_DAYS", 20),
            MA_SHORT=_get_int_env("MA_SHORT", 20),
            MARKET_MA_DAYS=_get_int_env("MARKET_MA_DAYS", 20),
            MA5_DAYS=_get_int_env("MA5_DAYS", 5),
            HISTORY_MIN_FETCH_DAYS=_get_int_env("HISTORY_MIN_FETCH_DAYS", 25),
            HISTORY_RETENTION_DAYS=_get_int_env("HISTORY_RETENTION_DAYS", 90),
            MAX_MA20_BIAS_PCT=_get_float_env("MAX_MA20_BIAS_PCT", 14.0),
            AI_UPPER_SHADOW_WARN_PCT=_get_float_env("AI_UPPER_SHADOW_WARN_PCT", 3.0),
            VOL_RATIO_MIN=_get_float_env("VOL_RATIO_MIN", 1.5),
            VOL_RATIO_MAX=_get_float_env("VOL_RATIO_MAX", 3.5),
            RANK_BUY_TOP_K=_get_int_env("RANK_BUY_TOP_K", 5),
            RANK_HOLD_BUFFER=_get_int_env("RANK_HOLD_BUFFER", 15),
            FORCE_ALL_STRATEGIES=_get_bool_env("FORCE_ALL_STRATEGIES", True),
            ENABLED_STRATEGIES=_get_str_list_env(
                "ENABLED_STRATEGIES", _DEFAULT_ENABLED_STRATEGIES
            ),
            MARKET_REGIME_BENCHMARK=_get_str_env("MARKET_REGIME_BENCHMARK", "0050"),
            MAX_RISK_DISTANCE_PCT=_get_float_env("MAX_RISK_DISTANCE_PCT", 8.5),
            DEFAULT_MAX_OPEN_GAP_PCT=_get_float_env("DEFAULT_MAX_OPEN_GAP_PCT", 0.02),
            DEFAULT_MAX_OPEN_DOWN_GAP_PCT=_get_float_env("DEFAULT_MAX_OPEN_DOWN_GAP_PCT", 0.035),
            ENABLE_PULLBACK_ENTRY=_get_bool_env("ENABLE_PULLBACK_ENTRY", True),
            PULLBACK_ENTRY_MIN_GAIN_PCT=_get_float_env("PULLBACK_ENTRY_MIN_GAIN_PCT", 0.005),
            PULLBACK_ENTRY_MAX_GAIN_PCT=_get_float_env("PULLBACK_ENTRY_MAX_GAIN_PCT", 0.015),
            DEFAULT_BREAKEVEN_THRESHOLD=_get_float_env("DEFAULT_BREAKEVEN_THRESHOLD", 0.05),
            BREAKEVEN_BUFFER_PCT=_get_float_env("BREAKEVEN_BUFFER_PCT", 0.003),
            TRAILING_STOP_PROFIT_PCT=_get_float_env("TRAILING_STOP_PROFIT_PCT", 0.08),
            TRAILING_MA_DAYS=_get_int_env("TRAILING_MA_DAYS", 10),
            DEFAULT_TIME_STOP_DAYS=_get_int_env("DEFAULT_TIME_STOP_DAYS", 5),
            TIME_STOP_EXEMPT_ON_PROFIT=_get_bool_env("TIME_STOP_EXEMPT_ON_PROFIT", True),
            TIME_STOP_EXTEND_DAYS=_get_int_env("TIME_STOP_EXTEND_DAYS", 3),
            LIMIT_UP_THRESHOLD_PCT=_get_float_env("LIMIT_UP_THRESHOLD_PCT", 0.095),
            LIMIT_DOWN_THRESHOLD_PCT=_get_float_env("LIMIT_DOWN_THRESHOLD_PCT", -0.095),
            TWSE_MI_INDEX_URL=_get_str_env(
                "TWSE_MI_INDEX_URL", "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX"
            ),
            TWSE_OPENDATA_URL=_get_str_env(
                "TWSE_OPENDATA_URL", "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
            ),
            TWSE_INSTITUTIONAL_URL=_get_str_env(
                "TWSE_INSTITUTIONAL_URL", "https://www.twse.com.tw/rwd/zh/fund/T86"
            ),
            TWSE_MARGIN_URL=_get_str_env(
                "TWSE_MARGIN_URL", "https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN"
            ),
            HTTP_REQUEST_TIMEOUT=_get_int_env("HTTP_REQUEST_TIMEOUT", 10),
            OPENDATA_REQUEST_TIMEOUT=_get_int_env("OPENDATA_REQUEST_TIMEOUT", 15),
            SCREENER_CACHE_MIN_RECORDS=_get_int_env("SCREENER_CACHE_MIN_RECORDS", 900),
        )
        settings_path = get_user_settings_path(cfg)
        if settings_path.exists():
            _apply_user_settings(cfg, load_user_settings(settings_path))
        return cfg


def get_user_settings_path(config: Config | None = None) -> Path:
    """Return path to the UI-managed user_settings.json next to trading.db."""
    if config is not None:
        return config.DB_PATH.parent / "user_settings.json"
    return (BASE_DIR / "data" / "user_settings.json").resolve()


def load_user_settings(path: Path) -> dict[str, Any]:
    """Load persisted JSON user settings, returning {} on missing/corrupt file."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def save_user_settings(path: Path, data: dict[str, Any]) -> None:
    """Persist user settings JSON atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _apply_user_settings(cfg: Config, data: dict[str, Any]) -> None:
    """Overlay persisted UI user settings onto a Config instance."""
    if not data:
        return
    if "ai_provider" in data and str(data["ai_provider"]).strip():
        cfg.AI_PROVIDER = str(data["ai_provider"]).strip().lower()
    if "ai_api_key" in data and data["ai_api_key"] is not None:
        cfg.AI_API_KEY = str(data["ai_api_key"]).strip()
        if cfg.AI_PROVIDER == "gemini" and cfg.AI_API_KEY:
            cfg.GEMINI_API_KEY = cfg.AI_API_KEY
    if "ai_model" in data and data["ai_model"] is not None:
        cfg.AI_MODEL = str(data["ai_model"]).strip()
        if cfg.AI_PROVIDER == "gemini" and cfg.AI_MODEL:
            cfg.GEMINI_MODEL = cfg.AI_MODEL
    if "ai_base_url" in data and data["ai_base_url"] is not None:
        cfg.AI_BASE_URL = str(data["ai_base_url"]).strip()
    if "discord_webhook_url" in data and data["discord_webhook_url"] is not None:
        cfg.DISCORD_WEBHOOK_URL = str(data["discord_webhook_url"]).strip()
    if "initial_capital" in data and data["initial_capital"] is not None:
        try:
            val = float(data["initial_capital"])
            if val > 0:
                cfg.INITIAL_CAPITAL = val
        except (TypeError, ValueError):
            pass
    if "max_positions" in data and data["max_positions"] is not None:
        try:
            val = int(data["max_positions"])
            if val >= 1:
                cfg.MAX_CONCURRENT_POSITIONS = val
        except (TypeError, ValueError):
            pass
    if "risk_per_trade_pct" in data and data["risk_per_trade_pct"] is not None:
        try:
            val = float(data["risk_per_trade_pct"])
            if 0 < val <= 1.0:
                cfg.RISK_PER_TRADE_PCT = val
        except (TypeError, ValueError):
            pass
    if "remote_deploy_enabled" in data:
        cfg.REMOTE_DEPLOY_ENABLED = bool(data["remote_deploy_enabled"])
    if "pi_host" in data and data["pi_host"] is not None:
        cfg.PI_HOST = str(data["pi_host"]).strip()
    if "pi_user" in data and data["pi_user"] is not None:
        cfg.PI_USER = str(data["pi_user"]).strip()
    if "pi_stock_dir" in data and data["pi_stock_dir"] is not None:
        cfg.PI_STOCK_DIR = str(data["pi_stock_dir"]).strip()
        if cfg.PI_STOCK_DIR:
            cfg.PI_DB_PATH = f"{cfg.PI_STOCK_DIR.rstrip('/')}/trading.db"
            cfg.PI_PYTHON_BIN = f"{cfg.PI_STOCK_DIR.rstrip('/')}/venv/bin/python"
        else:
            cfg.PI_DB_PATH = ""
            cfg.PI_PYTHON_BIN = ""


_CONFIG: Config | None = None


def reload_config(env_path: Path | str | None = None, *, override: bool = False) -> Config:
    """Load `.env` (if present) and rebuild the cached Config instance."""
    global _CONFIG
    target_env = Path(env_path) if env_path is not None else (BASE_DIR / ".env")
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=override)
    _CONFIG = Config.from_env(base_dir=BASE_DIR)
    return _CONFIG


def get_config() -> Config:
    """Return the cached Config instance, initializing it on first access."""
    global _CONFIG
    if _CONFIG is None:
        return reload_config()
    return _CONFIG

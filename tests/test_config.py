"""Unit tests for core.config."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from core.config import BASE_DIR, Config, get_config, reload_config


def test_config_defaults_and_aliases(isolated_config: Config) -> None:
    cfg = isolated_config
    assert cfg.INITIAL_CAPITAL == 1_000_000.0
    assert cfg.MAX_CONCURRENT_POSITIONS == 5
    assert cfg.MAX_POSITION_VALUE_PCT == 0.20
    assert cfg.RISK_PER_TRADE_PCT == 0.015
    assert cfg.SHARES_PER_LOT == 1_000
    assert cfg.BROKER_FEE_RATE == pytest.approx(0.000855)
    assert cfg.MIN_BROKER_FEE == 20.0
    assert cfg.TAX_RATE == pytest.approx(0.003)
    assert cfg.SLIPPAGE_RATE == pytest.approx(0.001)
    assert cfg.BREAKEVEN_BUFFER_PCT == pytest.approx(0.003)
    assert cfg.FORCE_ALL_STRATEGIES is True
    assert cfg.RANK_BUY_TOP_K == 5
    assert cfg.RANK_HOLD_BUFFER == 15
    assert cfg.GEMINI_MODEL == "gemini-2.5-flash"
    assert cfg.MARKET_REGIME_BENCHMARK == "0050"

    # Parity aliases
    assert cfg.MAX_BIAS_PCT == cfg.MAX_MA20_BIAS_PCT == 14.0
    assert cfg.MAX_OPEN_GAP_PCT == cfg.DEFAULT_MAX_OPEN_GAP_PCT == 0.02
    assert cfg.BREAKEVEN_TRIGGER_PCT == cfg.DEFAULT_BREAKEVEN_THRESHOLD == 0.05
    assert cfg.MAX_HOLDING_DAYS == cfg.DEFAULT_TIME_STOP_DAYS == 5


def test_config_env_overrides_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MIN_BROKER_FEE", "0")
    monkeypatch.setenv("FORCE_ALL_STRATEGIES", "false")
    monkeypatch.setenv("ENABLED_STRATEGIES", "momentum, vcp_breakout")
    monkeypatch.setenv("RISK_PER_TRADE_PCT", "not_a_float")
    monkeypatch.setenv("MAX_CONCURRENT_POSITIONS", "bad_int")
    monkeypatch.setenv("DB_PATH", "custom_data/my.db")
    monkeypatch.setenv("RESEARCH_CACHE_DB_PATH", "custom_data/cache.db")

    cfg = reload_config(env_path=tmp_path / ".missing.env")
    assert cfg.MIN_BROKER_FEE == 0.0
    assert cfg.FORCE_ALL_STRATEGIES is False
    assert cfg.ENABLED_STRATEGIES == ["MOMENTUM", "VCP_BREAKOUT"]
    assert cfg.RISK_PER_TRADE_PCT == pytest.approx(0.015)
    assert cfg.MAX_CONCURRENT_POSITIONS == 5
    assert cfg.DB_PATH == (BASE_DIR / "custom_data" / "my.db").resolve()
    assert cfg.RESEARCH_CACHE_DB_PATH == (BASE_DIR / "custom_data" / "cache.db").resolve()
    assert cfg.DB_PATH != cfg.RESEARCH_CACHE_DB_PATH
    assert get_config() is cfg


def test_dotenv_loaded_without_overriding_process_env(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "MIN_BROKER_FEE=0.0\nGEMINI_MODEL=gemini-custom-test\nPI_HOST=10.0.0.2\n",
        encoding="utf-8",
    )
    keys = ("MIN_BROKER_FEE", "GEMINI_MODEL", "PI_HOST")
    prev_env = {k: os.environ.get(k) for k in keys}
    try:
        for k in ("MIN_BROKER_FEE", "GEMINI_MODEL"):
            os.environ.pop(k, None)
        os.environ["PI_HOST"] = "192.168.1.99"

        cfg = reload_config(env_path=env_file, override=False)
        assert cfg.MIN_BROKER_FEE == 0.0
        assert cfg.GEMINI_MODEL == "gemini-custom-test"
        # Process env wins over .env when override=False
        assert cfg.PI_HOST == "192.168.1.99"
    finally:
        for k, old_val in prev_env.items():
            if old_val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_val
        reload_config(env_path=tmp_path / ".nonexistent_env")


def test_config_domain_validation_direct_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Valid boundary values
    cfg_ok = Config(
        INITIAL_CAPITAL=1.0,
        MAX_CONCURRENT_POSITIONS=1,
        MAX_POSITION_VALUE_PCT=1.0,
        RISK_PER_TRADE_PCT=1.0,
        MIN_BROKER_FEE=0.0,
        BROKER_FEE_RATE=0.1,
        MAX_MA20_BIAS_PCT=18.0,
        DEFAULT_MAX_OPEN_GAP_PCT=0.03,
        DEFAULT_BREAKEVEN_THRESHOLD=0.06,
        DEFAULT_TIME_STOP_DAYS=7,
        VOL_RATIO_MIN=1.2,
        VOL_RATIO_MAX=4.0,
    )
    assert cfg_ok.MAX_BIAS_PCT == 18.0
    assert cfg_ok.MAX_OPEN_GAP_PCT == pytest.approx(0.03)
    assert cfg_ok.BREAKEVEN_TRIGGER_PCT == pytest.approx(0.06)
    assert cfg_ok.MAX_HOLDING_DAYS == 7
    assert cfg_ok.AI_IDEAL_VOL_RATIO_MIN == pytest.approx(1.2)
    assert cfg_ok.AI_VOLUME_EXPLOSION_RATIO == pytest.approx(4.0)

    # Direct construction rejects out-of-range and non-finite values
    bad_kwargs = [
        {"INITIAL_CAPITAL": 0.0},
        {"INITIAL_CAPITAL": -100.0},
        {"INITIAL_CAPITAL": float("nan")},
        {"INITIAL_CAPITAL": float("inf")},
        {"MAX_CONCURRENT_POSITIONS": 0},
        {"MAX_CONCURRENT_POSITIONS": -2},
        {"MAX_CONCURRENT_POSITIONS": True},
        {"MAX_CONCURRENT_POSITIONS": 1.5},
        {"MAX_POSITION_VALUE_PCT": 0.0},
        {"MAX_POSITION_VALUE_PCT": -0.1},
        {"MAX_POSITION_VALUE_PCT": 1.01},
        {"MAX_POSITION_VALUE_PCT": float("nan")},
        {"RISK_PER_TRADE_PCT": 0.0},
        {"RISK_PER_TRADE_PCT": -0.01},
        {"RISK_PER_TRADE_PCT": 1.5},
        {"RISK_PER_TRADE_PCT": float("inf")},
        {"MIN_BROKER_FEE": -1.0},
        {"MIN_BROKER_FEE": float("nan")},
        {"BROKER_FEE_RATE": -0.001},
        {"BROKER_FEE_RATE": 0.11},
        {"BROKER_FEE_RATE": float("inf")},
    ]
    for kwargs in bad_kwargs:
        with pytest.raises(ValueError):
            Config(**kwargs)

    # reload_config validates parsed env values (including NaN/inf) while keeping unparseable fallback
    env_missing = tmp_path / ".missing.env"
    for key, bad_val in [
        ("INITIAL_CAPITAL", "0"),
        ("INITIAL_CAPITAL", "-500"),
        ("INITIAL_CAPITAL", "nan"),
        ("INITIAL_CAPITAL", "inf"),
        ("MAX_CONCURRENT_POSITIONS", "0"),
        ("MAX_POSITION_VALUE_PCT", "1.01"),
        ("RISK_PER_TRADE_PCT", "1.5"),
        ("MIN_BROKER_FEE", "-1"),
        ("BROKER_FEE_RATE", "-0.01"),
        ("BROKER_FEE_RATE", "0.2"),
    ]:
        with monkeypatch.context() as mp:
            mp.setenv(key, bad_val)
            with pytest.raises(ValueError):
                reload_config(env_path=env_missing)

    # Unparseable string still falls back to default without raising
    with monkeypatch.context() as mp:
        mp.setenv("INITIAL_CAPITAL", "not_a_float")
        mp.setenv("MAX_CONCURRENT_POSITIONS", "bad_int")
        fallback_cfg = reload_config(env_path=env_missing)
        assert fallback_cfg.INITIAL_CAPITAL == pytest.approx(1_000_000.0)
        assert fallback_cfg.MAX_CONCURRENT_POSITIONS == 5

"""平台 → 樹莓派一鍵自動化部署腳本（含測試閘門、非盤中保護、備份與失敗回滾）。

預設為 `--dry-run` 安全模式；加上 `--apply` 才會實際寫入樹莓派。
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
from dataclasses import replace
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.config import Config
from core.risk_execution import RiskExecutionConfig
from core.signal_adapter import build_deploy_config_payload
from plugins.registry import get_execution, get_screener

TAIPEI_TZ = ZoneInfo("Asia/Taipei")

PRESET_OVERRIDES: dict[str, dict[str, float | int]] = {
    "default": {},
    "swing_em": {
        "breakeven_r": 1.25,
        "partial_tp_r": 2.5,
        "partial_tp_ratio": 0.4,
        "trail_atr_mult": 2.8,
        "time_stop_days": 12,
    },
    "swing_d": {
        "risk_per_trade_pct": 0.02,
        "breakeven_r": 2.5,
        "partial_tp_r": 5.0,
        "partial_tp_ratio": 0.2,
        "trail_atr_mult": 2.5,
        "time_stop_days": 20,
    },
}


def apply_risk_preset(base_rc: RiskExecutionConfig, preset: str) -> RiskExecutionConfig:
    """依預設組合名稱覆寫可調風控執行參數（不改動凍結的引擎邏輯）。"""
    key = str(preset or "default").strip().lower()
    if key not in PRESET_OVERRIDES:
        raise ValueError(f"不支援的 preset：{preset}（可用：{', '.join(sorted(PRESET_OVERRIDES))}）")
    overrides = PRESET_OVERRIDES[key]
    return replace(base_rc, **overrides) if overrides else base_rc


def is_trading_hours(now: datetime | None = None) -> bool:
    dt = (now or datetime.now(TAIPEI_TZ)).astimezone(TAIPEI_TZ)
    if dt.weekday() >= 5:
        return False
    return time(8, 50) <= dt.time() <= time(13, 35)


def build_manifest(screener_ids: list[str], execution_id: str) -> tuple[list[str], dict[str, Path]]:
    rel_files: list[str] = []
    src_map: dict[str, Path] = {}

    for py_file in sorted((REPO_ROOT / "core").glob("*.py")):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        rel_files.append(rel)
        src_map[rel] = py_file

    for fixed in (
        REPO_ROOT / "plugins" / "__init__.py",
        REPO_ROOT / "plugins" / "registry.py",
        REPO_ROOT / "plugins" / "screeners" / "__init__.py",
        REPO_ROOT / "plugins" / "executions" / "__init__.py",
    ):
        if fixed.is_file():
            rel = fixed.relative_to(REPO_ROOT).as_posix()
            rel_files.append(rel)
            src_map[rel] = fixed

    for sid in screener_ids:
        spec = get_screener(sid)
        p = Path(spec.file_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"找不到選股外掛檔案：{p}")
        rel = f"plugins/screeners/{p.name}"
        if rel not in src_map:
            rel_files.append(rel)
            src_map[rel] = p

    exec_spec = get_execution(execution_id)
    ep = Path(exec_spec.file_path).resolve()
    if not ep.is_file():
        raise FileNotFoundError(f"找不到執行外掛檔案：{ep}")
    exec_rel = f"plugins/executions/{ep.name}"
    if exec_rel not in src_map:
        rel_files.append(exec_rel)
        src_map[exec_rel] = ep

    rel_files.append("deploy_config.json")
    return list(dict.fromkeys(rel_files)), src_map


def _run_ssh(ssh_target: str, cmd: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", ssh_target, cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _rollback(ssh_target: str, remote_dir: str, backup_dir: str, rel_files: list[str]) -> bool:
    quoted = " ".join(shlex.quote(rel) for rel in rel_files)
    cmd = (
        f"rb_ok=0; for f in {quoted}; do "
        f"if [ -f {shlex.quote(backup_dir)}/\"$f\" ]; then "
        f"mkdir -p {shlex.quote(remote_dir)}/\"$(dirname \"$f\")\" && "
        f"cp -p {shlex.quote(backup_dir)}/\"$f\" {shlex.quote(remote_dir)}/\"$f\" || rb_ok=1; "
        f"else rm -f {shlex.quote(remote_dir)}/\"$f\" || rb_ok=1; fi; done; exit $rb_ok"
    )
    res = _run_ssh(ssh_target, cmd, timeout=30)
    return res.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="部署平台核心、外掛與 deploy_config.json 至樹莓派")
    parser.add_argument("--host", default="192.168.68.65")
    parser.add_argument("--user", default="bot")
    parser.add_argument("--remote-dir", default="/home/bot/stock_system")
    parser.add_argument("--screeners", default="MOMENTUM", help="逗號分隔之策略外掛 ID")
    parser.add_argument("--execution", default="DEFAULT_ATR", help="執行外掛 ID")
    parser.add_argument(
        "--preset",
        default="swing_em",
        choices=sorted(PRESET_OVERRIDES.keys()),
        help="風控參數預設組（預設 swing_em：EM 中波段設定）",
    )
    parser.add_argument("--apply", action="store_true", help="真正部署寫入樹莓派（預設為 dry-run）")
    parser.add_argument("--force", action="store_true", help="忽略盤中交易時段保護")
    parser.add_argument("--skip-tests", action="store_true", help="略過本機 pytest 閘門")
    args = parser.parse_args()

    screener_ids = [s.strip().upper() for s in args.screeners.split(",") if s.strip()]
    exec_id = args.execution.strip().upper()
    cfg = Config()
    risk_cfg = apply_risk_preset(cfg.to_risk_execution_config(), args.preset)
    rel_files, src_map = build_manifest(screener_ids, exec_id)
    ssh_target = f"{args.user}@{args.host}"
    remote_dir = args.remote_dir.rstrip("/")
    payload = build_deploy_config_payload(
        screener_ids,
        exec_id,
        risk_cfg,
        force_restart=args.force,
        files=rel_files,
    )

    if not args.apply:
        print(
            json.dumps(
                {
                    "status": "dry_run",
                    "target": f"{ssh_target}:{remote_dir}",
                    "trading_hours_active": is_trading_hours(),
                    "manifest": rel_files,
                    "deploy_config": payload,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if is_trading_hours() and not args.force:
        print("[阻擋] 目前為台股盤中交易時段 (08:50-13:35)，如需強制部署請加上 --force。", file=sys.stderr)
        sys.exit(2)

    if not args.skip_tests:
        print("[1/4] 執行本機核心測試閘門...")
        test_res = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tests/test_chips_vcp_swing.py",
                "tests/test_signal_adapter.py",
                "tests/test_risk_execution.py",
                "tests/test_config.py",
                "tests/test_broker.py",
                "tests/test_data_manager.py",
            ],
            cwd=str(REPO_ROOT),
            text=True,
        )
        if test_res.returncode != 0:
            print("[失敗] 本機測試閘門未通過，已中止部署。", file=sys.stderr)
            sys.exit(1)

    ts = datetime.now(TAIPEI_TZ).strftime("%Y%m%d_%H%M%S")
    backup_dir = f"{remote_dir}/.backups/deploy_{ts}"
    print(f"[2/4] 建立樹莓派備份：{backup_dir}")
    quoted = " ".join(shlex.quote(rel) for rel in rel_files)
    parent_dirs = sorted({f"{remote_dir}/{Path(rel).parent.as_posix()}" for rel in rel_files})
    prep_cmd = (
        f"mkdir -p {shlex.quote(backup_dir)} "
        + " ".join(shlex.quote(d) for d in parent_dirs)
        + f" && for f in {quoted}; do "
        f"if [ -f {shlex.quote(remote_dir)}/\"$f\" ]; then "
        f"mkdir -p {shlex.quote(backup_dir)}/\"$(dirname \"$f\")\" && "
        f"cp -p {shlex.quote(remote_dir)}/\"$f\" {shlex.quote(backup_dir)}/\"$f\"; fi; done"
    )
    bkp = _run_ssh(ssh_target, prep_cmd, timeout=30)
    if bkp.returncode != 0:
        print(f"[失敗] 遠端備份失敗：{bkp.stderr.strip()}", file=sys.stderr)
        sys.exit(1)

    print(f"[3/4] 同步 {len(rel_files)} 個檔案至 {ssh_target}:{remote_dir}")
    with tempfile.TemporaryDirectory(prefix="twq_pi_deploy_") as tmp_dir:
        cfg_path = Path(tmp_dir) / "deploy_config.json"
        cfg_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        src_map["deploy_config.json"] = cfg_path

        for rel in rel_files:
            scp_res = subprocess.run(
                [
                    "scp",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=5",
                    str(src_map[rel]),
                    f"{ssh_target}:{remote_dir}/{rel}",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if scp_res.returncode != 0:
                rb = _rollback(ssh_target, remote_dir, backup_dir, rel_files)
                print(
                    f"[失敗] SCP 傳輸 {rel} 失敗：{scp_res.stderr.strip()}（回滾：{'成功' if rb else '失敗'}）",
                    file=sys.stderr,
                )
                sys.exit(1)

    print("[4/4] 執行樹莓派匯入與服務健康檢查...")
    pi_py = f"{remote_dir}/venv/bin/python"
    health_cmd = (
        f"systemctl is-active stock-bot.service && "
        f"cd {shlex.quote(remote_dir)} && "
        f"{shlex.quote(pi_py)} -c "
        f"\"import core.risk_execution, core.signal_adapter, core.feature_engine, plugins.registry; "
        f"print('HEALTH_OK', len(plugins.registry.list_screeners()))\""
    )
    hres = _run_ssh(ssh_target, health_cmd, timeout=30)
    if hres.returncode != 0:
        rb = _rollback(ssh_target, remote_dir, backup_dir, rel_files)
        print(
            f"[失敗] 健康檢查失敗：{(hres.stdout + ' ' + hres.stderr).strip()}（回滾：{'成功' if rb else '失敗'}）",
            file=sys.stderr,
        )
        sys.exit(1)

    print(
        json.dumps(
            {
                "status": "success",
                "target": f"{ssh_target}:{remote_dir}",
                "backup_dir": backup_dir,
                "copied_files": rel_files,
                "health_output": hres.stdout.strip(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

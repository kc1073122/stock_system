"""Dual-mode portfolio broker, cost/fee model, trade lifecycle FSM, and equity curve tracker."""

from __future__ import annotations

import math
import numbers
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from core.config import Config, get_config
from core.data_manager import ensure_stock_record, get_connection, init_db

ACTIVE_BLACKLIST_STATUSES: tuple[str, ...] = (
    "HOLDING",
    "APPROVED",
    "PENDING",
    "WAITING_PULLBACK",
)
COMMITTED_STATUSES: tuple[str, ...] = ("APPROVED", "WAITING_PULLBACK")
TERMINAL_STATUSES: tuple[str, ...] = ("CLOSED", "SKIPPED", "BROKEN", "EXPIRED")
LEGACY_IGNORED_STATUSES: tuple[str, ...] = ("BROKEN", "EXPIRED", "WATCHING")

_PROTECTED_TRADE_FIELDS: frozenset[str] = frozenset(
    {
        "id",
        "stock_id",
        "status",
        "status_updated_at",
        "entry_date",
        "entry_price",
        "exit_date",
        "exit_price",
        "gross_pnl",
        "fee_and_tax",
        "net_pnl",
        "return_pct",
        "order_lots",
        "trigger_date",
        "trigger_close",
        "slippage_pts",
        "approved_at",
        "commission",
        "tax",
        "slippage_cost",
        "buy_commission",
        "sell_commission",
        "buy_slippage_cost",
    }
)

VALID_TRANSITIONS: dict[str, set[str]] = {
    "PENDING": {"APPROVED", "SKIPPED"},
    "APPROVED": {"WAITING_PULLBACK", "HOLDING", "SKIPPED"},
    "WAITING_PULLBACK": {"HOLDING", "SKIPPED"},
    "HOLDING": {"CLOSED"},
    "CLOSED": set(),
    "SKIPPED": set(),
    "BROKEN": set(),
    "EXPIRED": set(),
}


class InvalidTradeTransitionError(ValueError):
    """Raised when attempting an illegal trade lifecycle FSM transition."""


class InsufficientCashError(ValueError):
    """Raised when available_cash cannot cover a fill's total_cost."""


def _validate_positive_price(price: Any, *, name: str = "price") -> float:
    if isinstance(price, (bool, np.bool_)) or not isinstance(price, numbers.Real):
        raise TypeError(f"{name} must be a finite real number, got {price!r}")
    fval = float(price)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {price!r}")
    return fval


def _validate_positive_lots(lots: Any, *, name: str = "lots") -> int:
    if isinstance(lots, (bool, np.bool_)) or not isinstance(lots, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {lots!r}")
    ival = int(lots)
    if ival <= 0:
        raise ValueError(f"{name} must be >= 1, got {lots!r}")
    return ival


def _validate_finite_override(
    value: Any,
    *,
    name: str,
    min_val: float | None = None,
    max_val: float | None = None,
    allow_min_equal: bool = True,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if allow_min_equal and fval < min_val:
            raise ValueError(f"{name} must be >= {min_val}, got {value!r}")
        if not allow_min_equal and fval <= min_val:
            raise ValueError(f"{name} must be > {min_val}, got {value!r}")
    if max_val is not None and fval > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {value!r}")
    return fval


def _validate_int_override(value: Any, *, name: str, min_val: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= {min_val}, got {value!r}")
    ival = int(value)
    if ival < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {value!r}")
    return ival


class _DictAccessMixin:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self):
        return self.to_dict().keys()

    def items(self):
        return self.to_dict().items()

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)


@dataclass
class BuyCostBreakdown(_DictAccessMixin):
    raw_price: float
    exec_price: float
    lots: int
    shares: int
    notional: float
    commission: float
    tax: float
    slippage_pts: float
    slippage_cost: float
    total_cost: float


@dataclass
class SellProceedsBreakdown(_DictAccessMixin):
    raw_price: float
    exec_price: float
    lots: int
    shares: int
    gross_proceeds: float
    commission: float
    tax: float
    fee_and_tax: float
    slippage_pts: float
    slippage_cost: float
    net_proceeds: float


class Broker:
    """Unified in-memory (backtest) and SQLite-backed (live/DB) portfolio broker."""

    def __init__(
        self,
        config: Config | None = None,
        *,
        db_path: Path | str | None = None,
        initial_capital: float | None = None,
        max_positions: int | None = None,
        min_broker_fee: float | None = None,
        broker_fee_rate: float | None = None,
        tax_rate: float | None = None,
        slippage_rate: float | None = None,
        shares_per_lot: int | None = None,
    ) -> None:
        self.config = config or get_config()
        validated_initial_capital = (
            _validate_finite_override(
                initial_capital,
                name="initial_capital",
                min_val=0.0,
                allow_min_equal=False,
            )
            if initial_capital is not None
            else None
        )
        self.max_positions = (
            _validate_int_override(max_positions, name="max_positions", min_val=1)
            if max_positions is not None
            else int(self.config.MAX_CONCURRENT_POSITIONS)
        )
        self.min_broker_fee = (
            _validate_finite_override(min_broker_fee, name="min_broker_fee", min_val=0.0)
            if min_broker_fee is not None
            else float(self.config.MIN_BROKER_FEE)
        )
        self.broker_fee_rate = (
            _validate_finite_override(
                broker_fee_rate, name="broker_fee_rate", min_val=0.0, max_val=0.1
            )
            if broker_fee_rate is not None
            else float(self.config.BROKER_FEE_RATE)
        )
        self.tax_rate = (
            _validate_finite_override(tax_rate, name="tax_rate", min_val=0.0, max_val=0.1)
            if tax_rate is not None
            else float(self.config.TAX_RATE)
        )
        self.slippage_rate = (
            _validate_finite_override(
                slippage_rate, name="slippage_rate", min_val=0.0, max_val=0.1
            )
            if slippage_rate is not None
            else float(self.config.SLIPPAGE_RATE)
        )
        self.shares_per_lot = (
            _validate_int_override(shares_per_lot, name="shares_per_lot", min_val=1)
            if shares_per_lot is not None
            else int(self.config.SHARES_PER_LOT)
        )

        if db_path is not None and str(db_path).strip() == ":memory:":
            raise ValueError(
                "db_path=':memory:' is not supported; pass db_path=None for in-memory mode."
            )

        self._db_path: Path | None = Path(db_path) if db_path is not None else None
        self._trade_meta: dict[int, dict[str, Any]] = {}
        self._equity_curve: list[dict[str, Any]] = []

        if self._db_path is None:
            self.initial_capital = (
                validated_initial_capital
                if validated_initial_capital is not None
                else float(self.config.INITIAL_CAPITAL)
            )
            self._available_cash = self.initial_capital
            self._trades: dict[int, dict[str, Any]] = {}
            self._next_id = 1
        else:
            needs_init = not self._db_path.exists()
            row = None
            trade_count = 0

            if not needs_init:
                ro_conn = get_connection(self._db_path, readonly=True, config=self.config)
                try:
                    tables = {
                        r[0]
                        for r in ro_conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                        ).fetchall()
                    }
                    if not {"account", "trades"}.issubset(tables):
                        needs_init = True
                    else:
                        row = ro_conn.execute(
                            "SELECT initial_cash, available_cash FROM account WHERE id = 1"
                        ).fetchone()
                        trade_count = int(
                            ro_conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
                        )
                        if row is None:
                            needs_init = True
                finally:
                    ro_conn.close()

            if needs_init:
                init_db(self._db_path, config=self.config)
                ro_conn = get_connection(self._db_path, readonly=True, config=self.config)
                try:
                    row = ro_conn.execute(
                        "SELECT initial_cash, available_cash FROM account WHERE id = 1"
                    ).fetchone()
                    trade_count = int(
                        ro_conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
                    )
                finally:
                    ro_conn.close()

            if validated_initial_capital is not None and trade_count == 0:
                cap = validated_initial_capital
                cur_init = float(row[0]) if row is not None and row[0] is not None else None
                cur_avail = float(row[1]) if row is not None and row[1] is not None else None
                if cur_init != cap or cur_avail != cap:
                    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    rw_conn = get_connection(self._db_path, config=self.config)
                    try:
                        with rw_conn:
                            rw_conn.execute(
                                "UPDATE account SET initial_cash = ?, available_cash = ?, updated_at = ? WHERE id = 1",
                                (cap, cap, now_str),
                            )
                    finally:
                        rw_conn.close()
                self.initial_capital = cap
            elif row is not None and row[0] is not None:
                self.initial_capital = float(row[0])
            else:
                self.initial_capital = (
                    float(initial_capital)
                    if initial_capital is not None
                    else float(self.config.INITIAL_CAPITAL)
                )

    @property
    def mode(self) -> str:
        return "memory" if self._db_path is None else "sqlite"

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    @property
    def equity_curve(self) -> list[dict[str, Any]]:
        return list(self._equity_curve)

    # ------------------------------------------------------------------
    # Cash, Slots & Blacklist
    # ------------------------------------------------------------------

    @property
    def available_cash(self) -> float:
        if self._db_path is None:
            return float(self._available_cash)
        conn = get_connection(self._db_path, readonly=True, config=self.config)
        try:
            row = conn.execute(
                "SELECT available_cash FROM account WHERE id = 1"
            ).fetchone()
            return float(row[0]) if row and row[0] is not None else 0.0
        finally:
            conn.close()

    def _estimate_order_cost(self, lots: int, ref_price: float) -> float:
        if lots <= 0 or not math.isfinite(ref_price) or ref_price <= 0.0:
            return 0.0
        notional = float(lots) * float(self.shares_per_lot) * float(ref_price)
        if not math.isfinite(notional) or notional <= 0.0:
            return 0.0
        fee = max(self.min_broker_fee, notional * self.broker_fee_rate)
        return float(notional + fee)

    @staticmethod
    def _valid_committed_price(val: Any) -> float | None:
        if val is None or isinstance(val, (bool, np.bool_)):
            return None
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return None
        return fval if (math.isfinite(fval) and fval > 0.0) else None

    def _trade_committed_cost(self, trade: dict[str, Any]) -> float:
        raw_lots = trade.get("order_lots")
        if raw_lots is None or isinstance(raw_lots, (bool, np.bool_)):
            return 0.0
        try:
            lots = int(raw_lots)
        except (TypeError, ValueError):
            return 0.0
        if lots <= 0:
            return 0.0
        ref = self._valid_committed_price(trade.get("ref_price"))
        if ref is None:
            ref = self._valid_committed_price(trade.get("trigger_close"))
        if ref is None:
            ref = self._valid_committed_price(trade.get("entry_price"))
        if ref is None:
            ref = 100.0
        return self._estimate_order_cost(lots, ref)

    @property
    def committed_cash(self) -> float:
        pending = self.get_trades(status=COMMITTED_STATUSES)
        return float(sum(self._trade_committed_cost(t) for t in pending))

    @property
    def free_cash(self) -> float:
        return max(0.0, self.available_cash - self.committed_cash)

    def available_slots(self) -> int:
        if self._db_path is None:
            occupied = sum(
                1 for t in self._trades.values() if t["status"] in ACTIVE_BLACKLIST_STATUSES
            )
            return max(0, self.max_positions - occupied)

        placeholders = ", ".join("?" for _ in ACTIVE_BLACKLIST_STATUSES)
        conn = get_connection(self._db_path, readonly=True, config=self.config)
        try:
            row = conn.execute(
                f"SELECT COUNT(*) FROM trades WHERE status IN ({placeholders})",
                ACTIVE_BLACKLIST_STATUSES,
            ).fetchone()
            occupied = int(row[0]) if row else 0
            return max(0, self.max_positions - occupied)
        finally:
            conn.close()

    def get_active_blacklist(self) -> set[str]:
        if self._db_path is None:
            return {
                str(t["stock_id"])
                for t in self._trades.values()
                if t["status"] in ACTIVE_BLACKLIST_STATUSES
            }

        placeholders = ", ".join("?" for _ in ACTIVE_BLACKLIST_STATUSES)
        conn = get_connection(self._db_path, readonly=True, config=self.config)
        try:
            rows = conn.execute(
                f"SELECT DISTINCT stock_id FROM trades WHERE status IN ({placeholders})",
                ACTIVE_BLACKLIST_STATUSES,
            ).fetchall()
            return {str(r[0]) for r in rows if r and r[0]}
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Cost & Proceeds Calculation
    # ------------------------------------------------------------------

    def compute_buy_cost(
        self,
        price: float,
        lots: int,
        *,
        apply_slippage: bool = True,
    ) -> BuyCostBreakdown:
        valid_price = _validate_positive_price(price, name="price")
        valid_lots = _validate_positive_lots(lots, name="lots")

        exec_price = (
            round(valid_price * (1.0 + self.slippage_rate), 2)
            if apply_slippage
            else round(valid_price, 2)
        )
        shares = valid_lots * self.shares_per_lot
        slippage_pts = round(exec_price - valid_price, 6)
        slippage_cost = round(slippage_pts * shares, 6)
        notional = exec_price * shares
        commission = max(self.min_broker_fee, notional * self.broker_fee_rate)
        total_cost = notional + commission

        return BuyCostBreakdown(
            raw_price=valid_price,
            exec_price=exec_price,
            lots=valid_lots,
            shares=shares,
            notional=notional,
            commission=commission,
            tax=0.0,
            slippage_pts=slippage_pts,
            slippage_cost=slippage_cost,
            total_cost=total_cost,
        )

    def compute_sell_proceeds(
        self,
        price: float,
        lots: int,
        *,
        apply_slippage: bool = True,
    ) -> SellProceedsBreakdown:
        valid_price = _validate_positive_price(price, name="price")
        valid_lots = _validate_positive_lots(lots, name="lots")

        exec_price = (
            round(valid_price * (1.0 - self.slippage_rate), 2)
            if apply_slippage
            else round(valid_price, 2)
        )
        shares = valid_lots * self.shares_per_lot
        slippage_pts = round(valid_price - exec_price, 6)
        slippage_cost = round(slippage_pts * shares, 6)
        gross_proceeds = exec_price * shares
        commission = max(self.min_broker_fee, gross_proceeds * self.broker_fee_rate)
        tax = gross_proceeds * self.tax_rate
        fee_and_tax = commission + tax
        net_proceeds = gross_proceeds - fee_and_tax

        return SellProceedsBreakdown(
            raw_price=valid_price,
            exec_price=exec_price,
            lots=valid_lots,
            shares=shares,
            gross_proceeds=gross_proceeds,
            commission=commission,
            tax=tax,
            fee_and_tax=fee_and_tax,
            slippage_pts=slippage_pts,
            slippage_cost=slippage_cost,
            net_proceeds=net_proceeds,
        )

    # ------------------------------------------------------------------
    # Trade Retrieval & Normalization
    # ------------------------------------------------------------------

    def _normalize_trade_dict(self, raw: dict[str, Any]) -> dict[str, Any]:
        out = dict(raw)
        if out.get("valid_date") is None and out.get("last_check_date") is not None:
            out["valid_date"] = out["last_check_date"]
        tid = out.get("id")
        if tid is not None and tid in self._trade_meta:
            out.update(self._trade_meta[tid])
        return out

    def get_trade(self, trade_id: int) -> dict[str, Any] | None:
        if self._db_path is None:
            raw = self._trades.get(int(trade_id))
            return self._normalize_trade_dict(raw) if raw is not None else None

        conn = get_connection(self._db_path, readonly=True, config=self.config)
        try:
            conn.row_factory = _dict_row_factory
            row = conn.execute(
                "SELECT * FROM trades WHERE id = ?", (int(trade_id),)
            ).fetchone()
            return self._normalize_trade_dict(row) if row is not None else None
        finally:
            conn.close()

    def get_trades(
        self,
        status: str | tuple[str, ...] | list[str] | None = None,
    ) -> list[dict[str, Any]]:
        statuses: tuple[str, ...] | None
        if status is None:
            statuses = None
        elif isinstance(status, str):
            statuses = (status,)
        else:
            statuses = tuple(status)

        if self._db_path is None:
            items = [
                self._normalize_trade_dict(t)
                for t in self._trades.values()
                if statuses is None or t["status"] in statuses
            ]
            items.sort(key=lambda t: int(t["id"]))
            return items

        conn = get_connection(self._db_path, readonly=True, config=self.config)
        try:
            conn.row_factory = _dict_row_factory
            if statuses is None:
                rows = conn.execute("SELECT * FROM trades ORDER BY id ASC").fetchall()
            elif not statuses:
                rows = []
            else:
                placeholders = ", ".join("?" for _ in statuses)
                rows = conn.execute(
                    f"SELECT * FROM trades WHERE status IN ({placeholders}) ORDER BY id ASC",
                    statuses,
                ).fetchall()
            return [self._normalize_trade_dict(r) for r in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Order Submission & Lifecycle FSM
    # ------------------------------------------------------------------

    def submit_order(
        self,
        stock_id: str,
        trigger_date: str,
        trigger_close: float,
        order_lots: int,
        stop_loss_price: float,
        *,
        status: str = "APPROVED",
        valid_date: str | None = None,
        ref_price: float | None = None,
        strategy_type: str = "MOMENTUM",
        quant_score: float = 0.0,
        factor_details: str = "",
        breakeven_threshold: float | None = None,
        max_open_gap_pct: float | None = None,
        time_stop_days: int | None = None,
        ma20_slope: float = 0.0,
        trigger_turnover: float = 0.0,
        trigger_volume_lots: int = 0,
        stock_name: str | None = None,
    ) -> dict[str, Any]:
        sid = str(stock_id).strip()
        if not sid:
            raise ValueError("stock_id must be a non-empty string")
        if status not in ("APPROVED", "PENDING"):
            raise ValueError(f"Initial order status must be APPROVED or PENDING, got {status!r}")
        valid_lots = _validate_positive_lots(order_lots, name="order_lots")
        valid_trigger_close = _validate_positive_price(trigger_close, name="trigger_close")
        valid_stop_loss = _validate_finite_override(
            stop_loss_price, name="stop_loss_price", min_val=0.0
        )
        eff_ref = (
            _validate_positive_price(ref_price, name="ref_price")
            if ref_price is not None
            else valid_trigger_close
        )
        if self.available_slots() <= 0:
            raise ValueError("No available portfolio slots")
        if sid in self.get_active_blacklist():
            raise ValueError(f"Stock {sid} is already in active blacklist")

        estimated_notional = float(valid_lots) * float(self.shares_per_lot) * eff_ref
        estimated_fee = max(self.min_broker_fee, estimated_notional * self.broker_fee_rate)
        estimated_cost = estimated_notional + estimated_fee
        if estimated_cost > self.free_cash:
            raise InsufficientCashError(
                f"Insufficient free_cash ({self.free_cash:.2f}) for order estimated_cost ({estimated_cost:.2f})"
            )

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        eff_be = (
            float(breakeven_threshold)
            if breakeven_threshold is not None
            else float(self.config.DEFAULT_BREAKEVEN_THRESHOLD)
        )
        eff_gap = (
            float(max_open_gap_pct)
            if max_open_gap_pct is not None
            else float(self.config.DEFAULT_MAX_OPEN_GAP_PCT)
        )
        eff_tstop = (
            int(time_stop_days)
            if time_stop_days is not None
            else int(self.config.DEFAULT_TIME_STOP_DAYS)
        )
        approved_at = trigger_date if status == "APPROVED" else None

        if self._db_path is None:
            tid = self._next_id
            self._next_id += 1
            trade: dict[str, Any] = {
                "id": tid,
                "stock_id": sid,
                "status": status,
                "status_updated_at": now_str,
                "trigger_date": str(trigger_date),
                "trigger_close": valid_trigger_close,
                "trigger_turnover": float(trigger_turnover),
                "trigger_volume_lots": int(trigger_volume_lots),
                "support_price": valid_stop_loss,
                "ma20_slope": float(ma20_slope),
                "watch_days": 1,
                "last_check_date": valid_date,
                "valid_date": valid_date,
                "ai_score": None,
                "ai_rationale": None,
                "quant_score": float(quant_score),
                "factor_details": str(factor_details),
                "strategy_type": str(strategy_type),
                "stop_loss_price": valid_stop_loss,
                "breakeven_threshold": eff_be,
                "max_open_gap_pct": eff_gap,
                "time_stop_days": eff_tstop,
                "ref_price": eff_ref,
                "order_lots": valid_lots,
                "approved_at": approved_at,
                "entry_date": None,
                "entry_price": None,
                "slippage_pts": 0.0,
                "peak_price": None,
                "trough_price": None,
                "is_breakeven_active": 0,
                "exit_date": None,
                "exit_price": None,
                "exit_reason": None,
                "holding_days": 0,
                "gross_pnl": None,
                "fee_and_tax": None,
                "net_pnl": None,
                "return_pct": None,
            }
            self._trades[tid] = trade
            return self._normalize_trade_dict(trade)

        conn = get_connection(self._db_path, config=self.config)
        try:
            with conn:
                ensure_stock_record(conn, sid, stock_name=stock_name)
                cur = conn.execute(
                    """
                    INSERT INTO trades (
                        stock_id, status, status_updated_at,
                        trigger_date, trigger_close, trigger_turnover, trigger_volume_lots,
                        support_price, ma20_slope, last_check_date,
                        quant_score, factor_details, strategy_type,
                        stop_loss_price, breakeven_threshold, max_open_gap_pct,
                        time_stop_days, ref_price, order_lots, approved_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        status,
                        now_str,
                        str(trigger_date),
                        valid_trigger_close,
                        float(trigger_turnover),
                        int(trigger_volume_lots),
                        valid_stop_loss,
                        float(ma20_slope),
                        valid_date,
                        float(quant_score),
                        str(factor_details),
                        str(strategy_type),
                        valid_stop_loss,
                        eff_be,
                        eff_gap,
                        eff_tstop,
                        eff_ref,
                        valid_lots,
                        approved_at,
                    ),
                )
                tid = int(cur.lastrowid)
        finally:
            conn.close()

        created = self.get_trade(tid)
        assert created is not None
        return created

    def approve_order(
        self,
        stock_id: str,
        order_lots: int,
        ref_price: float,
        stop_loss_price: float,
        *,
        valid_date: str | None = None,
        trigger_date: str | None = None,
        trigger_close: float | None = None,
        strategy_type: str = "MOMENTUM",
        quant_score: float = 0.0,
        factor_details: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Convenience wrapper for submit_order(..., status='APPROVED')."""
        t_date = trigger_date or valid_date or datetime.now().strftime("%Y-%m-%d")
        valid_ref = _validate_positive_price(ref_price, name="ref_price")
        t_close = (
            _validate_positive_price(trigger_close, name="trigger_close")
            if trigger_close is not None
            else valid_ref
        )
        return self.submit_order(
            stock_id=stock_id,
            trigger_date=t_date,
            trigger_close=t_close,
            order_lots=order_lots,
            stop_loss_price=stop_loss_price,
            status="APPROVED",
            valid_date=valid_date,
            ref_price=valid_ref,
            strategy_type=strategy_type,
            quant_score=quant_score,
            factor_details=factor_details,
            **kwargs,
        )

    def transition_trade(
        self,
        trade_id: int,
        to_status: str,
        *,
        date: str | None = None,
        price: float | None = None,
        entry_date: str | None = None,
        entry_price: float | None = None,
        exit_date: str | None = None,
        exit_price: float | None = None,
        apply_slippage: bool = True,
        exit_reason: str | None = None,
        holding_days: int | None = None,
        ref_price: float | None = None,
        **updates: Any,
    ) -> dict[str, Any]:
        protected_hits = _PROTECTED_TRADE_FIELDS.intersection(updates.keys())
        if protected_hits:
            raise ValueError(
                f"Cannot override protected trade fields via updates: {sorted(protected_hits)}"
            )

        tid = int(trade_id)
        trade = self.get_trade(tid)
        if trade is None:
            raise KeyError(f"Trade id {tid} not found")

        cur_status = str(trade["status"])
        allowed = VALID_TRANSITIONS.get(cur_status, set())
        if to_status not in allowed:
            raise InvalidTradeTransitionError(
                f"Invalid trade transition for id={tid}: {cur_status} -> {to_status}"
            )

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lots = int(trade.get("order_lots") or 1)
        fields_to_set: dict[str, Any] = {
            "status": to_status,
            "status_updated_at": now_str,
        }
        new_cash: float | None = None
        meta_update: dict[str, Any] = {}

        if to_status == "APPROVED":
            fields_to_set["approved_at"] = date or now_str
            if ref_price is not None:
                eff_ref_val = _validate_positive_price(ref_price, name="ref_price")
                fields_to_set["ref_price"] = eff_ref_val
                new_est_cost = self._estimate_order_cost(lots, eff_ref_val)
            else:
                new_est_cost = self._trade_committed_cost(trade)
            old_est_cost = (
                self._trade_committed_cost(trade)
                if cur_status in COMMITTED_STATUSES
                else 0.0
            )
            delta_cost = max(0.0, new_est_cost - old_est_cost)
            if delta_cost > self.free_cash + 1e-9:
                raise InsufficientCashError(
                    f"Insufficient free_cash ({self.free_cash:.2f}) to approve order estimated_cost ({new_est_cost:.2f})"
                )

        elif to_status == "WAITING_PULLBACK":
            if ref_price is not None:
                new_ref = _validate_positive_price(ref_price, name="ref_price")
                new_est_cost = self._estimate_order_cost(lots, new_ref)
                old_est_cost = (
                    self._trade_committed_cost(trade)
                    if cur_status in COMMITTED_STATUSES
                    else 0.0
                )
                delta_cost = max(0.0, new_est_cost - old_est_cost)
                if delta_cost > self.free_cash + 1e-9:
                    raise InsufficientCashError(
                        f"Insufficient free_cash ({self.free_cash:.2f}) for WAITING_PULLBACK "
                        f"ref_price={new_ref:.2f} delta_cost ({delta_cost:.2f})"
                    )
                fields_to_set["ref_price"] = new_ref
            elif cur_status not in COMMITTED_STATUSES:
                new_est_cost = self._trade_committed_cost(trade)
                if new_est_cost > self.free_cash + 1e-9:
                    raise InsufficientCashError(
                        f"Insufficient free_cash ({self.free_cash:.2f}) for WAITING_PULLBACK "
                        f"estimated_cost ({new_est_cost:.2f})"
                    )

        elif to_status == "HOLDING":
            eff_date = date or entry_date
            eff_price = price if price is not None else entry_price
            if eff_price is None:
                raise ValueError(f"Filling trade id={tid} requires price > 0, got {eff_price}")
            valid_fill_price = _validate_positive_price(eff_price, name="price")
            buy = self.compute_buy_cost(valid_fill_price, lots, apply_slippage=apply_slippage)
            avail = self.available_cash
            if avail < buy.total_cost:
                raise InsufficientCashError(
                    f"Insufficient available_cash ({avail:.2f}) for buy total_cost ({buy.total_cost:.2f})"
                )
            new_cash = avail - buy.total_cost
            fields_to_set.update(
                {
                    "entry_date": eff_date,
                    "entry_price": buy.exec_price,
                    "slippage_pts": buy.slippage_pts,
                    "peak_price": buy.exec_price,
                    "trough_price": buy.exec_price,
                    "is_breakeven_active": 0,
                }
            )
            meta_update.update(
                {
                    "buy_commission": buy.commission,
                    "buy_slippage_cost": buy.slippage_cost,
                }
            )

        elif to_status == "SKIPPED":
            eff_date = date or exit_date
            fields_to_set["exit_reason"] = exit_reason or "SKIPPED"
            if eff_date is not None:
                fields_to_set["exit_date"] = eff_date

        elif to_status == "CLOSED":
            eff_date = date or exit_date
            eff_price = price if price is not None else exit_price
            if eff_price is None:
                raise ValueError(f"Closing trade id={tid} requires price > 0, got {eff_price}")
            valid_exit_price = _validate_positive_price(eff_price, name="price")
            entry_price_val = float(trade.get("entry_price") or 0.0)
            shares = lots * self.shares_per_lot
            sell = self.compute_sell_proceeds(valid_exit_price, lots, apply_slippage=apply_slippage)

            buy_commission = meta_update.get("buy_commission") or self._trade_meta.get(tid, {}).get(
                "buy_commission"
            )
            if buy_commission is None:
                buy_notional = entry_price_val * shares
                buy_commission = (
                    max(self.min_broker_fee, buy_notional * self.broker_fee_rate)
                    if buy_notional > 0
                    else 0.0
                )
            else:
                buy_commission = float(buy_commission)

            buy_slip_cost = self._trade_meta.get(tid, {}).get("buy_slippage_cost")
            if buy_slip_cost is None:
                buy_slip_cost = round(float(trade.get("slippage_pts") or 0.0) * shares, 6)
            else:
                buy_slip_cost = float(buy_slip_cost)

            total_buy_cost = (entry_price_val * shares) + buy_commission
            gross_pnl = sell.gross_proceeds - (entry_price_val * shares)
            total_commission = buy_commission + sell.commission
            total_fees = total_commission + sell.tax
            net_pnl = sell.net_proceeds - total_buy_cost
            return_pct = (net_pnl / total_buy_cost) * 100.0 if total_buy_cost > 0 else 0.0

            new_cash = self.available_cash + sell.net_proceeds
            eff_holding_days = (
                int(holding_days)
                if holding_days is not None
                else max(1, int(trade.get("holding_days") or 1))
            )

            fields_to_set.update(
                {
                    "exit_date": eff_date,
                    "exit_price": sell.exec_price,
                    "exit_reason": exit_reason or "CLOSED",
                    "holding_days": eff_holding_days,
                    "gross_pnl": gross_pnl,
                    "fee_and_tax": total_fees,
                    "net_pnl": net_pnl,
                    "return_pct": return_pct,
                }
            )
            meta_update.update(
                {
                    "buy_commission": buy_commission,
                    "sell_commission": sell.commission,
                    "commission": total_commission,
                    "tax": sell.tax,
                    "slippage_cost": round(buy_slip_cost + sell.slippage_cost, 6),
                }
            )

        for k, v in updates.items():
            if k == "valid_date":
                fields_to_set["last_check_date"] = v
                if self._db_path is None:
                    fields_to_set["valid_date"] = v
            elif k in trade:
                fields_to_set[k] = v

        if self._db_path is None:
            if new_cash is not None:
                self._available_cash = new_cash
            self._trades[tid].update(fields_to_set)
            if meta_update:
                self._trade_meta.setdefault(tid, {}).update(meta_update)
            return self._normalize_trade_dict(self._trades[tid])

        conn = get_connection(self._db_path, config=self.config)
        try:
            with conn:
                if new_cash is not None:
                    conn.execute(
                        "UPDATE account SET available_cash = ?, updated_at = ? WHERE id = 1",
                        (new_cash, now_str),
                    )
                set_cols = [k for k in fields_to_set if k != "valid_date"]
                assignments = ", ".join(f"{col} = ?" for col in set_cols)
                params = [fields_to_set[col] for col in set_cols] + [tid]
                conn.execute(f"UPDATE trades SET {assignments} WHERE id = ?", params)
        finally:
            conn.close()

        if meta_update:
            self._trade_meta.setdefault(tid, {}).update(meta_update)

        updated = self.get_trade(tid)
        assert updated is not None
        return updated

    def update_holding_metrics(
        self,
        trade_id: int,
        *,
        peak_price: float | None = None,
        trough_price: float | None = None,
        is_breakeven_active: bool | int | None = None,
        time_stop_days: int | None = None,
        holding_days: int | None = None,
    ) -> dict[str, Any]:
        tid = int(trade_id)
        trade = self.get_trade(tid)
        if trade is None:
            raise KeyError(f"Trade id {tid} not found")
        if trade["status"] != "HOLDING":
            raise InvalidTradeTransitionError(
                f"Cannot update holding metrics for trade id={tid} in status={trade['status']}"
            )

        updates: dict[str, Any] = {}
        if peak_price is not None:
            updates["peak_price"] = float(peak_price)
        if trough_price is not None:
            updates["trough_price"] = float(trough_price)
        if is_breakeven_active is not None:
            updates["is_breakeven_active"] = 1 if bool(is_breakeven_active) else 0
        if time_stop_days is not None:
            updates["time_stop_days"] = int(time_stop_days)
        if holding_days is not None:
            updates["holding_days"] = int(holding_days)

        if not updates:
            return trade

        if self._db_path is None:
            self._trades[tid].update(updates)
            return self._normalize_trade_dict(self._trades[tid])

        conn = get_connection(self._db_path, config=self.config)
        try:
            with conn:
                assignments = ", ".join(f"{k} = ?" for k in updates)
                params = list(updates.values()) + [tid]
                conn.execute(f"UPDATE trades SET {assignments} WHERE id = ?", params)
        finally:
            conn.close()

        updated = self.get_trade(tid)
        assert updated is not None
        return updated

    def expire_pending_orders(
        self,
        current_date: str,
        *,
        end_of_day: bool = True,
    ) -> list[dict[str, Any]]:
        """Expire unfilled APPROVED / WAITING_PULLBACK orders whose valid_date has elapsed."""
        pending = self.get_trades(status=COMMITTED_STATUSES)
        expired: list[dict[str, Any]] = []

        for t in pending:
            vdate = t.get("valid_date") or t.get("last_check_date")
            tdate = t.get("trigger_date")

            should_expire = False
            if vdate is not None:
                should_expire = current_date >= vdate if end_of_day else current_date > vdate
            elif tdate is not None:
                should_expire = end_of_day and (current_date > tdate)

            if should_expire:
                reason = (
                    "PULLBACK_TIMEOUT"
                    if t["status"] == "WAITING_PULLBACK"
                    else "EXPIRED_UNFILLED"
                )
                expired.append(
                    self.transition_trade(
                        int(t["id"]),
                        "SKIPPED",
                        date=current_date,
                        exit_reason=reason,
                    )
                )

        return expired

    # ------------------------------------------------------------------
    # Valuation & Equity Curve
    # ------------------------------------------------------------------

    def holding_market_value(self, price_map: dict[str, float] | None = None) -> float:
        pmap = price_map or {}
        holdings = self.get_trades(status="HOLDING")
        total = 0.0
        for t in holdings:
            sid = str(t["stock_id"])
            lots = int(t.get("order_lots") or 0)
            raw_px = pmap.get(sid)
            px: float | None = None
            if (
                raw_px is not None
                and not isinstance(raw_px, (bool, np.bool_))
                and isinstance(raw_px, numbers.Real)
            ):
                fval = float(raw_px)
                if math.isfinite(fval) and fval > 0.0:
                    px = fval
            if px is None:
                for fallback_key in ("entry_price", "trigger_close"):
                    fb = t.get(fallback_key)
                    if (
                        fb is not None
                        and not isinstance(fb, (bool, np.bool_))
                        and isinstance(fb, numbers.Real)
                    ):
                        ffb = float(fb)
                        if math.isfinite(ffb) and ffb > 0.0:
                            px = ffb
                            break
            if px is None:
                px = 0.0
            total += float(lots) * float(self.shares_per_lot) * px
        return float(total)

    def total_equity(self, price_map: dict[str, float] | None = None) -> float:
        return self.available_cash + self.holding_market_value(price_map)

    def record_equity(
        self,
        date: str,
        price_map: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        avail = self.available_cash
        holding_val = self.holding_market_value(price_map)
        total_eq = avail + holding_val
        committed = self.committed_cash
        free = max(0.0, avail - committed)
        open_slots = self.available_slots()

        # Replace existing same-date entry if present, preserving chronological order
        existing_idx = next(
            (i for i, item in enumerate(self._equity_curve) if item["date"] == date),
            None,
        )
        prev_equities = [
            item["total_equity"]
            for i, item in enumerate(self._equity_curve)
            if i != existing_idx
        ]
        peak_eq = max([self.initial_capital, *prev_equities, total_eq])
        drawdown_pct = (
            ((total_eq - peak_eq) / peak_eq) * 100.0 if peak_eq > 0 else 0.0
        )
        cum_return_pct = (
            ((total_eq - self.initial_capital) / self.initial_capital) * 100.0
            if self.initial_capital > 0
            else 0.0
        )

        snapshot = {
            "date": str(date),
            "available_cash": round(avail, 4),
            "holding_market_value": round(holding_val, 4),
            "total_equity": round(total_eq, 4),
            "equity": round(total_eq, 4),
            "committed_cash": round(committed, 4),
            "free_cash": round(free, 4),
            "open_slots": open_slots,
            "drawdown_pct": round(drawdown_pct, 4),
            "cum_return_pct": round(cum_return_pct, 4),
        }

        if existing_idx is not None:
            self._equity_curve[existing_idx] = snapshot
        else:
            self._equity_curve.append(snapshot)
        return snapshot


def _dict_row_factory(cursor: Any, row: tuple[Any, ...]) -> dict[str, Any]:
    return {col[0]: row[idx] for idx, col in enumerate(cursor.description)}

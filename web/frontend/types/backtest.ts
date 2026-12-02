export interface Bar {
  date?: string;
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface EquityPoint {
  date: string;
  available_cash: number;
  holding_market_value: number;
  total_equity: number;
  equity: number;
  cash?: number;
  committed_cash: number;
  free_cash: number;
  open_slots: number;
  drawdown_pct: number;
  cum_return_pct: number;
}

export interface Trade {
  id?: number;
  stock_id?: string;
  symbol?: string;
  status?: string;
  strategy_type?: string;
  trigger_date?: string;
  trigger_close?: number;
  ref_price?: number;
  entry_date?: string | null;
  entry_price?: number | null;
  exit_date?: string | null;
  exit_price?: number | null;
  exit_reason?: string | null;
  reason?: string | null;
  order_lots?: number;
  holding_days?: number;
  stop_loss_price?: number;
  quant_score?: number;
  factor_details?: string;
  gross_pnl?: number | null;
  fee_and_tax?: number | null;
  net_pnl?: number | null;
  return_pct?: number | null;
  commission?: number;
  tax?: number;
  slippage_cost?: number;
  is_breakeven_active?: boolean;
  time?: number;
  side?: "BUY" | "SELL";
  price?: number;
  qty?: number;
  pnl?: number;
  cash?: number;
  equity?: number;
}

export interface BacktestMetrics {
  initial_capital: number;
  final_equity: number;
  total_return: number;
  max_drawdown: number;
  win_rate: number;
  profit_factor: number;
  total_trades: number;
  closed_trades?: number;
  total_commission: number;
  total_tax: number;
  total_slippage: number;
}

export interface StrategyBreakdownEntry {
  total_trades: number;
  closed_trades: number;
  wins: number;
  win_rate: number;
  net_pnl: number;
  avg_return_pct: number;
}

export interface BacktestResult {
  status?: string;
  mode?: "single" | "portfolio" | string;
  simulation_assumption?: string;
  bars: Bar[];
  benchmark_bars?: Bar[];
  trades: Trade[];
  equity_curve: Array<EquityPoint | number>;
  metrics: BacktestMetrics | null;
  strategy_breakdown?: Record<string, StrategyBreakdownEntry>;
  exit_reason_breakdown?: Record<string, number>;
  logs: string[];
}

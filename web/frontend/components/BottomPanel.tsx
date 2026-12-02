"use client";

import { useState } from "react";
import type {
  BacktestMetrics,
  BacktestResult,
  StrategyBreakdownEntry,
  Trade,
} from "@/types/backtest";

interface BottomPanelProps {
  logs: string[];
  trades?: Trade[];
  metrics?: BacktestMetrics | null;
  rawData?: BacktestResult | null;
  simulationAssumption?: string;
  strategyBreakdown?: Record<string, StrategyBreakdownEntry>;
  exitReasonBreakdown?: Record<string, number>;
}

const BOTTOM_TABS = [
  "PERFORMANCE METRICS",
  "TRADE LOG",
  "CONSOLE OUTPUT",
  "RAW JSON RESPONSE",
] as const;

type BottomTab = (typeof BOTTOM_TABS)[number];

function safeNum(val: unknown, fallback = 0): number {
  return typeof val === "number" && Number.isFinite(val) ? val : fallback;
}

function formatTradeTime(rawTime: unknown): string | null {
  if (typeof rawTime !== "number" || !Number.isFinite(rawTime) || rawTime <= 0) {
    return null;
  }
  const ms = rawTime > 1e12 ? rawTime : rawTime * 1000;
  if (!Number.isFinite(ms) || Math.abs(ms) > 8.64e15) {
    return null;
  }
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) {
    return null;
  }
  return d.toISOString().slice(0, 10);
}

function tabDomId(tab: BottomTab): string {
  return `bottom-tab-${tab.toLowerCase().replace(/\s+/g, "-")}`;
}

export default function BottomPanel({
  logs,
  metrics,
  trades = [],
  rawData,
  simulationAssumption,
  strategyBreakdown,
  exitReasonBreakdown,
}: BottomPanelProps) {
  const [activeTab, setActiveTab] = useState<BottomTab>("PERFORMANCE METRICS");

  const totalCost =
    safeNum(metrics?.total_commission) +
    safeNum(metrics?.total_tax) +
    safeNum(metrics?.total_slippage);

  const strategyEntries = Object.entries(strategyBreakdown || {});
  const exitReasonEntries = Object.entries(exitReasonBreakdown || {});

  return (
    <div className="h-full flex flex-col bg-slate-950">
      {/* Tablist */}
      <div
        role="tablist"
        aria-label="Backtest Results Panel"
        className="flex items-center justify-between border-b border-slate-800 bg-slate-900 px-4 overflow-x-auto"
      >
        <div className="flex">
          {BOTTOM_TABS.map((tab) => {
            const isSelected = activeTab === tab;
            return (
              <button
                key={tab}
                id={tabDomId(tab)}
                type="button"
                role="tab"
                aria-selected={isSelected}
                onClick={() => setActiveTab(tab)}
                className={`px-4 py-2 text-[10px] font-bold tracking-widest whitespace-nowrap transition-colors ${
                  isSelected
                    ? "text-indigo-400 border-b-2 border-indigo-500"
                    : "text-slate-400 hover:text-slate-200 border-b-2 border-transparent"
                }`}
              >
                {tab}
              </button>
            );
          })}
        </div>

        {simulationAssumption && (
          <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-300 shrink-0">
            {simulationAssumption}
          </span>
        )}
      </div>

      {/* Panel Body */}
      <div
        role="tabpanel"
        aria-labelledby={tabDomId(activeTab)}
        className="flex-1 p-4 font-mono text-xs overflow-y-auto bg-black/40 text-slate-300"
      >
        {/* PERFORMANCE METRICS */}
        {activeTab === "PERFORMANCE METRICS" && (
          <div className="space-y-3">
            {!metrics ? (
              <p className="text-slate-500 italic">
                Run a backtest to view performance metrics, itemized TWSE costs,
                and strategy breakdowns.
              </p>
            ) : (
              <>
                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 bg-slate-900/70 border border-slate-800 p-3 rounded">
                  <div>
                    <span className="text-slate-500 text-[10px] block">
                      Total Return
                    </span>
                    <span
                      className={`font-bold ${
                        safeNum(metrics.total_return) >= 0
                          ? "text-emerald-400"
                          : "text-rose-400"
                      }`}
                    >
                      {(safeNum(metrics.total_return) * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 text-[10px] block">
                      Max Drawdown
                    </span>
                    <span className="text-rose-400 font-bold">
                      {(safeNum(metrics.max_drawdown) * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 text-[10px] block">
                      Win Rate
                    </span>
                    <span className="text-slate-200 font-bold">
                      {(safeNum(metrics.win_rate) * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 text-[10px] block">
                      Profit Factor
                    </span>
                    <span className="text-indigo-300 font-bold">
                      {safeNum(metrics.profit_factor).toFixed(2)}
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 text-[10px] block">
                      Trades (Closed)
                    </span>
                    <span className="text-slate-200 font-bold">
                      {safeNum(metrics.total_trades)} ({safeNum(metrics.closed_trades ?? metrics.total_trades)})
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 text-[10px] block">
                      Final Equity
                    </span>
                    <span className="text-slate-200 font-bold">
                      ${safeNum(metrics.final_equity).toLocaleString(undefined, { maximumFractionDigits: 0 })}
                    </span>
                  </div>
                </div>

                {/* Itemized Costs */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 bg-slate-900/50 border border-slate-800/80 p-2.5 rounded">
                  <div>
                    <span className="text-slate-500 text-[10px] block">
                      Commission
                    </span>
                    <span>${safeNum(metrics.total_commission).toFixed(2)}</span>
                  </div>
                  <div>
                    <span className="text-slate-500 text-[10px] block">
                      Transaction Tax
                    </span>
                    <span>${safeNum(metrics.total_tax).toFixed(2)}</span>
                  </div>
                  <div>
                    <span className="text-slate-500 text-[10px] block">
                      Slippage Cost
                    </span>
                    <span>${safeNum(metrics.total_slippage).toFixed(2)}</span>
                  </div>
                  <div>
                    <span className="text-slate-500 text-[10px] block">
                      Total Friction
                    </span>
                    <span className="text-amber-300">${totalCost.toFixed(2)}</span>
                  </div>
                </div>

                {/* Breakdowns */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                  {strategyEntries.length > 0 && (
                    <div className="bg-slate-900/50 border border-slate-800 rounded p-2.5 overflow-x-auto">
                      <span className="text-[10px] text-slate-400 font-bold uppercase block mb-1.5">
                        Strategy Breakdown
                      </span>
                      <table
                        aria-label="Strategy Breakdown"
                        className="w-full text-left border-collapse text-[11px]"
                      >
                        <thead>
                          <tr className="text-slate-500 border-b border-slate-800">
                            <th scope="col" className="py-1 pr-2">
                              Strategy
                            </th>
                            <th scope="col" className="py-1 text-right">
                              Trades
                            </th>
                            <th scope="col" className="py-1 text-right">
                              Win Rate
                            </th>
                            <th scope="col" className="py-1 text-right">
                              Net PnL
                            </th>
                          </tr>
                        </thead>
                        <tbody>
                          {strategyEntries.map(([name, st]) => {
                            const stWinRate = safeNum(st?.win_rate);
                            const stNetPnl = safeNum(st?.net_pnl);
                            const stClosed = safeNum(st?.closed_trades);
                            const stTotal = safeNum(st?.total_trades);
                            const stAvgRet = safeNum(st?.avg_return_pct);
                            return (
                              <tr
                                key={name}
                                className="border-b border-slate-800/40"
                                title={`Avg return: ${stAvgRet.toFixed(2)}%`}
                              >
                                <td className="py-1 pr-2 font-bold text-indigo-300">
                                  {name}
                                </td>
                                <td className="py-1 text-right">
                                  {stClosed}/{stTotal}
                                </td>
                                <td className="py-1 text-right">
                                  {(stWinRate * 100).toFixed(1)}%
                                </td>
                                <td
                                  className={`py-1 text-right ${
                                    stNetPnl >= 0
                                      ? "text-emerald-400"
                                      : "text-rose-400"
                                  }`}
                                >
                                  {stNetPnl.toFixed(0)}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {exitReasonEntries.length > 0 && (
                    <div className="bg-slate-900/50 border border-slate-800 rounded p-2.5">
                      <span className="text-[10px] text-slate-400 font-bold uppercase block mb-1.5">
                        Exit Reason Breakdown
                      </span>
                      <div className="flex flex-wrap gap-2">
                        {exitReasonEntries.map(([reason, count]) => (
                          <span
                            key={reason}
                            className="px-2 py-1 rounded bg-slate-800 border border-slate-700 text-[11px]"
                          >
                            <span className="text-slate-300">{reason}:</span>{" "}
                            <span className="text-indigo-300 font-bold">
                              {count}
                            </span>
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        )}

        {/* TRADE LOG */}
        {activeTab === "TRADE LOG" && (
          <table
            aria-label="Backtest Trade Log"
            className="w-full text-left border-collapse"
          >
            <thead>
              <tr className="text-slate-500 border-b border-slate-700">
                <th scope="col" className="py-1.5 pr-2">
                  Symbol
                </th>
                <th scope="col" className="py-1.5 pr-2">
                  Strategy / Status
                </th>
                <th scope="col" className="py-1.5 pr-2">
                  Entry
                </th>
                <th scope="col" className="py-1.5 pr-2">
                  Exit
                </th>
                <th scope="col" className="py-1.5 text-right pr-2">
                  Lots / Qty
                </th>
                <th scope="col" className="py-1.5 text-right pr-2">
                  Net PnL
                </th>
                <th scope="col" className="py-1.5 text-right">
                  Reason / Costs
                </th>
              </tr>
            </thead>
            <tbody>
              {trades.length === 0 ? (
                <tr>
                  <td
                    colSpan={7}
                    className="py-4 text-center text-slate-500"
                  >
                    No trades recorded
                  </td>
                </tr>
              ) : (
                trades.map((t, i) => {
                  const sym = t.stock_id || t.symbol || "-";
                  const stratStatus = t.strategy_type
                    ? `${t.strategy_type} (${t.status || "-"})`
                    : t.side || t.status || "-";
                  const formattedTime = formatTradeTime(t.time);
                  const entryText = t.entry_date
                    ? `${t.entry_date} @ ${
                        typeof t.entry_price === "number" &&
                        Number.isFinite(t.entry_price)
                          ? t.entry_price.toFixed(2)
                          : "-"
                      }`
                    : formattedTime
                    ? `${formattedTime} @ ${
                        typeof t.price === "number" && Number.isFinite(t.price)
                          ? t.price.toFixed(2)
                          : "-"
                      }`
                    : "-";
                  const exitText = t.exit_date
                    ? `${t.exit_date} @ ${
                        typeof t.exit_price === "number" &&
                        Number.isFinite(t.exit_price)
                          ? t.exit_price.toFixed(2)
                          : "-"
                      }`
                    : "-";
                  const qtyText =
                    typeof t.order_lots === "number" &&
                    Number.isFinite(t.order_lots)
                      ? `${t.order_lots} lots`
                      : typeof t.qty === "number" && Number.isFinite(t.qty)
                      ? String(t.qty)
                      : "-";
                  const rawPnl = t.net_pnl ?? t.pnl;
                  const pnlVal =
                    typeof rawPnl === "number" && Number.isFinite(rawPnl)
                      ? rawPnl
                      : null;
                  const reasonText = t.exit_reason || t.reason || "-";
                  const friction =
                    safeNum(t.commission) +
                    safeNum(t.tax) +
                    safeNum(t.slippage_cost);

                  return (
                    <tr
                      key={t.id ?? i}
                      className="border-b border-slate-800/50 hover:bg-slate-800/30"
                    >
                      <td className="py-1.5 pr-2 font-bold text-slate-200">
                        {sym}
                      </td>
                      <td className="py-1.5 pr-2 text-slate-300">
                        {stratStatus}
                      </td>
                      <td className="py-1.5 pr-2 text-slate-400">
                        {entryText}
                      </td>
                      <td className="py-1.5 pr-2 text-slate-400">{exitText}</td>
                      <td className="py-1.5 text-right pr-2">{qtyText}</td>
                      <td
                        className={`py-1.5 text-right pr-2 font-bold ${
                          pnlVal !== null
                            ? pnlVal >= 0
                              ? "text-emerald-400"
                              : "text-rose-400"
                            : "text-slate-400"
                        }`}
                      >
                        {pnlVal !== null
                          ? `${pnlVal.toFixed(0)}${
                              typeof t.return_pct === "number" &&
                              Number.isFinite(t.return_pct)
                                ? ` (${t.return_pct.toFixed(2)}%)`
                                : ""
                            }`
                          : "-"}
                      </td>
                      <td className="py-1.5 text-right text-slate-400">
                        {reasonText}
                        {friction > 0 ? ` [$${friction.toFixed(0)}]` : ""}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        )}

        {/* CONSOLE OUTPUT */}
        {activeTab === "CONSOLE OUTPUT" && (
          <div className="space-y-1" aria-live="polite">
            {logs.length === 0 ? (
              <span className="text-slate-500 italic">
                No logs available...
              </span>
            ) : (
              logs.map((log, idx) => (
                <div key={idx} className="border-b border-slate-800/50 pb-0.5">
                  <span className="text-slate-500 mr-2">[{idx + 1}]</span>
                  <span>{log}</span>
                </div>
              ))
            )}
          </div>
        )}

        {/* RAW JSON RESPONSE */}
        {activeTab === "RAW JSON RESPONSE" && (
          <div className="h-full overflow-auto text-slate-400">
            {!rawData ? (
              <span className="text-slate-500 italic">
                Run a backtest to see the API response...
              </span>
            ) : (
              <pre className="text-[10px] leading-relaxed">
                {JSON.stringify(rawData, null, 2)}
              </pre>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

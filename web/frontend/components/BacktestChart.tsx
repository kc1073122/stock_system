"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  createChart,
  ColorType,
  IChartApi,
  LineStyle,
  SeriesMarker,
  Time,
  UTCTimestamp,
} from "lightweight-charts";
import type { Bar, EquityPoint, Trade } from "@/types/backtest";

interface BacktestChartProps {
  bars: Bar[];
  benchmarkBars?: Bar[];
  trades: Trade[];
  equityCurve?: Array<EquityPoint | number>;
  initialCapital?: number;
  mode?: string;
}

type ChartViewMode = "split" | "price" | "equity";

function dateStrToUnix(dateStr?: string | null): number | null {
  if (!dateStr) return null;
  const trimmed = String(dateStr).trim();
  if (/^\d{4}-\d{2}-\d{2}/.test(trimmed)) {
    const [y, m, d] = trimmed.slice(0, 10).split("-").map(Number);
    if (y && m && d) {
      return Math.floor(Date.UTC(y, m - 1, d) / 1000);
    }
  }
  const parsed = Date.parse(trimmed);
  return Number.isFinite(parsed) ? Math.floor(parsed / 1000) : null;
}

function toTimestamp(rawTime?: number, dateStr?: string | null): UTCTimestamp | null {
  if (typeof rawTime === "number" && Number.isFinite(rawTime) && rawTime > 0) {
    const seconds =
      rawTime > 1e12 ? Math.floor(rawTime / 1000) : Math.floor(rawTime);
    return seconds as UTCTimestamp;
  }
  const fromDate = dateStrToUnix(dateStr);
  return fromDate !== null ? (fromDate as UTCTimestamp) : null;
}

function dedupeSortByTime<T extends { time: Time }>(items: T[]): T[] {
  const map = new Map<number, T>();
  for (const item of items) {
    map.set(Number(item.time), item);
  }
  return Array.from(map.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([, v]) => v);
}

export default function BacktestChart({
  bars,
  benchmarkBars = [],
  trades,
  equityCurve = [],
  initialCapital = 1_000_000,
  mode,
}: BacktestChartProps) {
  const priceContainerRef = useRef<HTMLDivElement>(null);
  const equityContainerRef = useRef<HTMLDivElement>(null);

  const hasBars = Array.isArray(bars) && bars.length > 0;
  const hasEquity = Array.isArray(equityCurve) && equityCurve.length > 0;
  const hasBenchmark = Array.isArray(benchmarkBars) && benchmarkBars.length > 0;

  const [viewMode, setViewMode] = useState<ChartViewMode>("split");

  const formattedBars = useMemo(() => {
    if (!hasBars) return [];
    const items: Array<{
      time: UTCTimestamp;
      open: number;
      high: number;
      low: number;
      close: number;
    }> = [];
    for (const b of bars) {
      const t = toTimestamp(b.time, b.date);
      if (t === null) continue;
      const open = Number(b.open);
      const high = Number(b.high);
      const low = Number(b.low);
      const close = Number(b.close);
      if (
        !Number.isFinite(open) ||
        !Number.isFinite(high) ||
        !Number.isFinite(low) ||
        !Number.isFinite(close)
      ) {
        continue;
      }
      items.push({ time: t, open, high, low, close });
    }
    return dedupeSortByTime(items);
  }, [bars, hasBars]);

  const markers = useMemo(() => {
    if (!Array.isArray(trades) || trades.length === 0 || formattedBars.length === 0) {
      return [];
    }
    const barTimes = new Set<number>(formattedBars.map((b) => Number(b.time)));
    const rawMarkers: SeriesMarker<Time>[] = [];

    for (const t of trades) {
      const ticker = t.stock_id || t.symbol || "";
      const entryPx = Number(t.entry_price);
      if (
        t.entry_date &&
        t.entry_price !== null &&
        t.entry_price !== undefined &&
        Number.isFinite(entryPx)
      ) {
        const entryUnix = dateStrToUnix(t.entry_date);
        if (entryUnix !== null && barTimes.has(entryUnix)) {
          rawMarkers.push({
            time: entryUnix as UTCTimestamp,
            position: "belowBar",
            color: "#10b981",
            shape: "arrowUp",
            text: `${ticker ? `${ticker} ` : ""}BUY @ ${entryPx.toFixed(2)}`,
          });
        }
      }
      const exitPx = Number(t.exit_price);
      if (
        t.exit_date &&
        t.exit_price !== null &&
        t.exit_price !== undefined &&
        Number.isFinite(exitPx)
      ) {
        const exitUnix = dateStrToUnix(t.exit_date);
        if (exitUnix !== null && barTimes.has(exitUnix)) {
          const reasonTag = t.exit_reason || t.reason || "SELL";
          rawMarkers.push({
            time: exitUnix as UTCTimestamp,
            position: "aboveBar",
            color: "#f43f5e",
            shape: "arrowDown",
            text: `${ticker ? `${ticker} ` : ""}${reasonTag} @ ${exitPx.toFixed(2)}`,
          });
        }
      }
      const tradePx = Number(t.price);
      if (
        !t.entry_date &&
        !t.exit_date &&
        typeof t.time === "number" &&
        t.side &&
        t.price !== undefined &&
        Number.isFinite(tradePx)
      ) {
        const unix = toTimestamp(t.time);
        if (unix !== null && barTimes.has(Number(unix))) {
          const isBuy = String(t.side).toUpperCase() === "BUY";
          rawMarkers.push({
            time: unix,
            position: isBuy ? "belowBar" : "aboveBar",
            color: isBuy ? "#10b981" : "#f43f5e",
            shape: isBuy ? "arrowUp" : "arrowDown",
            text: `${t.side} @ ${tradePx.toFixed(2)}`,
          });
        }
      }
    }

    return rawMarkers.sort((a, b) => Number(a.time) - Number(b.time));
  }, [trades, formattedBars]);

  const equitySeriesData = useMemo(() => {
    if (!hasEquity) return [];
    const items: Array<{ time: UTCTimestamp; value: number }> = [];
    equityCurve.forEach((pt, idx) => {
      if (typeof pt === "number") {
        if (!Number.isFinite(pt)) return;
        const rawBar = hasBars ? bars[idx] : undefined;
        const rawTime = rawBar ? toTimestamp(rawBar.time, rawBar.date) : null;
        if (rawTime !== null) {
          items.push({ time: rawTime, value: pt });
        }
        return;
      }
      if (pt && typeof pt === "object") {
        const unix = dateStrToUnix(pt.date);
        const val = pt.total_equity ?? pt.equity;
        if (unix !== null && typeof val === "number" && Number.isFinite(val)) {
          items.push({ time: unix as UTCTimestamp, value: val });
        }
      }
    });
    return dedupeSortByTime(items);
  }, [equityCurve, hasEquity, bars, hasBars]);

  const benchmarkSeriesData = useMemo(() => {
    const sourceBars = hasBenchmark ? benchmarkBars : mode === "portfolio" ? bars : [];
    if (!Array.isArray(sourceBars) || sourceBars.length === 0) return [];

    const parsed: Array<{ time: UTCTimestamp; close: number }> = [];
    for (const b of sourceBars) {
      const t = toTimestamp(b.time, b.date);
      const close = Number(b.close);
      if (t !== null && Number.isFinite(close) && close > 0) {
        parsed.push({ time: t, close });
      }
    }
    const sorted = dedupeSortByTime(parsed);
    if (sorted.length === 0) return [];

    const baseClose = sorted[0].close;
    const baseCap =
      equitySeriesData.length > 0 ? equitySeriesData[0].value : initialCapital;

    return sorted.map((p) => ({
      time: p.time,
      value: Number(((baseCap * p.close) / baseClose).toFixed(2)),
    }));
  }, [benchmarkBars, hasBenchmark, mode, bars, equitySeriesData, initialCapital]);

  const hasValidBars = formattedBars.length > 0;
  const hasValidEquity = equitySeriesData.length > 0;
  const hasValidBenchmark = benchmarkSeriesData.length > 0;
  const isEmpty = !hasValidBars && !hasValidEquity && !hasValidBenchmark;

  const effectiveViewMode: ChartViewMode = useMemo(() => {
    if (viewMode === "split" && hasValidBars && (hasValidEquity || hasValidBenchmark)) {
      return "split";
    }
    if (viewMode === "equity" && (hasValidEquity || hasValidBenchmark)) {
      return "equity";
    }
    if (viewMode === "price" && hasValidBars) {
      return "price";
    }
    if (hasValidBars && (hasValidEquity || hasValidBenchmark)) return "split";
    if (hasValidEquity || hasValidBenchmark) return "equity";
    return "price";
  }, [viewMode, hasValidBars, hasValidEquity, hasValidBenchmark]);

  // Price & Trade Markers Chart
  useEffect(() => {
    const container = priceContainerRef.current;
    if (!container || effectiveViewMode === "equity" || !hasValidBars) return;

    const chart: IChartApi = createChart(container, {
      layout: {
        background: { type: ColorType.Solid, color: "transparent" },
        textColor: "#94a3b8",
      },
      grid: {
        vertLines: { color: "rgba(30, 41, 59, 0.5)" },
        horzLines: { color: "rgba(30, 41, 59, 0.5)" },
      },
      width: container.clientWidth || 600,
      height: container.clientHeight || 300,
      timeScale: {
        borderColor: "#1e293b",
        timeVisible: true,
        secondsVisible: false,
      },
      rightPriceScale: {
        borderColor: "#1e293b",
      },
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: "#10b981",
      downColor: "#ef4444",
      borderVisible: false,
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
    });

    if (formattedBars.length > 0) {
      candleSeries.setData(formattedBars);
    }
    if (markers.length > 0) {
      candleSeries.setMarkers(markers);
    }
    chart.timeScale().fitContent();

    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          chart.applyOptions({ width, height });
        }
      }
    });
    observer.observe(container);

    return () => {
      observer.disconnect();
      chart.remove();
    };
  }, [formattedBars, markers, effectiveViewMode, hasValidBars]);

  // Equity Curve vs 0050 Benchmark Chart
  useEffect(() => {
    const container = equityContainerRef.current;
    if (
      !container ||
      effectiveViewMode === "price" ||
      (equitySeriesData.length === 0 && benchmarkSeriesData.length === 0)
    ) {
      return;
    }

    const chart: IChartApi = createChart(container, {
      layout: {
        background: { type: ColorType.Solid, color: "transparent" },
        textColor: "#94a3b8",
      },
      grid: {
        vertLines: { color: "rgba(30, 41, 59, 0.5)" },
        horzLines: { color: "rgba(30, 41, 59, 0.5)" },
      },
      width: container.clientWidth || 600,
      height: container.clientHeight || 220,
      timeScale: {
        borderColor: "#1e293b",
        timeVisible: true,
        secondsVisible: false,
      },
      rightPriceScale: {
        borderColor: "#1e293b",
      },
    });

    if (equitySeriesData.length > 0) {
      const equitySeries = chart.addLineSeries({
        color: "#6366f1",
        lineWidth: 2,
        title: "Portfolio Equity",
      });
      equitySeries.setData(equitySeriesData);
    }

    if (benchmarkSeriesData.length > 0) {
      const benchSeries = chart.addLineSeries({
        color: "#f59e0b",
        lineWidth: 2,
        lineStyle: LineStyle.Dashed,
        title: "0050 Benchmark",
      });
      benchSeries.setData(benchmarkSeriesData);
    }

    chart.timeScale().fitContent();

    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          chart.applyOptions({ width, height });
        }
      }
    });
    observer.observe(container);

    return () => {
      observer.disconnect();
      chart.remove();
    };
  }, [equitySeriesData, benchmarkSeriesData, effectiveViewMode]);

  return (
    <div className="w-full h-full flex flex-col relative bg-slate-950">
      {/* Top Toolbar */}
      <div className="flex items-center justify-between px-4 py-2 border-b border-slate-800/80 bg-slate-900/30 text-[11px]">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 bg-emerald-500 rounded-sm inline-block" />
            <span className="text-slate-400 font-mono">BUY SIGNAL</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 bg-rose-500 rounded-sm inline-block" />
            <span className="text-slate-400 font-mono">SELL SIGNAL</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-indigo-500 inline-block" />
            <span className="text-slate-400 font-mono">PORTFOLIO EQUITY</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-3 h-0.5 border-t-2 border-dashed border-amber-500 inline-block" />
            <span className="text-slate-400 font-mono">0050 BENCHMARK</span>
          </div>
        </div>

        <div className="flex items-center gap-1 bg-slate-900 border border-slate-800 rounded p-0.5">
          {(
            [
              { id: "split", label: "Split" },
              { id: "price", label: "Price + Signals" },
              { id: "equity", label: "Equity vs 0050" },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setViewMode(item.id)}
              className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors ${
                effectiveViewMode === item.id
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {/* Charts or Empty State */}
      {isEmpty ? (
        <div className="flex-1 flex flex-col items-center justify-center text-center p-8 text-slate-400">
          <p className="text-sm font-medium text-slate-300">
            No backtest chart data loaded yet
          </p>
          <p className="text-xs text-slate-500 mt-1 max-w-md">
            Select Universe Mode (ALL / PORTFOLIO or a TWSE ticker), Screener,
            and Execution plugin in the sidebar, then click RUN BACKTEST to
            plot candlesticks, BUY/SELL markers, and 0050 benchmark comparison.
          </p>
        </div>
      ) : (
        <div className="flex-1 flex flex-col min-h-0">
          {effectiveViewMode !== "equity" && hasValidBars && (
            <div
              className={`relative min-h-0 ${
                effectiveViewMode === "split" && (hasValidEquity || hasValidBenchmark)
                  ? "flex-[3] border-b border-slate-800/80"
                  : "flex-1"
              }`}
            >
              <div ref={priceContainerRef} className="absolute inset-0" />
            </div>
          )}

          {effectiveViewMode !== "price" && (hasValidEquity || hasValidBenchmark) && (
            <div
              className={`relative min-h-0 ${
                effectiveViewMode === "split" && hasValidBars
                  ? "flex-[2]"
                  : "flex-1"
              }`}
            >
              <div ref={equityContainerRef} className="absolute inset-0" />
            </div>
          )}
        </div>
      )}
    </div>
  );
}

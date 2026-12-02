"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, Code2, Database, Play, RefreshCw, Settings } from "lucide-react";
import { toast } from "react-hot-toast";
import { ApiService } from "@/services/api";
import { resolvePluginPath } from "@/services/pluginPaths";
import type {
  BacktestRequest,
  DataDateRangeResponse,
  LiveTaskProgress,
  NormalizedCapabilities,
  ParamSchemaField,
  PluginCapability,
  RuntimeSettings,
} from "@/types/api";
import type { BacktestResult } from "@/types/backtest";

const STARTER_SYMBOLS = [
  "0050",
  "2330",
  "2317",
  "2454",
  "2308",
  "2881",
  "2882",
  "2303",
  "2603",
  "0056",
  "00878",
];

interface SidebarProps {
  onResultsUpdate: (data: BacktestResult | null) => void;
  refreshTrigger?: number;
  capabilities: NormalizedCapabilities;
  onCapabilitiesLoaded: (caps: NormalizedCapabilities) => void;
  onOpenStrategyFile: (filename: string) => void;
  onSelectionChange?: (selection: {
    symbol: string;
    screenerIds: string[];
    executionId: string;
  }) => void;
  onProgressChange?: (progress: LiveTaskProgress | null) => void;
  settings?: RuntimeSettings | null;
  onOpenSettings?: () => void;
}

function reconcileParamsWithSchema(
  prev: Record<string, unknown>,
  plugin?: PluginCapability
): Record<string, unknown> {
  const result: Record<string, unknown> = {};
  if (!plugin) return result;
  const schema = plugin.param_schema ?? plugin.paramSchema ?? [];
  for (const field of schema) {
    const hasExisting =
      Object.prototype.hasOwnProperty.call(prev, field.id) &&
      prev[field.id] !== undefined;
    if (!hasExisting) {
      result[field.id] = field.default;
      continue;
    }

    const existing = prev[field.id];
    if (field.type === "select") {
      const opts = Array.isArray(field.options) ? field.options : [];
      if (opts.length > 0 && !opts.includes(String(existing))) {
        result[field.id] = opts.includes(String(field.default))
          ? field.default
          : opts[0];
      } else {
        result[field.id] = existing;
      }
    } else if (field.type === "number") {
      if (
        typeof existing === "number" &&
        !Number.isFinite(existing)
      ) {
        result[field.id] = field.default;
      } else {
        result[field.id] = existing;
      }
    } else {
      result[field.id] = existing;
    }
  }
  return result;
}

function clampSchemaNumber(
  raw: unknown,
  field: ParamSchemaField
): number {
  const fallback =
    typeof field.default === "number" && Number.isFinite(field.default)
      ? field.default
      : 0;
  const trimmed = typeof raw === "string" ? raw.trim() : raw;
  if (trimmed === "" || trimmed === null || trimmed === undefined) {
    return fallback;
  }
  let num = Number(trimmed);
  if (!Number.isFinite(num)) {
    return fallback;
  }
  if (typeof field.min === "number" && Number.isFinite(field.min)) {
    num = Math.max(field.min, num);
  }
  if (typeof field.max === "number" && Number.isFinite(field.max)) {
    num = Math.min(field.max, num);
  }
  return num;
}

function sanitizeParamsForSubmit(
  values: Record<string, unknown>,
  plugin?: PluginCapability
): Record<string, unknown> {
  if (!plugin) return values;
  const schema = plugin.param_schema ?? plugin.paramSchema ?? [];
  const sanitized: Record<string, unknown> = { ...values };
  for (const field of schema) {
    const raw = sanitized[field.id] ?? field.default;
    if (field.type === "number") {
      sanitized[field.id] = clampSchemaNumber(raw, field);
    } else if (field.type === "checkbox" || field.type === "boolean") {
      sanitized[field.id] = Boolean(raw);
    }
  }
  return sanitized;
}

const CONTROL_CLASS =
  "w-full min-w-0 h-9 px-2.5 bg-slate-800 border border-slate-700 rounded text-xs text-slate-200 focus:outline-none focus:border-indigo-500 box-border";
const DATE_CONTROL_CLASS =
  "w-full min-w-0 h-9 px-2 bg-slate-800 border border-slate-700 rounded text-[11px] font-mono tabular-nums text-slate-200 focus:outline-none focus:border-indigo-500 box-border";

function getDefaultDates(): { start: string; end: string } {
  const end = new Date();
  const start = new Date();
  start.setMonth(start.getMonth() - 6);
  return {
    start: start.toISOString().slice(0, 10),
    end: end.toISOString().slice(0, 10),
  };
}

function formatSymbolLabel(sym: string): string {
  if (sym === "ALL") return "ALL (Cross-Sectional Portfolio)";
  if (sym === "PORTFOLIO") return "PORTFOLIO (Cross-Sectional)";
  return sym;
}

export default function Sidebar({
  onResultsUpdate,
  refreshTrigger = 0,
  capabilities,
  onCapabilitiesLoaded,
  onOpenStrategyFile,
  onSelectionChange,
  onProgressChange,
  settings,
  onOpenSettings,
}: SidebarProps) {
  const defaultDates = useMemo(() => getDefaultDates(), []);

  const [symbols, setSymbols] = useState<string[]>(["ALL", "PORTFOLIO", "0050", "2330"]);
  const [selectedSymbol, setSelectedSymbol] = useState<string>("ALL");
  const [symbolInput, setSymbolInput] = useState<string>("ALL");
  const [symbolMenuOpen, setSymbolMenuOpen] = useState<boolean>(false);
  const symbolBoxRef = useRef<HTMLDivElement | null>(null);

  const [startDate, setStartDate] = useState<string>(defaultDates.start);
  const [endDate, setEndDate] = useState<string>(defaultDates.end);
  const [autoBackfill, setAutoBackfill] = useState<boolean>(true);
  const [dataRange, setDataRange] = useState<DataDateRangeResponse | null>(null);
  const [initialCapital, setInitialCapital] = useState<number>(1_000_000);
  const [capitalInput, setCapitalInput] = useState<string>("1000000");
  const hasEditedCapitalRef = useRef<boolean>(false);

  useEffect(() => {
    const nextCap = settings?.initial_capital;
    if (
      !hasEditedCapitalRef.current &&
      typeof nextCap === "number" &&
      Number.isFinite(nextCap) &&
      nextCap > 0
    ) {
      setInitialCapital(nextCap);
      setCapitalInput(String(nextCap));
    }
  }, [settings?.initial_capital]);
  const [minBrokerFee, setMinBrokerFee] = useState<number>(20);

  const [selectedScreenerId, setSelectedScreenerId] = useState<string>("MOMENTUM");
  const [multiScreenerMode, setMultiScreenerMode] = useState<boolean>(false);
  const [extraScreenerIds, setExtraScreenerIds] = useState<string[]>([]);
  const [selectedExecutionId, setSelectedExecutionId] = useState<string>("DEFAULT_ATR");

  const [screenerParams, setScreenerParams] = useState<Record<string, unknown>>({});
  const [executionParams, setExecutionParams] = useState<Record<string, unknown>>({});

  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [isSyncingPi, setIsSyncingPi] = useState<boolean>(false);
  const [isBackfilling, setIsBackfilling] = useState<boolean>(false);
  const [liveProgress, setLiveProgress] = useState<LiveTaskProgress | null>(null);

  const updateLiveProgress = useCallback(
    (next: LiveTaskProgress | null) => {
      setLiveProgress(next);
      onProgressChange?.(next);
    },
    [onProgressChange]
  );

  const abortControllerRef = useRef<AbortController | null>(null);
  const selectedScreenerIdRef = useRef<string>(selectedScreenerId);
  const selectedExecutionIdRef = useRef<string>(selectedExecutionId);
  selectedScreenerIdRef.current = selectedScreenerId;
  selectedExecutionIdRef.current = selectedExecutionId;

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    const handleOutsideClick = (ev: MouseEvent) => {
      if (
        symbolBoxRef.current &&
        !symbolBoxRef.current.contains(ev.target as Node)
      ) {
        setSymbolMenuOpen(false);
      }
    };
    document.addEventListener("mousedown", handleOutsideClick);
    return () => document.removeEventListener("mousedown", handleOutsideClick);
  }, []);

  const refreshDataRange = useCallback(async (sym: string) => {
    try {
      const range = await ApiService.getDataRange(sym);
      setDataRange(range);
    } catch {
      // keep previous cached range on transient error
    }
  }, []);

  const loadMetadata = useCallback(async () => {
    try {
      const [syms, caps] = await Promise.all([
        ApiService.getSymbols(),
        ApiService.getCapabilities(),
      ]);

      const uniqueSyms = Array.from(
        new Set(["ALL", "PORTFOLIO", ...STARTER_SYMBOLS, ...syms.filter(Boolean)])
      );
      setSymbols(uniqueSyms);
      onCapabilitiesLoaded(caps);

      if (caps.screeners.length > 0) {
        const current =
          selectedScreenerIdRef.current === "NONE"
            ? undefined
            : caps.screeners.find((s) => s.id === selectedScreenerIdRef.current) ||
              caps.screeners[0];
        if (current) {
          selectedScreenerIdRef.current = current.id;
          setSelectedScreenerId(current.id);
          setExtraScreenerIds((prev) =>
            prev.filter((id) => id !== current.id)
          );
          setScreenerParams((prev) => reconcileParamsWithSchema(prev, current));
        }
      }

      if (caps.executions.length > 0) {
        const currentExec =
          caps.executions.find((e) => e.id === selectedExecutionIdRef.current) ||
          caps.executions[0];
        selectedExecutionIdRef.current = currentExec.id;
        setSelectedExecutionId(currentExec.id);
        setExecutionParams((prev) =>
          reconcileParamsWithSchema(prev, currentExec)
        );
      }
    } catch {
      toast.error("Backend API unreachable — using default plugin placeholders");
    }
  }, [onCapabilitiesLoaded]);

  useEffect(() => {
    void loadMetadata();
  }, [refreshTrigger, loadMetadata]);

  useEffect(() => {
    void refreshDataRange(selectedSymbol);
  }, [selectedSymbol, refreshTrigger, refreshDataRange]);

  const isSingleSymbol = useMemo(() => {
    const upper = selectedSymbol.trim().toUpperCase();
    return upper !== "" && upper !== "ALL" && upper !== "PORTFOLIO";
  }, [selectedSymbol]);

  useEffect(() => {
    if (!isSingleSymbol && selectedScreenerId === "NONE") {
      const fallback = capabilities.screeners[0]?.id || "MOMENTUM";
      selectedScreenerIdRef.current = fallback;
      setSelectedScreenerId(fallback);
    }
  }, [isSingleSymbol, selectedScreenerId, capabilities.screeners]);

  const filteredSymbols = useMemo(() => {
    const q = symbolInput.trim().toUpperCase();
    if (!q || q === selectedSymbol.trim().toUpperCase()) {
      return symbols.slice(0, 80);
    }
    const matches = symbols.filter((s) => s.toUpperCase().includes(q));
    return matches.slice(0, 80);
  }, [symbols, symbolInput, selectedSymbol]);

  const commitSymbolValue = useCallback(
    (raw: string) => {
      const cleaned = raw.trim().toUpperCase();
      if (!cleaned) {
        setSymbolInput(selectedSymbol);
        return selectedSymbol;
      }
      setSelectedSymbol(cleaned);
      setSymbolInput(cleaned);
      if (!symbols.includes(cleaned)) {
        setSymbols((prev) => [...prev, cleaned]);
      }
      return cleaned;
    },
    [selectedSymbol, symbols]
  );

  const activeScreenerIds = useMemo(() => {
    if (selectedScreenerId === "NONE") {
      return ["NONE"];
    }
    if (!multiScreenerMode) {
      return selectedScreenerId ? [selectedScreenerId] : [];
    }
    const merged = Array.from(
      new Set(
        [
          selectedScreenerId,
          ...extraScreenerIds.filter((id) => id !== selectedScreenerId),
        ].filter(Boolean)
      )
    );
    return merged;
  }, [multiScreenerMode, selectedScreenerId, extraScreenerIds]);

  useEffect(() => {
    onSelectionChange?.({
      symbol: selectedSymbol,
      screenerIds: activeScreenerIds,
      executionId: selectedExecutionId,
    });
  }, [selectedSymbol, activeScreenerIds, selectedExecutionId, onSelectionChange]);

  const handleScreenerChange = (id: string) => {
    selectedScreenerIdRef.current = id;
    setSelectedScreenerId(id);
    if (id === "NONE") {
      setMultiScreenerMode(false);
      setExtraScreenerIds([]);
      setScreenerParams({});
      return;
    }
    const plugin = capabilities.screeners.find((s) => s.id === id);
    setScreenerParams(reconcileParamsWithSchema({}, plugin));
    setExtraScreenerIds((prev) =>
      multiScreenerMode ? prev.filter((item) => item !== id) : []
    );
  };

  const handleExecutionChange = (id: string) => {
    selectedExecutionIdRef.current = id;
    setSelectedExecutionId(id);
    const plugin = capabilities.executions.find((e) => e.id === id);
    setExecutionParams(reconcileParamsWithSchema({}, plugin));
  };

  const toggleExtraScreener = (id: string) => {
    if (id === selectedScreenerId) return;
    setExtraScreenerIds((prev) => {
      const cleaned = prev.filter((item) => item !== selectedScreenerId);
      return cleaned.includes(id)
        ? cleaned.filter((item) => item !== id)
        : [...cleaned, id];
    });
  };

  const handleSyncPi = async () => {
    setIsSyncingPi(true);
    updateLiveProgress({
      active: true,
      progress: null,
      stage: "正在從樹莓派同步 trading.db...",
    });
    try {
      const res = await ApiService.syncData({ action: "pi_sync" });
      toast.success(res.message || "Synced trading.db from Raspberry Pi");
      const syms = await ApiService.getSymbols();
      setSymbols(Array.from(new Set(["ALL", "PORTFOLIO", ...syms])));
      void refreshDataRange(selectedSymbol);
    } catch (err: unknown) {
      toast.error(err instanceof Error ? err.message : "Pi sync failed");
    } finally {
      setIsSyncingPi(false);
      updateLiveProgress(null);
    }
  };

  const handleBackfill = async () => {
    setIsBackfilling(true);
    const activeSym = commitSymbolValue(symbolInput);
    const singleTarget =
      activeSym !== "ALL" && activeSym !== "PORTFOLIO" ? activeSym : undefined;
    updateLiveProgress({
      active: true,
      progress: null,
      stage: `正在從 TWSE 補抓 ${singleTarget || "全市場"} (${startDate} ~ ${endDate})...`,
    });
    try {
      const res = await ApiService.syncData({
        action: "backfill",
        start_date: startDate,
        end_date: endDate,
        symbol: singleTarget,
        skip_existing: true,
      });
      toast.success(
        res.message ||
          `TWSE backfill finished (${singleTarget || "ALL"}: ${startDate} ~ ${endDate})`
      );
      const syms = await ApiService.getSymbols();
      setSymbols(Array.from(new Set(["ALL", "PORTFOLIO", ...syms])));
      void refreshDataRange(activeSym);
    } catch (err: unknown) {
      toast.error(err instanceof Error ? err.message : "TWSE backfill failed");
    } finally {
      setIsBackfilling(false);
      updateLiveProgress(null);
    }
  };

  const currentScreener = capabilities.screeners.find(
    (s) => s.id === selectedScreenerId
  );
  const currentExecution = capabilities.executions.find(
    (e) => e.id === selectedExecutionId
  );

  const commitCapitalInput = (): number => {
    const parsed = Number(capitalInput.trim());
    const settingsCapital =
      typeof settings?.initial_capital === "number" &&
      Number.isFinite(settings.initial_capital) &&
      settings.initial_capital > 0
        ? settings.initial_capital
        : 1_000_000;
    const valid =
      capitalInput.trim() !== "" && Number.isFinite(parsed) && parsed > 0
        ? parsed
        : initialCapital > 0 && Number.isFinite(initialCapital)
        ? initialCapital
        : settingsCapital;
    setInitialCapital(valid);
    setCapitalInput(String(valid));
    return valid;
  };

  const handleRunBacktest = async () => {
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    const validCapital = commitCapitalInput();
    const validFee =
      Number.isFinite(minBrokerFee) && minBrokerFee >= 0 ? minBrokerFee : 20;
    const cleanScreenerParams = sanitizeParamsForSubmit(
      screenerParams,
      currentScreener
    );
    const cleanExecutionParams = sanitizeParamsForSubmit(
      executionParams,
      currentExecution
    );
    setScreenerParams(cleanScreenerParams);
    setExecutionParams(cleanExecutionParams);

    setIsRunning(true);
    updateLiveProgress({
      active: true,
      progress: 5,
      stage: "啟動回測任務...",
    });
    onResultsUpdate({
      bars: [],
      benchmark_bars: [],
      trades: [],
      equity_curve: [],
      metrics: null,
      logs: ["Starting backtest task..."],
    });

    const activeSymbol = commitSymbolValue(symbolInput);
    const activeIsSingle =
      activeSymbol !== "ALL" && activeSymbol !== "PORTFOLIO";
    const effScreenerCsv =
      !activeIsSingle && selectedScreenerId === "NONE"
        ? capabilities.screeners[0]?.id || "MOMENTUM"
        : activeScreenerIds.join(",") || selectedScreenerId;

    const payload: BacktestRequest = {
      symbol: activeSymbol,
      screener_id: effScreenerCsv,
      execution_id: selectedExecutionId,
      start_date: startDate,
      end_date: endDate,
      initial_capital: validCapital,
      min_broker_fee: validFee,
      screener_params:
        selectedScreenerId === "NONE" ? {} : cleanScreenerParams,
      execution_params: cleanExecutionParams,
      params: selectedScreenerId === "NONE" ? {} : cleanScreenerParams,
      auto_backfill: autoBackfill,
    };

    try {
      const result = await ApiService.runBacktest(
        payload,
        (logs, meta) => {
          if (meta) {
            updateLiveProgress({
              active: true,
              progress: meta.progress,
              stage: meta.stage || "執行回測中...",
            });
          }
          onResultsUpdate({
            bars: [],
            benchmark_bars: [],
            trades: [],
            equity_curve: [],
            metrics: null,
            logs,
          });
        },
        controller.signal
      );
      onResultsUpdate(result);
      void refreshDataRange(activeSymbol);
      const warnLog = (result.logs || []).find((l) => l.includes("[WARN] 資金不足"));
      if (warnLog) {
        toast(warnLog.replace(/^\[WARN\]\s*/, ""), { icon: "⚠️", duration: 6000 });
      }
      toast.success("Backtest completed");
    } catch (err: unknown) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      const message = err instanceof Error ? err.message : "Backtest failed";
      toast.error(message, { duration: 5000 });
      onResultsUpdate({
        bars: [],
        benchmark_bars: [],
        trades: [],
        equity_curve: [],
        metrics: null,
        logs: [`ERROR: ${message}`],
      });
    } finally {
      setIsRunning(false);
      updateLiveProgress(null);
    }
  };

  const renderParamField = (
    field: ParamSchemaField,
    values: Record<string, unknown>,
    setValues: React.Dispatch<React.SetStateAction<Record<string, unknown>>>,
    prefix: string
  ) => {
    const inputId = `${prefix}-${field.id}`;
    const rawVal = values[field.id] ?? field.default;

    if (field.type === "checkbox" || field.type === "boolean") {
      return (
        <label
          key={field.id}
          htmlFor={inputId}
          className="flex items-center justify-between gap-2 bg-slate-900/60 border border-slate-800 rounded px-2.5 py-1.5 text-xs text-slate-300 cursor-pointer"
        >
          <span>{field.label}</span>
          <input
            id={inputId}
            type="checkbox"
            checked={Boolean(rawVal)}
            onChange={(e) =>
              setValues((prev) => ({ ...prev, [field.id]: e.target.checked }))
            }
          />
        </label>
      );
    }

    if (field.type === "select") {
      const options = Array.isArray(field.options) ? field.options : [];
      const fallbackText =
        rawVal !== undefined && rawVal !== null && String(rawVal) !== ""
          ? String(rawVal)
          : "";
      return (
        <div key={field.id} className="space-y-1">
          <label
            htmlFor={inputId}
            className="text-[10px] text-slate-400 uppercase block"
          >
            {field.label}
          </label>
          <select
            id={inputId}
            disabled={options.length === 0}
            value={
              options.length > 0
                ? String(rawVal ?? options[0] ?? "")
                : fallbackText
            }
            onChange={(e) =>
              setValues((prev) => ({ ...prev, [field.id]: e.target.value }))
            }
            className={`${CONTROL_CLASS} disabled:opacity-60`}
          >
            {options.length > 0 ? (
              options.map((opt) => (
                <option key={opt} value={opt}>
                  {opt}
                </option>
              ))
            ) : (
              <option value={fallbackText}>
                {fallbackText || "No options available"}
              </option>
            )}
          </select>
        </div>
      );
    }

    if (field.type === "number") {
      const displayVal =
        typeof rawVal === "string"
          ? rawVal
          : typeof rawVal === "number" && Number.isFinite(rawVal)
          ? String(rawVal)
          : String(field.default ?? 0);
      return (
        <div key={field.id} className="space-y-1">
          <label
            htmlFor={inputId}
            className="text-[10px] text-slate-400 uppercase block"
          >
            {field.label}
          </label>
          <input
            id={inputId}
            type="number"
            step={field.step ?? "any"}
            min={field.min}
            max={field.max}
            value={displayVal}
            onChange={(e) => {
              const nextRaw = e.target.value;
              setValues((prev) => ({
                ...prev,
                [field.id]: nextRaw,
              }));
            }}
            onBlur={() => {
              setValues((prev) => ({
                ...prev,
                [field.id]: clampSchemaNumber(prev[field.id], field),
              }));
            }}
            className={`${CONTROL_CLASS} bg-slate-800/70 text-right font-mono`}
          />
        </div>
      );
    }

    return (
      <div key={field.id} className="space-y-1">
        <label
          htmlFor={inputId}
          className="text-[10px] text-slate-400 uppercase block"
        >
          {field.label}
        </label>
        <input
          id={inputId}
          type="text"
          value={String(rawVal ?? "")}
          onChange={(e) =>
            setValues((prev) => ({ ...prev, [field.id]: e.target.value }))
          }
          className={`${CONTROL_CLASS} bg-slate-800/70`}
        />
      </div>
    );
  };

  return (
    <div className="flex flex-col h-full text-slate-200 bg-slate-950 overflow-hidden">
      <div className="flex-1 min-h-0 overflow-y-auto p-4 space-y-5">
        {/* Header */}
      <div className="flex items-center justify-between">
        <h1 className="text-lg font-bold font-mono tracking-tight">
          TW Quant{" "}
          <span className="text-[11px] bg-indigo-950 border border-indigo-800 px-1.5 py-0.5 rounded text-indigo-300">
            v2.0
          </span>
        </h1>
        <div className="flex items-center gap-1.5">
          {onOpenSettings && (
            <button
              type="button"
              onClick={onOpenSettings}
              className="p-1.5 rounded bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-400 hover:text-slate-200"
              title="System & AI Settings"
              aria-label="System & AI Settings"
            >
              <Settings className="w-3.5 h-3.5" />
            </button>
          )}
          <button
            type="button"
            onClick={() => void loadMetadata()}
            className="p-1.5 rounded bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-400 hover:text-slate-200"
            title="Refresh symbols and plugins"
            aria-label="Refresh symbols and plugins"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Data Sync Controls */}
      <section className="space-y-2">
        <span className="text-[10px] font-bold text-slate-500 tracking-widest uppercase block">
          SQLite Data & Sync
        </span>
        <div className={`grid gap-2 ${settings?.remote_deploy_enabled ? "grid-cols-2" : "grid-cols-1"}`}>
          {settings?.remote_deploy_enabled && (
            <button
              type="button"
              disabled={isSyncingPi}
              onClick={() => void handleSyncPi()}
              className="w-full min-w-0 h-9 flex items-center justify-center gap-1.5 px-2.5 bg-slate-900 hover:bg-slate-800 border border-slate-700 rounded text-[11px] font-medium text-slate-200 disabled:opacity-50"
            >
              <Database className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
              <span className="truncate">{isSyncingPi ? "Syncing..." : "Pi Sync"}</span>
            </button>
          )}
          <button
            type="button"
            disabled={isBackfilling}
            onClick={() => void handleBackfill()}
            className="w-full min-w-0 h-9 flex items-center justify-center gap-1.5 px-2.5 bg-slate-900 hover:bg-slate-800 border border-slate-700 rounded text-[11px] font-medium text-slate-200 disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 text-emerald-400 shrink-0 ${isBackfilling ? "animate-spin" : ""}`} />
            <span className="truncate">{isBackfilling ? "Backfilling..." : "TWSE Backfill"}</span>
          </button>
        </div>
      </section>

      {/* Universe Mode & Date Range */}
      <section className="space-y-2.5">
        <div ref={symbolBoxRef} className="relative">
          <label
            htmlFor="sidebar-symbol-select"
            className="text-[10px] font-bold text-slate-500 tracking-widest uppercase block mb-1"
          >
            Universe Mode / Symbol
          </label>
          <div className="relative flex items-center">
            <input
              id="sidebar-symbol-select"
              type="text"
              value={symbolInput}
              placeholder="輸入代碼 (如 2330) 或 ALL"
              autoComplete="off"
              onFocus={() => setSymbolMenuOpen(true)}
              onChange={(e) => {
                setSymbolInput(e.target.value.toUpperCase());
                setSymbolMenuOpen(true);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  commitSymbolValue(symbolInput);
                  setSymbolMenuOpen(false);
                } else if (e.key === "Escape") {
                  setSymbolInput(selectedSymbol);
                  setSymbolMenuOpen(false);
                }
              }}
              onBlur={() => {
                setTimeout(() => {
                  if (
                    symbolBoxRef.current &&
                    !symbolBoxRef.current.contains(document.activeElement)
                  ) {
                    commitSymbolValue(symbolInput);
                    setSymbolMenuOpen(false);
                  }
                }, 120);
              }}
              className={`${CONTROL_CLASS} pr-8 font-mono`}
            />
            <button
              type="button"
              aria-label="Toggle symbol list"
              onMouseDown={(e) => {
                e.preventDefault();
                setSymbolMenuOpen((prev) => !prev);
              }}
              className="absolute right-1.5 p-1 text-slate-400 hover:text-slate-200"
            >
              <ChevronDown className="w-3.5 h-3.5" />
            </button>
          </div>
          {symbolMenuOpen && (
            <div className="absolute z-30 mt-1 w-full max-h-56 overflow-y-auto bg-slate-900 border border-slate-700 rounded shadow-xl">
              {filteredSymbols.length === 0 ? (
                <button
                  type="button"
                  onMouseDown={(e) => {
                    e.preventDefault();
                    commitSymbolValue(symbolInput);
                    setSymbolMenuOpen(false);
                  }}
                  className="w-full text-left px-2.5 py-2 text-xs text-indigo-300 hover:bg-slate-800 font-mono"
                >
                  使用輸入代碼: {symbolInput.trim().toUpperCase()}
                </button>
              ) : (
                filteredSymbols.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onMouseDown={(e) => {
                      e.preventDefault();
                      setSelectedSymbol(s);
                      setSymbolInput(s);
                      setSymbolMenuOpen(false);
                    }}
                    className={`w-full text-left px-2.5 py-1.5 text-xs font-mono hover:bg-slate-800 ${
                      s === selectedSymbol
                        ? "bg-indigo-600/30 text-indigo-200 font-semibold"
                        : "text-slate-200"
                    }`}
                  >
                    {formatSymbolLabel(s)}
                  </button>
                ))
              )}
            </div>
          )}
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div className="min-w-0">
            <label
              htmlFor="sidebar-start-date"
              className="text-[10px] text-slate-400 uppercase block mb-1"
            >
              Start Date
            </label>
            <input
              id="sidebar-start-date"
              type="date"
              value={startDate}
              onChange={(e) => setStartDate(e.target.value)}
              className={DATE_CONTROL_CLASS}
            />
          </div>
          <div className="min-w-0">
            <label
              htmlFor="sidebar-end-date"
              className="text-[10px] text-slate-400 uppercase block mb-1"
            >
              End Date
            </label>
            <input
              id="sidebar-end-date"
              type="date"
              value={endDate}
              onChange={(e) => setEndDate(e.target.value)}
              className={DATE_CONTROL_CLASS}
            />
          </div>
        </div>

        <label className="flex items-center justify-between gap-2 bg-slate-900/60 border border-slate-800 rounded px-2.5 py-1.5 text-[11px] text-slate-300 cursor-pointer">
          <span>Auto-fetch missing TWSE data</span>
          <input
            type="checkbox"
            checked={autoBackfill}
            onChange={(e) => setAutoBackfill(e.target.checked)}
          />
        </label>

        {dataRange && (
          <p className="text-[10px] font-mono text-slate-400 leading-relaxed">
            {(() => {
              const effMin = isSingleSymbol
                ? dataRange.symbol_min_date
                : dataRange.min_date;
              const effMax = isSingleSymbol
                ? dataRange.symbol_max_date
                : dataRange.max_date;
              if (!effMin || !effMax) {
                return (
                  <span className="text-amber-400">
                    本地無 {selectedSymbol} 資料，執行時將從 TWSE 補抓
                  </span>
                );
              }
              const needsFetch = startDate < effMin || endDate > effMax;
              return (
                <>
                  <span>
                    DB: {effMin} ~ {effMax}
                  </span>
                  {needsFetch && (
                    <span className="block text-amber-400">
                      區間超出本地 DB，執行時自動從 TWSE 補抓
                    </span>
                  )}
                </>
              );
            })()}
          </p>
        )}
      </section>

      {/* Capital & Taiwan Broker Fee */}
      <section className="space-y-2.5">
        <span className="text-[10px] font-bold text-slate-500 tracking-widest uppercase block">
          Capital & TWSE Fees
        </span>

        <div className="grid grid-cols-2 gap-2">
          <div className="min-w-0">
            <label
              htmlFor="sidebar-capital"
              className="text-[10px] text-slate-400 uppercase block mb-1"
            >
              Initial Capital
            </label>
            <input
              id="sidebar-capital"
              type="number"
              min={1}
              step={10000}
              value={capitalInput}
              onChange={(e) => {
                hasEditedCapitalRef.current = true;
                const raw = e.target.value;
                setCapitalInput(raw);
                const parsed = Number(raw);
                if (raw.trim() !== "" && Number.isFinite(parsed) && parsed > 0) {
                  setInitialCapital(parsed);
                }
              }}
              onBlur={() => {
                commitCapitalInput();
              }}
              className={`${CONTROL_CLASS} text-right font-mono`}
            />
          </div>
          <div className="min-w-0">
            <label
              htmlFor="sidebar-min-fee"
              className="text-[10px] text-slate-400 uppercase block mb-1"
            >
              Min Broker Fee
            </label>
            <select
              id="sidebar-min-fee"
              value={minBrokerFee}
              onChange={(e) => {
                const val = Number(e.target.value);
                setMinBrokerFee(Number.isFinite(val) && val >= 0 ? val : 20);
              }}
              className={CONTROL_CLASS}
            >
              <option value={20}>20 TWD (Standard)</option>
              <option value={0}>0 TWD (Discount)</option>
            </select>
          </div>
        </div>
        <p className="text-[10px] text-slate-500 font-mono">
          Buy 0.0855% | Sell 0.3855% | Slip 0.10%
        </p>
      </section>

      {/* Screener Plugin & Dynamic paramSchema */}
      <section className="space-y-2.5">
        <div className="flex items-center justify-between">
          <label
            htmlFor="sidebar-screener-select"
            className="text-[10px] font-bold text-slate-500 tracking-widest uppercase"
          >
            Screener Plugin
          </label>
          {selectedScreenerId !== "NONE" && (
            <div className="flex items-center gap-2">
              <label className="flex items-center gap-1 text-[10px] text-slate-400 cursor-pointer">
                <input
                  type="checkbox"
                  checked={multiScreenerMode}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    setMultiScreenerMode(checked);
                    setExtraScreenerIds((prev) =>
                      checked ? prev.filter((id) => id !== selectedScreenerId) : []
                    );
                  }}
                />
                Multi
              </label>
              <button
                type="button"
                onClick={() =>
                  onOpenStrategyFile(
                    resolvePluginPath(currentScreener, "screener", selectedScreenerId)
                  )
                }
                className="text-[10px] text-indigo-400 hover:text-indigo-300 flex items-center gap-0.5"
                title="Open screener in Strategy Editor"
              >
                <Code2 className="w-3 h-3" />
                Edit
              </button>
            </div>
          )}
        </div>

        <select
          id="sidebar-screener-select"
          value={selectedScreenerId}
          onChange={(e) => handleScreenerChange(e.target.value)}
          className={CONTROL_CLASS}
        >
          {isSingleSymbol && (
            <option value="NONE">None — 僅用交易策略 (No Screener)</option>
          )}
          {(capabilities.screeners.length > 0
            ? capabilities.screeners
            : [
                {
                  id: "MOMENTUM",
                  name: "MOMENTUM",
                  display_name: "MOMENTUM",
                  type: "screener",
                  param_schema: [],
                },
              ]
          ).map((s) => (
            <option key={s.id} value={s.id}>
              {s.display_name || s.name}
            </option>
          ))}
        </select>

        {selectedScreenerId === "NONE" && (
          <p className="text-[10px] text-indigo-300/90 bg-indigo-950/40 border border-indigo-800/60 rounded px-2.5 py-1.5">
            單股純交易策略模式：跳過選股條件，直接測試下方 Execution Plugin 進出場規則。
          </p>
        )}

        {multiScreenerMode && capabilities.screeners.length > 0 && (
          <div className="bg-slate-900/60 border border-slate-800 rounded p-2 space-y-1">
            {capabilities.screeners.map((s) => (
              <label
                key={s.id}
                className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer"
              >
                <input
                  type="checkbox"
                  checked={
                    s.id === selectedScreenerId ||
                    extraScreenerIds.includes(s.id)
                  }
                  disabled={s.id === selectedScreenerId}
                  onChange={() => toggleExtraScreener(s.id)}
                />
                <span className="font-mono">{s.id}</span>
              </label>
            ))}
          </div>
        )}

        {(currentScreener?.param_schema || currentScreener?.paramSchema || [])
          .length > 0 && (
          <div className="space-y-2 pt-1">
            {(
              currentScreener?.param_schema ||
              currentScreener?.paramSchema ||
              []
            ).map((field) =>
              renderParamField(
                field,
                screenerParams,
                setScreenerParams,
                "scr-param"
              )
            )}
          </div>
        )}
      </section>

      {/* Execution Plugin & Dynamic paramSchema */}
      <section className="space-y-2.5 flex-1">
        <div className="flex items-center justify-between">
          <label
            htmlFor="sidebar-execution-select"
            className="text-[10px] font-bold text-slate-500 tracking-widest uppercase"
          >
            Execution Plugin
          </label>
          <button
            type="button"
            onClick={() =>
              onOpenStrategyFile(
                resolvePluginPath(currentExecution, "execution", selectedExecutionId)
              )
            }
            className="text-[10px] text-indigo-400 hover:text-indigo-300 flex items-center gap-0.5"
            title="Open execution plugin in Strategy Editor"
          >
            <Code2 className="w-3 h-3" />
            Edit
          </button>
        </div>

        <select
          id="sidebar-execution-select"
          value={selectedExecutionId}
          onChange={(e) => handleExecutionChange(e.target.value)}
          className={CONTROL_CLASS}
        >
          {(capabilities.executions.length > 0
            ? capabilities.executions
            : [
                {
                  id: "DEFAULT_ATR",
                  name: "DEFAULT_ATR",
                  display_name: "DEFAULT_ATR",
                  type: "execution",
                  param_schema: [],
                },
              ]
          ).map((ex) => (
            <option key={ex.id} value={ex.id}>
              {ex.display_name || ex.name}
            </option>
          ))}
        </select>

        {(
          currentExecution?.param_schema ||
          currentExecution?.paramSchema ||
          []
        ).length > 0 && (
          <div className="space-y-2 pt-1">
            {(
              currentExecution?.param_schema ||
              currentExecution?.paramSchema ||
              []
            ).map((field) =>
              renderParamField(
                field,
                executionParams,
                setExecutionParams,
                "exec-param"
              )
            )}
          </div>
        )}
      </section>
      </div>

      {/* Run Backtest (Fixed Footer) */}
      <div className="shrink-0 p-4 pt-3 border-t border-slate-800 bg-slate-950 space-y-2.5">
        {liveProgress?.active && (
          <div className="space-y-1">
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <span className="text-indigo-300 truncate">
                {liveProgress.stage}
              </span>
              {liveProgress.progress !== null && (
                <span className="font-mono text-indigo-300 font-semibold shrink-0">
                  {Math.max(0, Math.min(100, Math.round(liveProgress.progress)))}%
                </span>
              )}
            </div>
            <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
              {liveProgress.progress === null ? (
                <div className="h-full w-1/3 bg-indigo-500 rounded-full animate-pulse" />
              ) : (
                <div
                  className="h-full bg-indigo-500 rounded-full transition-all duration-300"
                  style={{
                    width: `${Math.max(4, Math.min(100, liveProgress.progress))}%`,
                  }}
                />
              )}
            </div>
          </div>
        )}
        <button
          type="button"
          disabled={isRunning}
          onClick={() => void handleRunBacktest()}
          className={`w-full py-2.5 rounded font-bold text-xs tracking-wider flex items-center justify-center gap-2 transition-all ${
            isRunning
              ? "bg-slate-700 text-slate-400"
              : "bg-indigo-600 hover:bg-indigo-500 shadow-lg shadow-indigo-500/20 text-white"
          }`}
        >
          <Play className="w-3.5 h-3.5" />
          {isRunning ? "EXECUTING BACKTEST..." : "RUN BACKTEST"}
        </button>
      </div>
    </div>
  );
}

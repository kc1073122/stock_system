"use client";

import Editor from "@monaco-editor/react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { RefreshCw, Save, FileCode2, Plus, Lock, Copy } from "lucide-react";
import { toast } from "react-hot-toast";
import { ApiService } from "@/services/api";
import { resolvePluginPath, validatePluginPath } from "@/services/pluginPaths";
import type { NormalizedCapabilities } from "@/types/api";

const BUILTIN_PLUGIN_PATHS = new Set<string>([
  "screeners/momentum.py",
  "screeners/pullback_20ma.py",
  "screeners/reversal.py",
  "screeners/trust_breakout.py",
  "screeners/tsmc_trend_wave.py",
  "screeners/vcp_breakout.py",
  "executions/default_atr_exec.py",
  "executions/tight_trail_exec.py",
  "executions/tsmc_swing_exec.py",
]);

function normalizeRelPluginPath(raw: string): string {
  let norm = raw.trim().replaceAll("\\", "/");
  while (norm.startsWith("./") || norm.startsWith("/")) {
    norm = norm.startsWith("./") ? norm.slice(2) : norm.slice(1);
  }
  if (norm.toLowerCase().startsWith("plugins/")) {
    norm = norm.slice("plugins/".length);
  }
  return norm.toLowerCase();
}

const SCREENER_TEMPLATE = `"""Custom Screener Plugin."""

from __future__ import annotations

from typing import Any
from core.feature_engine import FeatureSnapshot
from plugins.registry import ScreenResult, register_screener

PARAM_SCHEMA = [
    {"id": "min_close", "name": "min_close", "label": "Min Close", "type": "number", "default": 25.0},
]


@register_screener(
    name="CUSTOM_SCREENER",
    display_name="Custom Screener",
    regime="BULL",
    max_slots=5,
    description="Custom Python screener plugin.",
    icon="TrendingUp",
    param_schema=PARAM_SCHEMA,
)
def evaluate(f: FeatureSnapshot, params: dict[str, Any] | None = None) -> ScreenResult:
    p = params or {}
    min_close = float(p.get("min_close", 25.0))
    if f.close < min_close or f.volume <= 0:
        return ScreenResult(passed=False, score=0.0, reason="filtered")
    score = round(float(f.z_A + f.z_B + f.z_C), 4)
    return ScreenResult(passed=True, score=score, reason="custom_pass")
`;

const EXECUTION_TEMPLATE = `"""Custom Execution Plugin."""

from __future__ import annotations

from typing import Any
from plugins.registry import ExecutionPlugin, register_execution

PARAM_SCHEMA = [
    {"id": "atr_multiplier", "name": "atr_multiplier", "label": "ATR Multiplier", "type": "number", "default": 2.0},
]


@register_execution(
    name="CUSTOM_EXEC",
    display_name="Custom Execution",
    description="Custom Python execution plugin.",
    param_schema=PARAM_SCHEMA,
)
class CustomExecution(ExecutionPlugin):
    def on_sizing(
        self,
        snapshot: Any,
        equity: float,
        free_cash: float,
        config: Any,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        close = float(getattr(snapshot, "close", 0.0) or 0.0)
        atr = float(getattr(snapshot, "atr_14", 0.0) or (close * 0.03))
        mult = float((params or {}).get("atr_multiplier", 2.0))
        stop_loss = round(max(close - mult * atr, close * 0.915), 2) if close > 0 else 0.0
        lot_cost = close * 1000 * 1.03
        lots = 1 if (close > 0 and free_cash >= lot_cost) else 0
        return {
            "order_lots": lots,
            "stop_loss_price": stop_loss,
            "breakeven_threshold": 0.05,
            "max_open_gap_pct": 0.02,
            "time_stop_days": 5,
        }

    def on_entry_quote(self, trade, quote, config, params=None):
        return {"action": "FILL", "raw_price": float(quote["open"]), "reason": "OPEN"}

    def on_position_quote(self, trade, quote, indicators, config, params=None):
        return {"action": "HOLD"}
`;

interface ScriptEditorProps {
  onSaved?: () => void;
  activeFilename: string | null;
  capabilities: NormalizedCapabilities;
}

export default function ScriptEditor({
  onSaved,
  activeFilename,
  capabilities,
}: ScriptEditorProps) {
  const [code, setCode] = useState<string>(SCREENER_TEMPLATE);
  const [filename, setFilename] = useState<string>("screeners/momentum.py");
  const [isSaving, setIsSaving] = useState(false);
  const [isReloading, setIsReloading] = useState(false);

  const hasInitializedRef = useRef(false);
  const lastOpenedActiveFilenameRef = useRef<string | null>(null);

  const availableFiles = useMemo(() => {
    const screenerFiles: string[] = [];
    const executionFiles: string[] = [];

    for (const s of capabilities.screeners) {
      const rel = resolvePluginPath(s, "screener");
      if (!screenerFiles.includes(rel)) screenerFiles.push(rel);
    }
    for (const e of capabilities.executions) {
      const rel = resolvePluginPath(e, "execution");
      if (!executionFiles.includes(rel)) executionFiles.push(rel);
    }

    if (screenerFiles.length === 0) {
      screenerFiles.push(
        "screeners/momentum.py",
        "screeners/trust_breakout.py",
        "screeners/pullback_20ma.py",
        "screeners/vcp_breakout.py",
        "screeners/reversal.py"
      );
    }
    if (executionFiles.length === 0) {
      executionFiles.push(
        "executions/default_atr_exec.py",
        "executions/tight_trail_exec.py"
      );
    }

    return {
      screeners: screenerFiles,
      executions: executionFiles,
      all: [...screenerFiles, ...executionFiles],
    };
  }, [capabilities]);

  const handleOpen = useCallback(async (fname: string, silent = false) => {
    hasInitializedRef.current = true;
    try {
      const content = await ApiService.getStrategyContent(fname);
      setFilename(fname);
      setCode(content);
      if (!silent) toast.success(`Loaded ${fname}`);
    } catch (err: unknown) {
      if (!silent) {
        const msg = err instanceof Error ? err.message : "Failed to load Python plugin";
        toast.error(msg);
      }
    }
  }, []);

  useEffect(() => {
    if (activeFilename) {
      if (activeFilename !== lastOpenedActiveFilenameRef.current) {
        lastOpenedActiveFilenameRef.current = activeFilename;
        hasInitializedRef.current = true;
        void handleOpen(activeFilename);
      }
      return;
    }

    if (!hasInitializedRef.current && availableFiles.screeners.length > 0) {
      hasInitializedRef.current = true;
      void handleOpen(availableFiles.screeners[0], true);
    }
  }, [activeFilename, availableFiles.screeners, handleOpen]);

  const handleNewScreener = () => {
    hasInitializedRef.current = true;
    setFilename("screeners/custom_screener.py");
    setCode(SCREENER_TEMPLATE);
  };

  const handleNewExecution = () => {
    hasInitializedRef.current = true;
    setFilename("executions/custom_execution.py");
    setCode(EXECUTION_TEMPLATE);
  };

  const isBuiltinFile = useMemo(
    () => BUILTIN_PLUGIN_PATHS.has(normalizeRelPluginPath(filename)),
    [filename]
  );

  const handleSaveAsCustom = () => {
    const norm = normalizeRelPluginPath(filename);
    const parts = norm.split("/");
    const subdir = parts[0] === "executions" ? "executions" : "screeners";
    const stem = (parts[1] || "custom.py").replace(/\.py$/i, "");
    const nextPath = `${subdir}/custom_${stem}.py`;
    hasInitializedRef.current = true;
    setFilename(nextPath);
    toast.success(`Switched path to ${nextPath}. Edit plugin ID & save when ready.`);
  };

  const handleSave = async () => {
    if (isBuiltinFile) {
      toast.error("Built-in strategies are read-only. Use 'Save As Custom' to fork.");
      return;
    }
    const validation = validatePluginPath(filename);
    if (!validation.valid) {
      toast.error(validation.error);
      return;
    }
    const targetName = validation.path;
    hasInitializedRef.current = true;

    setFilename(targetName);
    setIsSaving(true);
    try {
      await ApiService.saveAndReloadStrategy(targetName, code);
      toast.success(`Saved & reloaded ${targetName}`);
      onSaved?.();
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : "Failed to save Python strategy";
      toast.error(msg, { duration: 5000 });
    } finally {
      setIsSaving(false);
    }
  };

  const handleReloadPlugins = async () => {
    setIsReloading(true);
    try {
      const res = await ApiService.reloadPlugins();
      const errCount = res.errors?.length || 0;
      if (errCount > 0) {
        toast.error(`Reloaded with ${errCount} error(s): ${res.errors?.join("; ")}`);
      } else {
        toast.success("Plugins reloaded from disk");
      }
      onSaved?.();
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : "Failed to reload plugins";
      toast.error(msg);
    } finally {
      setIsReloading(false);
    }
  };

  return (
    <div className="h-full flex flex-col bg-[#1e1e1e] text-slate-200">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center gap-2 p-2.5 bg-[#252526] border-b border-slate-800">
        <div className="flex items-center gap-1.5 mr-2">
          <FileCode2 className="w-4 h-4 text-indigo-400" />
          <span className="text-xs font-bold text-slate-300 tracking-wide">
            MONACO PYTHON EDITOR
          </span>
        </div>

        <div className="flex items-center gap-2 bg-slate-900 border border-slate-700 rounded px-2 py-1">
          <label htmlFor="plugin-file-select" className="text-xs text-slate-400">
            Plugin:
          </label>
          <select
            id="plugin-file-select"
            className="bg-slate-900 text-xs text-slate-200 max-w-[220px]"
            value={availableFiles.all.includes(filename) ? filename : ""}
            onChange={(e) => {
              const val = e.target.value;
              if (val === "__NEW_SCREENER__") handleNewScreener();
              else if (val === "__NEW_EXECUTION__") handleNewExecution();
              else if (val) void handleOpen(val);
            }}
          >
            <option value="" disabled>
              -- Select Python Plugin --
            </option>
            <optgroup label="Templates">
              <option value="__NEW_SCREENER__">+ New Screener (.py)</option>
              <option value="__NEW_EXECUTION__">+ New Execution (.py)</option>
            </optgroup>
            <optgroup label="Screeners (plugins/screeners)">
              {availableFiles.screeners.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </optgroup>
            <optgroup label="Executions (plugins/executions)">
              {availableFiles.executions.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </optgroup>
          </select>
        </div>

        <button
          type="button"
          onClick={handleNewScreener}
          className="flex items-center gap-1 px-2 py-1 text-[11px] bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded text-slate-300"
        >
          <Plus className="w-3 h-3" />
          Screener
        </button>
        <button
          type="button"
          onClick={handleNewExecution}
          className="flex items-center gap-1 px-2 py-1 text-[11px] bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded text-slate-300"
        >
          <Plus className="w-3 h-3" />
          Execution
        </button>

        <div className="flex-1" />

        <div className="flex items-center gap-2">
          {isBuiltinFile && (
            <>
              <span
                className="inline-flex items-center gap-1 px-2 py-0.5 text-[10px] font-bold tracking-wider rounded bg-amber-500/15 text-amber-300 border border-amber-500/30"
                title="Built-in strategy files are read-only and protected on the server"
              >
                <Lock className="w-3 h-3" />
                READ-ONLY BUILT-IN
              </span>
              <button
                type="button"
                onClick={handleSaveAsCustom}
                className="flex items-center gap-1 px-2 py-1 text-[11px] bg-indigo-600/80 hover:bg-indigo-500 rounded text-white font-semibold"
                title="Switch path to a custom strategy copy"
              >
                <Copy className="w-3 h-3" />
                Save As Custom
              </button>
            </>
          )}
          <label htmlFor="plugin-save-path" className="text-xs text-slate-400">
            Path:
          </label>
          <input
            id="plugin-save-path"
            type="text"
            value={filename}
            onChange={(e) => setFilename(e.target.value)}
            placeholder="screeners/my_strategy.py"
            className="bg-slate-900 border border-slate-700 text-xs px-2.5 py-1 rounded w-56 text-slate-200 font-mono"
          />
          <button
            type="button"
            disabled={isSaving || isBuiltinFile}
            onClick={handleSave}
            title={
              isBuiltinFile
                ? "Built-in strategies are read-only; click 'Save As Custom' first"
                : "Validate and save strategy plugin"
            }
            className="flex items-center gap-1.5 px-3 py-1 text-xs bg-emerald-600 hover:bg-emerald-500 disabled:bg-slate-700 disabled:text-slate-400 disabled:cursor-not-allowed rounded text-white font-bold"
          >
            <Save className="w-3.5 h-3.5" />
            {isSaving ? "SAVING..." : "SAVE & RELOAD"}
          </button>
          <button
            type="button"
            disabled={isReloading}
            onClick={handleReloadPlugins}
            className="flex items-center gap-1.5 px-2.5 py-1 text-xs bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded text-slate-200"
            title="Reload all Python plugins from disk"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isReloading ? "animate-spin" : ""}`} />
            RELOAD
          </button>
        </div>
      </div>

      {/* Monaco Editor */}
      <div className="flex-1 overflow-hidden relative">
        <Editor
          height="100%"
          defaultLanguage="python"
          language="python"
          theme="vs-dark"
          value={code}
          onChange={(value) => setCode(value ?? "")}
          options={{
            fontSize: 13,
            minimap: { enabled: false },
            scrollBeyondLastLine: false,
            lineNumbers: "on",
            automaticLayout: true,
            tabSize: 4,
          }}
        />
      </div>
    </div>
  );
}

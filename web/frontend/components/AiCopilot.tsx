"use client";

import Editor from "@monaco-editor/react";
import { useState } from "react";
import {
  Sparkles,
  Stethoscope,
  CheckCircle2,
  XCircle,
  Save,
  Code2,
} from "lucide-react";
import { toast } from "react-hot-toast";
import { ApiService } from "@/services/api";
import { resolvePluginPath, validatePluginPath } from "@/services/pluginPaths";
import type {
  AiDiagnoseResponse,
  AiGenerateResponse,
  NormalizedCapabilities,
  RuntimeSettings,
} from "@/types/api";
import type { BacktestResult } from "@/types/backtest";

interface AiCopilotProps {
  backtestData: BacktestResult | null;
  capabilities?: NormalizedCapabilities;
  selectedScreenerId: string;
  selectedExecutionId: string;
  onOpenInEditor: (filename: string) => void;
  onPluginsChanged?: () => void;
  settings?: RuntimeSettings | null;
  onOpenSettings?: () => void;
}

export default function AiCopilot({
  backtestData,
  capabilities,
  selectedScreenerId,
  selectedExecutionId,
  onOpenInEditor,
  onPluginsChanged,
  settings,
  onOpenSettings,
}: AiCopilotProps) {
  // Generator State
  const [layer, setLayer] = useState<"screener" | "execution">("screener");
  const [prompt, setPrompt] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [genResult, setGenResult] = useState<AiGenerateResponse | null>(null);
  const [targetFilename, setTargetFilename] = useState(
    "screeners/ai_generated.py"
  );
  const [isSavingGenerated, setIsSavingGenerated] = useState(false);

  // Doctor State
  const [isDiagnosing, setIsDiagnosing] = useState(false);
  const [diagResult, setDiagResult] = useState<AiDiagnoseResponse | null>(null);

  const handleGenerate = async () => {
    if (!prompt.trim()) {
      toast.error("Please describe the strategy logic first");
      return;
    }
    setIsGenerating(true);
    try {
      const res = await ApiService.generateStrategy({
        prompt: prompt.trim(),
        layer,
      });
      setGenResult(res);
      const suggested =
        res.filename_suggestion ||
        (layer === "execution"
          ? "executions/ai_generated_exec.py"
          : "screeners/ai_generated.py");
      setTargetFilename(suggested);
      if (res.validation?.passed) {
        toast.success(
          `Strategy generated & verified (${res.validation.attempts} attempt${res.validation.attempts > 1 ? "s" : ""})`
        );
      } else {
        toast.error("Generated code failed smoke validation — inspect errors");
      }
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : "AI generation request failed";
      toast.error(msg, { duration: 5000 });
    } finally {
      setIsGenerating(false);
    }
  };

  const handleSaveAndOpenGenerated = async () => {
    if (!genResult?.code) return;
    const validation = validatePluginPath(targetFilename, layer);
    if (!validation.valid) {
      toast.error(validation.error);
      return;
    }
    const fname = validation.path;
    setTargetFilename(fname);

    setIsSavingGenerated(true);
    try {
      await ApiService.saveAndReloadStrategy(fname, genResult.code);
      toast.success(`Saved & loaded ${fname}`);
      onPluginsChanged?.();
      onOpenInEditor(fname);
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : "Failed to save generated code";
      toast.error(msg);
    } finally {
      setIsSavingGenerated(false);
    }
  };

  const primaryScreener = selectedScreenerId.split(",")[0]?.trim() || "";
  const activeScreenerPlugin = capabilities?.screeners.find(
    (s) => s.id === primaryScreener
  );
  const activeExecutionPlugin = capabilities?.executions.find(
    (e) => e.id === selectedExecutionId
  );

  const handleDiagnose = async () => {
    if (!backtestData || !backtestData.metrics) {
      toast.error("Run a backtest first before calling Backtest Doctor");
      return;
    }
    setIsDiagnosing(true);
    try {
      let strategyCode: string | undefined;
      let executionCode: string | undefined;

      if (primaryScreener) {
        try {
          strategyCode = await ApiService.getStrategyContent(
            resolvePluginPath(activeScreenerPlugin, "screener", primaryScreener)
          );
        } catch {
          // Non-fatal if custom filename differs from ID
        }
      }
      if (selectedExecutionId) {
        try {
          executionCode = await ApiService.getStrategyContent(
            resolvePluginPath(
              activeExecutionPlugin,
              "execution",
              selectedExecutionId
            )
          );
        } catch {
          // Non-fatal
        }
      }

      const res = await ApiService.diagnoseBacktest({
        backtest_result: backtestData,
        screener_id: selectedScreenerId,
        execution_id: selectedExecutionId,
        strategy_code: strategyCode,
        execution_code: executionCode,
      });
      setDiagResult(res);
      toast.success("Backtest Doctor diagnosis complete");
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : "Backtest diagnosis failed";
      toast.error(msg, { duration: 5000 });
    } finally {
      setIsDiagnosing(false);
    }
  };

  return (
    <div className="h-full overflow-y-auto bg-slate-950 p-4 text-slate-200">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 h-full min-h-0">
        {/* Left: AI Strategy Generator */}
        <section className="flex flex-col bg-slate-900/60 border border-slate-800 rounded-lg p-4 space-y-3 min-h-[420px]">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold flex items-center gap-2 text-indigo-300">
              <Sparkles className="w-4 h-4" />
              AI Strategy Generator
            </h2>
            <span className="text-[11px] text-slate-400 font-mono">
              AST + Interface + Smoke Test
            </span>
          </div>

          <div className="grid grid-cols-3 gap-3 items-end">
            <div className="min-w-0">
              <label
                htmlFor="copilot-layer"
                className="block text-[11px] font-semibold text-slate-400 mb-1"
              >
                Plugin Layer
              </label>
              <select
                id="copilot-layer"
                value={layer}
                onChange={(e) =>
                  setLayer(e.target.value as "screener" | "execution")
                }
                className="w-full min-w-0 h-9 px-2.5 bg-slate-800 border border-slate-700 rounded text-xs text-slate-200 focus:outline-none focus:border-indigo-500 box-border"
              >
                <option value="screener">Screener (@register_screener)</option>
                <option value="execution">Execution (@register_execution)</option>
              </select>
            </div>
            <div className="col-span-2 min-w-0">
              <div className="flex items-center justify-between mb-1">
                <label
                  htmlFor="copilot-filename"
                  className="block text-[11px] font-semibold text-slate-400"
                >
                  Target Plugin Path
                </label>
                {settings && (
                  <button
                    type="button"
                    onClick={onOpenSettings}
                    className="text-[10px] px-2 py-0.5 rounded border border-slate-700 bg-slate-800/80 text-slate-300 hover:border-indigo-500"
                    title="Configure AI Provider & API Key"
                  >
                    {settings.ai_provider} · {settings.ai_model || "default"}
                    {!settings.has_ai_api_key &&
                    settings.ai_provider !== "ollama" &&
                    settings.ai_provider !== "openai_compatible"
                      ? " (Set Key)"
                      : ""}
                  </button>
                )}
              </div>
              <input
                id="copilot-filename"
                type="text"
                value={targetFilename}
                onChange={(e) => setTargetFilename(e.target.value)}
                className="w-full min-w-0 h-9 px-2.5 bg-slate-800 border border-slate-700 rounded text-xs font-mono text-slate-200 focus:outline-none focus:border-indigo-500 box-border"
              />
            </div>
          </div>

          <div>
            <label
              htmlFor="copilot-prompt"
              className="block text-[11px] font-semibold text-slate-400 mb-1"
            >
              Natural Language Strategy Prompt
            </label>
            <textarea
              id="copilot-prompt"
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="e.g. Find mid-cap stocks above 20MA with 5-day trust accumulation > 200 lots, volume ratio >= 1.5, and negative 5-day margin change."
              className="w-full bg-slate-800 border border-slate-700 rounded p-2.5 text-xs text-slate-200 resize-y"
            />
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={isGenerating}
              onClick={handleGenerate}
              className="px-3.5 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-700 text-white text-xs font-bold rounded flex items-center gap-1.5"
            >
              <Sparkles className="w-3.5 h-3.5" />
              {isGenerating ? "Generating & Smoke Testing..." : "Generate Strategy"}
            </button>

            {genResult?.code && (
              <button
                type="button"
                disabled={isSavingGenerated}
                onClick={handleSaveAndOpenGenerated}
                className="px-3.5 py-2 bg-emerald-600 hover:bg-emerald-500 disabled:bg-slate-700 text-white text-xs font-bold rounded flex items-center gap-1.5"
              >
                <Save className="w-3.5 h-3.5" />
                {isSavingGenerated ? "Saving..." : "Save & Open in Editor"}
              </button>
            )}
          </div>

          {genResult && (
            <div className="flex-1 flex flex-col space-y-2 min-h-0" aria-live="polite">
              <div className="flex items-center justify-between bg-slate-950/80 border border-slate-800 rounded p-2.5 text-xs">
                <div className="flex items-center gap-2">
                  {genResult.validation?.passed ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                  ) : (
                    <XCircle className="w-4 h-4 text-rose-400 shrink-0" />
                  )}
                  <span className="font-semibold">
                    {genResult.validation?.passed
                      ? "Validation Passed"
                      : "Validation Failed"}
                  </span>
                  <span className="text-slate-400 font-mono text-[11px]">
                    (Attempts: {genResult.validation?.attempts ?? 1})
                  </span>
                </div>
                <span className="text-[11px] text-slate-400 truncate max-w-[220px]">
                  {genResult.summary}
                </span>
              </div>

              {genResult.validation?.errors &&
                genResult.validation.errors.length > 0 && (
                  <div className="bg-rose-950/40 border border-rose-800/60 rounded p-2 text-[11px] text-rose-300 space-y-1">
                    {genResult.validation.errors.map((e, idx) => (
                      <div key={idx}>{e}</div>
                    ))}
                  </div>
                )}

              {genResult.validation?.smoke_test_summary && (
                <div className="bg-slate-950/60 border border-slate-800 rounded p-2 text-[11px] text-slate-300 font-mono">
                  Smoke Test:{" "}
                  {typeof genResult.validation.smoke_test_summary === "string"
                    ? genResult.validation.smoke_test_summary
                    : JSON.stringify(genResult.validation.smoke_test_summary)}
                </div>
              )}

              <div className="flex-1 min-h-[180px] border border-slate-800 rounded overflow-hidden">
                <Editor
                  height="100%"
                  defaultLanguage="python"
                  language="python"
                  theme="vs-dark"
                  value={genResult.code || ""}
                  options={{
                    readOnly: true,
                    fontSize: 12,
                    minimap: { enabled: false },
                    scrollBeyondLastLine: false,
                    automaticLayout: true,
                  }}
                />
              </div>
            </div>
          )}
        </section>

        {/* Right: Backtest Doctor */}
        <section className="flex flex-col bg-slate-900/60 border border-slate-800 rounded-lg p-4 space-y-3 min-h-[420px]">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold flex items-center gap-2 text-emerald-300">
              <Stethoscope className="w-4 h-4" />
              Backtest Doctor
            </h2>
            <span className="text-[11px] text-slate-400 font-mono">
              {selectedScreenerId || "N/A"} + {selectedExecutionId || "N/A"}
            </span>
          </div>

          {backtestData?.metrics ? (
            <div className="grid grid-cols-4 gap-2 bg-slate-950/70 border border-slate-800 rounded p-2.5 text-xs">
              <div>
                <span className="text-slate-500 block text-[10px]">RETURN</span>
                <span
                  className={
                    backtestData.metrics.total_return >= 0
                      ? "text-emerald-400 font-bold"
                      : "text-rose-400 font-bold"
                  }
                >
                  {(backtestData.metrics.total_return * 100).toFixed(2)}%
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">MDD</span>
                <span className="text-rose-400 font-bold">
                  {(backtestData.metrics.max_drawdown * 100).toFixed(2)}%
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">WIN RATE</span>
                <span className="text-slate-200 font-bold">
                  {(backtestData.metrics.win_rate * 100).toFixed(1)}%
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">TRADES</span>
                <span className="text-slate-200 font-bold">
                  {backtestData.metrics.total_trades}
                </span>
              </div>
            </div>
          ) : (
            <div className="bg-slate-950/50 border border-slate-800 rounded p-3 text-xs text-slate-400">
              Run a backtest in the Sidebar to attach metrics, trade logs, and
              exit-reason breakdowns for AI diagnosis.
            </div>
          )}

          <div>
            <button
              type="button"
              disabled={isDiagnosing || !backtestData?.metrics}
              onClick={handleDiagnose}
              className="px-3.5 py-2 bg-emerald-600 hover:bg-emerald-500 disabled:bg-slate-700 disabled:text-slate-400 text-white text-xs font-bold rounded flex items-center gap-1.5"
            >
              <Stethoscope className="w-3.5 h-3.5" />
              {isDiagnosing ? "Analyzing Backtest..." : "Diagnose Current Backtest"}
            </button>
          </div>

          {diagResult && (
            <div className="flex-1 overflow-y-auto space-y-3 text-xs pr-1" aria-live="polite">
              <div className="bg-slate-950/70 border border-slate-800 rounded p-3 space-y-1.5">
                <h3 className="font-bold text-slate-300 text-[11px] uppercase tracking-wider">
                  Diagnosis
                </h3>
                <p className="text-slate-300 leading-relaxed whitespace-pre-wrap">
                  {diagResult.diagnosis}
                </p>
              </div>

              {diagResult.recommendations &&
                diagResult.recommendations.length > 0 && (
                  <div className="bg-slate-950/70 border border-slate-800 rounded p-3 space-y-1.5">
                    <h3 className="font-bold text-slate-300 text-[11px] uppercase tracking-wider">
                      Recommendations
                    </h3>
                    <ol className="list-decimal list-inside space-y-1 text-slate-300">
                      {diagResult.recommendations.map((rec, i) => (
                        <li key={i}>{rec}</li>
                      ))}
                    </ol>
                  </div>
                )}

              {diagResult.suggested_params && (
                <div className="bg-slate-950/70 border border-slate-800 rounded p-3 space-y-1.5">
                  <h3 className="font-bold text-slate-300 text-[11px] uppercase tracking-wider">
                    Suggested Parameters
                  </h3>
                  <pre className="text-[11px] font-mono text-indigo-300 overflow-x-auto">
                    {JSON.stringify(diagResult.suggested_params, null, 2)}
                  </pre>
                </div>
              )}

              {diagResult.suggested_code && (
                <div className="bg-slate-950/70 border border-slate-800 rounded p-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <h3 className="font-bold text-slate-300 text-[11px] uppercase tracking-wider">
                      Suggested Code
                    </h3>
                    <button
                      type="button"
                      onClick={() => {
                        onOpenInEditor(
                          resolvePluginPath(
                            activeScreenerPlugin,
                            "screener",
                            primaryScreener || "momentum"
                          )
                        );
                      }}
                      className="flex items-center gap-1 text-[11px] text-indigo-400 hover:text-indigo-300"
                    >
                      <Code2 className="w-3.5 h-3.5" />
                      Open Strategy Editor
                    </button>
                  </div>
                  <pre className="text-[11px] font-mono text-slate-300 overflow-x-auto max-h-48">
                    {diagResult.suggested_code}
                  </pre>
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

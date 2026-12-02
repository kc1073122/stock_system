"use client";

import { LineChart, Code2, Sparkles, Server, Loader2 } from "lucide-react";
import BacktestChart from "./BacktestChart";
import ScriptEditor from "./ScriptEditor";
import AiCopilot from "./AiCopilot";
import LivePiDeploy from "./LivePiDeploy";
import type {
  LiveTaskProgress,
  NormalizedCapabilities,
  RuntimeSettings,
} from "@/types/api";
import type { BacktestResult } from "@/types/backtest";

export type MainTabId = "chart" | "editor" | "copilot" | "live";

interface MainViewProps {
  activeTab: MainTabId;
  onTabChange: (tab: MainTabId) => void;
  data: BacktestResult | null;
  capabilities: NormalizedCapabilities;
  onStrategySaved?: () => void;
  activeStrategyFile: string | null;
  onOpenInEditor: (filename: string) => void;
  selectedScreenerIds: string[];
  selectedExecutionId: string;
  taskProgress?: LiveTaskProgress | null;
  settings?: RuntimeSettings | null;
  onOpenSettings?: () => void;
}

const TABS: Array<{ id: MainTabId; label: string; icon: typeof LineChart }> = [
  { id: "chart", label: "CHART VISUALIZATION", icon: LineChart },
  { id: "editor", label: "STRATEGY EDITOR (PYTHON)", icon: Code2 },
  { id: "copilot", label: "AI COPILOT", icon: Sparkles },
  { id: "live", label: "LIVE PI & DEPLOY", icon: Server },
];

export default function MainView({
  activeTab,
  onTabChange,
  data,
  capabilities,
  onStrategySaved,
  activeStrategyFile,
  onOpenInEditor,
  selectedScreenerIds,
  selectedExecutionId,
  taskProgress,
  settings,
  onOpenSettings,
}: MainViewProps) {
  const visibleTabs = TABS.filter(
    (tab) => tab.id !== "live" || Boolean(settings?.remote_deploy_enabled)
  );
  return (
    <div className="flex flex-col h-full bg-slate-950">
      {/* Accessible Tab Switcher */}
      <div
        role="tablist"
        aria-label="Dashboard Workspace Views"
        className="flex items-center border-b border-slate-800 bg-slate-900/60 px-2 overflow-x-auto"
      >
        {visibleTabs.map((tab) => {
          const Icon = tab.icon;
          const isSelected = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              id={`main-tab-${tab.id}`}
              aria-selected={isSelected}
              onClick={() => onTabChange(tab.id)}
              className={`relative flex items-center gap-2 px-4 py-3 text-xs font-bold tracking-wider whitespace-nowrap transition-colors ${
                isSelected
                  ? "text-indigo-400 bg-indigo-500/10 border-b-2 border-indigo-500"
                  : "text-slate-400 hover:text-slate-200 border-b-2 border-transparent"
              }`}
            >
              <Icon className="w-4 h-4" />
              <span>{tab.label}</span>
            </button>
          );
        })}
      </div>

      {/* Live Progress Banner */}
      {taskProgress?.active && (
        <div
          role="status"
          aria-live="polite"
          className="px-4 py-2 bg-indigo-950/60 border-b border-indigo-800/70 space-y-1.5 shrink-0"
        >
          <div className="flex items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2 min-w-0 text-indigo-200">
              <Loader2 className="w-3.5 h-3.5 text-indigo-400 animate-spin shrink-0" />
              <span className="truncate font-medium">
                {taskProgress.stage || "處理中..."}
              </span>
            </div>
            {taskProgress.progress !== null && (
              <span className="font-mono text-[11px] font-bold text-indigo-300 shrink-0">
                {Math.max(0, Math.min(100, Math.round(taskProgress.progress)))}%
              </span>
            )}
          </div>
          <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
            {taskProgress.progress === null ? (
              <div className="h-full w-1/3 bg-indigo-500 rounded-full animate-pulse" />
            ) : (
              <div
                className="h-full bg-indigo-500 rounded-full transition-all duration-300"
                style={{
                  width: `${Math.max(4, Math.min(100, taskProgress.progress))}%`,
                }}
              />
            )}
          </div>
        </div>
      )}

      {/* Content Area */}
      <div
        role="tabpanel"
        aria-labelledby={`main-tab-${activeTab}`}
        className="flex-1 relative overflow-hidden"
      >
        {activeTab === "chart" && (
          <BacktestChart
            bars={data?.bars || []}
            benchmarkBars={data?.benchmark_bars || []}
            trades={data?.trades || []}
            equityCurve={data?.equity_curve || []}
            initialCapital={data?.metrics?.initial_capital ?? 1_000_000}
            mode={data?.mode}
          />
        )}
        {activeTab === "editor" && (
          <ScriptEditor
            onSaved={onStrategySaved}
            activeFilename={activeStrategyFile}
            capabilities={capabilities}
          />
        )}
        {activeTab === "copilot" && (
          <AiCopilot
            backtestData={data}
            capabilities={capabilities}
            selectedScreenerId={selectedScreenerIds.join(",")}
            selectedExecutionId={selectedExecutionId}
            onOpenInEditor={onOpenInEditor}
            onPluginsChanged={onStrategySaved}
            settings={settings}
            onOpenSettings={onOpenSettings}
          />
        )}
        {activeTab === "live" && (
          <LivePiDeploy
            capabilities={capabilities}
            selectedScreenerIds={selectedScreenerIds}
            selectedExecutionId={selectedExecutionId}
            piHost={settings?.pi_host}
            remoteDeployEnabled={settings?.remote_deploy_enabled}
            onOpenSettings={onOpenSettings}
          />
        )}
      </div>
    </div>
  );
}

"use client";

import { useCallback, useEffect, useState } from "react";
import Sidebar from "@/components/Sidebar";
import MainView, { type MainTabId } from "@/components/MainView";
import BottomPanel from "@/components/BottomPanel";
import SettingsModal from "@/components/SettingsModal";
import { ApiService } from "@/services/api";
import type {
  LiveTaskProgress,
  NormalizedCapabilities,
  RuntimeSettings,
} from "@/types/api";
import type { BacktestResult } from "@/types/backtest";

export default function Dashboard() {
  const [activeTab, setActiveTab] = useState<MainTabId>("chart");
  const [backtestData, setBacktestData] = useState<BacktestResult | null>(null);
  const [taskProgress, setTaskProgress] = useState<LiveTaskProgress | null>(null);
  const [refreshInfo, setRefreshInfo] = useState<number>(0);
  const [settings, setSettings] = useState<RuntimeSettings | null>(null);
  const [isSettingsOpen, setIsSettingsOpen] = useState<boolean>(false);
  const [activeStrategyFile, setActiveStrategyFile] = useState<string | null>(
    null
  );
  const [capabilities, setCapabilities] = useState<NormalizedCapabilities>({
    screeners: [],
    executions: [],
    all: [],
  });
  const [selection, setSelection] = useState<{
    symbol: string;
    screenerIds: string[];
    executionId: string;
  }>({
    symbol: "ALL",
    screenerIds: ["MOMENTUM"],
    executionId: "DEFAULT_ATR",
  });

  useEffect(() => {
    ApiService.getSettings()
      .then(setSettings)
      .catch(() => {
        // ignore transient startup error
      });
  }, []);

  const handleStrategySaved = useCallback(() => {
    setRefreshInfo((prev) => prev + 1);
  }, []);

  const handleOpenInEditor = useCallback((filename: string) => {
    setActiveStrategyFile(filename);
    setActiveTab("editor");
  }, []);

  const handleOpenSettings = useCallback(() => {
    setIsSettingsOpen(true);
  }, []);

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-slate-950">
      <aside
        aria-label="Backtest Configuration Sidebar"
        className="w-[340px] border-r border-slate-800 shrink-0"
      >
        <Sidebar
          onResultsUpdate={setBacktestData}
          refreshTrigger={refreshInfo}
          capabilities={capabilities}
          onCapabilitiesLoaded={setCapabilities}
          onOpenStrategyFile={handleOpenInEditor}
          onSelectionChange={setSelection}
          onProgressChange={setTaskProgress}
          settings={settings}
          onOpenSettings={handleOpenSettings}
        />
      </aside>

      <main className="flex flex-1 flex-col overflow-hidden min-w-0">
        <div className="flex-1 relative min-h-0">
          <MainView
            activeTab={activeTab}
            onTabChange={setActiveTab}
            data={backtestData}
            capabilities={capabilities}
            onStrategySaved={handleStrategySaved}
            activeStrategyFile={activeStrategyFile}
            onOpenInEditor={handleOpenInEditor}
            selectedScreenerIds={selection.screenerIds}
            selectedExecutionId={selection.executionId}
            taskProgress={taskProgress}
            settings={settings}
            onOpenSettings={handleOpenSettings}
          />
        </div>

        <section
          aria-label="Backtest Metrics and Logs"
          className="h-64 border-t border-slate-800 bg-slate-900/50 shrink-0"
        >
          <BottomPanel
            logs={backtestData?.logs || []}
            metrics={backtestData?.metrics}
            trades={backtestData?.trades || []}
            rawData={backtestData}
            simulationAssumption={backtestData?.simulation_assumption}
            strategyBreakdown={backtestData?.strategy_breakdown}
            exitReasonBreakdown={backtestData?.exit_reason_breakdown}
          />
        </section>
      </main>

      <SettingsModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        settings={settings}
        onSaved={(updated) => {
          setSettings(updated);
          if (!updated.remote_deploy_enabled && activeTab === "live") {
            setActiveTab("chart");
          }
        }}
      />
    </div>
  );
}

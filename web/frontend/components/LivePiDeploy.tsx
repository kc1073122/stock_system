"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Server,
  RefreshCw,
  Rocket,
  ShieldAlert,
  CheckCircle2,
  XCircle,
  AlertTriangle,
} from "lucide-react";
import { toast } from "react-hot-toast";
import { ApiService } from "@/services/api";
import type {
  DeployResponse,
  LiveOverviewResponse,
  NormalizedCapabilities,
} from "@/types/api";

interface LivePiDeployProps {
  capabilities: NormalizedCapabilities;
  selectedScreenerIds: string[];
  selectedExecutionId: string;
  piHost?: string;
  remoteDeployEnabled?: boolean;
  onOpenSettings?: () => void;
}

function isTwseTradingHoursNow(): boolean {
  try {
    const parts = new Intl.DateTimeFormat("en-US", {
      timeZone: "Asia/Taipei",
      weekday: "short",
      hour: "2-digit",
      minute: "2-digit",
      hourCycle: "h23",
    }).formatToParts(new Date());

    const map: Record<string, string> = {};
    for (const p of parts) {
      map[p.type] = p.value;
    }
    if (map.weekday === "Sat" || map.weekday === "Sun") return false;
    const hour = Number(map.hour) % 24;
    const minute = Number(map.minute);
    if (!Number.isFinite(hour) || !Number.isFinite(minute)) return false;
    const mins = hour * 60 + minute;
    // TWSE live guard window: 08:50 (530) to 13:35 (815) CST
    return mins >= 530 && mins <= 815;
  } catch {
    return false;
  }
}

export default function LivePiDeploy({
  capabilities,
  selectedScreenerIds,
  selectedExecutionId,
  piHost,
  remoteDeployEnabled,
  onOpenSettings,
}: LivePiDeployProps) {
  const [overview, setOverview] = useState<LiveOverviewResponse | null>(null);
  const [overviewError, setOverviewError] = useState<string | null>(null);
  const [isLoadingOverview, setIsLoadingOverview] = useState(false);

  const [deployScreeners, setDeployScreeners] = useState<string[]>(
    selectedScreenerIds.length > 0 ? selectedScreenerIds : ["MOMENTUM"]
  );
  const [deployExecution, setDeployExecution] = useState<string>(
    selectedExecutionId || "DEFAULT_ATR"
  );
  const [forceRestart, setForceRestart] = useState(false);
  const [confirmLiveOpen, setConfirmLiveOpen] = useState(false);
  const [isDeploying, setIsDeploying] = useState(false);
  const [deployResult, setDeployResult] = useState<DeployResponse | null>(null);

  const [inTradingHours, setInTradingHours] = useState<boolean>(() =>
    isTwseTradingHoursNow()
  );

  useEffect(() => {
    setInTradingHours(isTwseTradingHoursNow());
    const timer = setInterval(() => {
      setInTradingHours(isTwseTradingHoursNow());
    }, 30_000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    if (selectedScreenerIds.length > 0) {
      setDeployScreeners(selectedScreenerIds);
    }
  }, [selectedScreenerIds]);

  useEffect(() => {
    if (selectedExecutionId) {
      setDeployExecution(selectedExecutionId);
    }
  }, [selectedExecutionId]);

  const fetchOverview = useCallback(async () => {
    setIsLoadingOverview(true);
    setOverviewError(null);
    try {
      const res = await ApiService.getLiveOverview();
      setOverview(res);
      if (res.error) {
        setOverviewError(res.error);
      }
    } catch (err: unknown) {
      const msg =
        err instanceof Error
          ? err.message
          : "Raspberry Pi live overview unreachable";
      setOverviewError(msg);
    } finally {
      setIsLoadingOverview(false);
    }
  }, []);

  useEffect(() => {
    void fetchOverview();
  }, [fetchOverview]);

  const toggleScreener = (id: string) => {
    setDeployScreeners((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const executeDeploy = async (dryRun: boolean) => {
    if (deployScreeners.length === 0) {
      toast.error("Select at least one screener plugin to deploy");
      return;
    }
    setIsDeploying(true);
    try {
      const res = await ApiService.deployToPi({
        screener_ids: deployScreeners,
        execution_id: deployExecution,
        dry_run: dryRun,
        force_restart: forceRestart,
      });
      setDeployResult(res);
      setConfirmLiveOpen(false);
      const isDeployFailed =
        res.status === "error" ||
        res.status === "failed" ||
        res.pytest_passed === false ||
        res.health_ok === false;
      if (res.trading_hours_blocked || res.status === "blocked") {
        toast.error(
          res.message || "Deployment blocked during TWSE trading hours"
        );
      } else if (res.rolled_back) {
        toast.error("Deploy health check failed — rolled back on Pi");
      } else if (isDeployFailed) {
        toast.error(
          res.message || "Deployment failed validation or health checks"
        );
      } else if (dryRun) {
        toast.success("Dry-run deployment validation complete");
      } else {
        toast.success("Scoped deployment to Raspberry Pi completed");
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Deployment failed";
      toast.error(msg, { duration: 5000 });
    } finally {
      setIsDeploying(false);
    }
  };

  const account = overview?.account || {};
  const stats = overview?.stats || {};
  const positions = Array.isArray(overview?.positions) ? overview.positions : [];
  const queue = Array.isArray(overview?.queue) ? overview.queue : [];
  const isOnline = !overviewError && overview !== null && overview.status !== "offline";

  return (
    <div className="h-full overflow-y-auto bg-slate-950 p-4 text-slate-200 space-y-4">
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Left 2 Columns: Live Raspberry Pi Overview */}
        <section className="lg:col-span-2 bg-slate-900/60 border border-slate-800 rounded-lg p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Server className="w-4 h-4 text-indigo-400" />
              <h2 className="text-sm font-bold text-slate-200">
                Live Remote Host Overview ({piHost || "Not Configured"})
              </h2>
              <span
                className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                  isOnline
                    ? "bg-emerald-950 text-emerald-400 border border-emerald-800"
                    : "bg-slate-800 text-slate-400 border border-slate-700"
                }`}
              >
                {isOnline ? "Online (Read-Only)" : "Offline / Standby"}
              </span>
            </div>

            <button
              type="button"
              disabled={isLoadingOverview}
              onClick={fetchOverview}
              className="flex items-center gap-1.5 px-2.5 py-1 bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded text-xs text-slate-200"
            >
              <RefreshCw
                className={`w-3.5 h-3.5 ${isLoadingOverview ? "animate-spin" : ""}`}
              />
              Refresh
            </button>
          </div>

          {overviewError && (
            <div
              role="status"
              className="bg-amber-950/40 border border-amber-800/60 rounded p-3 text-xs text-amber-300 flex items-start gap-2"
            >
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <div>
                <span className="font-semibold">Pi Connection Notice: </span>
                {overviewError}
              </div>
            </div>
          )}

          {/* Account KPI Cards */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="bg-slate-950/70 border border-slate-800 rounded p-3">
              <span className="text-[10px] text-slate-500 uppercase block">
                Available Cash
              </span>
              <span className="text-sm font-mono font-bold text-slate-200">
                $
                {Number(
                  account.available_cash ?? account.cash ?? 0
                ).toLocaleString()}
              </span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded p-3">
              <span className="text-[10px] text-slate-500 uppercase block">
                Free Cash
              </span>
              <span className="text-sm font-mono font-bold text-emerald-400">
                ${Number(account.free_cash ?? 0).toLocaleString()}
              </span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded p-3">
              <span className="text-[10px] text-slate-500 uppercase block">
                Total Equity
              </span>
              <span className="text-sm font-mono font-bold text-indigo-300">
                $
                {Number(
                  account.total_equity ?? account.equity ?? 0
                ).toLocaleString()}
              </span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded p-3">
              <span className="text-[10px] text-slate-500 uppercase block">
                Closed Win Rate
              </span>
              <span className="text-sm font-mono font-bold text-slate-200">
                {typeof stats.win_rate === "number"
                  ? `${(stats.win_rate * 100).toFixed(1)}%`
                  : String(stats.win_rate ?? "-")}
              </span>
            </div>
          </div>

          {/* Active HOLDING Positions */}
          <div className="space-y-2">
            <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider">
              Active HOLDING Positions ({positions.length})
            </h3>
            <div className="overflow-x-auto border border-slate-800 rounded">
              <table
                aria-label="Live Pi Positions"
                className="w-full text-left border-collapse text-xs font-mono"
              >
                <thead className="bg-slate-950/80 text-slate-400 border-b border-slate-800">
                  <tr>
                    <th scope="col" className="px-3 py-2">
                      Symbol
                    </th>
                    <th scope="col" className="px-3 py-2">
                      Strategy
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      Lots
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      Entry
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      Stop Line
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      Unrealized PnL
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {positions.length === 0 ? (
                    <tr>
                      <td
                        colSpan={6}
                        className="px-3 py-4 text-center text-slate-500"
                      >
                        No active HOLDING positions on Pi
                      </td>
                    </tr>
                  ) : (
                    positions.map((pos, idx) => (
                      <tr
                        key={pos.id ?? idx}
                        className="border-b border-slate-800/60 hover:bg-slate-800/30"
                      >
                        <td className="px-3 py-2 font-bold text-slate-200">
                          {pos.stock_id || pos.symbol || "-"}
                        </td>
                        <td className="px-3 py-2 text-slate-400">
                          {pos.strategy_type || "-"}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {pos.order_lots ?? "-"}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {typeof pos.entry_price === "number"
                            ? pos.entry_price.toFixed(2)
                            : "-"}
                        </td>
                        <td className="px-3 py-2 text-right text-amber-400">
                          {typeof pos.stop_loss_price === "number"
                            ? pos.stop_loss_price.toFixed(2)
                            : "-"}
                        </td>
                        <td
                          className={`px-3 py-2 text-right ${
                            Number(pos.unrealized_pnl ?? 0) >= 0
                              ? "text-emerald-400"
                              : "text-rose-400"
                          }`}
                        >
                          {typeof pos.unrealized_pnl === "number"
                            ? pos.unrealized_pnl.toFixed(0)
                            : "-"}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* Pending Queue */}
          <div className="space-y-2">
            <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider">
              Next-Day Pending Queue ({queue.length})
            </h3>
            <div className="overflow-x-auto border border-slate-800 rounded">
              <table
                aria-label="Pending Pi Orders Queue"
                className="w-full text-left border-collapse text-xs font-mono"
              >
                <thead className="bg-slate-950/80 text-slate-400 border-b border-slate-800">
                  <tr>
                    <th scope="col" className="px-3 py-2">
                      Symbol
                    </th>
                    <th scope="col" className="px-3 py-2">
                      Status
                    </th>
                    <th scope="col" className="px-3 py-2">
                      Strategy
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      Ref Price
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      Lots
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {queue.length === 0 ? (
                    <tr>
                      <td
                        colSpan={5}
                        className="px-3 py-4 text-center text-slate-500"
                      >
                        No APPROVED or WAITING_PULLBACK orders queued
                      </td>
                    </tr>
                  ) : (
                    queue.map((q, idx) => (
                      <tr
                        key={q.id ?? idx}
                        className="border-b border-slate-800/60 hover:bg-slate-800/30"
                      >
                        <td className="px-3 py-2 font-bold">
                          {q.stock_id || q.symbol || "-"}
                        </td>
                        <td className="px-3 py-2 text-indigo-300">
                          {q.status || "-"}
                        </td>
                        <td className="px-3 py-2 text-slate-400">
                          {q.strategy_type || "-"}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {typeof q.ref_price === "number"
                            ? q.ref_price.toFixed(2)
                            : "-"}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {q.order_lots ?? "-"}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* Right Column: Scoped Deploy to Pi */}
        <section className="bg-slate-900/60 border border-slate-800 rounded-lg p-4 space-y-4">
          <div className="flex items-center gap-2">
            <Rocket className="w-4 h-4 text-emerald-400" />
            <h2 className="text-sm font-bold text-slate-200">
              Scoped Deploy to Pi
            </h2>
          </div>

          {inTradingHours && (
            <div className="bg-amber-950/60 border border-amber-700/70 rounded p-3 text-xs text-amber-200 flex items-start gap-2">
              <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
              <div>
                <p className="font-bold">TWSE Live Trading Hours Active</p>
                <p className="text-[11px] text-amber-300/90 mt-0.5">
                  08:50–13:35 CST (Mon–Fri). Live deploy is guarded unless
                  Force Restart is explicitly enabled.
                </p>
              </div>
            </div>
          )}

          <div className="space-y-2">
            <span className="text-[11px] font-bold text-slate-400 uppercase block">
              Screener Plugins to Sync
            </span>
            <div className="space-y-1.5 bg-slate-950/60 border border-slate-800 rounded p-2.5">
              {(capabilities.screeners.length > 0
                ? capabilities.screeners
                : [
                    { id: "MOMENTUM", name: "MOMENTUM" },
                    { id: "TRUST_BREAKOUT", name: "TRUST_BREAKOUT" },
                    { id: "PULLBACK_20MA", name: "PULLBACK_20MA" },
                    { id: "VCP_BREAKOUT", name: "VCP_BREAKOUT" },
                    { id: "REVERSAL", name: "REVERSAL" },
                  ]
              ).map((s) => (
                <label
                  key={s.id}
                  className="flex items-center gap-2 text-xs text-slate-200 cursor-pointer"
                >
                  <input
                    type="checkbox"
                    checked={deployScreeners.includes(s.id)}
                    onChange={() => toggleScreener(s.id)}
                  />
                  <span className="font-mono">{s.id}</span>
                </label>
              ))}
            </div>
          </div>

          <div className="space-y-1">
            <label
              htmlFor="deploy-execution-select"
              className="text-[11px] font-bold text-slate-400 uppercase block"
            >
              Execution Plugin
            </label>
            <select
              id="deploy-execution-select"
              value={deployExecution}
              onChange={(e) => setDeployExecution(e.target.value)}
              className="w-full bg-slate-800 border border-slate-700 rounded p-2 text-xs text-slate-200"
            >
              {(capabilities.executions.length > 0
                ? capabilities.executions
                : [
                    { id: "DEFAULT_ATR", name: "DEFAULT_ATR" },
                    { id: "TIGHT_TRAIL", name: "TIGHT_TRAIL" },
                  ]
              ).map((ex) => (
                <option key={ex.id} value={ex.id}>
                  {ex.id}
                </option>
              ))}
            </select>
          </div>

          <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={forceRestart}
              onChange={(e) => setForceRestart(e.target.checked)}
            />
            <span>Force Restart during TWSE trading hours</span>
          </label>

          <div className="flex flex-col gap-2 pt-1">
            <button
              type="button"
              disabled={isDeploying}
              onClick={() => void executeDeploy(true)}
              className="w-full py-2 bg-slate-800 hover:bg-slate-700 border border-slate-600 rounded text-xs font-bold text-slate-200"
            >
              {isDeploying ? "Validating..." : "Dry Run Preview"}
            </button>

            {!confirmLiveOpen ? (
              <button
                type="button"
                disabled={isDeploying}
                onClick={() => setConfirmLiveOpen(true)}
                className="w-full py-2 bg-indigo-600 hover:bg-indigo-500 rounded text-xs font-bold text-white"
              >
                Deploy to Pi
              </button>
            ) : (
              <div className="bg-rose-950/50 border border-rose-700 rounded p-3 space-y-2">
                <p className="text-[11px] text-rose-200 font-semibold">
                  Confirm live deploy to {piHost || "remote host"}? Creates timestamped
                  .backups/ snapshot before syncing selected plugins.
                </p>
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={isDeploying}
                    onClick={() => void executeDeploy(false)}
                    className="flex-1 py-1.5 bg-rose-600 hover:bg-rose-500 text-white text-xs font-bold rounded"
                  >
                    {isDeploying ? "Deploying..." : "Confirm Deploy"}
                  </button>
                  <button
                    type="button"
                    disabled={isDeploying}
                    onClick={() => setConfirmLiveOpen(false)}
                    className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs rounded"
                  >
                    Cancel
                  </button>
                </div>
              </div>
            )}
          </div>

          {deployResult && (() => {
            const isFailure =
              deployResult.status === "error" ||
              deployResult.status === "failed" ||
              deployResult.pytest_passed === false ||
              deployResult.health_ok === false;
            const isWarn =
              !isFailure &&
              (deployResult.rolled_back ||
                deployResult.trading_hours_blocked ||
                deployResult.status === "blocked");
            return (
              <div
                aria-live="polite"
                className={`bg-slate-950/80 border rounded p-3 text-xs space-y-1.5 ${
                  isFailure
                    ? "border-rose-800/80"
                    : isWarn
                    ? "border-amber-800/80"
                    : "border-slate-800"
                }`}
              >
                <div className="flex items-center gap-1.5 font-bold">
                  {isFailure ? (
                    <XCircle className="w-4 h-4 text-rose-400" />
                  ) : isWarn ? (
                    <AlertTriangle className="w-4 h-4 text-amber-400" />
                  ) : (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                  )}
                  <span className={isFailure ? "text-rose-300" : undefined}>
                    Status: {deployResult.status}{" "}
                    {deployResult.dry_run ? "(Dry Run)" : "(Live)"}
                  </span>
                </div>
                {deployResult.message && (
                  <p className="text-slate-300">{deployResult.message}</p>
                )}
                {deployResult.backup_dir && (
                  <p className="text-[11px] font-mono text-slate-400">
                    Backup: {deployResult.backup_dir}
                  </p>
                )}
                {(deployResult.synced_files || deployResult.files) && (
                  <div className="text-[11px] font-mono text-indigo-300">
                    Files:{" "}
                    {(deployResult.synced_files || deployResult.files || []).join(
                      ", "
                    )}
                  </div>
                )}
              </div>
            );
          })()}
        </section>
      </div>
    </div>
  );
}

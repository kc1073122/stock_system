import type {
  AiDiagnoseRequest,
  AiDiagnoseResponse,
  AiGenerateRequest,
  AiGenerateResponse,
  BacktestRequest,
  DataDateRangeResponse,
  DataSyncRequest,
  DataSyncResponse,
  DeployRequest,
  DeployResponse,
  LiveOverviewResponse,
  NormalizedCapabilities,
  ParamSchemaField,
  PluginCapability,
  PluginsReloadResponse,
  TaskProgressResponse,
} from "@/types/api";
import type { BacktestResult } from "@/types/backtest";

const RAW_BASE = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8080"
).replace(/\/+$/, "");
export const API_ROOT = RAW_BASE.endsWith("/api")
  ? RAW_BASE.slice(0, -4)
  : RAW_BASE;
export const API_BASE = `${API_ROOT}/api`;

export interface ApiHttpError extends Error {
  status: number;
  isHttpError: boolean;
  payload?: unknown;
}

function buildApiError(
  status: number,
  fallbackMessage: string,
  payload?: unknown
): ApiHttpError {
  let detail = fallbackMessage;
  if (payload && typeof payload === "object") {
    const obj = payload as Record<string, unknown>;
    if (typeof obj.detail === "string") detail = obj.detail;
    else if (typeof obj.message === "string") detail = obj.message;
    else if (typeof obj.error === "string") detail = obj.error;
  }
  const err = new Error(detail) as ApiHttpError;
  err.status = status;
  err.isHttpError = true;
  err.payload = payload;
  return err;
}

async function requestJson<T>(
  path: string,
  init?: RequestInit
): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });

  const text = await res.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = { message: text };
    }
  }

  if (!res.ok) {
    throw buildApiError(res.status, `HTTP ${res.status} on ${path}`, parsed);
  }

  return parsed as T;
}

function parseParamSchema(raw: unknown): ParamSchemaField[] {
  let list: unknown = raw;
  if (typeof list === "string") {
    try {
      list = JSON.parse(list);
    } catch {
      return [];
    }
  }
  if (!Array.isArray(list)) return [];
  return list.map((item) => {
    const field = (item || {}) as Record<string, unknown>;
    const id = String(field.id ?? field.name ?? "");
    return {
      id,
      name: String(field.name ?? id),
      label: String(field.label ?? id),
      type: (field.type as ParamSchemaField["type"]) || "text",
      default:
        field.default !== undefined
          ? (field.default as number | string | boolean)
          : "",
      options: Array.isArray(field.options)
        ? field.options.map((o) => String(o))
        : undefined,
      min: typeof field.min === "number" ? field.min : undefined,
      max: typeof field.max === "number" ? field.max : undefined,
      step: typeof field.step === "number" ? field.step : undefined,
    };
  });
}

function normalizePlugin(
  raw: Record<string, unknown>,
  inferredType?: "screener" | "execution"
): PluginCapability {
  const schema = parseParamSchema(raw.param_schema ?? raw.paramSchema);
  const typeValue = String(
    raw.type ?? inferredType ?? "screener"
  ).toLowerCase();
  const id = String(raw.id || raw.name || "").trim();
  const name = String(raw.name || raw.display_name || id).trim();
  return {
    id,
    name,
    display_name:
      typeof raw.display_name === "string" ? raw.display_name : name,
    type: typeValue,
    regime: typeof raw.regime === "string" ? raw.regime : undefined,
    max_slots: typeof raw.max_slots === "number" ? raw.max_slots : undefined,
    description:
      typeof raw.description === "string" ? raw.description : undefined,
    icon: typeof raw.icon === "string" ? raw.icon : undefined,
    param_schema: schema,
    paramSchema: schema,
    file_path: typeof raw.file_path === "string" ? raw.file_path : undefined,
  };
}

export function normalizeCapabilitiesPayload(
  raw: unknown
): NormalizedCapabilities {
  const screeners: PluginCapability[] = [];
  const executions: PluginCapability[] = [];

  const pushItem = (
    item: unknown,
    inferredType?: "screener" | "execution"
  ) => {
    if (!item || typeof item !== "object") return;
    const cap = normalizePlugin(
      item as Record<string, unknown>,
      inferredType
    );
    if (!cap.id) return;
    if (cap.type === "execution") {
      executions.push(cap);
    } else {
      screeners.push(cap);
    }
  };

  if (Array.isArray(raw)) {
    raw.forEach((item) => pushItem(item));
  } else if (raw && typeof raw === "object") {
    const obj = raw as Record<string, unknown>;
    if (Array.isArray(obj.screeners)) {
      obj.screeners.forEach((item) => pushItem(item, "screener"));
    }
    if (Array.isArray(obj.executions)) {
      obj.executions.forEach((item) => pushItem(item, "execution"));
    }
    const listCandidate =
      obj.strategies ?? obj.plugins ?? obj.capabilities ?? null;
    if (Array.isArray(listCandidate)) {
      listCandidate.forEach((item) => pushItem(item));
    } else if (
      obj.capabilities &&
      typeof obj.capabilities === "object" &&
      !Array.isArray(obj.capabilities)
    ) {
      const nested = normalizeCapabilitiesPayload(obj.capabilities);
      nested.screeners.forEach((s) => {
        if (!screeners.some((existing) => existing.id === s.id)) {
          screeners.push(s);
        }
      });
      nested.executions.forEach((e) => {
        if (!executions.some((existing) => existing.id === e.id)) {
          executions.push(e);
        }
      });
    }
  }

  return {
    screeners,
    executions,
    all: [...screeners, ...executions],
  };
}

export const ApiService = {
  async getCapabilities(): Promise<NormalizedCapabilities> {
    const raw = await requestJson<unknown>("/capabilities");
    return normalizeCapabilitiesPayload(raw);
  },

  async getSymbols(): Promise<string[]> {
    const cleanSymbols = (items: unknown[]): string[] => {
      const cleaned = items
        .filter((s) => s !== null && s !== undefined)
        .map((s) => String(s).trim())
        .filter(Boolean);
      return cleaned.length > 0 ? cleaned : ["ALL"];
    };

    const data = await requestJson<unknown>("/symbols");
    if (Array.isArray(data)) {
      return cleanSymbols(data);
    }
    if (data && typeof data === "object") {
      const syms = (data as Record<string, unknown>).symbols;
      if (Array.isArray(syms)) {
        return cleanSymbols(syms);
      }
    }
    return ["ALL"];
  },

  async runBacktest(
    payload: BacktestRequest,
    onProgress?: (
      logs: string[],
      meta?: { progress: number; stage: string; status: string }
    ) => void,
    signal?: AbortSignal
  ): Promise<BacktestResult> {
    const initResp = await requestJson<{ status: string; taskId: string }>(
      "/backtest",
      {
        method: "POST",
        body: JSON.stringify(payload),
        signal,
      }
    );

    const taskId = initResp.taskId;
    if (!taskId) {
      throw new Error("Backtest endpoint did not return taskId");
    }

    return new Promise<BacktestResult>((resolve, reject) => {
      let stopped = false;
      let isPolling = false;
      let intervalId: ReturnType<typeof setTimeout> | undefined;

      const cleanup = () => {
        if (intervalId !== undefined) {
          clearTimeout(intervalId);
          intervalId = undefined;
        }
        if (signal) {
          signal.removeEventListener("abort", onAbort);
        }
      };

      const onAbort = () => {
        if (stopped) return;
        stopped = true;
        cleanup();
        reject(new DOMException("Backtest polling aborted", "AbortError"));
      };

      if (signal) {
        if (signal.aborted) {
          onAbort();
          return;
        }
        signal.addEventListener("abort", onAbort, { once: true });
      }

      const scheduleNext = () => {
        if (stopped || signal?.aborted) return;
        intervalId = setTimeout(() => {
          void poll();
        }, 350);
      };

      const poll = async () => {
        if (stopped || signal?.aborted || isPolling) return;
        isPolling = true;
        try {
          const progress = await requestJson<TaskProgressResponse>(
            `/tasks/progress?taskId=${encodeURIComponent(taskId)}`,
            { signal }
          );

          if (stopped || signal?.aborted) return;

          if (onProgress && Array.isArray(progress.logs)) {
            onProgress(progress.logs, {
              progress:
                typeof progress.progress === "number" ? progress.progress : 0,
              stage: progress.stage || "",
              status: progress.status,
            });
          }

          if (progress.status === "completed") {
            stopped = true;
            cleanup();
            resolve(
              progress.result || {
                bars: [],
                benchmark_bars: [],
                trades: [],
                equity_curve: [],
                metrics: null,
                logs: progress.logs || [],
              }
            );
          } else if (progress.status === "error") {
            stopped = true;
            cleanup();
            reject(
              buildApiError(
                500,
                progress.error || "Backtest task failed",
                progress
              )
            );
          } else {
            scheduleNext();
          }
        } catch (err) {
          if (stopped) return;
          stopped = true;
          cleanup();
          reject(err);
        } finally {
          isPolling = false;
        }
      };

      void poll();
    });
  },

  async reloadPlugins(): Promise<PluginsReloadResponse> {
    return requestJson<PluginsReloadResponse>("/plugins/reload", {
      method: "POST",
    });
  },

  async syncData(payload: DataSyncRequest): Promise<DataSyncResponse> {
    return requestJson<DataSyncResponse>("/data/sync", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  async getDataRange(symbol?: string): Promise<DataDateRangeResponse> {
    const query =
      symbol && symbol.trim()
        ? `?symbol=${encodeURIComponent(symbol.trim())}`
        : "";
    return requestJson<DataDateRangeResponse>(`/data/range${query}`);
  },

  async getStrategyContent(filename: string): Promise<string> {
    const data = await requestJson<{ content?: string }>(
      `/strategies/content?filename=${encodeURIComponent(filename)}`
    );
    return data.content ?? "";
  },

  async saveAndReloadStrategy(
    filename: string,
    content: string
  ): Promise<boolean> {
    await requestJson<{ status?: string }>("/strategies/save", {
      method: "POST",
      body: JSON.stringify({ filename, content }),
    });
    return true;
  },

  async generateStrategy(
    payload: AiGenerateRequest
  ): Promise<AiGenerateResponse> {
    return requestJson<AiGenerateResponse>("/ai/generate", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  async diagnoseBacktest(
    payload: AiDiagnoseRequest
  ): Promise<AiDiagnoseResponse> {
    return requestJson<AiDiagnoseResponse>("/ai/diagnose", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  async getLiveOverview(): Promise<LiveOverviewResponse> {
    return requestJson<LiveOverviewResponse>("/live/overview");
  },

  async deployToPi(payload: DeployRequest): Promise<DeployResponse> {
    return requestJson<DeployResponse>("/deploy", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  async getSettings(): Promise<import("@/types/api").RuntimeSettings> {
    return requestJson<import("@/types/api").RuntimeSettings>("/settings");
  },

  async saveSettings(
    payload: import("@/types/api").SettingsUpdateRequest
  ): Promise<import("@/types/api").RuntimeSettings> {
    return requestJson<import("@/types/api").RuntimeSettings>("/settings", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  async testAiConnection(
    payload: import("@/types/api").TestAiConnectionRequest
  ): Promise<import("@/types/api").TestAiConnectionResponse> {
    return requestJson<import("@/types/api").TestAiConnectionResponse>(
      "/settings/test-ai",
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    );
  },
};

export const BacktestService = ApiService;

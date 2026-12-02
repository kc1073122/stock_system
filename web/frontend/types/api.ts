import type { BacktestResult } from "./backtest";

export type ParamFieldType =
  | "number"
  | "text"
  | "input"
  | "string"
  | "checkbox"
  | "boolean"
  | "select";

export interface ParamSchemaField {
  id: string;
  name?: string;
  label: string;
  type: ParamFieldType;
  default: number | string | boolean;
  options?: string[];
  min?: number;
  max?: number;
  step?: number;
}

export interface PluginCapability {
  id: string;
  name: string;
  display_name?: string;
  type: "screener" | "execution" | string;
  regime?: string;
  max_slots?: number;
  description?: string;
  icon?: string;
  param_schema: ParamSchemaField[];
  paramSchema?: ParamSchemaField[];
  file_path?: string;
}

export interface NormalizedCapabilities {
  screeners: PluginCapability[];
  executions: PluginCapability[];
  all: PluginCapability[];
}

export interface BacktestRequest {
  symbol: string;
  screener_id: string;
  execution_id: string;
  strategy_id?: string;
  start_date?: string;
  end_date?: string;
  initial_capital: number;
  min_broker_fee: number;
  screener_params?: Record<string, unknown>;
  execution_params?: Record<string, unknown>;
  params?: Record<string, unknown>;
  auto_backfill?: boolean;
}

export interface DataDateRangeResponse {
  min_date: string | null;
  max_date: string | null;
  total_dates: number;
  symbol_min_date: string | null;
  symbol_max_date: string | null;
  symbol_dates: number;
}

export interface TaskProgressResponse {
  status: "running" | "completed" | "error" | string;
  progress?: number;
  stage?: string;
  logs: string[];
  result?: BacktestResult;
  error?: string;
}

export interface LiveTaskProgress {
  active: boolean;
  progress: number | null;
  stage: string;
}

export interface DataSyncRequest {
  action: "pi_sync" | "backfill";
  start_date?: string;
  end_date?: string;
  symbol?: string;
  skip_existing?: boolean;
}

export interface DataSyncResponse {
  status: string;
  message?: string;
  rows?: number;
  synced_at?: string;
  [key: string]: unknown;
}

export interface PluginsReloadResponse {
  status: string;
  plugins_dir?: string;
  screeners?: string[];
  executions?: string[];
  errors?: string[];
}

export interface StrategyContentResponse {
  status?: string;
  filename: string;
  content: string;
}

export interface AiGenerateRequest {
  prompt: string;
  layer: "screener" | "execution";
}

export interface AiValidationResult {
  passed: boolean;
  attempts: number;
  smoke_test_summary: string | Record<string, unknown>;
  errors: string[];
}

export interface AiGenerateResponse {
  status: string;
  code: string;
  filename_suggestion: string;
  summary: string;
  validation: AiValidationResult;
}

export interface AiDiagnoseRequest {
  backtest_result: BacktestResult | Record<string, unknown>;
  strategy_code?: string;
  execution_code?: string;
  screener_id?: string;
  execution_id?: string;
}

export interface AiDiagnoseResponse {
  status: string;
  diagnosis: string;
  recommendations: string[];
  suggested_params?: Record<string, unknown>;
  suggested_code?: string;
}

export interface LiveAccountSummary {
  available_cash?: number;
  committed_cash?: number;
  free_cash?: number;
  total_equity?: number;
  equity?: number;
  cash?: number;
  open_slots?: number;
  max_slots?: number;
  [key: string]: unknown;
}

export interface LivePosition {
  id?: number;
  stock_id?: string;
  symbol?: string;
  status?: string;
  strategy_type?: string;
  entry_date?: string;
  entry_price?: number;
  live_price?: number;
  stop_loss_price?: number;
  order_lots?: number;
  unrealized_pnl?: number;
  return_pct?: number;
  reason?: string;
  [key: string]: unknown;
}

export interface LiveQueueOrder {
  id?: number;
  stock_id?: string;
  symbol?: string;
  status?: string;
  strategy_type?: string;
  trigger_date?: string;
  ref_price?: number;
  stop_loss_price?: number;
  order_lots?: number;
  reason?: string;
  [key: string]: unknown;
}

export interface LiveOverviewResponse {
  status?: string;
  error?: string;
  account: LiveAccountSummary;
  positions: LivePosition[];
  queue: LiveQueueOrder[];
  stats: Record<string, unknown>;
}

export interface DeployRequest {
  screener_ids: string[];
  execution_id: string;
  dry_run: boolean;
  force_restart: boolean;
}

export interface DeployResponse {
  status: string;
  dry_run?: boolean;
  message?: string;
  backup_dir?: string;
  files?: string[];
  synced_files?: string[];
  manifest?: Record<string, unknown>;
  pytest_passed?: boolean;
  health_ok?: boolean;
  rolled_back?: boolean;
  trading_hours_blocked?: boolean;
  warning?: string;
}

export type AiProvider =
  | "gemini"
  | "openai"
  | "anthropic"
  | "ollama"
  | "openai_compatible";

export interface RuntimeSettings {
  ai_provider: AiProvider;
  ai_model: string;
  ai_base_url: string;
  has_ai_api_key: boolean;
  ai_api_key_preview: string;
  has_discord_webhook: boolean;
  discord_webhook_url_preview: string;
  initial_capital: number;
  max_positions: number;
  risk_per_trade_pct: number;
  remote_deploy_enabled: boolean;
  pi_host: string;
  pi_user: string;
  pi_stock_dir: string;
  settings_file: string;
}

export interface SettingsUpdateRequest {
  ai_provider?: AiProvider;
  ai_api_key?: string;
  ai_model?: string;
  ai_base_url?: string;
  discord_webhook_url?: string;
  initial_capital?: number;
  max_positions?: number;
  risk_per_trade_pct?: number;
  remote_deploy_enabled?: boolean;
  pi_host?: string;
  pi_user?: string;
  pi_stock_dir?: string;
}

export interface TestAiConnectionRequest {
  ai_provider?: AiProvider;
  ai_api_key?: string;
  ai_model?: string;
  ai_base_url?: string;
}

export interface TestAiConnectionResponse {
  status: string;
  provider: string;
  model: string;
  reply: string;
}

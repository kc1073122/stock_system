"use client";

import React, { useEffect, useState } from "react";
import { ApiService } from "@/services/api";
import type { AiProvider, RuntimeSettings } from "@/types/api";

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  settings: RuntimeSettings | null;
  onSaved: (updated: RuntimeSettings) => void;
}

const PROVIDER_META: Record<
  AiProvider,
  { label: string; defaultModel: string; defaultBaseUrl: string; needsKey: boolean; hint: string }
> = {
  gemini: {
    label: "Google Gemini",
    defaultModel: "gemini-2.5-flash",
    defaultBaseUrl: "",
    needsKey: true,
    hint: "Uses Google AI Studio API key (gemini-2.5-flash / gemini-2.5-pro).",
  },
  openai: {
    label: "OpenAI",
    defaultModel: "gpt-4o-mini",
    defaultBaseUrl: "https://api.openai.com/v1",
    needsKey: true,
    hint: "Uses standard OpenAI Chat Completions API (gpt-4o, gpt-4o-mini, o3-mini).",
  },
  anthropic: {
    label: "Anthropic Claude",
    defaultModel: "claude-3-5-sonnet-latest",
    defaultBaseUrl: "https://api.anthropic.com/v1",
    needsKey: true,
    hint: "Uses Anthropic Messages API (claude-3-5-sonnet-latest, claude-3-7-sonnet-latest).",
  },
  ollama: {
    label: "Ollama (Local LLM)",
    defaultModel: "qwen2.5-coder:14b",
    defaultBaseUrl: "http://host.docker.internal:11434",
    needsKey: false,
    hint: "No API key needed. In Docker, use http://host.docker.internal:11434 to reach host Ollama.",
  },
  openai_compatible: {
    label: "OpenAI-Compatible (vLLM / LM Studio / DeepSeek / OpenRouter)",
    defaultModel: "deepseek-chat",
    defaultBaseUrl: "https://api.deepseek.com/v1",
    needsKey: false,
    hint: "Any server exposing /v1/chat/completions.",
  },
};

export default function SettingsModal({
  isOpen,
  onClose,
  settings,
  onSaved,
}: SettingsModalProps) {
  const [aiProvider, setAiProvider] = useState<AiProvider>("gemini");
  const [aiModel, setAiModel] = useState("gemini-2.5-flash");
  const [aiApiKey, setAiApiKey] = useState("");
  const [aiBaseUrl, setAiBaseUrl] = useState("");
  const [discordWebhook, setDiscordWebhook] = useState("");
  const [initialCapital, setInitialCapital] = useState(1000000);
  const [maxPositions, setMaxPositions] = useState(5);
  const [riskPerTradePct, setRiskPerTradePct] = useState(0.015);
  const [remoteDeployEnabled, setRemoteDeployEnabled] = useState(false);
  const [piHost, setPiHost] = useState("");
  const [piUser, setPiUser] = useState("");
  const [piStockDir, setPiStockDir] = useState("");

  const [isSaving, setIsSaving] = useState(false);
  const [isTesting, setIsTesting] = useState(false);
  const [statusMsg, setStatusMsg] = useState<{ type: "ok" | "err"; text: string } | null>(null);

  useEffect(() => {
    if (!isOpen || !settings) return;
    setAiProvider(settings.ai_provider || "gemini");
    setAiModel(settings.ai_model || PROVIDER_META[settings.ai_provider || "gemini"].defaultModel);
    setAiBaseUrl(settings.ai_base_url || "");
    setAiApiKey("");
    setDiscordWebhook("");
    setInitialCapital(settings.initial_capital || 1000000);
    setMaxPositions(settings.max_positions || 5);
    setRiskPerTradePct(settings.risk_per_trade_pct || 0.015);
    setRemoteDeployEnabled(Boolean(settings.remote_deploy_enabled));
    setPiHost(settings.pi_host || "");
    setPiUser(settings.pi_user || "");
    setPiStockDir(settings.pi_stock_dir || "");
    setStatusMsg(null);
  }, [isOpen, settings]);

  if (!isOpen) return null;

  const meta = PROVIDER_META[aiProvider] || PROVIDER_META.gemini;

  const handleProviderChange = (next: AiProvider) => {
    setAiProvider(next);
    setAiModel(PROVIDER_META[next].defaultModel);
    setAiBaseUrl(PROVIDER_META[next].defaultBaseUrl);
    setStatusMsg(null);
  };

  const handleTestAi = async () => {
    setIsTesting(true);
    setStatusMsg(null);
    try {
      const res = await ApiService.testAiConnection({
        ai_provider: aiProvider,
        ai_api_key: aiApiKey.trim() || undefined,
        ai_model: aiModel.trim() || undefined,
        ai_base_url: aiBaseUrl.trim() || undefined,
      });
      setStatusMsg({
        type: "ok",
        text: `Connected to ${res.provider} (${res.model}): "${res.reply}"`,
      });
    } catch (err) {
      setStatusMsg({
        type: "err",
        text: err instanceof Error ? err.message : "AI connection test failed",
      });
    } finally {
      setIsTesting(false);
    }
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsSaving(true);
    setStatusMsg(null);
    try {
      const updated = await ApiService.saveSettings({
        ai_provider: aiProvider,
        ai_model: aiModel.trim(),
        ai_base_url: aiBaseUrl.trim(),
        ...(aiApiKey.trim() ? { ai_api_key: aiApiKey.trim() } : {}),
        ...(discordWebhook.trim() ? { discord_webhook_url: discordWebhook.trim() } : {}),
        initial_capital: Number(initialCapital),
        max_positions: Number(maxPositions),
        risk_per_trade_pct: Number(riskPerTradePct),
        remote_deploy_enabled: remoteDeployEnabled,
        pi_host: piHost.trim(),
        pi_user: piUser.trim(),
        pi_stock_dir: piStockDir.trim(),
      });
      onSaved(updated);
      setStatusMsg({ type: "ok", text: "Settings saved & applied immediately (no restart required)." });
      setAiApiKey("");
      setDiscordWebhook("");
    } catch (err) {
      setStatusMsg({
        type: "err",
        text: err instanceof Error ? err.message : "Failed to save settings",
      });
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-xs p-4">
      <div className="w-full max-w-2xl max-h-[90vh] overflow-y-auto rounded-xl border border-slate-700 bg-slate-900 shadow-2xl">
        <div className="sticky top-0 z-10 flex items-center justify-between border-b border-slate-800 bg-slate-900/95 px-6 py-4 backdrop-blur-xs">
          <div>
            <h2 className="text-base font-bold text-slate-100">⚙️ System Settings</h2>
            <p className="text-xs text-slate-400">
              Saved to <code className="text-slate-300">data/user_settings.json</code> — no <code className="text-slate-300">.env</code> editing or container restart needed.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-700 px-2.5 py-1 text-xs text-slate-300 hover:bg-slate-800"
          >
            ✕ Close
          </button>
        </div>

        <form onSubmit={(e) => void handleSave(e)} className="space-y-6 p-6 text-xs">
          {/* AI Copilot Provider */}
          <section className="space-y-3 rounded-lg border border-slate-800 bg-slate-950/60 p-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-indigo-300">AI Copilot Provider</h3>
              <button
                type="button"
                disabled={isTesting}
                onClick={() => void handleTestAi()}
                className="rounded border border-indigo-500/50 bg-indigo-600/20 px-3 py-1 font-semibold text-indigo-200 hover:bg-indigo-600/35 disabled:opacity-50"
              >
                {isTesting ? "Testing..." : "Test AI Connection"}
              </button>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-slate-400">Provider</label>
                <select
                  value={aiProvider}
                  onChange={(e) => handleProviderChange(e.target.value as AiProvider)}
                  className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-slate-100"
                >
                  {(Object.keys(PROVIDER_META) as AiProvider[]).map((k) => (
                    <option key={k} value={k}>
                      {PROVIDER_META[k].label}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Model</label>
                <input
                  type="text"
                  value={aiModel}
                  onChange={(e) => setAiModel(e.target.value)}
                  placeholder={meta.defaultModel}
                  className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-slate-100"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-slate-400">
                  API Key{" "}
                  {settings?.has_ai_api_key && (
                    <span className="text-emerald-400">
                      (Current: {settings.ai_api_key_preview})
                    </span>
                  )}
                </label>
                <input
                  type="password"
                  value={aiApiKey}
                  onChange={(e) => setAiApiKey(e.target.value)}
                  placeholder={
                    meta.needsKey
                      ? settings?.has_ai_api_key
                        ? "Leave blank to keep existing key"
                        : "Paste API key..."
                      : "Optional"
                  }
                  className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Base URL (optional)</label>
                <input
                  type="text"
                  value={aiBaseUrl}
                  onChange={(e) => setAiBaseUrl(e.target.value)}
                  placeholder={meta.defaultBaseUrl || "Provider default"}
                  className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-slate-100"
                />
              </div>
            </div>
            <p className="text-[11px] text-slate-400">{meta.hint}</p>
          </section>

          {/* Trading Defaults */}
          <section className="space-y-3 rounded-lg border border-slate-800 bg-slate-950/60 p-4">
            <h3 className="text-sm font-semibold text-emerald-300">Default Backtest &amp; Risk Parameters</h3>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div>
                <label className="mb-1 block text-slate-400">Initial Capital (TWD)</label>
                <input
                  type="number"
                  min={10000}
                  step={10000}
                  value={initialCapital}
                  onChange={(e) => setInitialCapital(Number(e.target.value))}
                  className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Max Positions</label>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={maxPositions}
                  onChange={(e) => setMaxPositions(Number(e.target.value))}
                  className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Risk Per Trade (e.g. 0.015 = 1.5%)</label>
                <input
                  type="number"
                  min={0.001}
                  max={0.2}
                  step={0.001}
                  value={riskPerTradePct}
                  onChange={(e) => setRiskPerTradePct(Number(e.target.value))}
                  className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-slate-100"
                />
              </div>
            </div>
          </section>

          {/* Optional Notifications & Remote Deploy */}
          <section className="space-y-3 rounded-lg border border-slate-800 bg-slate-950/60 p-4">
            <h3 className="text-sm font-semibold text-slate-200">Optional Integrations</h3>
            <div>
              <label className="mb-1 block text-slate-400">
                Discord Webhook URL{" "}
                {settings?.has_discord_webhook && (
                  <span className="text-emerald-400">
                    (Configured: {settings.discord_webhook_url_preview})
                  </span>
                )}
              </label>
              <input
                type="password"
                value={discordWebhook}
                onChange={(e) => setDiscordWebhook(e.target.value)}
                placeholder="Optional: https://discord.com/api/webhooks/..."
                className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-slate-100"
              />
            </div>

            <label className="flex items-center gap-2 pt-1 text-slate-200 cursor-pointer">
              <input
                type="checkbox"
                checked={remoteDeployEnabled}
                onChange={(e) => setRemoteDeployEnabled(e.target.checked)}
                className="rounded border-slate-600 bg-slate-900 text-indigo-500"
              />
              <span>Enable Remote Host / Raspberry Pi SSH Deploy Tab (Optional)</span>
            </label>

            {remoteDeployEnabled && (
              <div className="grid grid-cols-1 gap-3 pt-1 sm:grid-cols-3">
                <div>
                  <label className="mb-1 block text-slate-400">Remote Host / IP</label>
                  <input
                    type="text"
                    value={piHost}
                    onChange={(e) => setPiHost(e.target.value)}
                    placeholder="e.g. 192.168.1.50"
                    className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-slate-100"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">SSH User</label>
                  <input
                    type="text"
                    value={piUser}
                    onChange={(e) => setPiUser(e.target.value)}
                    placeholder="e.g. bot"
                    className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-slate-100"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">Remote Stock Dir</label>
                  <input
                    type="text"
                    value={piStockDir}
                    onChange={(e) => setPiStockDir(e.target.value)}
                    placeholder="/opt/quant_system"
                    className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-slate-100"
                  />
                </div>
              </div>
            )}
          </section>

          {statusMsg && (
            <div
              className={`rounded-lg border px-3 py-2 text-xs ${
                statusMsg.type === "ok"
                  ? "border-emerald-700 bg-emerald-950/50 text-emerald-200"
                  : "border-rose-700 bg-rose-950/50 text-rose-200"
              }`}
            >
              {statusMsg.text}
            </div>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-700 px-4 py-2 text-slate-300 hover:bg-slate-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={isSaving}
              className="rounded-lg bg-emerald-600 px-5 py-2 font-bold text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              {isSaving ? "Saving..." : "Save Settings"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

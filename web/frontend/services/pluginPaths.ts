import type { PluginCapability } from "@/types/api";

export type PluginLayer = "screener" | "execution";

const VALID_PLUGIN_PATH_RE =
  /^(screeners|executions)\/[A-Za-z0-9][A-Za-z0-9_-]*\.py$/;

export type PluginPathValidation =
  | { valid: true; path: string }
  | { valid: false; error: string };

/**
 * Extract a safe `screeners/<name>.py` or `executions/<name>.py` relative path
 * from a backend absolute or relative `file_path`.
 */
export function extractRelativePluginPath(filePath?: string): string | null {
  if (!filePath) return null;
  const trimmed = filePath.trim();
  if (!trimmed || trimmed.includes("..") || /%2e/i.test(trimmed)) {
    return null;
  }

  const norm = trimmed.replace(/\\/g, "/");
  const idx = norm.lastIndexOf("/plugins/");
  const candidate =
    idx >= 0
      ? norm.slice(idx + "/plugins/".length)
      : norm.replace(/^(?:\.\/|\/)+/, "");

  if (
    candidate.endsWith("/__init__.py") ||
    !VALID_PLUGIN_PATH_RE.test(candidate)
  ) {
    return null;
  }
  return candidate;
}

/**
 * Validate and normalize a user-provided plugin path before sending to `/api/strategies/save`.
 * Rejects path traversal (`..`, `%2e`, `\`), `__init__.py`, nested subdirs, empty stems,
 * invalid directories, and any existing non-`.py` extension.
 */
export function validatePluginPath(
  raw: string,
  defaultLayer?: PluginLayer
): PluginPathValidation {
  const trimmed = raw.trim();
  if (!trimmed) {
    return {
      valid: false,
      error: "Filename cannot be empty",
    };
  }

  if (
    trimmed.includes("..") ||
    /%2e/i.test(trimmed) ||
    trimmed.includes("\\")
  ) {
    return {
      valid: false,
      error: "Invalid plugin path: traversal or backslashes are not allowed",
    };
  }

  let candidate = trimmed.replace(/^(?:\.\/|\/)+/, "");
  if (!candidate) {
    return {
      valid: false,
      error: "Filename cannot be empty",
    };
  }

  if (!candidate.includes("/")) {
    if (!defaultLayer) {
      return {
        valid: false,
        error:
          "Filename must be under screeners/<name>.py or executions/<name>.py",
      };
    }
    candidate = `${defaultLayer === "execution" ? "executions" : "screeners"}/${candidate}`;
  }

  const parts = candidate.split("/");
  if (parts.length !== 2) {
    return {
      valid: false,
      error:
        "Nested subdirectories are not allowed; use screeners/<name>.py or executions/<name>.py",
    };
  }

  const [dir, rawBase] = parts;
  if (dir !== "screeners" && dir !== "executions") {
    return {
      valid: false,
      error: "Directory must be screeners/ or executions/",
    };
  }

  if (!rawBase || rawBase.startsWith(".")) {
    return {
      valid: false,
      error: "Plugin filename stem cannot be empty",
    };
  }

  let base = rawBase;
  if (base.includes(".")) {
    if (!base.endsWith(".py")) {
      return {
        valid: false,
        error: "Only .py Python plugin files are allowed",
      };
    }
  } else {
    base = `${base}.py`;
  }

  const normalized = `${dir}/${base}`;
  if (base === "__init__.py") {
    return {
      valid: false,
      error: "__init__.py cannot be overwritten",
    };
  }

  if (!VALID_PLUGIN_PATH_RE.test(normalized)) {
    return {
      valid: false,
      error:
        "Filename must match screeners/<name>.py or executions/<name>.py using alphanumeric, underscore, or hyphen characters",
    };
  }

  return { valid: true, path: normalized };
}

/**
 * Resolve a plugin's relative path consistently from `file_path` or its ID.
 */
export function resolvePluginPath(
  plugin: Pick<PluginCapability, "id" | "file_path"> | undefined,
  layer: PluginLayer,
  fallbackId?: string
): string {
  const extracted = extractRelativePluginPath(plugin?.file_path);
  if (extracted) return extracted;

  const rawId = (
    plugin?.id ||
    fallbackId ||
    (layer === "execution" ? "default_atr" : "momentum")
  )
    .trim()
    .toLowerCase();

  return layer === "execution"
    ? `executions/${rawId}_exec.py`
    : `screeners/${rawId}.py`;
}

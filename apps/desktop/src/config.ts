import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import type { ReasoningEffort } from "@openspacedive/core";

export interface DesktopConfig {
  deepseekApiKey: string;
  deepseekBaseUrl: string;
  deepseekModel: string;
  reasoningEffort: ReasoningEffort | undefined;
  dashscopeApiKey: string;
  dashscopeWsUrl: string;
  qwenRealtimeModel: string;
  qwenVoice: string;
  realInput: boolean;
  fps: number;
  maxEdge: number;
  singleShotMaxEdge: number;
  jpegQuality: number;
  pipelineDepth: number;
  targetTickMs: number;
  recordOverlay: boolean;
}

function parseDotEnv(filePath: string): Record<string, string> {
  if (!existsSync(filePath)) return {};
  const out: Record<string, string> = {};
  const lines = readFileSync(filePath, "utf8").split(/\r?\n/);
  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const eq = line.indexOf("=");
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    let val = line.slice(eq + 1).trim();
    if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
      val = val.slice(1, -1);
    }
    out[key] = val;
  }
  return out;
}

export function loadConfig(repoRoot: string, defaultRealInput = false): DesktopConfig {
  const userEnv = parseDotEnv(join(homedir(), ".config", "openspacedive", ".env"));
  const repoEnv = parseDotEnv(join(repoRoot, ".env"));
  const get = (k: string, fallback = ""): string =>
    process.env[k] ?? userEnv[k] ?? repoEnv[k] ?? fallback;
  const num = (k: string, fallback: number, min: number, max: number): number => {
    const v = Number(get(k, String(fallback)));
    if (!Number.isFinite(v)) return fallback;
    return Math.max(min, Math.min(max, Math.round(v)));
  };

  const model = get("DEEPSEEK_MODEL", "deepseek-flash");
  const effortRaw = get("OSD_REASONING_EFFORT", "").toLowerCase();
  const disableRaw = get("OSD_DISABLE_THINKING", "");
  const validEfforts = new Set<ReasoningEffort>(["none", "minimal", "low", "medium", "high"]);
  let reasoningEffort: ReasoningEffort | undefined;
  if (validEfforts.has(effortRaw as ReasoningEffort)) {
    reasoningEffort = effortRaw as ReasoningEffort;
  } else if (disableRaw === "1") {
    reasoningEffort = "none";
  } else if (/deepseek/i.test(model)) {
    reasoningEffort = "low";
  }
  return {
    deepseekApiKey: get("DEEPSEEK_API_KEY"),
    deepseekBaseUrl: get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
    deepseekModel: model,
    reasoningEffort,
    dashscopeApiKey: get("DASHSCOPE_API_KEY"),
    dashscopeWsUrl: get("DASHSCOPE_WS_URL", "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"),
    qwenRealtimeModel: get("QWEN_REALTIME_MODEL", "qwen3.8-omni-flash-realtime"),
    qwenVoice: get("QWEN_VOICE", "Serena"),
    realInput: get("OSD_REAL_INPUT", defaultRealInput ? "1" : "0") === "1",
    fps: num("OSD_FPS", 15, 1, 60),
    maxEdge: num("OSD_MAX_EDGE", 768, 544, 2560),
    singleShotMaxEdge: num("OSD_SINGLE_SHOT_MAX_EDGE", 1280, 544, 2560),
    jpegQuality: num("OSD_JPEG_QUALITY", 60, 30, 95),
    pipelineDepth: num("OSD_PIPELINE_DEPTH", 3, 1, 4),
    targetTickMs: num("OSD_TARGET_TICK_MS", 440, 150, 2000),
    recordOverlay: get("OSD_RECORD_OVERLAY", "0") === "1",
  };
}

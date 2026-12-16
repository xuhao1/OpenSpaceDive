import { appendFileSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { BrowserWindow, app, globalShortcut, ipcMain, screen, shell, systemPreferences } from "electron";
import WebSocket from "ws";
import {
  OpenAICompatibleVisionProvider,
  QwenRealtimeClient,
  SessionActor,
  redactSecrets,
  type DriverAction,
  type DriverClient,
  type DriverResponse,
  type OverlayCue,
  type WatchSpec,
  type WebSocketLike,
} from "@openspacedive/core";
import { loadConfig } from "./config.js";
import { DriverProcess } from "./driver-process.js";
import { FrameReader } from "./frame-reader.js";
import { detectEnvironmentHint, openAppViaOs, openUrlViaOs } from "./system-actions.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, "..", "..", "..");

let hudWindow: BrowserWindow | null = null;
let hudIgnoringMouse = true;
let driver: DriverProcess | null = null;
let session: SessionActor | null = null;
let qwen: QwenRealtimeClient | null = null;
let frameReader: FrameReader | null = null;
let lastFrameSize = { width: 1280, height: 720 };
let driverFrameSize = { width: 1280, height: 720 };
let traceFilePath: string | null = null;

function resolveDriverBinary(): string {
  const exe = process.platform === "win32" ? "openspacedive-driver.exe" : "openspacedive-driver";
  const bundled = resolve(process.resourcesPath, "..", "Helpers", exe);
  if (existsSync(bundled)) return bundled;
  const release = join(repoRoot, "driver", "target", "release", exe);
  if (existsSync(release)) return release;
  return join(repoRoot, "driver", "target", "debug", exe);
}

function initTraceFile(): string {
  const dir = app.isPackaged ? join(app.getPath("userData"), "runs") : join(repoRoot, "runs");
  mkdirSync(dir, { recursive: true });
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  return join(dir, `session-${stamp}.jsonl`);
}

function appendTrace(obj: unknown): void {
  if (!traceFilePath) return;
  try {
    appendFileSync(traceFilePath, JSON.stringify(obj) + "\n", "utf8");
  } catch {
    // ignore trace disk write errors
  }
}

/**
 * Maps coordinates from downscaled screenshot pixels (`lastFrameSize`) to the OS input space:
 * - macOS CGEventPost expects logical display points (`bounds.width x bounds.height`).
 * - Windows SendInput (ABSOLUTE | VIRTUALDESK) expects physical pixels (`bounds * scaleFactor`).
 */
function frameToInputPoint(x: number, y: number): { x: number; y: number } {
  const d = screen.getPrimaryDisplay();
  const mult = process.platform === "win32" ? d.scaleFactor : 1;
  const targetW = d.bounds.width * mult;
  const targetH = d.bounds.height * mult;
  const ox = d.bounds.x * mult;
  const oy = d.bounds.y * mult;
  return {
    x: ox + (x / Math.max(1, lastFrameSize.width)) * targetW,
    y: oy + (y / Math.max(1, lastFrameSize.height)) * targetH,
  };
}

function frameToOverlayPoint(x: number, y: number): { x: number; y: number } {
  const d = screen.getPrimaryDisplay();
  return {
    x: (x / Math.max(1, lastFrameSize.width)) * d.bounds.width,
    y: (y / Math.max(1, lastFrameSize.height)) * d.bounds.height,
  };
}

function scaleAction(action: DriverAction): DriverAction {
  switch (action.kind) {
    case "move_to": {
      const p = frameToInputPoint(action.x, action.y);
      return { ...action, x: p.x, y: p.y };
    }
    case "click":
    case "mouse_down":
    case "mouse_up":
    case "scroll": {
      if (action.x === undefined || action.y === undefined) return action;
      const p = frameToInputPoint(action.x, action.y);
      return { ...action, x: p.x, y: p.y };
    }
    case "drag_to": {
      const a = frameToInputPoint(action.x1, action.y1);
      const b = frameToInputPoint(action.x2, action.y2);
      return { ...action, x1: a.x, y1: a.y, x2: b.x, y2: b.y };
    }
    default:
      return action;
  }
}

function scaleCue(cue: OverlayCue): OverlayCue {
  switch (cue.kind) {
    case "candidate":
    case "confirmed":
    case "click_pulse": {
      const p = frameToOverlayPoint(cue.x, cue.y);
      return { ...cue, x: p.x, y: p.y };
    }
    case "watch_roi": {
      const a = frameToOverlayPoint(cue.roi.x, cue.roi.y);
      const b = frameToOverlayPoint(cue.roi.x + cue.roi.w, cue.roi.y + cue.roi.h);
      return {
        ...cue,
        roi: { x: a.x, y: a.y, w: Math.max(1, b.x - a.x), h: Math.max(1, b.y - a.y) },
      };
    }
    default:
      return cue;
  }
}

class ScaledDriverClient implements DriverClient {
  constructor(private readonly inner: DriverClient) {}

  async act(epoch: number, action: DriverAction): Promise<DriverResponse> {
    if (
      action.kind === "click" ||
      action.kind === "move_to" ||
      action.kind === "move_by" ||
      action.kind === "mouse_down" ||
      action.kind === "mouse_up" ||
      action.kind === "drag_to" ||
      action.kind === "drag_by" ||
      action.kind === "scroll"
    ) {
      if (ensureHudClickThrough()) {
        await new Promise((r) => setTimeout(r, 15));
      }
    }
    return this.inner.act(epoch, scaleAction(action));
  }
  setEpoch(epoch: number): Promise<DriverResponse> {
    return this.inner.setEpoch(epoch);
  }
  pauseGate(reason: string): Promise<DriverResponse> {
    return this.inner.pauseGate(reason);
  }
  resumeGate(): Promise<DriverResponse> {
    return this.inner.resumeGate();
  }
  clearYield(epoch: number): Promise<DriverResponse> {
    return this.inner.clearYield(epoch);
  }
  emergencyStop(reason: string): Promise<DriverResponse> {
    return this.inner.emergencyStop(reason);
  }
  releaseAll(): Promise<DriverResponse> {
    return this.inner.releaseAll();
  }
  renewHold(params: { code?: string; button?: "left" | "right" | "middle"; ttl_ms?: number }): Promise<DriverResponse> {
    return this.inner.renewHold ? this.inner.renewHold(params) : Promise.resolve({ type: "response", id: 0, ok: true, result: { renewed: false } });
  }
  addWatch(spec: WatchSpec): Promise<DriverResponse> {
    // watch_until operates on driver's shm buffer (`driverFrameSize`); scale from model coords (`lastFrameSize`).
    const sx = driverFrameSize.width / Math.max(1, lastFrameSize.width);
    const sy = driverFrameSize.height / Math.max(1, lastFrameSize.height);
    const roi = {
      x: Math.max(0, Math.round(spec.roi.x * sx)),
      y: Math.max(0, Math.round(spec.roi.y * sy)),
      w: Math.max(1, Math.round(spec.roi.w * sx)),
      h: Math.max(1, Math.round(spec.roi.h * sy)),
    };
    return this.inner.addWatch({ ...spec, roi });
  }
  cancelWatch(watchId: string): Promise<DriverResponse> {
    return this.inner.cancelWatch(watchId);
  }
}

function sendHud(channel: string, payload: unknown): void {
  if (hudWindow && !hudWindow.isDestroyed()) {
    hudWindow.webContents.send(channel, payload);
  }
}

function ensureHudClickThrough(): boolean {
  if (!hudWindow || hudWindow.isDestroyed() || hudIgnoringMouse) return false;
  hudWindow.setIgnoreMouseEvents(true, { forward: true });
  hudIgnoringMouse = true;
  return true;
}

function computeHudTopInset(display: Electron.Display): number {
  const workAreaTop = Math.max(0, display.workArea.y - display.bounds.y);
  // Built-in MacBook displays can hide the menu bar in fullscreen while keeping the physical
  // camera notch (~32-37 pt tall), so keep a safe minimum clearance on macOS internal screens.
  const notchFloor = process.platform === "darwin" && display.internal ? 38 : 0;
  return Math.max(workAreaTop, notchFloor) + 10;
}

function syncHudLayout(): number {
  const display = screen.getPrimaryDisplay();
  const topInset = computeHudTopInset(display);
  if (hudWindow && !hudWindow.isDestroyed()) {
    const cur = hudWindow.getBounds();
    const target = display.bounds;
    if (cur.x !== target.x || cur.y !== target.y || cur.width !== target.width || cur.height !== target.height) {
      hudWindow.setBounds(target, false);
    }
    hudWindow.webContents.send("osd:layout", { topInset });
  }
  return topInset;
}

function createHudWindow(): BrowserWindow {
  const display = screen.getPrimaryDisplay();
  const win = new BrowserWindow({
    x: display.bounds.x,
    y: display.bounds.y,
    width: display.bounds.width,
    height: display.bounds.height,
    frame: false,
    transparent: true,
    resizable: false,
    movable: false,
    hasShadow: false,
    alwaysOnTop: true,
    skipTaskbar: true,
    focusable: false,
    enableLargerThanScreen: true,
    webPreferences: {
      preload: join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  // Hide from capture by default (WDA_EXCLUDEFROMCAPTURE on Windows; macOS also excludes our PIDs
  // in SCContentFilter). When OSD_RECORD_OVERLAY=1 is set on macOS for recording demos, screen
  // recorders capture the HUD while SCStream continues hiding it from the vision model.
  const recordOverlay = process.platform === "darwin" && process.env.OSD_RECORD_OVERLAY === "1";
  win.setContentProtection(!recordOverlay);
  win.setAlwaysOnTop(true, "screen-saver");
  win.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  win.setIgnoreMouseEvents(true, { forward: true });

  void win.loadFile(join(__dirname, "renderer", "index.html"));
  return win;
}

function ownProcessIds(): number[] {
  const ids = new Set<number>([process.pid]);
  for (const m of app.getAppMetrics()) {
    if (m.pid > 0) ids.add(m.pid);
  }
  return Array.from(ids);
}

async function bootRuntime(): Promise<void> {
  const cfg = loadConfig(repoRoot, app.isPackaged);
  traceFilePath = initTraceFile();
  frameReader = new FrameReader({
    maxEdge: cfg.maxEdge,
    jpegQuality: cfg.jpegQuality,
    onWarn: (message) => appendTrace({ kind: "capture_warn", message, tsMs: Date.now() }),
  });

  const binaryPath = resolveDriverBinary();
  if (!existsSync(binaryPath)) {
    sendHud("osd:status", {
      phase: "idle",
      epoch: 1,
      label: "未找到驱动，请先运行 cargo build --manifest-path driver/Cargo.toml",
    });
    return;
  }

  const args = cfg.realInput ? [`--parent-pid`, String(process.pid)] : ["--stub"];
  driver = new DriverProcess({
    binaryPath,
    args,
    onEvent: (event) => {
      if (event.event === "frame_ready") {
        const shm = typeof event.data.shm_path === "string" ? event.data.shm_path : null;
        if (shm) frameReader?.setShmPath(shm);
        const w = Number(event.data.width ?? 0);
        const h = Number(event.data.height ?? 0);
        if (w > 0 && h > 0) driverFrameSize = { width: w, height: h };
        const cr = event.data.changed_rect as { x: number; y: number; w: number; h: number } | null | undefined;
        if (cr && (cr.w > 0 || cr.h > 0) && (driverFrameSize.width !== lastFrameSize.width || driverFrameSize.height !== lastFrameSize.height)) {
          const sx = lastFrameSize.width / Math.max(1, driverFrameSize.width);
          const sy = lastFrameSize.height / Math.max(1, driverFrameSize.height);
          const scaled = {
            x: Math.floor(cr.x * sx),
            y: Math.floor(cr.y * sy),
            w: Math.max(1, Math.ceil(cr.w * sx)),
            h: Math.max(1, Math.ceil(cr.h * sy)),
          };
          void session?.onDriverEvent({ ...event, data: { ...event.data, changed_rect: scaled } });
          sendHud("osd:driver-event", event);
          return;
        }
      } else {
        appendTrace({ kind: "driver_event", event: event.event, data: event.data, tsMs: Date.now() });
      }
      if (event.event === "user_yield") {
        // Driver coordinates are in OS input space; convert back to overlay logical points.
        const d = screen.getPrimaryDisplay();
        const mult = process.platform === "win32" ? d.scaleFactor : 1;
        const ox = Number(event.data.x ?? 0) / mult - d.bounds.x;
        const oy = Number(event.data.y ?? 0) / mult - d.bounds.y;
        void session?.onDriverEvent({ ...event, data: { ...event.data, x: ox, y: oy } });
        sendHud("osd:driver-event", event);
        return;
      }
      void session?.onDriverEvent(event);
      sendHud("osd:driver-event", event);
    },
    onLog: (line) => {
      console.error(`[driver] ${redactSecrets(line)}`);
    },
    onExit: (code) => {
      sendHud("osd:status", {
        phase: "stopped",
        epoch: 0,
        label: `驱动已退出 (code=${code ?? "signal"})`,
      });
    },
  });

  const model = cfg.deepseekApiKey
    ? new OpenAICompatibleVisionProvider({
        apiKey: cfg.deepseekApiKey,
        baseUrl: cfg.deepseekBaseUrl,
        model: cfg.deepseekModel,
        ...(cfg.reasoningEffort ? { reasoningEffort: cfg.reasoningEffort } : {}),
      })
    : null;

  const environmentHint = detectEnvironmentHint();
  let lastLoggedPhase = "";
  let lastLoggedAt = 0;
  session = new SessionActor(
    new ScaledDriverClient(driver),
    model,
    async (reqOpts) => {
      const targetMaxEdge = reqOpts?.highDetail ? cfg.singleShotMaxEdge : cfg.maxEdge;
      const targetQuality = reqOpts?.highDetail ? Math.min(82, cfg.jpegQuality + 12) : cfg.jpegQuality;
      const f = await frameReader?.latest({ maxEdge: targetMaxEdge, jpegQuality: targetQuality });
      if (f) lastFrameSize = { width: f.width, height: f.height };
      return f ?? null;
    },
    {
      onStatus: (status) => {
        sendHud("osd:status", status);
        const now = Date.now();
        if (status.phase !== lastLoggedPhase || now - lastLoggedAt >= 1000) {
          lastLoggedPhase = status.phase;
          lastLoggedAt = now;
          appendTrace({ kind: "status", ...status, tsMs: now });
        }
      },
      onOverlay: (cue) => sendHud("osd:overlay", scaleCue(cue)),
      onConfirmationRequired: (item) => sendHud("osd:confirm-required", item),
      onConfirmationResolved: (id, approved, reason) =>
        sendHud("osd:confirm-resolved", { id, approved, reason }),
      onSay: (text) => {
        appendTrace({ kind: "say", text: redactSecrets(text), tsMs: Date.now() });
        sendHud("osd:say", { text });
      },
      onDuckTts: (duck) => sendHud("osd:tts-duck", { duck }),
      onCancelTts: () => {
        qwen?.cancelResponse();
        sendHud("osd:tts-cancel", {});
      },
      onHandEvent: (summary) => qwen?.notifyHandEvent(summary),
      onTrace: (trace) => appendTrace(trace),
      onError: (message) => {
        appendTrace({ kind: "error", message: redactSecrets(message), tsMs: Date.now() });
        sendHud("osd:say", { text: message, error: true });
      },
    },
    {
      environmentHint,
      pipelineDepth: cfg.pipelineDepth,
      targetTickMs: cfg.targetTickMs,
      openApp: async (name) => {
        const res = await openAppViaOs(name);
        appendTrace({ kind: "system_action", op: "open_app", name, ...res, tsMs: Date.now() });
        return res;
      },
      openUrl: async (url) => {
        const res = await openUrlViaOs(url);
        appendTrace({ kind: "system_action", op: "open_url", url, ...res, tsMs: Date.now() });
        return res;
      },
    },
  );

  if (cfg.dashscopeApiKey) {
    qwen = new QwenRealtimeClient(
      {
        apiKey: cfg.dashscopeApiKey,
        baseUrl: cfg.dashscopeWsUrl,
        model: cfg.qwenRealtimeModel,
        voice: cfg.qwenVoice,
        createWebSocket: (url, headers) =>
          new WebSocket(url, { headers }) as unknown as WebSocketLike,
      },
      {
        onStateChange: (state) => {
          appendTrace({ kind: "voice_state", state, tsMs: Date.now() });
          sendHud("osd:voice-state", { state });
        },
        onSpeechStarted: () => {
          // Duck TTS immediately; let local VAD drive onSpeechFrame and Qwen partials/finals
          // drive semantic pause/cancel/revise so the two timers do not fight each other.
          sendHud("osd:tts-duck", { duck: true });
        },
        onSpeechStopped: () => {},
        onPartialTranscript: (text) => {
          sendHud("osd:transcript", { text, final: false });
          void session?.onPartialTranscript(text);
        },
        onFinalTranscript: (text) => {
          appendTrace({ kind: "transcript", final: true, text, tsMs: Date.now() });
          sendHud("osd:transcript", { text, final: true });
          void session?.onFinalTranscript(text);
        },
        onAudioDelta: (pcm16Base64) => sendHud("osd:tts-audio", { pcm16Base64 }),
        onError: (message) => {
          appendTrace({ kind: "voice_error", message: redactSecrets(message), tsMs: Date.now() });
          sendHud("osd:say", { text: message, error: true });
        },
      },
    );
  }

  const hello = await driver.hello();
  let captureStarted = false;
  if (hello.ok) {
    const res = hello.result as {
      backend?: string;
      capabilities?: { capture?: boolean; screen_recording_granted?: boolean; accessibility_granted?: boolean; elevated?: boolean };
    };
    if (cfg.realInput && res.capabilities?.capture && res.capabilities?.screen_recording_granted) {
      const cap = await driver.captureStart({
        fps: cfg.fps,
        max_edge: Math.max(cfg.maxEdge, cfg.singleShotMaxEdge),
        exclude_pids: ownProcessIds(),
      });
      if (cap.ok) {
        captureStarted = true;
        const capRes = cap.result as { shm_path?: string };
        if (capRes.shm_path) frameReader.setShmPath(capRes.shm_path);
      }
    }
    const modeTag = cfg.realInput ? "实机操控" : "演练桩";
    const keyHint = cfg.deepseekApiKey ? "" : " · 未配 DEEPSEEK_API_KEY";
    sendHud("osd:meta", {
      realInput: cfg.realInput,
      hasDeepSeek: Boolean(cfg.deepseekApiKey),
      hasQwen: Boolean(cfg.dashscopeApiKey),
      captureStarted,
      backend: res.backend ?? "unknown",
    });
    const perms = await checkPermissions();
    appendTrace({
      kind: "boot",
      realInput: cfg.realInput,
      captureStarted,
      backend: res.backend ?? "unknown",
      elevated: Boolean(res.capabilities?.elevated),
      model: cfg.deepseekModel,
      reasoningEffort: cfg.reasoningEffort ?? "default",
      maxEdge: cfg.maxEdge,
      singleShotMaxEdge: cfg.singleShotMaxEdge,
      jpegQuality: cfg.jpegQuality,
      pipelineDepth: cfg.pipelineDepth,
      targetTickMs: cfg.targetTickMs,
      recordOverlay: cfg.recordOverlay,
      topInset: computeHudTopInset(screen.getPrimaryDisplay()),
      hudBounds: hudWindow && !hudWindow.isDestroyed() ? hudWindow.getBounds() : null,
      hasDeepSeek: Boolean(cfg.deepseekApiKey),
      hasQwen: Boolean(cfg.dashscopeApiKey),
      perms,
      environmentHint,
      tsMs: Date.now(),
    });
    sendHud("osd:permissions", perms);
    sendHud("osd:status", {
      phase: "idle",
      epoch: 1,
      label: `待命中 · ${modeTag}${keyHint}`,
    });

    const initialGoal = (process.env.OSD_INITIAL_GOAL ?? "").trim();
    const initialContinuous = process.env.OSD_CONTINUOUS === "1";
    delete process.env.OSD_INITIAL_GOAL;
    delete process.env.OSD_CONTINUOUS;
    if ((initialGoal || initialContinuous) && session) {
      // Allow the first captured frame to settle into the shared frame slot before submitting.
      setTimeout(() => {
        if (initialContinuous) {
          appendTrace({ kind: "goal", source: "env_autopilot", text: initialGoal || "(default autopilot)", tsMs: Date.now() });
          void session?.startAutopilot(initialGoal || undefined);
        } else {
          appendTrace({ kind: "goal", source: "env", text: initialGoal, tsMs: Date.now() });
          void session?.submitGoal(initialGoal);
        }
      }, 400);
    }
  }
}

async function checkPermissions(): Promise<{
  platform: string;
  isPackaged: boolean;
  bundlePath: string;
  accessibility: boolean;
  inputMonitoring: boolean | null;
  screen: boolean;
  microphone: boolean;
}> {
  if (process.platform !== "darwin") {
    return {
      platform: process.platform,
      isPackaged: app.isPackaged,
      bundlePath: app.getAppPath(),
      accessibility: true,
      inputMonitoring: true,
      screen: true,
      microphone: true,
    };
  }
  let accessibility = systemPreferences.isTrustedAccessibilityClient(false);
  let screenOk = systemPreferences.getMediaAccessStatus("screen") === "granted";
  const microphone = systemPreferences.getMediaAccessStatus("microphone") === "granted";
  let inputMonitoring: boolean | null = null;

  if (driver) {
    const hello = await driver.hello();
    if (hello.ok) {
      const caps = (hello.result as { capabilities?: Record<string, unknown> }).capabilities ?? {};
      if (caps.stub === false) {
        if (typeof caps.accessibility_granted === "boolean") accessibility = caps.accessibility_granted;
        if (typeof caps.input_monitoring_granted === "boolean") inputMonitoring = caps.input_monitoring_granted;
        if (typeof caps.screen_recording_granted === "boolean") screenOk = caps.screen_recording_granted;
      }
    }
  }
  return {
    platform: "darwin",
    isPackaged: app.isPackaged,
    bundlePath: resolve(app.getPath("exe"), "..", "..", ".."),
    accessibility,
    inputMonitoring,
    screen: screenOk,
    microphone,
  };
}

function openPrivacyPane(kind: string): void {
  if (process.platform !== "darwin") return;
  const map: Record<string, string> = {
    accessibility: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    input_monitoring: "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
    screen: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
    microphone: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
  };
  const url = map[kind];
  if (url) void shell.openExternal(url);
}

app.whenReady().then(() => {
  hudWindow = createHudWindow();

  hudWindow.webContents.once("did-finish-load", () => {
    syncHudLayout();
    void bootRuntime();
  });

  const handleDisplayChange = () => {
    syncHudLayout();
  };
  screen.on("display-metrics-changed", handleDisplayChange);
  screen.on("display-added", handleDisplayChange);
  screen.on("display-removed", handleDisplayChange);

  // Global emergency stop (Esc is intentionally left untouched for games and apps).
  globalShortcut.register("Control+Alt+.", () => {
    void session?.emergencyStop("hotkey");
  });

  ipcMain.on("osd:set-ignore-mouse", (_ev, ignore: boolean) => {
    hudIgnoringMouse = Boolean(ignore);
    hudWindow?.setIgnoreMouseEvents(hudIgnoringMouse, { forward: true });
  });

  ipcMain.on("osd:set-focusable", (_ev, focusable: boolean) => {
    if (!hudWindow) return;
    hudWindow.setFocusable(Boolean(focusable));
    if (focusable) {
      hudWindow.focus();
    } else {
      hudWindow.blur();
    }
  });

  ipcMain.handle("osd:submit-goal", async (_ev, goal: string) => {
    ensureHudClickThrough();
    const text = String(goal ?? "");
    appendTrace({ kind: "goal", source: "text", text, tsMs: Date.now() });
    void session?.submitGoal(text);
  });

  ipcMain.handle("osd:start-autopilot", async (_ev, goal?: string) => {
    ensureHudClickThrough();
    const text = typeof goal === "string" ? goal.trim() : "";
    appendTrace({ kind: "goal", source: "autopilot_button", text: text || "(default)", tsMs: Date.now() });
    void session?.startAutopilot(text || undefined);
  });

  ipcMain.handle("osd:stop-task", async () => {
    appendTrace({ kind: "goal", source: "stop_button", text: "", tsMs: Date.now() });
    await session?.stopTask();
  });

  ipcMain.handle("osd:resume", async () => {
    ensureHudClickThrough();
    void session?.resumeAfterYield("hud button");
  });

  ipcMain.handle("osd:emergency-stop", async () => {
    await session?.emergencyStop("hud_button");
  });

  ipcMain.on("osd:confirm-approve", (_ev, id: string) => {
    session?.approveConfirmation(String(id));
  });

  ipcMain.on("osd:confirm-reject", (_ev, id: string) => {
    session?.rejectConfirmation(String(id), "user_rejected");
  });

  ipcMain.handle("osd:voice-connect", async (_ev, enable: boolean) => {
    if (!qwen) return { ok: false, reason: "未配置 DASHSCOPE_API_KEY" };
    if (enable) qwen.connect();
    else qwen.disconnect();
    return { ok: true };
  });

  ipcMain.on("osd:voice-pcm", (_ev, pcm16Base64: string) => {
    qwen?.sendAudioBase64(pcm16Base64);
  });

  ipcMain.on("osd:voice-vad", (_ev, active: boolean) => {
    void session?.onSpeechFrame(Boolean(active));
  });

  ipcMain.handle("osd:check-permissions", async () => {
    const perms = await checkPermissions();
    appendTrace({ kind: "permissions", source: "check", perms, tsMs: Date.now() });
    sendHud("osd:permissions", perms);
    return perms;
  });

  ipcMain.handle("osd:request-permission", async (_ev, kind: string) => {
    if (process.platform === "darwin") {
      if (kind === "accessibility") {
        systemPreferences.isTrustedAccessibilityClient(true);
        await driver?.requestPermissions("accessibility");
        openPrivacyPane("accessibility");
      } else if (kind === "input_monitoring") {
        await driver?.requestPermissions("input_monitoring");
        openPrivacyPane("input_monitoring");
      } else if (kind === "screen") {
        await driver?.requestPermissions("screen");
        openPrivacyPane("screen");
      } else if (kind === "microphone") {
        const granted = await systemPreferences.askForMediaAccess("microphone");
        if (!granted) openPrivacyPane("microphone");
      }
    }
    const perms = await checkPermissions();
    appendTrace({ kind: "permissions", source: `request:${kind}`, perms, tsMs: Date.now() });
    sendHud("osd:permissions", perms);
    return perms;
  });

  ipcMain.on("osd:relaunch", () => {
    app.relaunch();
    app.exit(0);
  });

  ipcMain.on("osd:quit", () => {
    app.quit();
  });
});

app.on("before-quit", () => {
  globalShortcut.unregisterAll();
  qwen?.disconnect();
  frameReader?.close();
  void driver?.shutdown();
});

import { StreamCommandParser, type ParsedCommand } from "./commands.js";
import { GuardedDispatcher, type DriverClient } from "./driver-client.js";
import { buildSystemPrompt, formatTurnUserText } from "./prompt.js";
import type { VisionModelProvider } from "./providers/deepseek.js";
import type { DriverAction, DriverEvent, MouseButton, Point, Rect } from "./protocol.js";
import {
  ConfirmationGate,
  FrameHistory,
  InterruptionController,
  redactSecrets,
  type PendingConfirmation,
  type PointerAnchor,
  type SessionPhase,
} from "./safety.js";
import { TimingTracker, type ActionTrace } from "./telemetry.js";

export interface EncodedFrame {
  seq: number;
  width: number;
  height: number;
  jpegBase64: string;
  /** Optional smaller thumbnail cached for the next tick's 2-frame motion context. */
  thumbBase64?: string;
  tsMs: number;
}

export const DEFAULT_AUTOPILOT_GOAL =
  "观察当前屏幕并持续自主推进当前任务或游戏（如正在玩游戏就自动转视角、跑图、对话、交互、过任务、战斗；如需登录、验证码或付费请停下提示）";

export interface FrameRequestOptions {
  /** Hint that the caller prefers sharper resolution (e.g. single-shot desktop tasks with small text). */
  highDetail?: boolean;
}

export type FrameProvider = (opts?: FrameRequestOptions) => Promise<EncodedFrame | null>;

export type OverlayCue =
  | { kind: "clear" }
  | { kind: "candidate"; x: number; y: number; label?: string }
  | { kind: "confirmed"; x: number; y: number; label?: string }
  | { kind: "click_pulse"; x: number; y: number }
  | { kind: "watch_roi"; watchId: string; roi: Rect; label?: string }
  | { kind: "anchor"; x: number; y: number };

export type HudPhase = SessionPhase | "listening" | "thinking" | "confirming" | "watching";

export interface SessionStatus {
  phase: HudPhase;
  epoch: number;
  label: string;
  goal?: string;
}

export interface SessionListener {
  onStatus?: (status: SessionStatus) => void;
  onOverlay?: (cue: OverlayCue) => void;
  onConfirmationRequired?: (item: PendingConfirmation) => void;
  onConfirmationResolved?: (id: string, approved: boolean, reason?: string) => void;
  onSay?: (text: string) => void;
  onDuckTts?: (duck: boolean) => void;
  onCancelTts?: () => void;
  onHandEvent?: (summary: string) => void;
  onTrace?: (trace: ActionTrace) => void;
  onError?: (message: string) => void;
}

export interface SystemActionResult {
  ok: boolean;
  message: string;
}

export interface SessionOptions {
  settleDelayMs?: number;
  minTickMs?: number;
  pipelineDepth?: number;
  targetTickMs?: number;
  holdRenewIntervalMs?: number;
  maxActionsPerTick?: number;
  confirmationTtlMs?: number;
  softPauseWaitMs?: number;
  environmentHint?: string;
  openApp?: (name: string) => Promise<SystemActionResult>;
  openUrl?: (url: string) => Promise<SystemActionResult>;
  nowMs?: () => number;
  sleepMs?: (ms: number) => Promise<void>;
}

const DEICTIC_RE = /(这个|这里|这儿|这列|这行|那个|那里|那儿|那列|点它|改成|\bthis\b|\bhere\b|\bthat\b)/i;

function defaultSleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function normalizeCommandSignature(cmd: ParsedCommand): string {
  if (cmd.kind !== "action") return cmd.raw.trim().toLowerCase();
  const a = cmd.action;
  if (a.kind === "click" && a.x !== undefined && a.y !== undefined) {
    // Bucket coordinates to 16 px so tiny jitter around the same spot still counts as repeating.
    return `click ${Math.round(a.x / 16) * 16} ${Math.round(a.y / 16) * 16} ${a.button}`;
  }
  return cmd.raw.trim().toLowerCase();
}

interface ConfirmWaiter {
  resolve: (approved: boolean) => void;
  timer: ReturnType<typeof setTimeout>;
}

/**
 * Single unified streaming session coordinator (zero mode switching).
 * Connects the driver, vision model, 3-tier voice interruption controller,
 * local staleness check, and explicit high-risk confirmation gate.
 */
export class SessionActor {
  readonly interruption = new InterruptionController();
  readonly frames = new FrameHistory();
  readonly confirmations = new ConfirmationGate();
  private readonly dispatcher: GuardedDispatcher;
  private readonly settleDelayMs: number;
  private readonly minTickMs: number;
  private readonly pipelineDepth: number;
  private readonly targetTickMs: number;
  private readonly holdRenewIntervalMs: number;
  private readonly maxActionsPerTick: number;
  private readonly confirmationTtlMs: number;
  private readonly softPauseWaitMs: number;
  private readonly environmentHint: string | undefined;
  private readonly openAppFn: ((name: string) => Promise<SystemActionResult>) | undefined;
  private readonly openUrlFn: ((url: string) => Promise<SystemActionResult>) | undefined;
  private readonly nowMs: () => number;
  private readonly sleepMs: (ms: number) => Promise<void>;
  private readonly customSleep: boolean;

  private currentGoal = "";
  private continuous = false;
  private history: string[] = [];
  private lastSayText = "";
  private lastSayMs = 0;
  private heldKeys = new Set<string>();
  private heldButtons = new Set<MouseButton>();
  private renewTimer: ReturnType<typeof setInterval> | null = null;
  private lastBrainHealthyMs = 0;
  private tickTimestamps: number[] = [];
  private prevFrameSeq: number | null = null;
  private prevThumbBase64: string | undefined;
  private slotWake: (() => void) | null = null;
  private userAnchor: PointerAnchor | null = null;
  private activeAborts = new Map<number, AbortController>();
  private nextReqId = 0;
  private pauseLaunchUntilMs = 0;
  private staticPauseUntilMs = 0;
  private blockingActionEpoch = 0;
  private lastCommittedClick: { reqId: number; x: number; y: number; button: MouseButton; atMs: number } | null = null;
  private lastCommittedNav: { reqId: number; atMs: number } | null = null;
  private lastCommittedType: { reqId: number; text: string; atMs: number } | null = null;
  private lastDuck = false;
  private watchSeq = 0;
  private waitingWatchId: string | null = null;
  private waitingWatchEpoch = 0;
  private consecutiveWatchExpiries = 0;
  private confirmWaiters = new Map<string, ConfirmWaiter>();

  constructor(
    private readonly driver: DriverClient,
    private model: VisionModelProvider | null,
    private readonly frameProvider: FrameProvider,
    private readonly listener: SessionListener = {},
    options: SessionOptions = {},
  ) {
    this.dispatcher = new GuardedDispatcher(
      this.driver,
      this.interruption,
      this.frames,
      this.confirmations,
    );
    this.settleDelayMs = options.settleDelayMs ?? 20;
    this.minTickMs = options.minTickMs ?? (options.sleepMs ? 0 : 120);
    const rawDepth = options.pipelineDepth ?? (options.sleepMs ? 1 : 3);
    this.pipelineDepth = Math.max(1, Math.min(4, Math.round(rawDepth)));
    this.targetTickMs = Math.max(1, Math.round(options.targetTickMs ?? 440));
    this.holdRenewIntervalMs = options.holdRenewIntervalMs ?? 750;
    this.maxActionsPerTick = options.maxActionsPerTick ?? 4;
    this.confirmationTtlMs = options.confirmationTtlMs ?? 30000;
    this.softPauseWaitMs = options.softPauseWaitMs ?? 3000;
    this.environmentHint = options.environmentHint;
    this.openAppFn = options.openApp;
    this.openUrlFn = options.openUrl;
    this.nowMs = options.nowMs ?? (() => Date.now());
    this.customSleep = Boolean(options.sleepMs);
    this.sleepMs = options.sleepMs ?? defaultSleep;
  }

  setModel(model: VisionModelProvider | null): void {
    this.model = model;
  }

  get anchor(): PointerAnchor | null {
    return this.userAnchor;
  }

  private emitStatus(phase: HudPhase, label: string): void {
    this.listener.onStatus?.({
      phase,
      epoch: this.interruption.snapshot().epoch,
      label,
      ...(this.currentGoal ? { goal: this.currentGoal } : {}),
    });
  }

  private syncDuck(): void {
    const duck = this.interruption.snapshot().duckTts;
    if (duck !== this.lastDuck) {
      this.lastDuck = duck;
      this.listener.onDuckTts?.(duck);
    }
  }

  get held(): string[] {
    return [
      ...Array.from(this.heldKeys),
      ...Array.from(this.heldButtons).map((b) => `mouse:${b}`),
    ];
  }

  private clearHeld(): void {
    this.heldKeys.clear();
    this.heldButtons.clear();
  }

  private pushHistory(entry: string): void {
    const clean = entry.trim();
    if (!clean) return;
    const prev = this.history[this.history.length - 1];
    if (prev) {
      const m = /^(.*) \(x(\d+)\)$/.exec(prev);
      const base = m ? m[1]! : prev;
      const count = m ? Number(m[2]) : 1;
      if (base === clean) {
        this.history[this.history.length - 1] = `${base} (x${count + 1})`;
        return;
      }
    }
    this.history.push(clean);
    if (this.history.length > 24) {
      this.history.splice(0, this.history.length - 24);
    }
  }

  private trackExecutedAction(action: DriverAction): void {
    if (action.kind === "key_down") this.heldKeys.add(action.code);
    else if (action.kind === "key_up") this.heldKeys.delete(action.code);
    else if (action.kind === "mouse_down") this.heldButtons.add(action.button);
    else if (action.kind === "mouse_up") this.heldButtons.delete(action.button);
  }

  private startHoldRenewer(epoch: number): void {
    this.stopHoldRenewer();
    if (!this.driver.renewHold || this.holdRenewIntervalMs <= 0) return;
    this.renewTimer = setInterval(() => {
      const snap = this.interruption.snapshot();
      if (snap.epoch !== epoch || snap.phase !== "active") {
        this.stopHoldRenewer();
        return;
      }
      if (this.heldKeys.size === 0 && this.heldButtons.size === 0) return;
      if (this.nowMs() - this.lastBrainHealthyMs > 3500) {
        // Stop renewing if the brain stalled so the driver's 2 s TTL releases keys safely.
        return;
      }
      for (const code of this.heldKeys) {
        void this.driver.renewHold?.({ code, ttl_ms: 2000 });
      }
      for (const button of this.heldButtons) {
        void this.driver.renewHold?.({ button, ttl_ms: 2000 });
      }
    }, this.holdRenewIntervalMs);
  }

  private stopHoldRenewer(): void {
    if (this.renewTimer !== null) {
      clearInterval(this.renewTimer);
      this.renewTimer = null;
    }
  }

  private formatLiveLabel(fallback: string): string {
    const parts: string[] = [this.continuous ? "自动中" : fallback];
    if (this.tickTimestamps.length >= 2) {
      const span = this.tickTimestamps[this.tickTimestamps.length - 1]! - this.tickTimestamps[0]!;
      if (span > 0) {
        const hz = ((this.tickTimestamps.length - 1) * 1000) / span;
        parts.push(`${hz.toFixed(1)} Hz`);
      }
    }
    if (this.heldKeys.size > 0 || this.heldButtons.size > 0) {
      const pretty = this.held.map((h) => h.replace(/^Key/, "").replace(/^Digit/, ""));
      parts.push(`按住 ${pretty.join("+")}`);
    }
    return parts.join(" · ");
  }

  private async releaseHeldNow(): Promise<void> {
    if (this.heldKeys.size === 0 && this.heldButtons.size === 0) return;
    this.clearHeld();
    await this.driver.releaseAll();
  }

  private wakeSlotWaiter(): void {
    if (this.slotWake) {
      const fn = this.slotWake;
      this.slotWake = null;
      fn();
    }
  }

  private async waitForSlotOrTimeout(ms: number): Promise<void> {
    if (ms <= 0) return;
    if (this.customSleep) {
      await this.sleepMs(ms);
      return;
    }
    await new Promise<void>((resolve) => {
      const timer = setTimeout(() => {
        if (this.slotWake === done) this.slotWake = null;
        resolve();
      }, ms);
      const done = () => {
        clearTimeout(timer);
        resolve();
      };
      this.slotWake = done;
    });
  }

  private resetPipelineGuards(): void {
    this.pauseLaunchUntilMs = 0;
    this.staticPauseUntilMs = 0;
    this.blockingActionEpoch = 0;
    this.lastCommittedClick = null;
    this.lastCommittedNav = null;
    this.lastCommittedType = null;
  }

  private checkDuplicateOneShot(cmd: ParsedCommand, reqId: number, reqStartedAt: number, now: number): string | null {
    if (cmd.kind === "action") {
      const a = cmd.action;
      if (
        a.kind === "click" &&
        a.x !== undefined &&
        a.y !== undefined &&
        this.lastCommittedClick &&
        this.lastCommittedClick.reqId !== reqId &&
        this.lastCommittedClick.button === a.button &&
        this.lastCommittedClick.atMs > reqStartedAt &&
        now - this.lastCommittedClick.atMs < 1200 &&
        Math.hypot(a.x - this.lastCommittedClick.x, a.y - this.lastCommittedClick.y) <= 28
      ) {
        return "duplicate_overlapped_click";
      }
      if (
        a.kind === "type_text" &&
        ((this.lastCommittedNav &&
          this.lastCommittedNav.reqId !== reqId &&
          this.lastCommittedNav.atMs > reqStartedAt &&
          now - this.lastCommittedNav.atMs < 1500) ||
          (this.lastCommittedType &&
            this.lastCommittedType.reqId !== reqId &&
            this.lastCommittedType.text === a.text &&
            this.lastCommittedType.atMs > reqStartedAt &&
            now - this.lastCommittedType.atMs < 1500))
      ) {
        return "duplicate_overlapped_type";
      }
    } else if (
      (cmd.kind === "open_app" || cmd.kind === "open_url") &&
      this.lastCommittedNav &&
      this.lastCommittedNav.reqId !== reqId &&
      this.lastCommittedNav.atMs > reqStartedAt &&
      now - this.lastCommittedNav.atMs < 1500
    ) {
      return "duplicate_overlapped_nav";
    }
    return null;
  }

  private abortOlderInFlight(reqId: number): void {
    for (const [id, ac] of Array.from(this.activeAborts.entries())) {
      if (id < reqId) {
        this.activeAborts.delete(id);
        ac.abort();
      }
    }
  }

  private abortOtherInFlight(reqId: number): void {
    for (const [id, ac] of Array.from(this.activeAborts.entries())) {
      if (id !== reqId) {
        this.activeAborts.delete(id);
        ac.abort();
      }
    }
  }

  private abortInFlight(): void {
    this.stopHoldRenewer();
    this.resetPipelineGuards();
    this.wakeSlotWaiter();
    for (const ac of this.activeAborts.values()) {
      ac.abort();
    }
    this.activeAborts.clear();
    if (this.waitingWatchId) {
      const wid = this.waitingWatchId;
      this.waitingWatchId = null;
      this.waitingWatchEpoch = 0;
      void this.driver.cancelWatch(wid);
    }
  }

  private rejectAllConfirmations(reason: string): void {
    for (const [id, waiter] of this.confirmWaiters) {
      clearTimeout(waiter.timer);
      this.confirmations.reject(id);
      waiter.resolve(false);
      this.listener.onConfirmationResolved?.(id, false, reason);
    }
    this.confirmWaiters.clear();
  }

  async submitGoal(
    goal: string,
    note?: string,
    opts?: { continuous?: boolean },
  ): Promise<void> {
    const trimmed = goal.trim();
    if (!trimmed) return;
    if (!this.model) {
      this.listener.onError?.("未配置视觉模型 API Key（请设置 DEEPSEEK_API_KEY）");
      this.emitStatus("idle", "请先配置 DEEPSEEK_API_KEY");
      return;
    }

    this.abortInFlight();
    this.rejectAllConfirmations("new_goal");
    await this.releaseHeldNow();
    this.currentGoal = trimmed;
    if (opts?.continuous !== undefined) {
      this.continuous = opts.continuous;
    }
    this.history = [];
    this.tickTimestamps = [];
    this.prevFrameSeq = null;
    this.prevThumbBase64 = undefined;
    this.consecutiveWatchExpiries = 0;
    const epoch = this.interruption.startTask();
    this.lastBrainHealthyMs = this.nowMs();
    this.confirmations.invalidateBeforeEpoch(epoch);
    this.listener.onOverlay?.({ kind: "clear" });
    await this.driver.clearYield(epoch);
    this.emitStatus("thinking", this.continuous ? "自动中 · 正在观察画面…" : `正在处理：${trimmed.slice(0, 20)}`);
    await this.runLoop(epoch, note);
  }

  async startAutopilot(goal?: string): Promise<void> {
    const target = (goal && goal.trim()) || this.currentGoal || DEFAULT_AUTOPILOT_GOAL;
    await this.submitGoal(target, "continuous autopilot started", { continuous: true });
  }

  async stopTask(label = "已暂停 · 待命中"): Promise<void> {
    this.continuous = false;
    this.abortInFlight();
    const epoch = this.interruption.cancelTask();
    this.confirmations.invalidateBeforeEpoch(epoch);
    this.rejectAllConfirmations("user_stopped");
    this.listener.onCancelTts?.();
    this.listener.onOverlay?.({ kind: "clear" });
    this.clearHeld();
    await this.driver.releaseAll();
    await this.driver.setEpoch(epoch);
    this.emitStatus("idle", label);
  }

  async resumeAfterYield(note = "user resumed"): Promise<void> {
    if (!this.currentGoal || !this.model) {
      const epoch = this.interruption.clearYieldAndResume();
      await this.driver.clearYield(epoch);
      this.interruption.finishTask();
      this.emitStatus("idle", "已就绪，等待指令");
      return;
    }
    this.abortInFlight();
    this.rejectAllConfirmations("resumed");
    this.clearHeld();
    this.tickTimestamps = [];
    const epoch = this.interruption.clearYieldAndResume();
    this.lastBrainHealthyMs = this.nowMs();
    await this.driver.clearYield(epoch);
    this.listener.onOverlay?.({ kind: "clear" });
    this.emitStatus("thinking", this.continuous ? "自动中 · 已重新观察画面…" : "已重新观察画面，继续执行…");
    await this.runLoop(epoch, note);
  }

  async emergencyStop(reason = "user"): Promise<void> {
    this.continuous = false;
    this.abortInFlight();
    this.clearHeld();
    const epoch = this.interruption.onEmergencyStop();
    this.confirmations.invalidateBeforeEpoch(epoch);
    this.rejectAllConfirmations("emergency_stop");
    this.listener.onCancelTts?.();
    this.listener.onOverlay?.({ kind: "clear" });
    await this.driver.emergencyStop(reason);
    this.emitStatus("stopped", "已急停并释放所有按键");
  }

  approveConfirmation(id: string): void {
    const waiter = this.confirmWaiters.get(id);
    if (!waiter) return;
    clearTimeout(waiter.timer);
    this.confirmWaiters.delete(id);
    waiter.resolve(true);
    this.listener.onConfirmationResolved?.(id, true);
  }

  rejectConfirmation(id: string, reason = "user_rejected"): void {
    const waiter = this.confirmWaiters.get(id);
    if (!waiter) return;
    clearTimeout(waiter.timer);
    this.confirmWaiters.delete(id);
    this.confirmations.reject(id);
    waiter.resolve(false);
    this.listener.onConfirmationResolved?.(id, false, reason);
  }

  async onSpeechFrame(active: boolean): Promise<void> {
    const effect = this.interruption.onSpeechFrame(active, this.nowMs());
    this.syncDuck();
    if (effect.type === "pause_writes") {
      await this.driver.pauseGate(effect.reason);
      this.emitStatus("soft_paused", "检测到说话，已暂停手部操作");
    } else if (effect.type === "resume_writes") {
      await this.driver.resumeGate();
      this.wakeSlotWaiter();
      this.emitStatus("active", this.currentGoal ? `继续：${this.currentGoal.slice(0, 18)}` : "待命中");
    }
  }

  async onPartialTranscript(text: string): Promise<void> {
    const effect = this.interruption.onPartialTranscript(text);
    this.syncDuck();
    if (effect.type === "pause_writes") {
      await this.driver.pauseGate(effect.reason);
      this.emitStatus("soft_paused", `听到“${text.slice(0, 16)}”，暂停等待…`);
    } else if (effect.type === "resume_writes") {
      await this.driver.resumeGate();
      this.wakeSlotWaiter();
      this.emitStatus("active", "继续执行");
    } else if (effect.type === "cancel_task") {
      this.continuous = false;
      this.abortInFlight();
      this.clearHeld();
      this.confirmations.invalidateBeforeEpoch(effect.newEpoch);
      this.rejectAllConfirmations("stop_word");
      this.listener.onCancelTts?.();
      await this.driver.setEpoch(effect.newEpoch);
      await this.driver.releaseAll();
      this.listener.onOverlay?.({ kind: "clear" });
      this.emitStatus("idle", "已按指令停止");
      this.listener.onHandEvent?.(`hand.cancelled: ${effect.reason}`);
    }
  }

  async onFinalTranscript(text: string): Promise<void> {
    const effect = this.interruption.onFinalTranscript(text);
    this.syncDuck();
    if (effect.type === "resume_writes") {
      await this.driver.resumeGate();
      this.wakeSlotWaiter();
      this.emitStatus("active", "继续执行");
    } else if (effect.type === "cancel_task") {
      this.continuous = false;
      this.abortInFlight();
      this.clearHeld();
      this.confirmations.invalidateBeforeEpoch(effect.newEpoch);
      this.rejectAllConfirmations("stop_word");
      this.listener.onCancelTts?.();
      await this.driver.setEpoch(effect.newEpoch);
      await this.driver.releaseAll();
      this.listener.onOverlay?.({ kind: "clear" });
      this.emitStatus("idle", "已按指令停止");
      this.listener.onHandEvent?.(`hand.cancelled: ${effect.reason}`);
    } else if (effect.type === "revise_goal") {
      this.listener.onCancelTts?.();
      const lower = effect.transcript.trim().toLowerCase();
      if (lower === "继续" || lower === "continue" || lower === "resume") {
        await this.resumeAfterYield("voice resume");
        return;
      }
      await this.submitGoal(effect.transcript, "revised by user voice", { continuous: this.continuous });
    }
  }

  async onDriverEvent(ev: DriverEvent): Promise<void> {
    switch (ev.event) {
      case "frame_ready": {
        const seq = Number(ev.data.seq ?? 0);
        const cr = ev.data.changed_rect as Rect | undefined;
        this.frames.record({
          seq,
          tsMs: this.nowMs(),
          changedRect: cr ?? null,
        });
        if (!cr || (cr.w > 0 && cr.h > 0)) {
          this.staticPauseUntilMs = 0;
          this.wakeSlotWaiter();
        }
        break;
      }
      case "hold_expired": {
        const item = String(ev.data.item ?? "");
        if (item.startsWith("key:")) this.heldKeys.delete(item.slice(4));
        else if (item.startsWith("mouse:")) this.heldButtons.delete(item.slice(6) as MouseButton);
        break;
      }
      case "released_all": {
        this.clearHeld();
        break;
      }
      case "user_yield": {
        const x = Number(ev.data.x ?? 0);
        const y = Number(ev.data.y ?? 0);
        this.userAnchor = { x, y, tsMs: this.nowMs() };
        this.clearHeld();
        const phase = this.interruption.snapshot().phase;
        if (phase === "idle" || phase === "stopped") {
          break;
        }
        this.abortInFlight();
        this.interruption.onUserYield();
        this.rejectAllConfirmations("user_yield");
        this.listener.onOverlay?.({ kind: "clear" });
        this.listener.onOverlay?.({ kind: "anchor", x, y });
        this.emitStatus("yielded", "你已接管，说“继续”或点按钮恢复");
        this.listener.onHandEvent?.("hand.yielded: user touched mouse or keyboard");
        break;
      }
      case "emergency_stop": {
        this.continuous = false;
        this.abortInFlight();
        this.clearHeld();
        const epoch = this.interruption.onEmergencyStop();
        this.confirmations.invalidateBeforeEpoch(epoch);
        this.rejectAllConfirmations("emergency_stop");
        this.listener.onCancelTts?.();
        this.listener.onOverlay?.({ kind: "clear" });
        this.emitStatus("stopped", "已急停并释放所有按键");
        this.listener.onHandEvent?.("hand.stopped: emergency hotkey triggered");
        break;
      }
      case "watch_hit": {
        const wid = String(ev.data.watch_id ?? "");
        const epoch = Number(ev.data.epoch ?? 0);
        const executed = Boolean(ev.data.executed);
        this.listener.onOverlay?.({ kind: "clear" });
        if (this.waitingWatchId === wid && epoch === this.interruption.snapshot().epoch) {
          this.waitingWatchId = null;
          this.waitingWatchEpoch = 0;
          this.consecutiveWatchExpiries = 0;
          if (executed) {
            this.history.push(`watch ${wid} hit (pre-authorized action executed)`);
            this.listener.onHandEvent?.(`hand.watch_hit: ${wid} triggered pre-authorized action`);
            this.emitStatus("thinking", "已触发预授权动作，继续观察…");
            void this.runLoop(
              epoch,
              `watch ${wid} triggered and executed its pre-authorized action; inspect the fresh frame and continue the goal or emit done if finished.`,
            );
          } else {
            this.history.push(`watch ${wid} hit`);
            this.emitStatus("thinking", "画面已变化，继续观察…");
            void this.runLoop(epoch, `watch ${wid} triggered`);
          }
        }
        break;
      }
      case "watch_expired": {
        const wid = String(ev.data.watch_id ?? "");
        const snap = this.interruption.snapshot();
        if (this.waitingWatchId === wid) {
          const watchEpoch = this.waitingWatchEpoch;
          this.waitingWatchId = null;
          this.waitingWatchEpoch = 0;
          this.listener.onOverlay?.({ kind: "clear" });
          this.history.push(`watch ${wid} expired (no change detected)`);
          this.consecutiveWatchExpiries += 1;
          if (
            this.currentGoal &&
            snap.epoch === watchEpoch &&
            snap.phase === "active" &&
            this.consecutiveWatchExpiries <= 2
          ) {
            this.emitStatus("thinking", "等待超时，重新检查当前画面…");
            void this.runLoop(
              watchEpoch,
              `watch ${wid} timed out with no further change (the screen may already be ready); inspect the fresh frame and proceed or use done.`,
            );
          } else {
            this.interruption.finishTask();
            this.emitStatus("idle", "等待超时，未检测到目标变化");
          }
        }
        break;
      }
      default:
        break;
    }
  }

  private async waitWhileSoftPaused(epoch: number): Promise<boolean> {
    const start = this.nowMs();
    const stepMs = 40;
    const maxPolls = Math.max(1, Math.ceil(this.softPauseWaitMs / stepMs));
    for (let i = 0; i < maxPolls; i++) {
      const snap = this.interruption.snapshot();
      if (snap.epoch !== epoch) return false;
      if (snap.phase === "active") return true;
      if (snap.phase !== "soft_paused") return false;
      if (this.nowMs() - start >= this.softPauseWaitMs) return false;
      await this.sleepMs(stepMs);
    }
    const finalSnap = this.interruption.snapshot();
    return finalSnap.epoch === epoch && finalSnap.phase === "active";
  }

  private async runLoop(epoch: number, initialNote?: string): Promise<void> {
    this.resetPipelineGuards();
    let note = initialNote;
    let consecutiveStale = 0;
    let consecutiveParseErrors = 0;
    let consecutiveEmptyResponses = 0;
    let consecutiveTransientErrors = 0;
    let staticTicks = 0;
    let lastTickSig = "";
    let repeatStreak = 0;
    let loopStopped = false;
    let latestExecutedReqId = 0;
    let execChain: Promise<void> = Promise.resolve();
    let nextLaunchAt = 0;
    let turn = 0;
    const inFlight = new Set<Promise<void>>();
    this.startHoldRenewer(epoch);

    const enqueueExec = <T>(fn: () => Promise<T>, fallback: T): Promise<T> => {
      const next = execChain.then(fn, () => fallback);
      execChain = next.then(
        () => undefined,
        () => undefined,
      );
      return next;
    };

    const isEpochLive = (): boolean => {
      const s = this.interruption.snapshot();
      return s.epoch === epoch && (s.phase === "active" || s.phase === "soft_paused");
    };

    const isStaleEpoch = (): boolean => loopStopped || !isEpochLive();

    const processRequest = async (params: {
      reqId: number;
      turnIndex: number;
      reqStartedAt: number;
      frame: EncodedFrame;
      frameChanged: boolean;
      previousJpegBase64: string | undefined;
      escalateThink: boolean;
      userText: string;
      tracker: TimingTracker;
      streakAtLaunch: number;
      ac: AbortController;
    }): Promise<void> => {
      const {
        reqId,
        turnIndex,
        reqStartedAt,
        frame,
        frameChanged,
        previousJpegBase64,
        escalateThink,
        userText,
        tracker,
        streakAtLaunch,
        ac,
      } = params;
      const parser = new StreamCommandParser();
      let sawDone = false;
      let sawWatch = false;
      let sawAction = false;
      let sawWait = false;
      let sawKeep = false;
      let sawSay = false;
      let sawSkippedDuplicate = false;
      let actionsThisTick = 0;
      let cappedTick = false;
      let superseded = false;
      const tickActionSigs: string[] = [];
      let sawParseError: string | null = null;
      let shouldReobserve = false;
      let firstToken = false;

      const applyCommand = (cmd: ParsedCommand): Promise<"ok" | "reobserve" | "cap" | "abort"> =>
        enqueueExec(async () => {
          if (isStaleEpoch()) return "abort";
          if (reqId < latestExecutedReqId) {
            superseded = true;
            ac.abort();
            return "abort";
          }
          if (reqId > latestExecutedReqId) {
            latestExecutedReqId = reqId;
            this.abortOlderInFlight(reqId);
          }
          const dupReason = this.checkDuplicateOneShot(cmd, reqId, reqStartedAt, this.nowMs());
          if (dupReason) {
            sawSkippedDuplicate = true;
            this.recordTrace(epoch, cmd.raw, "blocked", dupReason, tracker);
            return "ok";
          }
          const flow = await this.executeParsed(cmd, epoch, frame.seq, tracker, reqId);
          if (flow === "abort") {
            if (this.interruption.snapshot().phase !== "active") {
              loopStopped = true;
              this.abortOtherInFlight(reqId);
              this.wakeSlotWaiter();
            }
            return "abort";
          }
          if (flow === "reobserve") {
            shouldReobserve = true;
            ac.abort();
            return "reobserve";
          }
          if (flow === "done") {
            sawDone = true;
            loopStopped = true;
            this.wakeSlotWaiter();
            return "ok";
          }
          if (flow === "watch") {
            sawWatch = true;
            loopStopped = true;
            this.wakeSlotWaiter();
            return "ok";
          }
          if (flow === "wait") sawWait = true;
          if (flow === "keep") sawKeep = true;
          if (cmd.kind === "say") sawSay = true;
          if (flow === "action") {
            sawAction = true;
            tickActionSigs.push(normalizeCommandSignature(cmd));
            actionsThisTick += 1;
            if (actionsThisTick >= this.maxActionsPerTick) {
              cappedTick = true;
              ac.abort();
              return "cap";
            }
          }
          return "ok";
        }, "abort");

      if (escalateThink) {
        this.emitStatus("thinking", "检测到重复操作，正在切换思考模式…");
        this.recordTrace(epoch, `stuck_breaker: ${lastTickSig} (x${streakAtLaunch})`, "ok", undefined, tracker);
      } else if (turnIndex === 0 || this.tickTimestamps.length < 2) {
        this.emitStatus("thinking", this.formatLiveLabel("正在看图思考…"));
      }
      tracker.mark("req_sent", this.nowMs());

      try {
        const model = this.model;
        if (!model) return;
        streamLoop: for await (const chunk of model.streamTurn(
          {
            systemPrompt: buildSystemPrompt(),
            userText,
            jpegBase64: frame.jpegBase64,
            ...(previousJpegBase64 ? { previousJpegBase64 } : {}),
            ...(escalateThink
              ? { reasoningEffort: "medium" as const, temperature: 0.45, maxTokens: 1024 }
              : streakAtLaunch >= 3
                ? { temperature: 0.35 }
                : {}),
          },
          ac.signal,
        )) {
          if (isStaleEpoch()) return;
          if (reqId < latestExecutedReqId) {
            superseded = true;
            ac.abort();
            return;
          }
          if (!firstToken) {
            firstToken = true;
            consecutiveTransientErrors = 0;
            this.lastBrainHealthyMs = this.nowMs();
            tracker.mark("req_ack", this.lastBrainHealthyMs);
          }
          for (const res of parser.push(chunk)) {
            if (!res.ok) {
              sawParseError = res.raw;
              this.recordTrace(epoch, res.raw, "blocked", `parse_error: ${res.reason}`, tracker);
              continue;
            }
            const status = await applyCommand(res.command);
            if (status === "abort") return;
            if (status === "reobserve" || status === "cap") break streamLoop;
          }
        }
        if (!shouldReobserve && !cappedTick && !superseded && !isStaleEpoch()) {
          for (const res of parser.flush()) {
            if (!res.ok) {
              sawParseError = res.raw;
              this.recordTrace(epoch, res.raw, "blocked", `parse_error: ${res.reason}`, tracker);
              continue;
            }
            const status = await applyCommand(res.command);
            if (status === "abort") return;
            if (status === "reobserve" || status === "cap") break;
          }
        }
      } catch (err) {
        if (shouldReobserve || cappedTick || superseded) {
          // Intentionally aborted remaining lines to sample a fresh live frame or honor a newer response.
        } else if (ac.signal.aborted || isStaleEpoch()) {
          return;
        } else {
          const msg = redactSecrets(err instanceof Error ? err.message : String(err));
          if (
            this.pipelineDepth > 1 &&
            consecutiveTransientErrors === 0 &&
            /\b(429|502|503|504)\b|rate|timeout|econnreset|socket/i.test(msg)
          ) {
            consecutiveTransientErrors += 1;
            this.recordTrace(epoch, "transient_model_error", "blocked", msg, tracker);
            this.pauseLaunchUntilMs = Math.max(this.pauseLaunchUntilMs, this.nowMs() + 500);
            return;
          }
          loopStopped = true;
          this.abortOtherInFlight(reqId);
          this.interruption.finishTask();
          this.continuous = false;
          await this.releaseHeldNow();
          this.listener.onError?.(msg);
          this.emitStatus("idle", `模型调用失败: ${msg.slice(0, 32)}`);
          return;
        }
      } finally {
        this.activeAborts.delete(reqId);
      }

      await enqueueExec(async () => {
        if (superseded || reqId < latestExecutedReqId) return;
        if (sawDone || sawWatch || loopStopped) return;
        if (!isEpochLive()) return;

        const tickEnd = this.nowMs();
        this.lastBrainHealthyMs = tickEnd;
        if (firstToken && (sawAction || sawKeep || sawWait || sawSay)) {
          this.tickTimestamps.push(tickEnd);
          if (this.tickTimestamps.length > 10) this.tickTimestamps.shift();
        }

        if (shouldReobserve) {
          consecutiveStale += 1;
          if (consecutiveStale > 4) {
            loopStopped = true;
            this.abortOtherInFlight(reqId);
            this.interruption.finishTask();
            this.continuous = false;
            await this.releaseHeldNow();
            this.emitStatus("idle", "画面持续变化，已暂停等待确认");
            return;
          }
          note = "Previous target region changed before clicking; re-observe the fresh frame.";
          return;
        }
        consecutiveStale = 0;

        if (sawAction) {
          consecutiveParseErrors = 0;
          consecutiveEmptyResponses = 0;
          staticTicks = 0;
          this.consecutiveWatchExpiries = 0;
          const sig = tickActionSigs.join(" ; ");
          if (sig && sig === lastTickSig) {
            repeatStreak += 1;
          } else {
            lastTickSig = sig;
            repeatStreak = sig ? 1 : 0;
          }
          this.emitStatus("active", this.formatLiveLabel("执行中"));
        } else if (sawSkippedDuplicate) {
          consecutiveParseErrors = 0;
          consecutiveEmptyResponses = 0;
        } else if (sawKeep) {
          consecutiveParseErrors = 0;
          consecutiveEmptyResponses = 0;
          repeatStreak = 0;
          lastTickSig = "";
          this.emitStatus("active", this.formatLiveLabel("执行中"));
          if (!frameChanged && this.heldKeys.size === 0 && this.heldButtons.size === 0) {
            staticTicks += 1;
            const backoff = Math.min(1200, 350 + staticTicks * 200);
            this.staticPauseUntilMs = Math.max(this.staticPauseUntilMs, tickEnd + backoff);
            return;
          }
          staticTicks = 0;
        } else if (sawWait) {
          consecutiveParseErrors = 0;
          consecutiveEmptyResponses = 0;
        } else if (sawParseError !== null && (this.continuous || consecutiveParseErrors < 3)) {
          consecutiveParseErrors += 1;
          consecutiveEmptyResponses = 0;
          note = `Your last output was not a valid command ("${sawParseError.slice(0, 60)}"). Reply ONLY with 1-3 raw commands such as keep, wait 1500, hold w, click X Y, or done "summary".`;
          this.pauseLaunchUntilMs = Math.max(
            this.pauseLaunchUntilMs,
            tickEnd + Math.min(1500, 250 * consecutiveParseErrors),
          );
        } else if (!firstToken && (this.continuous || consecutiveEmptyResponses < 2)) {
          consecutiveEmptyResponses += 1;
          note =
            "Your last response emitted no command (likely exhausted token budget while thinking). Keep thinking very brief and output 1-2 raw commands immediately.";
          this.pauseLaunchUntilMs = Math.max(
            this.pauseLaunchUntilMs,
            tickEnd + (this.continuous ? 350 : 250 * consecutiveEmptyResponses),
          );
        } else if (inFlight.size <= 1 && this.interruption.snapshot().phase === "active") {
          loopStopped = true;
          this.interruption.finishTask();
          this.continuous = false;
          await this.releaseHeldNow();
          const stopLabel = sawParseError
            ? "模型输出格式异常，已暂停"
            : !firstToken
              ? "模型连续空输出，已暂停"
              : "已结束";
          this.emitStatus("idle", stopLabel);
        }
        tracker.mark("next_frame", this.nowMs());
      }, undefined);
    };

    try {
      while (!isStaleEpoch()) {
        if (!this.model) break;
        const snap = this.interruption.snapshot();
        if (snap.phase === "soft_paused") {
          if (inFlight.size > 0) {
            await this.waitForSlotOrTimeout(100);
            continue;
          }
          if (!(await this.waitWhileSoftPaused(epoch))) break;
          continue;
        }
        if (snap.phase !== "active") break;

        if (this.blockingActionEpoch === epoch || this.confirmWaiters.size > 0) {
          await this.waitForSlotOrTimeout(80);
          continue;
        }

        const escalateThink = repeatStreak >= 5 && (repeatStreak - 5) % 4 === 0;
        if (escalateThink && inFlight.size > 0) {
          await Promise.allSettled(Array.from(inFlight));
          continue;
        }

        const effectiveDepth = escalateThink || !this.continuous ? 1 : this.pipelineDepth;
        if (inFlight.size >= effectiveDepth) {
          await this.waitForSlotOrTimeout(Math.max(10, Math.min(200, this.targetTickMs)));
          continue;
        }

        const now = this.nowMs();
        const readyAt = Math.max(nextLaunchAt, this.pauseLaunchUntilMs, this.staticPauseUntilMs);
        if (now < readyAt) {
          await this.waitForSlotOrTimeout(readyAt - now);
          if (this.customSleep) {
            nextLaunchAt = 0;
            this.pauseLaunchUntilMs = 0;
            this.staticPauseUntilMs = 0;
          }
          continue;
        }

        const tickStart = this.nowMs();
        const tracker = new TimingTracker();
        tracker.mark("frame_start", tickStart);
        const frame = await this.frameProvider({ highDetail: !this.continuous });
        tracker.mark("frame_ready", this.nowMs());
        if (isStaleEpoch()) break;
        if (!frame) {
          loopStopped = true;
          this.abortInFlight();
          this.interruption.finishTask();
          this.continuous = false;
          await this.releaseHeldNow();
          this.listener.onError?.("无法获取屏幕画面（请检查屏幕录制权限）");
          this.emitStatus("idle", "无法获取屏幕画面");
          break;
        }

        // Avoid launching a redundant overlapped request for the exact same frame when no key is held.
        if (
          inFlight.size > 0 &&
          this.prevFrameSeq !== null &&
          frame.seq === this.prevFrameSeq &&
          this.heldKeys.size === 0 &&
          this.heldButtons.size === 0
        ) {
          await this.waitForSlotOrTimeout(Math.max(20, this.targetTickMs));
          continue;
        }

        const frameChanged = this.prevFrameSeq === null || this.prevFrameSeq !== frame.seq;
        const previousJpegBase64 = frameChanged ? this.prevThumbBase64 : undefined;
        // Advance prevFrameSeq/prevThumbBase64 at launch so overlapped requests receive accurate motion context.
        this.prevFrameSeq = frame.seq;
        if (frame.thumbBase64) this.prevThumbBase64 = frame.thumbBase64;

        const useAnchor = DEICTIC_RE.test(this.currentGoal) ? this.userAnchor : null;
        const streakAtLaunch = repeatStreak;
        let effectiveNote = note;
        if (escalateThink) {
          effectiveNote = `STUCK BREAKER: You repeated "${lastTickSig}" ${streakAtLaunch} times in a row. Do NOT repeat "${lastTickSig}" again! Carefully inspect the current screenshot: look for dialogue choice bubbles on the right side, a confirm/close/skip button, an [F] prompt, a popup/tutorial, or a different direction around an obstacle. Emit a DIFFERENT action.`;
        } else if (streakAtLaunch >= 3 && !effectiveNote) {
          effectiveNote = `Notice: "${lastTickSig}" already repeated ${streakAtLaunch}x. Verify the screen is actually advancing; if not, try a different action (e.g. click a dialogue option on the right, press f/Space/Escape, or turn).`;
        }
        const userText = formatTurnUserText({
          goal: this.currentGoal,
          ctx: {
            width: frame.width,
            height: frame.height,
            ...(this.environmentHint ? { environmentHint: this.environmentHint } : {}),
          },
          // Hide repetitive history on slow-brain recovery ticks so the model cannot mimic itself.
          history: escalateThink ? [] : this.history,
          held: this.held,
          continuous: this.continuous,
          hasPreviousFrame: Boolean(previousJpegBase64),
          anchor: useAnchor,
          note: effectiveNote,
        });
        note = undefined;

        const reqId = ++this.nextReqId;
        const turnIndex = turn++;
        const ac = new AbortController();
        this.activeAborts.set(reqId, ac);
        const runPromise = processRequest({
          reqId,
          turnIndex,
          reqStartedAt: tickStart,
          frame,
          frameChanged,
          previousJpegBase64,
          escalateThink,
          userText,
          tracker,
          streakAtLaunch,
          ac,
        }).finally(() => {
          inFlight.delete(runPromise);
          this.activeAborts.delete(reqId);
          this.wakeSlotWaiter();
        });
        inFlight.add(runPromise);

        if (effectiveDepth === 1) {
          await runPromise;
          const after = this.nowMs();
          if (this.pipelineDepth === 1) {
            const minEnd = Math.max(after + this.settleDelayMs, tickStart + this.minTickMs);
            nextLaunchAt = Math.max(nextLaunchAt, minEnd);
          } else {
            nextLaunchAt = after;
          }
        } else {
          nextLaunchAt = tickStart + this.targetTickMs;
        }
      }

      if (inFlight.size > 0) {
        await Promise.allSettled(Array.from(inFlight));
      }
      await execChain;
    } finally {
      if (this.interruption.snapshot().epoch === epoch) {
        this.stopHoldRenewer();
      }
    }
  }

  private async executeParsed(
    cmd: ParsedCommand,
    epoch: number,
    baseFrameSeq: number,
    tracker: TimingTracker,
    reqId: number,
  ): Promise<"continue" | "action" | "wait" | "keep" | "done" | "watch" | "reobserve" | "abort"> {
    const entrySnap = this.interruption.snapshot();
    if (entrySnap.epoch !== epoch || (entrySnap.phase !== "active" && entrySnap.phase !== "soft_paused")) {
      return "abort";
    }
    tracker.mark("line_ready", this.nowMs());

    switch (cmd.kind) {
      case "say": {
        const now = this.nowMs();
        if (cmd.text !== this.lastSayText || now - this.lastSayMs >= 15000) {
          this.lastSayText = cmd.text;
          this.lastSayMs = now;
          this.listener.onSay?.(cmd.text);
        }
        // Intentionally omit `say` from `history` so it never seeds a greedy repetition loop.
        return "continue";
      }
      case "point":
        this.listener.onOverlay?.({ kind: "candidate", x: cmd.x, y: cmd.y, label: cmd.label });
        this.history.push(cmd.raw);
        return "continue";
      case "open_app":
      case "open_url": {
        if (!(await this.waitWhileSoftPaused(epoch))) {
          const snap = this.interruption.snapshot();
          this.recordTrace(epoch, cmd.raw, "blocked", `gate phase is ${snap.phase}`, tracker);
          return "abort";
        }
        const isApp = cmd.kind === "open_app";
        const fn = isApp ? this.openAppFn : this.openUrlFn;
        if (!fn) {
          this.history.push(`${cmd.raw} -> FAILED: unsupported in this host`);
          this.recordTrace(epoch, cmd.raw, "blocked", "system action unsupported", tracker);
          return "continue";
        }
        this.abortOtherInFlight(reqId);
        this.blockingActionEpoch = epoch;
        try {
          this.emitStatus("active", isApp ? `正在打开：${cmd.name.slice(0, 20)}` : "正在打开网页…");
          const res = await fn(isApp ? cmd.name : cmd.url);
          const doneAt = this.nowMs();
          tracker.mark("act_done", doneAt);
          if (res.ok) {
            this.lastCommittedNav = { reqId, atMs: doneAt };
            this.history.push(`${cmd.raw} -> OK: ${res.message}`);
            this.recordTrace(epoch, cmd.raw, "ok", undefined, tracker);
            const settle = isApp ? 900 : 1500;
            this.pauseLaunchUntilMs = Math.max(this.pauseLaunchUntilMs, doneAt + settle);
            // Give web pages slightly longer to paint before the next screenshot.
            await this.sleepMs(settle);
            const afterSnap = this.interruption.snapshot();
            return afterSnap.epoch === epoch && (afterSnap.phase === "active" || afterSnap.phase === "soft_paused")
              ? "action"
              : "abort";
          }
          this.history.push(`${cmd.raw} -> FAILED: ${res.message}`);
          this.recordTrace(epoch, cmd.raw, "blocked", res.message, tracker);
          return "action";
        } finally {
          if (this.blockingActionEpoch === epoch) this.blockingActionEpoch = 0;
          this.wakeSlotWaiter();
        }
      }
      case "keep":
        return "keep";
      case "release_all": {
        await this.releaseHeldNow();
        tracker.mark("act_done", this.nowMs());
        this.pushHistory("release all");
        this.recordTrace(epoch, cmd.raw, "ok", undefined, tracker);
        return "action";
      }
      case "wait": {
        const hasHeld = this.heldKeys.size > 0 || this.heldButtons.size > 0;
        const pipelinedContinuous = this.pipelineDepth > 1 && this.continuous;
        // Never stay blind while holding a key; in continuous pipelined mode keep short trailing
        // waits (e.g. `wait 400` after a click) from stalling the next overlapped frame.
        const cap = hasHeld ? 180 : pipelinedContinuous && cmd.ms < 1200 ? 200 : this.continuous ? 2500 : 10000;
        const clamped = Math.min(cmd.ms, cap);
        const isBlockingWait = !hasHeld && (pipelinedContinuous ? clamped >= 1200 : clamped >= 500);
        if (isBlockingWait) {
          this.abortOtherInFlight(reqId);
          this.blockingActionEpoch = epoch;
          const sec = (clamped / 1000).toFixed(1).replace(/\.0$/, "");
          this.emitStatus("thinking", `等待 ${sec} 秒…`);
        }
        if (isBlockingWait || !pipelinedContinuous) {
          this.pauseLaunchUntilMs = Math.max(this.pauseLaunchUntilMs, this.nowMs() + clamped);
        }
        this.recordTrace(epoch, cmd.raw, "ok", undefined, tracker);
        try {
          await this.sleepMs(clamped);
        } finally {
          if (isBlockingWait) {
            if (this.blockingActionEpoch === epoch) this.blockingActionEpoch = 0;
            this.wakeSlotWaiter();
          }
        }
        const afterWait = this.interruption.snapshot();
        return afterWait.epoch === epoch && (afterWait.phase === "active" || afterWait.phase === "soft_paused")
          ? hasHeld
            ? "action"
            : "wait"
          : "abort";
      }
      case "done":
        this.abortOtherInFlight(reqId);
        this.continuous = false;
        this.interruption.finishTask();
        await this.releaseHeldNow();
        this.listener.onOverlay?.({ kind: "clear" });
        this.recordTrace(epoch, cmd.raw, "ok", undefined, tracker);
        this.emitStatus("idle", cmd.summary ? `完成：${cmd.summary.slice(0, 24)}` : "已完成");
        this.listener.onHandEvent?.(`hand.done: ${cmd.summary || this.currentGoal}`);
        return "done";
      case "watch": {
        this.abortOtherInFlight(reqId);
        const watchId = `w_${++this.watchSeq}`;
        this.waitingWatchId = watchId;
        this.waitingWatchEpoch = epoch;
        await this.driver.addWatch({
          watch_id: watchId,
          epoch,
          roi: cmd.roi,
          predicate: cmd.predicate,
          ttl_ms: cmd.ttlMs,
          on_hit: cmd.onHit,
        });
        this.listener.onOverlay?.({ kind: "watch_roi", watchId, roi: cmd.roi, label: "等待变化" });
        this.emitStatus("watching", "正在等待区域变化…");
        this.history.push(cmd.raw);
        this.recordTrace(epoch, cmd.raw, "ok", undefined, tracker);
        return "watch";
      }
      case "action": {
        if (!(await this.waitWhileSoftPaused(epoch))) {
          const snap = this.interruption.snapshot();
          this.recordTrace(epoch, cmd.raw, "blocked", `gate phase is ${snap.phase}`, tracker);
          return "abort";
        }
        if (cmd.target) {
          this.listener.onOverlay?.({ kind: "confirmed", x: cmd.target.x, y: cmd.target.y });
        }
        if (this.tickTimestamps.length < 2) {
          this.emitStatus("active", this.formatLiveLabel(`执行：${cmd.raw.slice(0, 20)}`));
        }
        const outcome = await this.dispatcher.dispatch({
          epoch,
          action: cmd.action,
          nowMs: this.nowMs(),
          baseFrameSeq,
          target: cmd.target,
        });

        if (outcome.status === "executed") {
          const doneAt = this.nowMs();
          this.trackExecutedAction(cmd.action);
          if (cmd.action.kind === "click" && cmd.action.x !== undefined && cmd.action.y !== undefined) {
            this.lastCommittedClick = {
              reqId,
              x: cmd.action.x,
              y: cmd.action.y,
              button: cmd.action.button,
              atMs: doneAt,
            };
          } else if (cmd.action.kind === "type_text") {
            this.lastCommittedType = { reqId, text: cmd.action.text, atMs: doneAt };
            this.abortOtherInFlight(reqId);
          } else if (
            cmd.action.kind === "key_chord" &&
            cmd.action.codes.some(
              (c) => c === "MetaLeft" || c === "MetaRight" || c === "ControlLeft" || c === "ControlRight",
            )
          ) {
            // Abort speculative frames captured before shortcuts like Cmd+N / Cmd+A / Cmd+T / Cmd+V.
            this.abortOtherInFlight(reqId);
          }
          tracker.mark("act_done", doneAt);
          if (cmd.target) {
            this.listener.onOverlay?.({ kind: "click_pulse", x: cmd.target.x, y: cmd.target.y });
          }
          this.pushHistory(cmd.raw);
          this.recordTrace(epoch, cmd.raw, "ok", undefined, tracker);
          return "action";
        }

        if (outcome.status === "needs_confirmation") {
          this.abortOtherInFlight(reqId);
          this.blockingActionEpoch = epoch;
          try {
            const item = outcome.confirmation;
            this.emitStatus("confirming", `等待确认：${item.summary}`);
            this.listener.onConfirmationRequired?.(item);
            const approved = await this.waitForConfirmation(item);
            if (!approved || this.interruption.snapshot().epoch !== epoch) {
              this.history.push(`cancelled(confirm): ${cmd.raw}`);
              this.recordTrace(epoch, cmd.raw, "blocked", "confirmation_rejected", tracker);
              return this.interruption.snapshot().epoch === epoch ? "continue" : "abort";
            }
            const retry = await this.dispatcher.dispatch({
              epoch,
              action: cmd.action,
              nowMs: this.nowMs(),
              baseFrameSeq,
              target: cmd.target,
              confirmationId: item.id,
            });
            if (retry.status === "executed") {
              const doneAt = this.nowMs();
              this.trackExecutedAction(cmd.action);
              if (cmd.action.kind === "click" && cmd.action.x !== undefined && cmd.action.y !== undefined) {
                this.lastCommittedClick = {
                  reqId,
                  x: cmd.action.x,
                  y: cmd.action.y,
                  button: cmd.action.button,
                  atMs: doneAt,
                };
              } else if (cmd.action.kind === "type_text") {
                this.lastCommittedType = { reqId, text: cmd.action.text, atMs: doneAt };
                this.abortOtherInFlight(reqId);
              }
              tracker.mark("act_done", doneAt);
              this.pushHistory(cmd.raw);
              this.recordTrace(epoch, cmd.raw, "ok", undefined, tracker);
              return "action";
            }
            this.recordTrace(epoch, cmd.raw, "blocked", "reason" in retry ? retry.reason : "failed", tracker);
            return "abort";
          } finally {
            if (this.blockingActionEpoch === epoch) this.blockingActionEpoch = 0;
            this.wakeSlotWaiter();
          }
        }

        if (outcome.status === "stale") {
          this.history.push(`stale: ${cmd.raw}`);
          this.recordTrace(epoch, cmd.raw, "stale", outcome.reason, tracker);
          return "reobserve";
        }

        if (outcome.reason.startsWith("PERMISSION_DENIED")) {
          this.continuous = false;
          this.interruption.finishTask();
          await this.releaseHeldNow();
          this.listener.onError?.("缺少辅助功能权限，系统拦截了键鼠操作，请点「权限」开启后重试");
          this.emitStatus("idle", "缺少辅助功能权限");
        } else if (outcome.reason.startsWith("ELEVATION_REQUIRED")) {
          this.continuous = false;
          this.interruption.finishTask();
          await this.releaseHeldNow();
          this.listener.onError?.("当前窗口权限更高，需要以管理员权限运行驱动");
          this.emitStatus("idle", "需要管理员权限");
        }
        this.history.push(`${outcome.status}: ${cmd.raw} (${outcome.reason})`);
        this.recordTrace(epoch, cmd.raw, "blocked", outcome.reason, tracker);
        return outcome.status === "denied" ? "continue" : "abort";
      }
    }
  }

  private waitForConfirmation(item: PendingConfirmation): Promise<boolean> {
    const ttl = Math.max(50, Math.min(this.confirmationTtlMs, item.expiresAtMs - this.nowMs()));
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        this.confirmWaiters.delete(item.id);
        this.confirmations.reject(item.id);
        // Never auto-execute on timeout.
        this.listener.onConfirmationResolved?.(item.id, false, "timeout");
        resolve(false);
      }, ttl);
      this.confirmWaiters.set(item.id, { resolve, timer });
    });
  }

  private recordTrace(
    epoch: number,
    raw: string,
    outcome: ActionTrace["outcome"],
    reason: string | undefined,
    tracker: TimingTracker,
  ): void {
    this.listener.onTrace?.({
      epoch,
      raw,
      outcome,
      ...(reason ? { reason } : {}),
      clocks: tracker.summarize(),
      tsMs: this.nowMs(),
    });
  }
}

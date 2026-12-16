import assert from "node:assert/strict";
import test from "node:test";
import {
  OpenAICompatibleVisionProvider,
  QwenRealtimeClient,
  RecordingDriver,
  SessionActor,
  StreamCommandParser,
  parseCommandLine,
  type SessionStatus,
  type VisionModelProvider,
  type WebSocketLike,
} from "../src/index.js";

class FakeWebSocket implements WebSocketLike {
  readyState = 0;
  sent: Array<Record<string, unknown>> = [];
  private listeners = new Map<string, Array<(ev?: unknown) => void>>();

  addEventListener(type: string, listener: (ev?: any) => void): void {
    const list = this.listeners.get(type) ?? [];
    list.push(listener);
    this.listeners.set(type, list);
  }
  send(data: string): void {
    this.sent.push(JSON.parse(data) as Record<string, unknown>);
  }
  close(): void {
    this.readyState = 3;
    this.emit("close", { code: 1000 });
  }
  open(): void {
    this.readyState = 1;
    this.emit("open");
  }
  receive(obj: Record<string, unknown>): void {
    this.emit("message", { data: JSON.stringify(obj) });
  }
  private emit(type: string, ev?: unknown): void {
    for (const fn of this.listeners.get(type) ?? []) fn(ev);
  }
}

test("parseCommandLine parses watch diff/color with optional pre-authorized key", () => {
  const c = parseCommandLine("watch color 100 200 50 40 200-255 0-20 0-20 3 15000 press Space");
  assert.ok(c && c.ok && c.command.kind === "watch");
  assert.deepEqual(c.command.roi, { x: 100, y: 200, w: 50, h: 40 });
  assert.deepEqual(c.command.predicate, {
    kind: "mean_color",
    r: [200, 255],
    g: [0, 20],
    b: [0, 20],
    consecutive_frames: 3,
  });
  assert.equal(c.command.ttlMs, 15000);
  assert.deepEqual(c.command.onHit, { kind: "key_tap", code: "Space", hold_ms: 50 });
});

test("OpenAICompatibleVisionProvider streams SSE deltas and scrubs API key on error", async () => {
  const encoder = new TextEncoder();
  const sse = [
    'data: {"choices":[{"delta":{"content":"click 10 "}}]}\n\n',
    'data: {"choices":[{"delta":{"content":"20\\n"}}]}\n\n',
    "data: [DONE]\n\n",
  ].join("");

  const provider = new OpenAICompatibleVisionProvider({
    apiKey: "sk-supersecretkey123456",
    fetchFn: async () =>
      new Response(
        new ReadableStream({
          start(c) {
            c.enqueue(encoder.encode(sse.slice(0, 30)));
            c.enqueue(encoder.encode(sse.slice(30)));
            c.close();
          },
        }),
        { status: 200 },
      ),
  });

  const chunks: string[] = [];
  for await (const d of provider.streamTurn(
    { systemPrompt: "sys", userText: "usr", jpegBase64: "AAAA" },
    new AbortController().signal,
  )) {
    chunks.push(d);
  }
  assert.equal(chunks.join(""), "click 10 20\n");

  const failing = new OpenAICompatibleVisionProvider({
    apiKey: "sk-supersecretkey123456",
    fetchFn: async () =>
      new Response("invalid key sk-supersecretkey123456", { status: 401 }),
  });
  await assert.rejects(async () => {
    for await (const _ of failing.streamTurn(
      { systemPrompt: "sys", userText: "usr", jpegBase64: "AAAA" },
      new AbortController().signal,
    )) {
      // noop
    }
  }, (err: Error) => !err.message.includes("sk-supersecretkey123456"));
});

test("SessionActor executes line 1 while stream is still open and aborts on voice revision", async () => {
  const driver = new RecordingDriver();
  const statuses: SessionStatus[] = [];
  let releaseSecondChunk!: () => void;
  let aborted = false;

  const model: VisionModelProvider = {
    name: "fake-stream",
    async *streamTurn(_input, signal) {
      signal.addEventListener("abort", () => {
        aborted = true;
      });
      yield "click 100 200\n";
      await new Promise<void>((resolve) => {
        releaseSecondChunk = resolve;
        signal.addEventListener("abort", () => resolve());
      });
      if (!signal.aborted) {
        yield "press cmd+enter\n";
      }
    },
  };

  let now = 1000;
  const session = new SessionActor(
    driver,
    model,
    async () => ({ seq: 2, width: 1280, height: 720, jpegBase64: "AAAA", tsMs: now }),
    { onStatus: (s) => statuses.push(s) },
    { nowMs: () => now, sleepMs: async () => {}, confirmationTtlMs: 80 },
  );

  const runPromise = session.submitGoal("发给张三");
  // Give microtasks a tick so line 1 executes before chunk 2 is released.
  await new Promise((r) => setTimeout(r, 15));
  const actsBeforeChunk2 = driver.calls.filter((c) => c.method === "act");
  assert.equal(actsBeforeChunk2.length, 1, "line 1 must execute before stream finishes");

  // User interrupts with "停" before chunk 2 arrives.
  await session.onPartialTranscript("停");
  releaseSecondChunk();
  await runPromise;

  assert.equal(aborted, true, "in-flight vision stream must abort on stop");
  const actsAfter = driver.calls.filter((c) => c.method === "act");
  assert.equal(actsAfter.length, 1, "second action must never execute after stop");
  assert.ok(statuses.some((s) => s.phase === "idle"));
});

test("SessionActor rejects high-risk action on confirmation timeout (never auto-executes)", async () => {
  const driver = new RecordingDriver();
  const resolved: Array<{ approved: boolean; reason?: string }> = [];
  let calls = 0;

  const model: VisionModelProvider = {
    name: "fake-risky",
    async *streamTurn() {
      calls++;
      if (calls === 1) {
        yield 'press cmd+enter\ndone "checked"\n';
      }
    },
  };

  const session = new SessionActor(
    driver,
    model,
    async () => ({ seq: 2, width: 1280, height: 720, jpegBase64: "AAAA", tsMs: Date.now() }),
    {
      onConfirmationResolved: (_id, approved, reason) => resolved.push({ approved, reason }),
    },
    { confirmationTtlMs: 60, sleepMs: async () => {} },
  );

  await session.submitGoal("发送消息");
  assert.equal(driver.calls.filter((c) => c.method === "act").length, 0);
  assert.equal(resolved.length, 1);
  assert.equal(resolved[0]?.approved, false);
  assert.equal(resolved[0]?.reason, "timeout");
});

test("QwenRealtimeClient stays audio-only and handles transcripts, cancel, and hand events", () => {
  let fake!: FakeWebSocket;
  const events: string[] = [];
  const client = new QwenRealtimeClient(
    {
      apiKey: "sk-qwen-test",
      createWebSocket: () => {
        fake = new FakeWebSocket();
        return fake;
      },
    },
    {
      onSpeechStarted: () => events.push("speech_start"),
      onPartialTranscript: (t) => events.push(`partial:${t}`),
      onFinalTranscript: (t) => events.push(`final:${t}`),
      onAudioDelta: (b) => events.push(`audio:${b}`),
    },
  );

  client.connect();
  fake.open();
  assert.equal(fake.sent[0]?.type, "session.update");
  client.sendAudioBase64("AQID");
  assert.equal(fake.sent[1]?.type, "input_audio_buffer.append");
  client.cancelResponse();
  assert.equal(fake.sent[2]?.type, "response.cancel");
  client.notifyHandEvent("hand.done: saved");
  assert.equal(fake.sent[3]?.type, "conversation.item.create");

  fake.receive({ type: "input_audio_buffer.speech_started" });
  fake.receive({ type: "conversation.item.input_audio_transcription.delta", item_id: "i1", text: "", stash: "改发" });
  fake.receive({ type: "conversation.item.input_audio_transcription.delta", item_id: "i1", text: "改发", stash: "给" });
  fake.receive({ type: "conversation.item.input_audio_transcription.completed", item_id: "i1", transcript: "改发给李四" });
  fake.receive({ type: "response.audio.delta", delta: "BBBB" });

  assert.deepEqual(events, ["speech_start", "partial:改发", "partial:改发给", "final:改发给李四", "audio:BBBB"]);
  client.disconnect();
});

test("parseCommandLine supports open_app and restricts open_url to http(s)", () => {
  const app = parseCommandLine('open_app "Safari"');
  assert.ok(app && app.ok && app.command.kind === "open_app" && app.command.name === "Safari");
  const okUrl = parseCommandLine('open_url "https://ys.mihoyo.com/cloud"');
  assert.ok(okUrl && okUrl.ok && okUrl.command.kind === "open_url");
  const badUrl = parseCommandLine('open_url "file:///etc/passwd"');
  assert.ok(badUrl && !badUrl.ok);
});

test("SessionActor waits out transient soft_paused and recovers on backchannel", async () => {
  const driver = new RecordingDriver();
  let calls = 0;
  let now = 1000;
  let session!: SessionActor;

  const model: VisionModelProvider = {
    name: "fake-soft-pause",
    async *streamTurn() {
      calls++;
      if (calls === 1) {
        // Trigger soft_paused right before the action arrives.
        await session.onSpeechFrame(true);
        now += 100;
        await session.onSpeechFrame(true);
        yield 'press Return\ndone "ok"\n';
      }
    },
  };

  session = new SessionActor(
    driver,
    model,
    async () => ({ seq: 2, width: 1280, height: 720, jpegBase64: "AAAA", tsMs: now }),
    {},
    {
      nowMs: () => now,
      sleepMs: async (ms) => {
        now += ms;
        if (session.interruption.snapshot().phase === "soft_paused" && now >= 1180) {
          await session.onPartialTranscript("嗯");
        }
      },
      softPauseWaitMs: 1000,
    },
  );

  await session.submitGoal("按回车");
  assert.equal(driver.calls.filter((c) => c.method === "act").length, 1);
});

test("SessionActor re-observes on stale click and runs open_app/open_url fallback", async () => {
  const driver = new RecordingDriver();
  const openedApps: string[] = [];
  const openedUrls: string[] = [];
  let now = 1000;
  let turn = 0;
  let session!: SessionActor;

  const model: VisionModelProvider = {
    name: "fake-stale-and-open",
    async *streamTurn() {
      turn++;
      if (turn === 1) {
        // Record base frame 2, then simulate a late change near (100, 100) after 2000 ms.
        session.frames.record({ seq: 2, tsMs: now, changedRect: null });
        now += 2000;
        session.frames.record({ seq: 4, tsMs: now, changedRect: { x: 90, y: 90, w: 30, h: 30 } });
        yield "click 100 100\n";
      } else if (turn === 2) {
        yield 'open_app "云原神"\n';
      } else if (turn === 3) {
        yield 'open_url "https://ys.mihoyo.com/cloud"\ndone "opened"\n';
      }
    },
  };

  session = new SessionActor(
    driver,
    model,
    async () => ({ seq: (turn + 1) * 2, width: 1280, height: 720, jpegBase64: "AAAA", tsMs: now }),
    {},
    {
      nowMs: () => now,
      sleepMs: async (ms) => {
        now += ms;
      },
      openApp: async (name) => {
        openedApps.push(name);
        return { ok: false, message: "app not installed: 云原神" };
      },
      openUrl: async (url) => {
        openedUrls.push(url);
        return { ok: true, message: "opened ys.mihoyo.com" };
      },
    },
  );

  await session.submitGoal("打开云原神");
  assert.equal(driver.calls.filter((c) => c.method === "act").length, 0);
  assert.deepEqual(openedApps, ["云原神"]);
  assert.deepEqual(openedUrls, ["https://ys.mihoyo.com/cloud"]);
});

test("SessionActor continues after wait-only turn, re-checks on watch_expired, and ignores user_yield after done", async () => {
  const driver = new RecordingDriver();
  const statuses: SessionStatus[] = [];
  let turn = 0;

  const model: VisionModelProvider = {
    name: "fake-wait-watch",
    async *streamTurn() {
      turn++;
      if (turn === 1) {
        yield "wait 1500\n";
      } else if (turn === 2) {
        yield "watch diff 0 0 200 200 15 2 3000\n";
      } else if (turn === 3) {
        yield 'done "all good"\n';
      }
    },
  };

  const session = new SessionActor(
    driver,
    model,
    async () => ({ seq: turn * 2, width: 1280, height: 720, jpegBase64: "AAAA", tsMs: Date.now() }),
    { onStatus: (s) => statuses.push(s) },
    { sleepMs: async () => {} },
  );

  await session.submitGoal("等加载完");
  assert.equal(turn, 2, "wait-only turn must advance to turn 2 and register watch");

  // Simulate watch_expired -> should resume runLoop on turn 3 and reach done.
  await session.onDriverEvent({
    type: "event",
    event: "watch_expired",
    ts_ms: Date.now(),
    data: { watch_id: "w_1" },
  });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(turn, 3, "watch_expired must re-inspect the screen instead of abandoning the task");
  assert.equal(session.interruption.snapshot().phase, "idle");

  // Typing after done must NOT emit a spurious "yielded" status.
  await session.onDriverEvent({
    type: "event",
    event: "user_yield",
    ts_ms: Date.now(),
    data: { kind: "key_down", x: 100, y: 100 },
  });
  assert.equal(statuses.some((s) => s.phase === "yielded"), false);
});

test("SessionActor retries when model emits prose instead of a command, and resets status to idle if exhausted", async () => {
  const driver = new RecordingDriver();
  let turn = 0;
  let lastNote = "";
  const model: VisionModelProvider = {
    name: "fake-prose",
    async *streamTurn(input) {
      turn++;
      lastNote = input.userText;
      if (turn === 1) {
        yield "等待画面加载并观察后续状态。\n";
      } else {
        yield 'done "recovered"\n';
      }
    },
  };
  const session = new SessionActor(
    driver,
    model,
    async () => ({ seq: turn * 2, width: 1280, height: 720, jpegBase64: "AAAA", tsMs: Date.now() }),
    {},
    { sleepMs: async () => {} },
  );
  await session.submitGoal("等待");
  assert.equal(turn, 2);
  assert.ok(lastNote.includes("not a valid command"));
  assert.equal(session.interruption.snapshot().phase, "idle");

  // Also ensure watch consecutive_frames is clamped to 1..10.
  const w = parseCommandLine("watch diff 0 0 100 100 15 30 5000");
  assert.ok(w && w.ok && w.command.kind === "watch" && w.command.predicate.consecutive_frames === 10);
});

test("OpenAICompatibleVisionProvider defaults deepseek to low reasoning effort and supports disabling + previous frame", async () => {
  const bodies: Array<Record<string, unknown>> = [];
  const encoder = new TextEncoder();
  const provider = new OpenAICompatibleVisionProvider({
    apiKey: "sk-test1234567890",
    model: "deepseek-flash",
    fetchFn: async (_url, init) => {
      bodies.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
      return new Response(
        encoder.encode('data: {"choices":[{"delta":{"content":"keep\\n"}}]}\n\ndata: [DONE]\n\n'),
        { status: 200 },
      );
    },
  });
  let out = "";
  for await (const d of provider.streamTurn(
    { systemPrompt: "sys", userText: "usr", jpegBase64: "CURR", previousJpegBase64: "PREV" },
    new AbortController().signal,
  )) {
    out += d;
  }
  assert.equal(out.trim(), "keep");
  assert.equal(bodies[0]?.reasoning_effort, "low");
  assert.equal(bodies[0]?.max_tokens, 2048);
  const msgs = bodies[0]?.messages as Array<{ content: unknown[] }>;
  assert.equal(msgs[1]?.content.length, 3);

  for await (const _ of provider.streamTurn(
    { systemPrompt: "sys", userText: "usr", jpegBase64: "CURR", reasoningEffort: "none" },
    new AbortController().signal,
  )) {
    // noop
  }
  assert.deepEqual(bodies[1]?.thinking, { type: "disabled" });
});

test("SessionActor tracks held keys across keep ticks, passes 2nd frame, and releases on release all / stopTask", async () => {
  assert.deepEqual(parseCommandLine("keep"), { ok: true, command: { kind: "keep", raw: "keep" } });
  assert.deepEqual(parseCommandLine("release all"), {
    ok: true,
    command: { kind: "release_all", raw: "release all" },
  });

  const driver = new RecordingDriver();
  const seenPrompts: string[] = [];
  const seenPrev: Array<string | undefined> = [];
  let turn = 0;
  let session!: SessionActor;

  const model: VisionModelProvider = {
    name: "fake-stream-game",
    async *streamTurn(input) {
      turn++;
      seenPrompts.push(input.userText);
      seenPrev.push(input.previousJpegBase64);
      if (turn === 1) yield "hold w\n";
      else if (turn === 2) yield "keep\n";
      else if (turn === 3) yield "release all\n";
      else {
        await session.stopTask();
      }
    },
  };

  session = new SessionActor(
    driver,
    model,
    async () => ({
      seq: (turn + 1) * 2,
      width: 960,
      height: 620,
      jpegBase64: `FRAME_${turn + 1}`,
      thumbBase64: `THUMB_${turn + 1}`,
      tsMs: Date.now(),
    }),
    {},
    { sleepMs: async () => {}, holdRenewIntervalMs: 0 },
  );

  await session.startAutopilot("往左走");
  assert.equal(turn, 4);
  assert.ok(seenPrompts[0]?.includes("Continuous: on"));
  assert.ok(seenPrompts[1]?.includes("Held: KeyW"), `expected Held: KeyW in ${seenPrompts[1]}`);
  assert.equal(seenPrev[0], undefined);
  assert.equal(seenPrev[1], "THUMB_1");
  assert.ok(seenPrompts[3]?.includes("Held: none"));
  assert.deepEqual(session.held, []);
  assert.equal(session.interruption.snapshot().phase, "idle");
});

test("SessionActor compresses repeated history, deduplicates say, and escalates to slow-brain on repeat streak", async () => {
  const driver = new RecordingDriver();
  const says: string[] = [];
  const inputs: Array<{ text: string; reasoningEffort?: string }> = [];
  let turn = 0;
  let now = 1000;
  let session!: SessionActor;

  const model: VisionModelProvider = {
    name: "fake-stuck-loop",
    async *streamTurn(input) {
      turn++;
      inputs.push({ text: input.userText, ...(input.reasoningEffort ? { reasoningEffort: input.reasoningEffort } : {}) });
      if (turn <= 6) {
        yield 'click 380 300\nsay "对话中"\n';
      } else {
        yield 'click 600 320\ndone "broke out"\n';
      }
    },
  };

  session = new SessionActor(
    driver,
    model,
    async () => ({ seq: turn * 2, width: 768, height: 496, jpegBase64: "F", tsMs: now }),
    { onSay: (t) => says.push(t) },
    {
      nowMs: () => now,
      sleepMs: async (ms) => {
        now += ms;
      },
      holdRenewIntervalMs: 0,
    },
  );

  await session.startAutopilot("过剧情");
  assert.equal(turn, 7);
  assert.equal(says.length, 1, "identical say toast within 15 s must be deduplicated");
  assert.equal(inputs[2]?.text.includes('say "对话中"'), false, "say must not pollute Recent actions");
  assert.ok(inputs[3]?.text.includes("click 380 300 (x3)"), `expected RLE compression in ${inputs[3]?.text}`);
  // After 5 identical ticks (turns 1..5), turn 6 must escalate to medium reasoning effort with cleared history.
  assert.equal(inputs[5]?.reasoningEffort, "medium");
  assert.ok(inputs[5]?.text.includes("STUCK BREAKER"));
  assert.equal(inputs[5]?.text.includes("Recent actions:"), false);
});

test("SessionActor pipelines overlapped requests, aborts older in-flight turn, and drops stale late actions", async () => {
  const driver = new RecordingDriver();
  let calls = 0;
  let seq = 0;
  let concurrent = 0;
  let maxConcurrent = 0;
  let req1Aborted = false;
  let releaseReq1!: () => void;
  const req1Gate = new Promise<void>((r) => {
    releaseReq1 = r;
  });

  const model: VisionModelProvider = {
    name: "fake-pipeline-order",
    async *streamTurn(_input, signal) {
      const id = ++calls;
      concurrent += 1;
      maxConcurrent = Math.max(maxConcurrent, concurrent);
      try {
        if (id === 1) {
          signal.addEventListener("abort", () => {
            req1Aborted = true;
          });
          await req1Gate;
          // Emit even after abort to verify reqId ordering guard drops late actions.
          yield "click 111 111\n";
        } else if (id === 2) {
          yield 'click 222 222\ndone "newer won"\n';
          releaseReq1();
        }
      } finally {
        concurrent -= 1;
      }
    },
  };

  const session = new SessionActor(
    driver,
    model,
    async () => {
      seq += 2;
      return { seq, width: 768, height: 496, jpegBase64: `F_${seq}`, tsMs: Date.now() };
    },
    {},
    { pipelineDepth: 2, targetTickMs: 20, holdRenewIntervalMs: 0 },
  );

  await session.startAutopilot("快速响应");
  assert.equal(maxConcurrent, 2, "two vision requests must overlap in flight");
  assert.equal(req1Aborted, true, "older in-flight request must be aborted once newer response runs");
  const clicks = driver.calls
    .filter((c) => c.method === "act")
    .map((c) => (c.args as { action: { kind: string; x?: number; y?: number } }).action);
  assert.equal(clicks.length, 1);
  assert.equal(clicks[0]?.x, 222);
  assert.equal(clicks[0]?.y, 222);
});

test("SessionActor skips duplicate one-shot click from an overlapped pre-commit frame", async () => {
  const driver = new RecordingDriver();
  const blockedReasons: string[] = [];
  let calls = 0;
  let seq = 0;
  let markReq2Started!: () => void;
  const req2Started = new Promise<void>((r) => {
    markReq2Started = r;
  });
  let markReq1Committed!: () => void;
  const req1Committed = new Promise<void>((r) => {
    markReq1Committed = r;
  });
  let markReq2Checked!: () => void;
  const req2Checked = new Promise<void>((r) => {
    markReq2Checked = r;
  });

  const model: VisionModelProvider = {
    name: "fake-pipeline-dedup",
    async *streamTurn(_input, signal) {
      const id = ++calls;
      if (id === 1) {
        await req2Started;
        await new Promise((r) => setTimeout(r, 5));
        if (!signal.aborted) yield "click 300 400\n";
      } else if (id === 2) {
        markReq2Started();
        await req1Committed;
        // Launched before req 1 clicked (300, 400); within 28 px -> must be skipped.
        if (!signal.aborted) yield "click 310 406\n";
      } else {
        await req2Checked;
        if (!signal.aborted) yield 'done "deduped"\n';
      }
    },
  };

  const session = new SessionActor(
    driver,
    model,
    async () => {
      seq += 2;
      return { seq, width: 768, height: 496, jpegBase64: `F_${seq}`, tsMs: Date.now() };
    },
    {
      onTrace: (t) => {
        if (t.outcome === "ok" && t.raw === "click 300 400") markReq1Committed();
        if (t.outcome === "blocked" && t.reason) {
          blockedReasons.push(t.reason);
          if (t.reason === "duplicate_overlapped_click") markReq2Checked();
        }
      },
    },
    { pipelineDepth: 2, targetTickMs: 20, holdRenewIntervalMs: 0 },
  );

  await session.startAutopilot("只点一次确认");
  const clicks = driver.calls
    .filter((c) => c.method === "act")
    .map((c) => (c.args as { action: { kind: string; x?: number; y?: number } }).action);
  assert.equal(clicks.length, 1, "overlapped duplicate click within 28 px must be skipped");
  assert.equal(clicks[0]?.x, 300);
  assert.equal(clicks[0]?.y, 400);
  assert.ok(blockedReasons.includes("duplicate_overlapped_click"));
});

test("parseCommandLine allows omitting mouse button before xN click repeat", () => {
  const c1 = parseCommandLine("click 384 248 x2");
  assert.ok(c1 && c1.ok && c1.command.kind === "action" && c1.command.action.kind === "click");
  assert.equal(c1.command.action.button, "left");
  assert.equal(c1.command.action.count, 2);

  const c2 = parseCommandLine("click 470 130 right x3");
  assert.ok(c2 && c2.ok && c2.command.kind === "action" && c2.command.action.kind === "click");
  assert.equal(c2.command.action.button, "right");
  assert.equal(c2.command.action.count, 3);
});

test("SessionActor runs single-shot goals serially and aborts stale overlapped requests on Cmd/Ctrl shortcuts", async () => {
  const driver = new RecordingDriver();
  let calls = 0;
  let seq = 0;
  let concurrent = 0;
  let maxConcurrent = 0;

  const serialModel: VisionModelProvider = {
    name: "fake-single-shot",
    async *streamTurn() {
      const id = ++calls;
      concurrent += 1;
      maxConcurrent = Math.max(maxConcurrent, concurrent);
      await new Promise((r) => setTimeout(r, 25));
      concurrent -= 1;
      if (id === 1) yield "press cmd+n\n";
      else yield 'done "ok"\n';
    },
  };
  const s1 = new SessionActor(
    driver,
    serialModel,
    async () => {
      seq += 2;
      return { seq, width: 768, height: 496, jpegBase64: "F", tsMs: Date.now() };
    },
    {},
    { pipelineDepth: 3, targetTickMs: 5, holdRenewIntervalMs: 0 },
  );
  await s1.submitGoal("新建文档");
  assert.equal(maxConcurrent, 1, "non-continuous single-shot goals must not overlap speculatively");

  // In continuous mode, a Cmd/Ctrl chord must abort an older/overlapped in-flight request.
  const driver2 = new RecordingDriver();
  let cCalls = 0;
  let req2Aborted = false;
  let markReq2Started!: () => void;
  const req2Started = new Promise<void>((r) => {
    markReq2Started = r;
  });
  const contModel: VisionModelProvider = {
    name: "fake-chord-abort",
    async *streamTurn(_input, signal) {
      const id = ++cCalls;
      if (id === 1) {
        await req2Started;
        yield "press cmd+n\n";
        yield 'done "new doc"\n';
      } else if (id === 2) {
        markReq2Started();
        signal.addEventListener("abort", () => {
          req2Aborted = true;
        });
        await new Promise<void>((resolve) => {
          signal.addEventListener("abort", () => resolve());
          setTimeout(resolve, 200);
        });
        if (!signal.aborted) yield "press cmd+a\n";
      }
    },
  };
  const s2 = new SessionActor(
    driver2,
    contModel,
    async () => {
      seq += 2;
      return { seq, width: 768, height: 496, jpegBase64: "F", tsMs: Date.now() };
    },
    {},
    { pipelineDepth: 3, targetTickMs: 10, holdRenewIntervalMs: 0 },
  );
  await s2.startAutopilot("新建");
  assert.equal(req2Aborted, true, "overlapped pre-shortcut request must be aborted after cmd+n");
  const acts = driver2.calls.filter((c) => c.method === "act");
  assert.equal(acts.length, 1);
});

test("SessionActor does not overwrite yielded status after open_url settle finishes", async () => {
  const driver = new RecordingDriver();
  const phases: string[] = [];
  let session!: SessionActor;
  const model: VisionModelProvider = {
    name: "fake-yield-during-open",
    async *streamTurn() {
      yield 'open_url "https://example.com"\n';
    },
  };
  session = new SessionActor(
    driver,
    model,
    async () => ({ seq: 2, width: 768, height: 496, jpegBase64: "F", tsMs: Date.now() }),
    { onStatus: (s) => phases.push(s.phase) },
    {
      holdRenewIntervalMs: 0,
      openUrl: async () => ({ ok: true, message: "opened" }),
      sleepMs: async () => {
        // User takes over while open_url post-delay is sleeping.
        await session.onDriverEvent({
          type: "event",
          event: "user_yield",
          ts_ms: Date.now(),
          data: { kind: "key_down", x: 10, y: 10 },
        });
      },
    },
  );
  await session.submitGoal("打开网页");
  const yieldedIdx = phases.indexOf("yielded");
  assert.ok(yieldedIdx >= 0, "expected yielded status");
  assert.equal(phases.slice(yieldedIdx + 1).includes("active"), false, `stale active status emitted after yield: ${phases.join(",")}`);
});

test("StreamCommandParser splits glued commands after closing quotes and clamps scroll pixels", () => {
  const parser = new StreamCommandParser();
  const out = [
    ...parser.push('open_app "Finder"keep\n'),
    ...parser.push('type "快速开始"click 530 60\n'),
    ...parser.push('type "say \\"keep\\""\n'),
    ...parser.push('say "keep going"\n'),
    ...parser.push("scroll 5000 -9999\n"),
    ...parser.flush(),
  ];
  assert.equal(out.length, 7);
  assert.ok(out[0]?.ok && out[0].command.kind === "open_app" && out[0].command.name === "Finder");
  assert.ok(out[1]?.ok && out[1].command.kind === "keep");
  assert.ok(out[2]?.ok && out[2].command.kind === "action" && out[2].command.action.kind === "type_text" && out[2].command.action.text === "快速开始");
  assert.ok(out[3]?.ok && out[3].command.kind === "action" && out[3].command.action.kind === "click" && out[3].command.action.x === 530);
  assert.ok(out[4]?.ok && out[4].command.kind === "action" && out[4].command.action.kind === "type_text" && out[4].command.action.text === 'say "keep"');
  assert.ok(out[5]?.ok && out[5].command.kind === "say" && out[5].command.text === "keep going");
  assert.ok(out[6]?.ok && out[6].command.kind === "action" && out[6].command.action.kind === "scroll" && out[6].command.action.dx === 2400 && out[6].command.action.dy === -2400);
});

test("SessionActor requests highDetail frames for single-shot goals and standard frames for autopilot", async () => {
  const hints: Array<boolean | undefined> = [];
  const makeModel = (): VisionModelProvider => ({
    name: "done-only",
    async *streamTurn() {
      yield 'done "ok"\n';
    },
  });
  const session = new SessionActor(
    new RecordingDriver(),
    makeModel(),
    async (opts) => {
      hints.push(opts?.highDetail);
      return { seq: hints.length * 2, width: 1280, height: 828, jpegBase64: "F", tsMs: Date.now() };
    },
    {},
    { sleepMs: async () => {}, holdRenewIntervalMs: 0 },
  );
  await session.submitGoal("读小字");
  await session.startAutopilot("跑图");
  assert.deepEqual(hints, [true, false]);
});

test("SessionActor retries empty single-shot responses before stopping with clear label", async () => {
  const driver = new RecordingDriver();
  let turn = 0;
  let seq = 0;
  const retryModel: VisionModelProvider = {
    name: "fake-empty-then-ok",
    async *streamTurn() {
      turn++;
      if (turn === 1) return;
      yield 'done "recovered"\n';
    },
  };
  const s1 = new SessionActor(
    driver,
    retryModel,
    async () => {
      seq += 2;
      return { seq, width: 768, height: 496, jpegBase64: "F", tsMs: Date.now() };
    },
    {},
    { holdRenewIntervalMs: 0, sleepMs: async () => {} },
  );
  await s1.submitGoal("点击开始");
  assert.equal(turn, 2);

  const statuses: Array<{ phase: string; label: string }> = [];
  let emptyTurns = 0;
  const alwaysEmpty: VisionModelProvider = {
    name: "fake-always-empty",
    async *streamTurn() {
      emptyTurns++;
    },
  };
  const s2 = new SessionActor(
    driver,
    alwaysEmpty,
    async () => {
      seq += 2;
      return { seq, width: 768, height: 496, jpegBase64: "F", tsMs: Date.now() };
    },
    { onStatus: (s) => statuses.push({ phase: s.phase, label: s.label }) },
    { holdRenewIntervalMs: 0, sleepMs: async () => {} },
  );
  await s2.submitGoal("进入卫戍协议");
  assert.equal(emptyTurns, 3);
  const last = statuses[statuses.length - 1];
  assert.deepEqual(last, { phase: "idle", label: "模型连续空输出，已暂停" });
});

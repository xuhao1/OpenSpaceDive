import { VoiceAudioEngine } from "./audio-engine.js";
import { OverlayCanvas } from "./overlay-canvas.js";

const api = window.openspacedive;
const canvas = new OverlayCanvas(document.getElementById("overlay-canvas"));

const hudStack = document.querySelector(".hud-stack");
const dot = document.getElementById("dot");
const label = document.getElementById("label");
const autoBtn = document.getElementById("auto-btn");
const resumeBtn = document.getElementById("resume-btn");
const askBtn = document.getElementById("ask-btn");
const micBtn = document.getElementById("mic-btn");
const permBtn = document.getElementById("perm-btn");
const stopBtn = document.getElementById("stop-btn");
const quitBtn = document.getElementById("quit-btn");
const permCard = document.getElementById("perm-card");
const permWarn = document.getElementById("perm-warn");
const permList = document.getElementById("perm-list");
const permRefresh = document.getElementById("perm-refresh");
const permRelaunch = document.getElementById("perm-relaunch");
const permClose = document.getElementById("perm-close");
const goalForm = document.getElementById("goal-form");
const goalInput = document.getElementById("goal-input");
const goalCancel = document.getElementById("goal-cancel");
const transcriptEl = document.getElementById("transcript");
const sayToast = document.getElementById("say-toast");
const confirmCard = document.getElementById("confirm-card");
const confirmSummary = document.getElementById("confirm-summary");
const confirmReason = document.getElementById("confirm-reason");
const confirmBar = document.getElementById("confirm-bar");
const confirmYes = document.getElementById("confirm-yes");
const confirmNo = document.getElementById("confirm-no");

const hovered = new Set();
let minTop = 48;
let customPos = null;
let dragState = null;
let activeConfirm = null;
let confirmTimer = null;
let sayTimer = null;
let transcriptTimer = null;
let hasQwen = false;
let micEnabled = false;

function updatePointerPassThrough() {
  for (const el of hovered) {
    if (el.classList.contains("hidden")) hovered.delete(el);
  }
  const interactiveOpen = Boolean(dragState) || !goalForm.classList.contains("hidden") || hovered.size > 0;
  api.setIgnoreMouse(!interactiveOpen);
}

function applyCustomPosition(left, top) {
  const rect = hudStack.getBoundingClientRect();
  const maxLeft = Math.max(8, window.innerWidth - rect.width - 8);
  const maxTop = Math.max(minTop, window.innerHeight - rect.height - 8);
  const clampedLeft = Math.max(8, Math.min(maxLeft, Math.round(left)));
  const clampedTop = Math.max(minTop, Math.min(maxTop, Math.round(top)));
  customPos = { left: clampedLeft, top: clampedTop };
  hudStack.style.transform = "none";
  hudStack.style.left = `${clampedLeft}px`;
  hudStack.style.top = `${clampedTop}px`;
}

function clampCustomPosition() {
  if (!customPos) return;
  applyCustomPosition(customPos.left, customPos.top);
}

function resetHudPosition() {
  customPos = null;
  hudStack.style.left = "";
  hudStack.style.top = "";
  hudStack.style.transform = "";
}

for (const handle of [dot, label]) {
  handle.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0) return;
    ev.preventDefault();
    const rect = hudStack.getBoundingClientRect();
    dragState = {
      pointerId: ev.pointerId,
      handle,
      startX: ev.clientX,
      startY: ev.clientY,
      originLeft: rect.left,
      originTop: rect.top,
      moved: false,
    };
    try {
      handle.setPointerCapture(ev.pointerId);
    } catch {
      // ignore if capture is unavailable
    }
    updatePointerPassThrough();
  });

  handle.addEventListener("pointermove", (ev) => {
    if (!dragState || ev.pointerId !== dragState.pointerId) return;
    const dx = ev.clientX - dragState.startX;
    const dy = ev.clientY - dragState.startY;
    if (!dragState.moved && Math.hypot(dx, dy) >= 3) {
      dragState.moved = true;
      handle.classList.add("dragging");
    }
    if (dragState.moved) {
      applyCustomPosition(dragState.originLeft + dx, dragState.originTop + dy);
    }
  });

  const finishDrag = (ev) => {
    if (!dragState || ev.pointerId !== dragState.pointerId) return;
    dragState.handle.classList.remove("dragging");
    try {
      if (handle.hasPointerCapture(ev.pointerId)) {
        handle.releasePointerCapture(ev.pointerId);
      }
    } catch {
      // ignore
    }
    dragState = null;
    hovered.clear();
    for (const el of document.querySelectorAll(".interactive")) {
      if (el.classList.contains("hidden")) continue;
      const r = el.getBoundingClientRect();
      if (ev.clientX >= r.left && ev.clientX <= r.right && ev.clientY >= r.top && ev.clientY <= r.bottom) {
        hovered.add(el);
      }
    }
    updatePointerPassThrough();
  };

  handle.addEventListener("pointerup", finishDrag);
  handle.addEventListener("pointercancel", finishDrag);
  handle.addEventListener("dblclick", (ev) => {
    ev.preventDefault();
    resetHudPosition();
  });
}

if (typeof api.onLayout === "function") {
  api.onLayout((layout) => {
    if (layout && typeof layout.topInset === "number" && Number.isFinite(layout.topInset)) {
      minTop = Math.max(8, Math.round(layout.topInset));
      document.documentElement.style.setProperty("--hud-top", `${minTop}px`);
      clampCustomPosition();
    }
  });
}

window.addEventListener("resize", () => {
  clampCustomPosition();
});

for (const el of document.querySelectorAll(".interactive")) {
  el.addEventListener("mouseenter", () => {
    hovered.add(el);
    updatePointerPassThrough();
  });
  el.addEventListener("mouseleave", () => {
    hovered.delete(el);
    updatePointerPassThrough();
  });
}

function showSay(text, isError = false) {
  sayToast.textContent = text;
  sayToast.classList.toggle("error", Boolean(isError));
  sayToast.classList.remove("hidden");
  clearTimeout(sayTimer);
  sayTimer = setTimeout(() => sayToast.classList.add("hidden"), 4500);
}

function openGoalForm() {
  goalForm.classList.remove("hidden");
  clampCustomPosition();
  api.setIgnoreMouse(false);
  api.setFocusable(true);
  goalInput.value = "";
  goalInput.focus();
}

function closeGoalForm() {
  goalForm.classList.add("hidden");
  api.setFocusable(false);
  updatePointerPassThrough();
}

askBtn.addEventListener("click", openGoalForm);
goalCancel.addEventListener("click", closeGoalForm);

goalForm.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const text = goalInput.value.trim();
  hovered.clear();
  closeGoalForm();
  if (text) {
    await api.submitGoal(text);
  }
});

let currentPhase = "idle";
autoBtn.addEventListener("click", () => {
  if (currentPhase === "active" || currentPhase === "thinking" || currentPhase === "watching") {
    void api.stopTask();
  } else {
    hovered.clear();
    updatePointerPassThrough();
    void api.startAutopilot();
  }
});

resumeBtn.addEventListener("click", () => {
  hovered.clear();
  updatePointerPassThrough();
  api.resume();
});

stopBtn.addEventListener("click", () => {
  api.emergencyStop();
});

quitBtn.addEventListener("click", () => {
  api.quit();
});

let lastPerms = null;
let autoOpenedPerms = false;

function renderPermissions(perms) {
  lastPerms = perms;
  if (!perms || perms.platform !== "darwin") {
    permBtn.classList.add("hidden");
    return;
  }
  permBtn.classList.remove("hidden");
  const missingCore = !perms.accessibility || !perms.screen || perms.inputMonitoring === false;
  permBtn.classList.toggle("warn", missingCore);
  permBtn.textContent = missingCore ? "去授权" : "权限";

  if (!perms.isPackaged) {
    permWarn.textContent =
      "提示：当前是通过未签名的默认 Electron 进程启动，macOS 无法稳定记住权限。请先退出，改用 npm run run:mac 启动已签名的 OpenSpaceDive.app。";
    permWarn.classList.remove("hidden");
  } else {
    permWarn.classList.add("hidden");
  }

  const rows = [
    { key: "accessibility", name: "辅助功能（控制鼠标键盘）", ok: perms.accessibility },
    { key: "input_monitoring", name: "输入监控（动键鼠立即让权）", ok: perms.inputMonitoring },
    { key: "screen", name: "屏幕录制（观察屏幕画面）", ok: perms.screen },
    { key: "microphone", name: "麦克风（实时语音）", ok: perms.microphone },
  ];
  permList.innerHTML = "";
  for (const r of rows) {
    const div = document.createElement("div");
    div.className = "perm-row";
    const statusText = r.ok === true ? "✓ 已授权" : r.ok === false ? "✗ 未授权" : "待实机检测";
    const statusCls = r.ok === true ? "perm-ok" : "perm-miss";
    div.innerHTML = `<span>${r.name}</span><span class="${statusCls}">${statusText}</span>`;
    if (r.ok !== true) {
      const b = document.createElement("button");
      b.className = "btn accent";
      b.textContent = "去开启";
      b.addEventListener("click", () => {
        void api.requestPermission(r.key);
      });
      div.appendChild(b);
    }
    permList.appendChild(div);
  }

  if (missingCore && !autoOpenedPerms) {
    autoOpenedPerms = true;
    permCard.classList.remove("hidden");
  }
}

permBtn.addEventListener("click", async () => {
  const willShow = permCard.classList.contains("hidden");
  permCard.classList.toggle("hidden", !willShow);
  if (willShow) {
    clampCustomPosition();
    const p = await api.checkPermissions();
    renderPermissions(p);
  }
  updatePointerPassThrough();
});
permRefresh.addEventListener("click", async () => {
  renderPermissions(await api.checkPermissions());
});
permRelaunch.addEventListener("click", () => api.relaunch());
permClose.addEventListener("click", () => {
  permCard.classList.add("hidden");
  updatePointerPassThrough();
});

api.onPermissions((perms) => renderPermissions(perms));

let lastLevelPaint = 0;
let lastLevelScale = 1;
const audio = new VoiceAudioEngine({
  onLevel: (level) => {
    if (!micEnabled) {
      if (lastLevelScale !== 1) {
        lastLevelScale = 1;
        dot.style.transform = "";
      }
      return;
    }
    const now = performance.now();
    if (now - lastLevelPaint < 66) return;
    const scale = 1 + level * 0.7;
    if (Math.abs(scale - lastLevelScale) < 0.03) return;
    lastLevelPaint = now;
    lastLevelScale = scale;
    dot.style.transform = `scale(${scale.toFixed(2)})`;
  },
  onVad: (active) => {
    api.sendVoiceVad(active);
  },
  onPcmBase64: (b64) => {
    if (hasQwen) api.sendVoicePcm(b64);
  },
});

micBtn.addEventListener("click", async () => {
  if (micEnabled) {
    micEnabled = false;
    audio.stop();
    await api.voiceConnect(false);
    micBtn.classList.remove("on");
    micBtn.textContent = "开麦";
    return;
  }
  try {
    await audio.start();
    micEnabled = true;
    micBtn.classList.add("on");
    micBtn.textContent = "关麦";
    if (hasQwen) {
      await api.voiceConnect(true);
    } else {
      showSay("麦克风与回声消除已开启（未配 DASHSCOPE_API_KEY，仅本地音量检测）");
    }
  } catch (err) {
    showSay(`麦克风打开失败: ${err.message || err}`, true);
  }
});

function hideConfirm() {
  activeConfirm = null;
  clearInterval(confirmTimer);
  confirmCard.classList.add("hidden");
  updatePointerPassThrough();
}

confirmYes.addEventListener("click", () => {
  if (activeConfirm) {
    const id = activeConfirm.id;
    hideConfirm();
    api.approveConfirmation(id);
  }
});

confirmNo.addEventListener("click", () => {
  if (activeConfirm) {
    const id = activeConfirm.id;
    hideConfirm();
    api.rejectConfirmation(id);
  }
});

api.onMeta((meta) => {
  hasQwen = Boolean(meta && meta.hasQwen);
});

api.onStatus((status) => {
  if (!status) return;
  currentPhase = status.phase || "idle";
  label.textContent = status.label || "待命中";
  dot.className = `dot ${currentPhase}`;
  const isRunning = currentPhase === "active" || currentPhase === "thinking" || currentPhase === "watching";
  autoBtn.textContent = isRunning ? "暂停" : "自动";
  autoBtn.classList.toggle("on", isRunning);
  autoBtn.classList.toggle("accent", !isRunning);
  const canResume = currentPhase === "yielded" || currentPhase === "stopped";
  resumeBtn.classList.toggle("hidden", !canResume);
  clampCustomPosition();
});

api.onOverlay((cue) => {
  if (cue) canvas.applyCue(cue);
});

api.onConfirmRequired((item) => {
  activeConfirm = item;
  confirmSummary.textContent = `${item.summary}  (epoch #${item.epoch})`;
  confirmReason.textContent = item.reason || "";
  confirmCard.classList.remove("hidden");
  clampCustomPosition();
  const total = Math.max(1000, item.expiresAtMs - item.createdAtMs);
  clearInterval(confirmTimer);
  const tick = () => {
    if (!activeConfirm) return;
    const rem = Math.max(0, activeConfirm.expiresAtMs - Date.now());
    confirmBar.style.width = `${(rem / total) * 100}%`;
    if (rem <= 0) {
      showSay("确认已超时，已自动取消操作");
      hideConfirm();
    }
  };
  tick();
  confirmTimer = setInterval(tick, 100);
});

api.onConfirmResolved((res) => {
  if (activeConfirm && res && activeConfirm.id === res.id) {
    if (!res.approved && res.reason === "timeout") {
      showSay("确认已超时，已自动取消操作");
    }
    hideConfirm();
  }
});

api.onSay((msg) => {
  if (msg && msg.text) showSay(msg.text, Boolean(msg.error));
});

api.onTranscript((msg) => {
  if (!msg || !msg.text) return;
  transcriptEl.textContent = msg.final ? `你说：${msg.text}` : `听写中：${msg.text}…`;
  transcriptEl.classList.remove("hidden");
  clearTimeout(transcriptTimer);
  transcriptTimer = setTimeout(() => transcriptEl.classList.add("hidden"), msg.final ? 3000 : 8000);
});

api.onTtsAudio((msg) => {
  if (msg && msg.pcm16Base64) {
    void audio.playPcm16Base64(msg.pcm16Base64);
  }
});

api.onTtsDuck((msg) => {
  audio.duck(Boolean(msg && msg.duck));
});

api.onTtsCancel(() => {
  audio.cancelPlayback();
});

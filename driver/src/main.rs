mod frame_gate;
mod gate;
mod held;
mod keymap;
mod platform;
mod protocol;
mod shm;
mod watch;

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Value};

use crate::frame_gate::{FrameDecision, FrameGate};
use crate::gate::{GateState, WriteGate};
use crate::held::{HeldInputs, HeldItem};
use crate::keymap::is_valid_code;
use crate::platform::stub::StubBackend;
use crate::platform::{generate_event_tag, BackendError, InputHookEvent, PlatformBackend};
use crate::protocol::{
    DriverAction, DriverEvent, DriverRequest, DriverResponse, MouseButton, Rect, WatchAddParams,
    WatchOnHit, DEFAULT_HOLD_MS, PROTOCOL_VERSION,
};
use crate::shm::{FrameSlot, PixelFormat};
use crate::watch::WatchRegistry;

struct DriverState {
    gate: WriteGate,
    held: HeldInputs,
    watches: WatchRegistry,
    frame_gate: FrameGate,
    frame_slot: Option<FrameSlot>,
    capture_active: bool,
}

struct Shared {
    state: Mutex<DriverState>,
    backend: Arc<dyn PlatformBackend>,
    stdout: Mutex<io::Stdout>,
    started: Instant,
    running: AtomicBool,
    is_stub: bool,
}

impl Shared {
    fn now_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    fn write_json_line<T: serde::Serialize>(&self, value: &T) {
        if let Ok(line) = serde_json::to_string(value) {
            if let Ok(mut out) = self.stdout.lock() {
                let _ = out.write_all(line.as_bytes());
                let _ = out.write_all(b"\n");
                let _ = out.flush();
            }
        }
    }

    fn emit(&self, event: &'static str, data: Value) {
        self.write_json_line(&DriverEvent {
            event,
            ts_ms: self.now_ms(),
            data,
        });
    }

    fn release_item(&self, item: &HeldItem) {
        match item {
            HeldItem::Key(code) => {
                let _ = self.backend.key_up(code);
            }
            HeldItem::Mouse(btn) => {
                let _ = self.backend.mouse_up(*btn, None, 1);
            }
        }
    }

    fn release_all(&self, reason: &str) -> Vec<String> {
        let items = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.held.take_all_reverse()
        };
        let mut labels = Vec::with_capacity(items.len());
        for item in &items {
            self.release_item(item);
            labels.push(item.label());
        }
        if !labels.is_empty() {
            self.emit("released_all", json!({ "reason": reason, "items": labels }));
        }
        labels
    }

    fn handle_frame(
        self: &Arc<Self>,
        pixels: &[u8],
        width: u32,
        height: u32,
        stride: usize,
        is_bgra: bool,
        ts_us: u64,
    ) {
        let now = Instant::now();
        let (eval, frame_event) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let eval = st
                .watches
                .evaluate_frame(pixels, width, height, stride, is_bgra, now);
            let decision = st
                .frame_gate
                .evaluate(pixels, width, height, stride, is_bgra, now);
            let frame_event = match decision {
                FrameDecision::Skip => None,
                FrameDecision::Heartbeat => {
                    if let Some(slot) = st.frame_slot.as_mut() {
                        let rect = Rect {
                            x: 0,
                            y: 0,
                            w: 0,
                            h: 0,
                        };
                        let fmt = if is_bgra {
                            PixelFormat::Bgra8
                        } else {
                            PixelFormat::Rgba8
                        };
                        slot.write_frame(pixels, width, height, stride, fmt, rect, ts_us)
                            .ok()
                            .map(|(seq, byte_len)| {
                                (
                                    seq,
                                    byte_len,
                                    rect,
                                    slot.path().to_string_lossy().to_string(),
                                )
                            })
                    } else {
                        None
                    }
                }
                FrameDecision::Changed(opt_rect) => {
                    if let Some(slot) = st.frame_slot.as_mut() {
                        let rect = opt_rect.unwrap_or(Rect {
                            x: 0,
                            y: 0,
                            w: width,
                            h: height,
                        });
                        let fmt = if is_bgra {
                            PixelFormat::Bgra8
                        } else {
                            PixelFormat::Rgba8
                        };
                        slot.write_frame(pixels, width, height, stride, fmt, rect, ts_us)
                            .ok()
                            .map(|(seq, byte_len)| {
                                (
                                    seq,
                                    byte_len,
                                    rect,
                                    slot.path().to_string_lossy().to_string(),
                                )
                            })
                    } else {
                        None
                    }
                }
            };
            (eval, frame_event)
        };

        if let Some((seq, byte_len, changed_rect, shm_path)) = frame_event {
            self.emit(
                "frame_ready",
                json!({
                    "seq": seq,
                    "width": width,
                    "height": height,
                    "changed_rect": changed_rect,
                    "shm_path": shm_path,
                    "byte_len": byte_len,
                }),
            );
        }

        for wid in eval.expired {
            self.emit("watch_expired", json!({ "watch_id": wid }));
        }

        for hit in eval.hits {
            match hit.on_hit {
                Some(WatchOnHit::Action(action)) => {
                    let me = Arc::clone(self);
                    let wid = hit.watch_id.clone();
                    let epoch = hit.epoch;
                    let metric = hit.metric;
                    let run = move || {
                        let res = execute_action(&me, epoch, action);
                        me.emit(
                            "watch_hit",
                            json!({
                                "watch_id": wid,
                                "epoch": epoch,
                                "metric": metric,
                                "executed": res.is_ok(),
                                "error": res.err().map(|e| e.code),
                            }),
                        );
                    };
                    if self.is_stub {
                        run();
                    } else {
                        let _ = thread::Builder::new().name("osd-watch-act".into()).spawn(run);
                    }
                }
                _ => {
                    self.emit(
                        "watch_hit",
                        json!({
                            "watch_id": hit.watch_id,
                            "epoch": hit.epoch,
                            "metric": hit.metric,
                            "executed": false,
                        }),
                    );
                }
            }
        }
    }

    fn handle_hook_event(&self, ev: InputHookEvent) {
        match ev {
            InputHookEvent::EmergencyStop => {
                let new_epoch = {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.watches.clear_all();
                    st.gate.emergency_stop()
                };
                let released = self.release_all("hotkey");
                self.emit(
                    "emergency_stop",
                    json!({ "reason": "hotkey", "epoch": new_epoch, "released": released }),
                );
            }
            InputHookEvent::UserYield { kind, x, y } => {
                let should_emit = {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    let busy = matches!(st.gate.state(), GateState::Open | GateState::SoftPaused);
                    if busy {
                        st.watches.clear_all();
                        st.gate.yield_to_user();
                    }
                    busy
                };
                if should_emit {
                    let released = self.release_all("user_yield");
                    self.emit(
                        "user_yield",
                        json!({ "kind": kind, "x": x, "y": y, "released": released }),
                    );
                }
            }
        }
    }
}

#[derive(Deserialize)]
struct EpochParams {
    epoch: u64,
}

#[derive(Deserialize)]
struct ReasonParams {
    #[serde(default)]
    reason: String,
}

#[derive(Deserialize)]
struct ActParams {
    epoch: u64,
    action: DriverAction,
}

#[derive(Deserialize)]
struct RenewHoldParams {
    code: Option<String>,
    button: Option<MouseButton>,
    ttl_ms: u64,
}

#[derive(Deserialize)]
struct WatchCancelParams {
    watch_id: String,
}

#[derive(Deserialize, Default)]
struct PermissionParams {
    #[serde(default = "default_perm_kind")]
    kind: String,
}

fn default_perm_kind() -> String {
    "all".into()
}

#[derive(Deserialize, Default)]
struct CaptureStartParams {
    #[serde(default = "default_fps")]
    fps: u32,
    #[serde(default = "default_max_edge")]
    max_edge: u32,
    #[serde(default = "default_heartbeat_ms")]
    heartbeat_ms: u64,
    #[serde(default)]
    exclude_pids: Vec<i32>,
    #[serde(default)]
    exclude_wids: Vec<u32>,
}

fn default_fps() -> u32 {
    15
}
fn default_max_edge() -> u32 {
    1280
}
fn default_heartbeat_ms() -> u64 {
    1000
}

#[derive(Deserialize)]
struct TestInjectFrameParams {
    width: u32,
    height: u32,
    #[serde(default)]
    is_bgra: bool,
    rgba_fill: [u8; 4],
}

fn build_backend(use_stub: bool, emit_stub_log: bool) -> Arc<dyn PlatformBackend> {
    let tag = generate_event_tag();
    if use_stub {
        return Arc::new(StubBackend::new(tag, emit_stub_log));
    }
    #[cfg(target_os = "macos")]
    {
        Arc::new(platform::macos::MacosBackend::new(tag))
    }
    #[cfg(target_os = "windows")]
    {
        return Arc::new(platform::windows::WindowsBackend::new(tag));
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        Arc::new(StubBackend::new(tag, emit_stub_log))
    }
}

fn check_gate_and_foreground(shared: &Shared, epoch: u64) -> Result<(), BackendError> {
    {
        let st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Err((code, msg)) = st.gate.check_write(epoch) {
            return Err(BackendError::new(code, msg));
        }
    }
    shared.backend.check_foreground_writable()
}

fn execute_action(shared: &Shared, epoch: u64, action: DriverAction) -> Result<Value, BackendError> {
    check_gate_and_foreground(shared, epoch)?;
    let now = Instant::now();
    match action {
        DriverAction::MoveTo { x, y } => {
            shared.backend.check_point_writable(x, y)?;
            shared.backend.move_to(x, y)?;
        }
        DriverAction::MoveBy { dx, dy } => {
            let dist = dx.hypot(dy);
            if shared.is_stub || dist <= 28.0 {
                shared.backend.move_by(dx, dy)?;
            } else {
                // Subdivide large relative camera turns so Pointer Lock games (e.g. cloud Genshin)
                // rotate smoothly instead of dropping or clamping a single giant delta.
                let steps = ((dist / 28.0).ceil() as u32).clamp(2, 10);
                let sx = dx / steps as f64;
                let sy = dy / steps as f64;
                let mut acc_x = 0.0;
                let mut acc_y = 0.0;
                for i in 0..steps {
                    if i > 0 {
                        thread::sleep(Duration::from_millis(6));
                        check_gate_and_foreground(shared, epoch)?;
                    }
                    let (step_x, step_y) = if i + 1 == steps {
                        (dx - acc_x, dy - acc_y)
                    } else {
                        acc_x += sx;
                        acc_y += sy;
                        (sx, sy)
                    };
                    shared.backend.move_by(step_x, step_y)?;
                }
            }
        }
        DriverAction::Click {
            x,
            y,
            button,
            count,
            hold_ms,
        } => {
            let pos = x.zip(y);
            if let Some((px, py)) = pos {
                shared.backend.check_point_writable(px, py)?;
                shared.backend.move_to(px, py)?;
            }
            let repeats = count.unwrap_or(1).clamp(1, 5);
            let hold = Duration::from_millis(hold_ms.unwrap_or(DEFAULT_HOLD_MS).min(5_000));
            for n in 1..=repeats {
                check_gate_and_foreground(shared, epoch)?;
                shared.backend.mouse_down(button, pos, n)?;
                if !hold.is_zero() {
                    thread::sleep(hold);
                }
                shared.backend.mouse_up(button, pos, n)?;
                if n < repeats {
                    thread::sleep(Duration::from_millis(30));
                }
            }
        }
        DriverAction::DragTo {
            x1,
            y1,
            x2,
            y2,
            button,
            steps,
            step_ms,
        } => {
            shared.backend.check_point_writable(x1, y1)?;
            let btn = button.unwrap_or(MouseButton::Left);
            let steps = steps.unwrap_or(8).clamp(1, 120);
            let step_delay = Duration::from_millis(step_ms.unwrap_or(12).min(500));
            shared.backend.move_to(x1, y1)?;
            shared.backend.mouse_down(btn, Some((x1, y1)), 1)?;
            {
                let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                st.held.press(HeldItem::Mouse(btn), None, now);
            }
            thread::sleep(Duration::from_millis(DEFAULT_HOLD_MS));
            for i in 1..=steps {
                if let Err(err) = check_gate_and_foreground(shared, epoch) {
                    shared.release_all("drag_interrupted");
                    return Err(err);
                }
                let t = i as f64 / steps as f64;
                shared
                    .backend
                    .mouse_drag(btn, x1 + (x2 - x1) * t, y1 + (y2 - y1) * t)?;
                if !step_delay.is_zero() {
                    thread::sleep(step_delay);
                }
            }
            shared.backend.mouse_up(btn, Some((x2, y2)), 1)?;
            {
                let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                st.held.release(&HeldItem::Mouse(btn));
            }
        }
        DriverAction::DragBy { dx, dy, button } => {
            let btn = button.unwrap_or(MouseButton::Left);
            shared.backend.mouse_down(btn, None, 1)?;
            thread::sleep(Duration::from_millis(20));
            shared.backend.mouse_drag_by(btn, dx, dy)?;
            thread::sleep(Duration::from_millis(20));
            shared.backend.mouse_up(btn, None, 1)?;
        }
        DriverAction::Scroll { dx, dy, x, y } => {
            let pos = x.zip(y);
            if let Some((px, py)) = pos {
                shared.backend.check_point_writable(px, py)?;
            }
            shared.backend.scroll(dx, dy, pos)?;
        }
        DriverAction::MouseDown {
            button,
            x,
            y,
            ttl_ms,
        } => {
            let pos = x.zip(y);
            if let Some((px, py)) = pos {
                shared.backend.check_point_writable(px, py)?;
            }
            shared.backend.mouse_down(button, pos, 1)?;
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.held.press(HeldItem::Mouse(button), ttl_ms, now);
        }
        DriverAction::MouseUp { button, x, y } => {
            shared.backend.mouse_up(button, x.zip(y), 1)?;
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.held.release(&HeldItem::Mouse(button));
        }
        DriverAction::KeyTap { code, hold_ms } => {
            if !is_valid_code(&code) {
                return Err(BackendError::new(
                    "INVALID_PARAMS",
                    format!("unknown key code: {code}"),
                ));
            }
            let hold = Duration::from_millis(hold_ms.unwrap_or(DEFAULT_HOLD_MS).min(5_000));
            shared.backend.key_down(&code)?;
            if !hold.is_zero() {
                thread::sleep(hold);
            }
            shared.backend.key_up(&code)?;
        }
        DriverAction::KeyChord { codes, hold_ms } => {
            if codes.is_empty() {
                return Err(BackendError::new(
                    "INVALID_PARAMS",
                    "key_chord cannot be empty",
                ));
            }
            for c in &codes {
                if !is_valid_code(c) {
                    return Err(BackendError::new(
                        "INVALID_PARAMS",
                        format!("unknown key code: {c}"),
                    ));
                }
            }
            let hold = Duration::from_millis(hold_ms.unwrap_or(DEFAULT_HOLD_MS).min(5_000));
            let stagger = if shared.is_stub {
                Duration::ZERO
            } else {
                Duration::from_millis(10)
            };
            let mut pressed: Vec<&str> = Vec::with_capacity(codes.len());
            for (i, c) in codes.iter().enumerate() {
                if i > 0 && !stagger.is_zero() {
                    thread::sleep(stagger);
                }
                if let Err(err) = shared.backend.key_down(c) {
                    for rev in pressed.iter().rev() {
                        let _ = shared.backend.key_up(rev);
                    }
                    return Err(err);
                }
                pressed.push(c.as_str());
            }
            if !hold.is_zero() {
                thread::sleep(hold);
            }
            for (i, rev) in pressed.iter().rev().enumerate() {
                if i > 0 && !stagger.is_zero() {
                    thread::sleep(stagger);
                }
                let _ = shared.backend.key_up(rev);
            }
        }
        DriverAction::KeyDown { code, ttl_ms } => {
            if !is_valid_code(&code) {
                return Err(BackendError::new(
                    "INVALID_PARAMS",
                    format!("unknown key code: {code}"),
                ));
            }
            shared.backend.key_down(&code)?;
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.held.press(HeldItem::Key(code), ttl_ms, now);
        }
        DriverAction::KeyUp { code } => {
            if !is_valid_code(&code) {
                return Err(BackendError::new(
                    "INVALID_PARAMS",
                    format!("unknown key code: {code}"),
                ));
            }
            shared.backend.key_up(&code)?;
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.held.release(&HeldItem::Key(code));
        }
        DriverAction::TypeText { text } => shared.backend.type_text(&text)?,
    }
    Ok(json!({ "executed": true }))
}

fn ensure_frame_slot(shared: &Shared) -> Result<String, BackendError> {
    let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    if st.frame_slot.is_none() {
        let slot = FrameSlot::create_default()
            .map_err(|e| BackendError::new("BACKEND_ERROR", format!("failed to create frame slot: {e}")))?;
        st.frame_slot = Some(slot);
    }
    Ok(st
        .frame_slot
        .as_ref()
        .unwrap()
        .path()
        .to_string_lossy()
        .to_string())
}

fn handle_request(shared: &Arc<Shared>, req: DriverRequest) -> (DriverResponse, bool) {
    let id = req.id;
    let mut should_exit = false;
    let resp = match req.method.as_str() {
        "hello" => {
            let shm_path = shared
                .state
                .lock()
                .ok()
                .and_then(|s| s.frame_slot.as_ref().map(|f| f.path().to_string_lossy().to_string()));
            DriverResponse::ok(
                id,
                json!({
                    "protocol_version": PROTOCOL_VERSION,
                    "backend": shared.backend.name(),
                    "event_tag": format!("0x{:016x}", shared.backend.event_tag()),
                    "capabilities": shared.backend.capabilities(),
                    "pid": std::process::id(),
                    "shm_path": shm_path,
                }),
            )
        }
        "set_epoch" => match serde_json::from_value::<EpochParams>(req.params) {
            Ok(p) => {
                let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                let cur = st.gate.set_epoch(p.epoch);
                DriverResponse::ok(id, json!({ "epoch": cur }))
            }
            Err(e) => DriverResponse::err(id, "INVALID_PARAMS", e.to_string()),
        },
        "gate_pause" => {
            let reason = serde_json::from_value::<ReasonParams>(req.params)
                .map(|p| p.reason)
                .unwrap_or_default();
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.gate.pause();
            DriverResponse::ok(id, json!({ "state": st.gate.state(), "reason": reason }))
        }
        "gate_resume" => {
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            match st.gate.resume() {
                Ok(()) => DriverResponse::ok(id, json!({ "state": st.gate.state() })),
                Err((code, msg)) => DriverResponse::err(id, code, msg),
            }
        }
        "yield_clear" => match serde_json::from_value::<EpochParams>(req.params) {
            Ok(p) => {
                let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                match st.gate.clear_yield(p.epoch) {
                    Ok(epoch) => {
                        DriverResponse::ok(id, json!({ "epoch": epoch, "state": st.gate.state() }))
                    }
                    Err((code, msg)) => DriverResponse::err(id, code, msg),
                }
            }
            Err(e) => DriverResponse::err(id, "INVALID_PARAMS", e.to_string()),
        },
        "emergency_stop" => {
            let reason = serde_json::from_value::<ReasonParams>(req.params)
                .map(|p| p.reason)
                .unwrap_or_else(|_| "requested".into());
            let new_epoch = {
                let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                st.watches.clear_all();
                st.gate.emergency_stop()
            };
            let released = shared.release_all("emergency_stop");
            shared.emit(
                "emergency_stop",
                json!({ "reason": reason, "epoch": new_epoch, "released": released }),
            );
            DriverResponse::ok(id, json!({ "epoch": new_epoch, "released": released }))
        }
        "release_all" => {
            let released = shared.release_all("requested");
            DriverResponse::ok(id, json!({ "released": released }))
        }
        "act" => match serde_json::from_value::<ActParams>(req.params) {
            Ok(p) => match execute_action(shared, p.epoch, p.action) {
                Ok(val) => DriverResponse::ok(id, val),
                Err(err) => DriverResponse::err(id, err.code, err.message),
            },
            Err(e) => DriverResponse::err(id, "INVALID_PARAMS", e.to_string()),
        },
        "renew_hold" => match serde_json::from_value::<RenewHoldParams>(req.params) {
            Ok(p) => {
                let item = match (p.code, p.button) {
                    (Some(c), None) => HeldItem::Key(c),
                    (None, Some(b)) => HeldItem::Mouse(b),
                    _ => {
                        return (
                            DriverResponse::err(
                                id,
                                "INVALID_PARAMS",
                                "provide exactly one of code or button",
                            ),
                            false,
                        );
                    }
                };
                let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                let renewed = st.held.renew(&item, p.ttl_ms, Instant::now());
                DriverResponse::ok(id, json!({ "renewed": renewed }))
            }
            Err(e) => DriverResponse::err(id, "INVALID_PARAMS", e.to_string()),
        },
        "watch_add" => match serde_json::from_value::<WatchAddParams>(req.params) {
            Ok(p) => {
                let wid = p.watch_id.clone();
                let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                st.watches.add(p, Instant::now());
                DriverResponse::ok(id, json!({ "watch_id": wid }))
            }
            Err(e) => DriverResponse::err(id, "INVALID_PARAMS", e.to_string()),
        },
        "watch_cancel" => match serde_json::from_value::<WatchCancelParams>(req.params) {
            Ok(p) => {
                let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                let removed = st.watches.cancel(&p.watch_id);
                DriverResponse::ok(id, json!({ "removed": removed }))
            }
            Err(e) => DriverResponse::err(id, "INVALID_PARAMS", e.to_string()),
        },
        "capture_start" => match serde_json::from_value::<CaptureStartParams>(req.params) {
            Ok(p) => match ensure_frame_slot(shared) {
                Ok(shm_path) => {
                    {
                        let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.frame_gate = FrameGate::new(16, 10, p.heartbeat_ms);
                    }
                    let me = Arc::clone(shared);
                    let cb = Arc::new(
                        move |pixels: &[u8], w: u32, h: u32, stride: usize, is_bgra: bool, ts_us: u64| {
                            me.handle_frame(pixels, w, h, stride, is_bgra, ts_us);
                        },
                    );
                    match shared.backend.start_capture(
                        p.fps,
                        p.max_edge,
                        &p.exclude_pids,
                        &p.exclude_wids,
                        cb,
                    ) {
                        Ok(()) => {
                            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                            st.capture_active = true;
                            DriverResponse::ok(
                                id,
                                json!({ "started": true, "shm_path": shm_path, "fps": p.fps, "max_edge": p.max_edge }),
                            )
                        }
                        Err(err) => DriverResponse::err(id, err.code, err.message),
                    }
                }
                Err(err) => DriverResponse::err(id, err.code, err.message),
            },
            Err(e) => DriverResponse::err(id, "INVALID_PARAMS", e.to_string()),
        },
        "capture_stop" => {
            shared.backend.stop_capture();
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.capture_active = false;
            DriverResponse::ok(id, json!({ "started": false }))
        }
        "capture_info" => {
            let st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            DriverResponse::ok(
                id,
                json!({
                    "active": st.capture_active,
                    "shm_path": st.frame_slot.as_ref().map(|f| f.path().to_string_lossy().to_string()),
                }),
            )
        }
        "test_inject_frame" => {
            if !shared.is_stub {
                DriverResponse::err(id, "INVALID_PARAMS", "test_inject_frame is only allowed in --stub mode")
            } else {
                match serde_json::from_value::<TestInjectFrameParams>(req.params) {
                    Ok(p) => {
                        if p.width == 0 || p.height == 0 || p.width > 1920 || p.height > 1080 {
                            return (
                                DriverResponse::err(id, "INVALID_PARAMS", "invalid test frame size"),
                                false,
                            );
                        }
                        match ensure_frame_slot(shared) {
                            Ok(shm_path) => {
                                let stride = (p.width as usize) * 4;
                                let pixels = p.rgba_fill.repeat((p.width as usize) * (p.height as usize));
                                let ts_us = shared.started.elapsed().as_micros() as u64;
                                shared.handle_frame(&pixels, p.width, p.height, stride, p.is_bgra, ts_us);
                                DriverResponse::ok(id, json!({ "injected": true, "shm_path": shm_path }))
                            }
                            Err(err) => DriverResponse::err(id, err.code, err.message),
                        }
                    }
                    Err(e) => DriverResponse::err(id, "INVALID_PARAMS", e.to_string()),
                }
            }
        }
        "held_state" => {
            let st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            DriverResponse::ok(
                id,
                json!({
                    "epoch": st.gate.epoch(),
                    "state": st.gate.state(),
                    "held": st.held.labels(),
                }),
            )
        }
        "request_permissions" => {
            let kind = serde_json::from_value::<PermissionParams>(req.params)
                .map(|p| p.kind)
                .unwrap_or_else(|_| "all".into());
            let caps = shared.backend.request_permissions(&kind);
            DriverResponse::ok(id, json!({ "capabilities": caps }))
        }
        "shutdown" => {
            shared.backend.stop_capture();
            let released = shared.release_all("shutdown");
            should_exit = true;
            DriverResponse::ok(id, json!({ "released": released }))
        }
        other => DriverResponse::err(id, "INVALID_PARAMS", format!("unknown method: {other}")),
    };
    (resp, should_exit)
}

fn parse_flag_u32(args: &[String], name: &str) -> Option<u32> {
    args.windows(2)
        .find(|w| w[0] == name)
        .and_then(|w| w[1].parse::<u32>().ok())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let use_stub = args.iter().any(|a| a == "--stub");
    let emit_stub_log = args.iter().any(|a| a == "--emit-stub-log");
    let no_hook = args.iter().any(|a| a == "--no-hook");
    let parent_pid = parse_flag_u32(&args, "--parent-pid");

    let shared = Arc::new(Shared {
        state: Mutex::new(DriverState {
            gate: WriteGate::default(),
            held: HeldInputs::default(),
            watches: WatchRegistry::default(),
            frame_gate: FrameGate::new(16, 10, 1000),
            frame_slot: None,
            capture_active: false,
        }),
        backend: build_backend(use_stub, emit_stub_log),
        stdout: Mutex::new(io::stdout()),
        started: Instant::now(),
        running: AtomicBool::new(true),
        is_stub: use_stub,
    });

    if !use_stub && !no_hook {
        let hook_shared = Arc::clone(&shared);
        let ok = shared.backend.start_input_hook(Arc::new(move |ev| {
            hook_shared.handle_hook_event(ev);
        }));
        if !ok {
            eprintln!("[driver] global input hook unavailable (grant Accessibility / Input Monitoring permission)");
        }
    }

    #[cfg(target_os = "windows")]
    if let Some(ppid) = parent_pid {
        let exit_shared = Arc::clone(&shared);
        platform::windows::spawn_parent_exit_watcher(ppid, move || {
            exit_shared.release_all("parent_exit");
            std::process::exit(0);
        });
    }
    #[cfg(not(target_os = "windows"))]
    let _ = parent_pid;

    // Background watchdog releases any held key/button whose TTL expired.
    let wd_shared = Arc::clone(&shared);
    let watchdog = thread::spawn(move || {
        while wd_shared.running.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(25));
            let now = Instant::now();
            let (expired_holds, expired_watches) = {
                let mut st = wd_shared.state.lock().unwrap_or_else(|e| e.into_inner());
                (st.held.drain_expired(now), st.watches.drain_expired(now))
            };
            for item in expired_holds {
                wd_shared.release_item(&item);
                wd_shared.emit("hold_expired", json!({ "item": item.label() }));
            }
            for wid in expired_watches {
                wd_shared.emit("watch_expired", json!({ "watch_id": wid }));
            }
        }
    });

    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<DriverRequest>(trimmed) {
            Ok(req) => {
                let (resp, should_exit) = handle_request(&shared, req);
                shared.write_json_line(&resp);
                if should_exit {
                    break;
                }
            }
            Err(err) => {
                shared.write_json_line(&DriverResponse::err(
                    0,
                    "INVALID_PARAMS",
                    format!("invalid JSON request: {err}"),
                ));
            }
        }
    }

    // Parent disconnected (EOF) or shutdown requested: always release every held input.
    shared.backend.stop_capture();
    shared.running.store(false, Ordering::Relaxed);
    shared.release_all("stdin_eof");
    let _ = watchdog.join();
}

//! Windows platform backend using `SendInput` (Set-1 scan codes + E0 extended flags),
//! Per-Monitor DPI v2, 1 ms timer resolution, UIPI foreground integrity checks,
//! dedicated `WH_KEYBOARD_LL` / `WH_MOUSE_LL` message-pump thread for instant yield,
//! and parent-process exit watching (`OpenProcess(SYNCHRONIZE)`).
//!
//! Native Windows Graphics Capture (WGC) is not bundled here yet; on Windows,
//! the Electron host falls back to Chromium's `desktopCapturer` (which uses WGC internally).

use std::mem::{size_of, zeroed};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::Instant;

use serde_json::json;
use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, ERROR_ACCESS_DENIED, HANDLE, HWND, LPARAM, LRESULT, POINT, WPARAM,
};
use windows_sys::Win32::Media::{timeBeginPeriod, timeEndPeriod};
use windows_sys::Win32::Security::{
    GetSidSubAuthority, GetSidSubAuthorityCount, GetTokenInformation, TokenIntegrityLevel,
    TOKEN_MANDATORY_LABEL, TOKEN_QUERY,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, OpenProcess, OpenProcessToken, WaitForSingleObject, INFINITE,
    PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
};
use windows_sys::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT,
    KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE, KEYEVENTF_UNICODE,
    MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_HWHEEL, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL, MOUSEINPUT, VK_CONTROL,
    VK_MENU, VK_OEM_PERIOD,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, DispatchMessageW, GetAncestor, GetForegroundWindow, GetMessageW,
    GetSystemMetrics, GetWindowThreadProcessId, SetWindowsHookExW, TranslateMessage,
    UnhookWindowsHookEx, WindowFromPoint, GA_ROOT, KBDLLHOOKSTRUCT, LLKHF_INJECTED,
    LLKHF_LOWER_IL_INJECTED, LLMHF_INJECTED, LLMHF_LOWER_IL_INJECTED, MSG, MSLLHOOKSTRUCT,
    SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, WHEEL_DELTA,
    WH_KEYBOARD_LL, WH_MOUSE_LL, WM_KEYDOWN, WM_LBUTTONDOWN, WM_MBUTTONDOWN, WM_MOUSEHWHEEL,
    WM_MOUSEMOVE, WM_MOUSEWHEEL, WM_RBUTTONDOWN, WM_SYSKEYDOWN,
};

use crate::keymap::to_windows_scancode;
use crate::platform::{
    normalize_virtual_desktop, BackendError, HookCallback, InputHookEvent, MoveAccumulator,
    PlatformBackend,
};
use crate::protocol::MouseButton;

struct HookState {
    tag: usize,
    cb: HookCallback,
    moves: Mutex<MoveAccumulator>,
}

static HOOK_STATE: OnceLock<HookState> = OnceLock::new();

#[inline]
fn is_injected_key(info: &KBDLLHOOKSTRUCT, tag: usize) -> bool {
    info.dwExtraInfo == tag || (info.flags & (LLKHF_INJECTED | LLKHF_LOWER_IL_INJECTED)) != 0
}

#[inline]
fn is_injected_mouse(info: &MSLLHOOKSTRUCT, tag: usize) -> bool {
    info.dwExtraInfo == tag || (info.flags & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED)) != 0
}

unsafe extern "system" fn kb_hook_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code >= 0 && (wparam == WM_KEYDOWN as usize || wparam == WM_SYSKEYDOWN as usize) {
        if let Some(st) = HOOK_STATE.get() {
            let info = &*(lparam as *const KBDLLHOOKSTRUCT);
            if !is_injected_key(info, st.tag) {
                let ctrl = (GetAsyncKeyState(VK_CONTROL as i32) as u16 & 0x8000) != 0;
                let alt = (GetAsyncKeyState(VK_MENU as i32) as u16 & 0x8000) != 0;
                let (x, y) = st.moves.lock().map(|m| m.last_pos()).unwrap_or((0.0, 0.0));
                if info.vkCode == VK_OEM_PERIOD as u32 && ctrl && alt {
                    (st.cb)(InputHookEvent::EmergencyStop);
                } else {
                    // Esc is always passed through via CallNextHookEx.
                    (st.cb)(InputHookEvent::UserYield {
                        kind: "key_down",
                        x,
                        y,
                    });
                }
            }
        }
    }
    CallNextHookEx(std::ptr::null_mut(), code, wparam, lparam)
}

unsafe extern "system" fn mouse_hook_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code >= 0 {
        if let Some(st) = HOOK_STATE.get() {
            let info = &*(lparam as *const MSLLHOOKSTRUCT);
            let x = info.pt.x as f64;
            let y = info.pt.y as f64;
            if is_injected_mouse(info, st.tag) {
                if wparam as u32 == WM_MOUSEMOVE {
                    if let Ok(mut acc) = st.moves.lock() {
                        acc.sync_position(x, y);
                    }
                }
            } else {
                match wparam as u32 {
                    WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN => {
                        (st.cb)(InputHookEvent::UserYield {
                            kind: "mouse_down",
                            x,
                            y,
                        });
                    }
                    WM_MOUSEWHEEL | WM_MOUSEHWHEEL => {
                        (st.cb)(InputHookEvent::UserYield {
                            kind: "scroll",
                            x,
                            y,
                        });
                    }
                    WM_MOUSEMOVE => {
                        if let Ok(mut acc) = st.moves.lock() {
                            if acc.push(x, y, Instant::now()) {
                                (st.cb)(InputHookEvent::UserYield {
                                    kind: "mouse_move",
                                    x,
                                    y,
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    CallNextHookEx(std::ptr::null_mut(), code, wparam, lparam)
}

enum TokenIntegrity {
    Rid(u32),
    AccessDenied,
    Unknown,
}

unsafe fn query_token_integrity(proc_handle: HANDLE) -> TokenIntegrity {
    let mut token: HANDLE = std::ptr::null_mut();
    if OpenProcessToken(proc_handle, TOKEN_QUERY, &mut token) == 0 {
        if GetLastError() == ERROR_ACCESS_DENIED {
            return TokenIntegrity::AccessDenied;
        }
        return TokenIntegrity::Unknown;
    }
    let mut needed: u32 = 0;
    GetTokenInformation(token, TokenIntegrityLevel, std::ptr::null_mut(), 0, &mut needed);
    if needed == 0 {
        CloseHandle(token);
        return TokenIntegrity::Unknown;
    }
    let mut buf = vec![0u8; needed as usize];
    let ok = GetTokenInformation(
        token,
        TokenIntegrityLevel,
        buf.as_mut_ptr() as *mut _,
        needed,
        &mut needed,
    );
    CloseHandle(token);
    if ok == 0 {
        return TokenIntegrity::Unknown;
    }
    let label = &*(buf.as_ptr() as *const TOKEN_MANDATORY_LABEL);
    let sid = label.Label.Sid;
    if sid.is_null() {
        return TokenIntegrity::Unknown;
    }
    let count = *GetSidSubAuthorityCount(sid);
    if count == 0 {
        return TokenIntegrity::Unknown;
    }
    TokenIntegrity::Rid(*GetSidSubAuthority(sid, (count - 1) as u32))
}

fn send_inputs(inputs: &[INPUT]) -> Result<(), BackendError> {
    if inputs.is_empty() {
        return Ok(());
    }
    let sent = unsafe { SendInput(inputs.len() as u32, inputs.as_ptr(), size_of::<INPUT>() as i32) };
    if sent != inputs.len() as u32 {
        return Err(BackendError::new(
            "BACKEND_ERROR",
            format!("SendInput accepted {sent}/{} events (possible UIPI block)", inputs.len()),
        ));
    }
    Ok(())
}

pub fn spawn_parent_exit_watcher<F>(parent_pid: u32, on_exit: F)
where
    F: FnOnce() + Send + 'static,
{
    let _ = thread::Builder::new()
        .name("osd-win-parent-watch".into())
        .spawn(move || unsafe {
            let handle = OpenProcess(PROCESS_SYNCHRONIZE, 0, parent_pid);
            if handle.is_null() {
                return;
            }
            WaitForSingleObject(handle, INFINITE);
            CloseHandle(handle);
            on_exit();
        });
}

pub struct WindowsBackend {
    tag: u64,
    own_rid: Option<u32>,
    hook_active: Arc<AtomicBool>,
}

impl WindowsBackend {
    pub fn new(tag: u64) -> Self {
        let own_rid = unsafe {
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            timeBeginPeriod(1);
            match query_token_integrity(GetCurrentProcess()) {
                TokenIntegrity::Rid(r) => Some(r),
                _ => None,
            }
        };
        Self {
            tag,
            own_rid,
            hook_active: Arc::new(AtomicBool::new(false)),
        }
    }

    fn check_hwnd_writable(&self, hwnd: HWND) -> Result<(), BackendError> {
        let Some(own) = self.own_rid else {
            return Ok(());
        };
        if hwnd.is_null() {
            return Ok(());
        }
        unsafe {
            let root = GetAncestor(hwnd, GA_ROOT);
            let target = if root.is_null() { hwnd } else { root };
            let mut pid: u32 = 0;
            GetWindowThreadProcessId(target, &mut pid);
            if pid == 0 || pid == std::process::id() {
                return Ok(());
            }
            let proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if proc.is_null() {
                return Err(BackendError::new(
                    "ELEVATION_REQUIRED",
                    "target window runs at a higher privilege level; run OpenSpaceDive as Administrator",
                ));
            }
            let fg_integrity = query_token_integrity(proc);
            CloseHandle(proc);
            match fg_integrity {
                TokenIntegrity::AccessDenied => {
                    return Err(BackendError::new(
                        "ELEVATION_REQUIRED",
                        "target window runs at a higher privilege level (token access denied); run OpenSpaceDive as Administrator",
                    ));
                }
                TokenIntegrity::Rid(fg) if fg > own => {
                    return Err(BackendError::new(
                        "ELEVATION_REQUIRED",
                        format!("target window integrity ({fg:#x}) exceeds driver ({own:#x}); run OpenSpaceDive as Administrator"),
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn mouse_input(&self, dx: i32, dy: i32, mouse_data: u32, flags: u32) -> INPUT {
        INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx,
                    dy,
                    mouseData: mouse_data,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: self.tag as usize,
                },
            },
        }
    }

    fn virtual_desktop(&self) -> (i32, i32, i32, i32) {
        unsafe {
            (
                GetSystemMetrics(SM_XVIRTUALSCREEN),
                GetSystemMetrics(SM_YVIRTUALSCREEN),
                GetSystemMetrics(SM_CXVIRTUALSCREEN),
                GetSystemMetrics(SM_CYVIRTUALSCREEN),
            )
        }
    }
}

impl Drop for WindowsBackend {
    fn drop(&mut self) {
        unsafe {
            timeEndPeriod(1);
        }
    }
}

impl PlatformBackend for WindowsBackend {
    fn name(&self) -> &'static str {
        "windows-sendinput"
    }

    fn event_tag(&self) -> u64 {
        self.tag
    }

    fn capabilities(&self) -> serde_json::Value {
        json!({
            "injection": true,
            "capture": false,
            "input_hook": self.hook_active.load(Ordering::Relaxed),
            "integrity_rid": self.own_rid,
            "elevated": self.own_rid.is_some_and(|r| r >= 0x3000),
            "stub": false
        })
    }

    fn check_foreground_writable(&self) -> Result<(), BackendError> {
        self.check_hwnd_writable(unsafe { GetForegroundWindow() })
    }

    fn check_point_writable(&self, x: f64, y: f64) -> Result<(), BackendError> {
        unsafe {
            let hwnd = WindowFromPoint(POINT {
                x: x.round() as i32,
                y: y.round() as i32,
            });
            self.check_hwnd_writable(hwnd)
        }
    }

    fn start_input_hook(&self, cb: HookCallback) -> bool {
        if self.hook_active.load(Ordering::Relaxed) {
            return true;
        }
        let _ = HOOK_STATE.set(HookState {
            tag: self.tag as usize,
            cb,
            moves: Mutex::new(MoveAccumulator::default()),
        });
        let active = Arc::clone(&self.hook_active);
        let (tx, rx) = std::sync::mpsc::channel::<bool>();
        let _ = thread::Builder::new()
            .name("osd-win-hook".into())
            .spawn(move || unsafe {
                let kb = SetWindowsHookExW(WH_KEYBOARD_LL, Some(kb_hook_proc), std::ptr::null_mut(), 0);
                let ms = SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_hook_proc), std::ptr::null_mut(), 0);
                if kb.is_null() || ms.is_null() {
                    if !kb.is_null() {
                        UnhookWindowsHookEx(kb);
                    }
                    if !ms.is_null() {
                        UnhookWindowsHookEx(ms);
                    }
                    let _ = tx.send(false);
                    return;
                }
                active.store(true, Ordering::Relaxed);
                let _ = tx.send(true);
                let mut msg: MSG = zeroed();
                while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
                active.store(false, Ordering::Relaxed);
                UnhookWindowsHookEx(kb);
                UnhookWindowsHookEx(ms);
            });
        rx.recv_timeout(std::time::Duration::from_secs(2))
            .unwrap_or(false)
    }

    fn move_to(&self, x: f64, y: f64) -> Result<(), BackendError> {
        if let Some(st) = HOOK_STATE.get() {
            if let Ok(mut acc) = st.moves.lock() {
                acc.sync_position(x.round(), y.round());
            }
        }
        let (vx, vy, vw, vh) = self.virtual_desktop();
        let (nx, ny) = normalize_virtual_desktop(x, y, vx, vy, vw, vh);
        send_inputs(&[self.mouse_input(
            nx,
            ny,
            0,
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        )])
    }

    fn move_by(&self, dx: f64, dy: f64) -> Result<(), BackendError> {
        send_inputs(&[self.mouse_input(dx.round() as i32, dy.round() as i32, 0, MOUSEEVENTF_MOVE)])
    }

    fn mouse_down(
        &self,
        button: MouseButton,
        pos: Option<(f64, f64)>,
        _click_state: u32,
    ) -> Result<(), BackendError> {
        if let Some((x, y)) = pos {
            self.move_to(x, y)?;
        }
        let flag = match button {
            MouseButton::Left => MOUSEEVENTF_LEFTDOWN,
            MouseButton::Right => MOUSEEVENTF_RIGHTDOWN,
            MouseButton::Middle => MOUSEEVENTF_MIDDLEDOWN,
        };
        send_inputs(&[self.mouse_input(0, 0, 0, flag)])
    }

    fn mouse_up(
        &self,
        button: MouseButton,
        pos: Option<(f64, f64)>,
        _click_state: u32,
    ) -> Result<(), BackendError> {
        if let Some((x, y)) = pos {
            self.move_to(x, y)?;
        }
        let flag = match button {
            MouseButton::Left => MOUSEEVENTF_LEFTUP,
            MouseButton::Right => MOUSEEVENTF_RIGHTUP,
            MouseButton::Middle => MOUSEEVENTF_MIDDLEUP,
        };
        send_inputs(&[self.mouse_input(0, 0, 0, flag)])
    }

    fn mouse_drag(&self, _button: MouseButton, x: f64, y: f64) -> Result<(), BackendError> {
        self.move_to(x, y)
    }

    fn mouse_drag_by(&self, _button: MouseButton, dx: f64, dy: f64) -> Result<(), BackendError> {
        self.move_by(dx, dy)
    }

    fn scroll(&self, dx: i32, dy: i32, pos: Option<(f64, f64)>) -> Result<(), BackendError> {
        if let Some((x, y)) = pos {
            self.move_to(x, y)?;
        }
        // Protocol contract: scroll deltas are pixels (-dy = down, +dy = up); 120 WHEEL_DELTA ~= 100 px.
        let to_delta = |px: i32| -> i32 {
            let c = px.clamp(-2400, 2400);
            if c == 0 {
                return 0;
            }
            let d = (c * WHEEL_DELTA as i32) / 100;
            if d == 0 { c.signum() } else { d }
        };
        let mut inputs = Vec::new();
        if dy != 0 {
            inputs.push(self.mouse_input(0, 0, to_delta(dy) as u32, MOUSEEVENTF_WHEEL));
        }
        if dx != 0 {
            inputs.push(self.mouse_input(0, 0, to_delta(dx) as u32, MOUSEEVENTF_HWHEEL));
        }
        send_inputs(&inputs)
    }

    fn key_down(&self, code: &str) -> Result<(), BackendError> {
        let sc = to_windows_scancode(code).ok_or_else(|| {
            BackendError::new("INVALID_PARAMS", format!("unmapped Windows key: {code}"))
        })?;
        let mut flags = KEYEVENTF_SCANCODE;
        if sc.extended {
            flags |= KEYEVENTF_EXTENDEDKEY;
        }
        send_inputs(&[INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: 0,
                    wScan: sc.code,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: self.tag as usize,
                },
            },
        }])
    }

    fn key_up(&self, code: &str) -> Result<(), BackendError> {
        let sc = to_windows_scancode(code).ok_or_else(|| {
            BackendError::new("INVALID_PARAMS", format!("unmapped Windows key: {code}"))
        })?;
        let mut flags = KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP;
        if sc.extended {
            flags |= KEYEVENTF_EXTENDEDKEY;
        }
        send_inputs(&[INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: 0,
                    wScan: sc.code,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: self.tag as usize,
                },
            },
        }])
    }

    fn type_text(&self, text: &str) -> Result<(), BackendError> {
        let mut inputs = Vec::new();
        for unit in text.encode_utf16() {
            inputs.push(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: 0,
                        wScan: unit,
                        dwFlags: KEYEVENTF_UNICODE,
                        time: 0,
                        dwExtraInfo: self.tag as usize,
                    },
                },
            });
            inputs.push(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: 0,
                        wScan: unit,
                        dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: self.tag as usize,
                    },
                },
            });
        }
        send_inputs(&inputs)
    }
}

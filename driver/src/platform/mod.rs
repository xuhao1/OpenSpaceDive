use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::protocol::MouseButton;

#[cfg(target_os = "macos")]
pub mod macos;
pub mod stub;
#[cfg(target_os = "windows")]
pub mod windows;

#[derive(Debug, Clone)]
pub struct BackendError {
    pub code: &'static str,
    pub message: String,
}

impl BackendError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum InputHookEvent {
    UserYield { kind: &'static str, x: f64, y: f64 },
    EmergencyStop,
}

pub type HookCallback = Arc<dyn Fn(InputHookEvent) + Send + Sync>;
/// `(pixels, width, height, stride, is_bgra, timestamp_us)`
pub type FrameCallback = Arc<dyn Fn(&[u8], u32, u32, usize, bool, u64) + Send + Sync>;

pub trait PlatformBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn event_tag(&self) -> u64;
    fn capabilities(&self) -> serde_json::Value;

    fn check_foreground_writable(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn check_point_writable(&self, _x: f64, _y: f64) -> Result<(), BackendError> {
        Ok(())
    }

    /// Triggers the OS's official permission prompt / System Settings registration.
    fn request_permissions(&self, _kind: &str) -> serde_json::Value {
        self.capabilities()
    }

    fn start_input_hook(&self, _cb: HookCallback) -> bool {
        false
    }

    fn start_capture(
        &self,
        _fps: u32,
        _max_edge: u32,
        _exclude_pids: &[i32],
        _exclude_wids: &[u32],
        _cb: FrameCallback,
    ) -> Result<(), BackendError> {
        Err(BackendError::new(
            "UNSUPPORTED",
            "native capture is not implemented for this backend",
        ))
    }

    fn stop_capture(&self) {}

    fn move_to(&self, x: f64, y: f64) -> Result<(), BackendError>;
    fn move_by(&self, dx: f64, dy: f64) -> Result<(), BackendError>;
    fn mouse_down(
        &self,
        button: MouseButton,
        pos: Option<(f64, f64)>,
        click_state: u32,
    ) -> Result<(), BackendError>;
    fn mouse_up(
        &self,
        button: MouseButton,
        pos: Option<(f64, f64)>,
        click_state: u32,
    ) -> Result<(), BackendError>;
    fn mouse_drag(&self, button: MouseButton, x: f64, y: f64) -> Result<(), BackendError>;
    fn mouse_drag_by(&self, button: MouseButton, dx: f64, dy: f64) -> Result<(), BackendError>;
    fn scroll(&self, dx: i32, dy: i32, pos: Option<(f64, f64)>) -> Result<(), BackendError>;
    fn key_down(&self, code: &str) -> Result<(), BackendError>;
    fn key_up(&self, code: &str) -> Result<(), BackendError>;
    fn type_text(&self, text: &str) -> Result<(), BackendError>;
}

/// Shared mouse-motion jitter filter: yields when untagged motion sums to >= `threshold_px`
/// inside `window_ms` (default 12 px / 150 ms).
pub struct MoveAccumulator {
    threshold_px: f64,
    window: Duration,
    last: Option<(f64, f64)>,
    samples: Vec<(f64, Instant)>,
}

impl Default for MoveAccumulator {
    fn default() -> Self {
        Self::new(12.0, 150)
    }
}

impl MoveAccumulator {
    pub fn new(threshold_px: f64, window_ms: u64) -> Self {
        Self {
            threshold_px,
            window: Duration::from_millis(window_ms),
            last: None,
            samples: Vec::new(),
        }
    }

    pub fn push(&mut self, x: f64, y: f64, now: Instant) -> bool {
        if let Some((lx, ly)) = self.last {
            let d = (x - lx).hypot(y - ly);
            if d > 0.0 {
                self.samples.push((d, now));
            }
        }
        self.last = Some((x, y));
        let cutoff = now.checked_sub(self.window);
        if let Some(c) = cutoff {
            self.samples.retain(|(_, ts)| *ts >= c);
        }
        let sum: f64 = self.samples.iter().map(|(d, _)| *d).sum();
        if sum >= self.threshold_px {
            self.samples.clear();
            true
        } else {
            false
        }
    }

    /// Synchronizes the tracked cursor baseline after synthetic movement so subsequent
    /// small physical motion is measured from the new position instead of the pre-jump point.
    #[allow(dead_code)]
    pub fn sync_position(&mut self, x: f64, y: f64) {
        self.last = Some((x, y));
        self.samples.clear();
    }

    #[allow(dead_code)]
    pub fn last_pos(&self) -> (f64, f64) {
        self.last.unwrap_or((0.0, 0.0))
    }
}

/// Normalizes physical pixel coordinates into Windows `ABSOLUTE | VIRTUALDESK` 0..65535 range.
#[allow(dead_code)]
pub fn normalize_virtual_desktop(x: f64, y: f64, vx: i32, vy: i32, vw: i32, vh: i32) -> (i32, i32) {
    let w = (vw - 1).max(1) as f64;
    let h = (vh - 1).max(1) as f64;
    let nx = (((x - vx as f64) * 65535.0) / w).round().clamp(0.0, 65535.0) as i32;
    let ny = (((y - vy as f64) * 65535.0) / h).round().clamp(0.0, 65535.0) as i32;
    (nx, ny)
}

/// Generates a non-zero per-process 64-bit tag used to distinguish synthetic events from real user input.
pub fn generate_event_tag() -> u64 {
    let state = RandomState::new();
    let mut h = state.build_hasher();
    h.write_u32(std::process::id());
    if let Ok(dur) = SystemTime::now().duration_since(UNIX_EPOCH) {
        h.write_u128(dur.as_nanos());
    }
    let val = h.finish();
    if val == 0 {
        0x4F53_4454_4147_0001
    } else {
        val
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_multi_monitor_virtual_desktop() {
        // Left monitor starts at x = -1920, total width = 3840
        assert_eq!(normalize_virtual_desktop(-1920.0, 0.0, -1920, 0, 3840, 1080), (0, 0));
        assert_eq!(
            normalize_virtual_desktop(1919.0, 1079.0, -1920, 0, 3840, 1080),
            (65535, 65535)
        );
    }

    #[test]
    fn move_accumulator_triggers_past_12px() {
        let mut acc = MoveAccumulator::default();
        let t0 = Instant::now();
        assert!(!acc.push(100.0, 100.0, t0));
        assert!(!acc.push(105.0, 100.0, t0 + Duration::from_millis(20)));
        assert!(acc.push(115.0, 100.0, t0 + Duration::from_millis(40)));
    }

    #[test]
    fn sync_position_resets_baseline_after_synthetic_jump() {
        let mut acc = MoveAccumulator::default();
        let t0 = Instant::now();
        assert!(!acc.push(100.0, 100.0, t0));
        acc.sync_position(800.0, 600.0);
        assert!(!acc.push(802.0, 601.0, t0 + Duration::from_millis(10)));
        assert!(acc.push(820.0, 601.0, t0 + Duration::from_millis(20)));
    }
}

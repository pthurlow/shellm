// Live "thinking" UI.
//
// Two cooperating threads on top of the controlling tty (raw mode set
// by run_query before we start):
//
//   - render thread: ticks every TICK and redraws the spinner row with
//     the current char counters.
//   - reader thread: reads bytes from /dev/tty so Ctrl-C (byte 0x03,
//     which raw mode delivers as data rather than a signal) can tear
//     down the terminal and exit. Other bytes are silently discarded —
//     raw mode has -echo, so nothing reaches the screen either way.
//
// `stop()` joins both threads and clears the spinner row, leaving the
// cursor at column 0 so the caller can `writeln!` the suggestion there.

use std::fs::OpenOptions;
use std::io::{self, Read, Write};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

const FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const TICK: Duration = Duration::from_millis(80);

/// Coarse phase of the work the spinner is reporting on. Backends call
/// `Stats::set_stage` at known transitions; the spinner picks a verb.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Stage {
    /// Model / engine being loaded into memory (or downloaded).
    Loading = 0,
    /// Backend has the prompt, hasn't emitted output yet (reasoning included).
    Thinking = 1,
    /// Backend is streaming the answer.
    Generating = 2,
}

impl Stage {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Stage::Loading,
            1 => Stage::Thinking,
            2 => Stage::Generating,
            _ => Stage::Thinking,
        }
    }

    fn verb(self) -> &'static str {
        match self {
            Stage::Loading => "loading",
            Stage::Thinking => "thinking",
            Stage::Generating => "generating",
        }
    }
}

/// Shared spinner state. Backends update; the render thread reads.
pub struct Stats {
    stage: AtomicU8,
    detail: Mutex<String>,
    pub output: AtomicUsize,
    pub thinking: AtomicUsize,
}

impl Stats {
    pub fn with_stage(stage: Stage) -> Arc<Self> {
        Arc::new(Self {
            stage: AtomicU8::new(stage as u8),
            detail: Mutex::new(String::new()),
            output: AtomicUsize::new(0),
            thinking: AtomicUsize::new(0),
        })
    }

    pub fn set_stage(&self, stage: Stage) {
        self.stage.store(stage as u8, Ordering::Relaxed);
    }

    pub fn stage(&self) -> Stage {
        Stage::from_u8(self.stage.load(Ordering::Relaxed))
    }

    /// Optional sub-stage label, e.g. "resolving model" or "weights → Metal".
    /// Pass an empty string to clear.
    pub fn set_detail(&self, detail: impl Into<String>) {
        if let Ok(mut d) = self.detail.lock() {
            *d = detail.into();
        }
    }

    fn detail(&self) -> String {
        self.detail.lock().map(|d| d.clone()).unwrap_or_default()
    }
}

pub struct Spinner {
    running: Arc<AtomicBool>,
    render_handle: Option<thread::JoinHandle<()>>,
    reader_handle: Option<thread::JoinHandle<()>>,
}

impl Spinner {
    pub fn start(prefix: String, stats: Arc<Stats>) -> Self {
        let running = Arc::new(AtomicBool::new(true));

        let render_handle = {
            let running = running.clone();
            let stats = stats.clone();
            thread::spawn(move || render_loop(running, prefix, stats))
        };

        let reader_handle = {
            let running = running.clone();
            thread::spawn(move || reader_loop(running))
        };

        Self {
            running,
            render_handle: Some(render_handle),
            reader_handle: Some(reader_handle),
        }
    }

    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        if self.running.swap(false, Ordering::Relaxed) {
            if let Some(h) = self.reader_handle.take() {
                let _ = h.join();
            }
            if let Some(h) = self.render_handle.take() {
                let _ = h.join();
            }
        }
    }
}

impl Drop for Spinner {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn render_loop(running: Arc<AtomicBool>, prefix: String, stats: Arc<Stats>) {
    let is_tty = is_stderr_tty();
    if !is_tty {
        while running.load(Ordering::Relaxed) {
            thread::sleep(TICK);
        }
        return;
    }

    let mut i = 0usize;
    while running.load(Ordering::Relaxed) {
        let frame = FRAMES[i % FRAMES.len()];
        let stage = stats.stage();
        let detail = stats.detail();
        let out = stats.output.load(Ordering::Relaxed);
        let think = stats.thinking.load(Ordering::Relaxed);

        let head = if detail.is_empty() {
            format!("{} ({prefix})", stage.verb())
        } else {
            format!("{}: {detail} ({prefix})", stage.verb())
        };
        let suffix = match (out, think) {
            (0, 0) => String::new(),
            (o, 0) => format!(" — {o} chars"),
            (0, t) => format!(" — {t} chars"),
            (o, t) => format!(" — {o} chars (+{t} reasoning)"),
        };

        let stderr = io::stderr();
        let mut e = stderr.lock();
        // \r → col 0, \x1b[2K → clear the row so a shrinking label
        // doesn't leave artifacts.
        let _ = write!(e, "\r\x1b[2K{frame} {head}{suffix}");
        let _ = e.flush();
        drop(e);

        i += 1;
        thread::sleep(TICK);
    }

    // Exit: clear the spinner row so the caller can write onto it.
    if is_tty {
        let stderr = io::stderr();
        let mut e = stderr.lock();
        let _ = write!(e, "\r\x1b[2K");
        let _ = e.flush();
    }
}

fn reader_loop(running: Arc<AtomicBool>) {
    // Best-effort: if /dev/tty is unavailable (cron, pipes), just spin.
    let mut tty = match OpenOptions::new().read(true).open("/dev/tty") {
        Ok(t) => t,
        Err(_) => {
            while running.load(Ordering::Relaxed) {
                thread::sleep(TICK);
            }
            return;
        }
    };
    let mut byte = [0u8; 1];
    while running.load(Ordering::Relaxed) {
        // Raw mode sets VTIME=1 → ~100ms timeout, so we re-check the
        // running flag at least that often.
        let n = match tty.read(&mut byte) {
            Ok(n) => n,
            Err(_) => continue,
        };
        if n == 0 {
            continue;
        }
        if byte[0] == 0x03 {
            // Ctrl-C: raw mode swallowed the signal, so we synthesize
            // it ourselves — restore the terminal and exit 130.
            crate::tty::abort_on_ctrl_c();
        }
        // Everything else is dropped on the floor. Echo is off, so the
        // user doesn't see their typing either way — keeping the rule
        // "no input during thinking" simple.
    }
}

fn is_stderr_tty() -> bool {
    // SAFETY: isatty is a thread-safe libc call.
    unsafe { libc_isatty(2) != 0 }
}

unsafe extern "C" {
    #[link_name = "isatty"]
    fn libc_isatty(fd: i32) -> i32;
}

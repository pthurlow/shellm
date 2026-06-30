// Small helpers for switching the controlling terminal in and out of
// raw mode by shelling out to `stty`. Both the binding capture in
// `init` and the review-input loop in `ui` need the same plumbing.

use anyhow::{Context, Result, bail};
use std::fs::OpenOptions;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

/// Stashed at the moment we first switch into raw mode so the Ctrl-C
/// path (which can't run RAII destructors) has something to restore.
/// Set-once: subsequent `RawMode::enter` calls don't overwrite it.
static SAVED_STTY: OnceLock<String> = OnceLock::new();

pub fn open_tty() -> Result<std::fs::File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/tty")
        .context("opening /dev/tty")
}

pub fn stty_get() -> Result<String> {
    let tty = open_tty()?;
    let out = Command::new("stty")
        .arg("-g")
        .stdin(Stdio::from(tty))
        .output()
        .context("invoking stty -g")?;
    if !out.status.success() {
        bail!("stty -g exited {:?}", out.status.code());
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

pub fn stty_apply(args: &[&str]) -> Result<()> {
    let tty = open_tty()?;
    let status = Command::new("stty")
        .args(args)
        .stdin(Stdio::from(tty))
        .status()
        .context("invoking stty")?;
    if !status.success() {
        bail!("stty {args:?} exited {:?}", status.code());
    }
    Ok(())
}

/// RAII guard: switches to raw mode on construction, restores on drop.
pub struct RawMode {
    saved: String,
}

impl RawMode {
    pub fn enter() -> Result<Self> {
        let saved = stty_get()?;
        let _ = SAVED_STTY.set(saved.clone());
        stty_apply(&["raw", "-echo", "min", "0", "time", "1"])?;
        Ok(Self { saved })
    }
}

impl Drop for RawMode {
    fn drop(&mut self) {
        let _ = stty_apply(&[&self.saved]);
    }
}

/// Ctrl-C escape hatch for the reader thread: restore the terminal
/// (process::exit skips Drop, so RAII guards never fire), then bail
/// with the conventional SIGINT exit code (128 + SIGINT=2 = 130) so
/// the shell wrapper sees a non-zero rc and leaves the buffer alone.
pub fn abort_on_ctrl_c() -> ! {
    // Restore termios. If we somehow never saved, `stty sane` is the
    // best-effort fallback.
    if let Some(saved) = SAVED_STTY.get() {
        let _ = stty_apply(&[saved]);
    } else {
        let _ = stty_apply(&["sane"]);
    }
    // Restore cursor + clear from there down, mirroring `CursorGuard`'s
    // drop behavior since that won't fire under process::exit.
    let stderr = std::io::stderr();
    if let Ok(mut e) = stderr.lock().write_all(b"\x1b8\x1b[J\n").map(|_| stderr.lock()) {
        let _ = e.flush();
    }
    std::process::exit(130);
}


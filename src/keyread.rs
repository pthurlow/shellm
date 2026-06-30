// Raw-mode key binding capture from /dev/tty.
//
// Strategy: put the controlling terminal into non-canonical mode with
// VMIN=0 VTIME=1 (100ms read timeout), then read bytes one at a time.
// We discriminate "bare ESC = terminator" from "ESC starts an escape
// sequence" using the read timeout: terminal emulators send the bytes
// of an Alt-combo back-to-back, while a user pressing ESC alone has
// nothing to follow.

use anyhow::{Result, bail};
use std::fs::OpenOptions;
use std::io::Read;

use crate::tty::RawMode;

pub enum BindingInput {
    /// User pressed Enter — caller should use the default binding.
    Default,
    /// User pressed ESC immediately — abort.
    Cancel,
    /// Captured byte sequence (ESC terminator already stripped).
    Captured(Vec<u8>),
}

pub fn read_binding() -> Result<BindingInput> {
    let _raw = RawMode::enter()?;
    read_loop()
}

fn read_loop() -> Result<BindingInput> {
    let mut tty = OpenOptions::new().read(true).open("/dev/tty")?;
    let mut buf: Vec<u8> = Vec::new();
    // Whether we just saw an ESC byte. If the next read times out (no
    // follow-up byte), ESC was alone — that's the terminator.
    let mut pending_esc = false;

    loop {
        let mut byte = [0u8; 1];
        let n = tty.read(&mut byte)?;

        if n == 0 {
            // Read timeout (VTIME).
            if pending_esc {
                buf.pop(); // drop the trailing ESC
                if buf.is_empty() {
                    return Ok(BindingInput::Cancel);
                }
                return Ok(BindingInput::Captured(buf));
            }
            continue;
        }

        let b = byte[0];

        // Empty-state shortcuts.
        if buf.is_empty() {
            if b == b'\r' || b == b'\n' {
                return Ok(BindingInput::Default);
            }
            if b == 0x03 {
                bail!("cancelled");
            }
        }

        buf.push(b);
        pending_esc = b == 0x1b;
    }
}

// Interactive review input.
//
// Renders a single-line input field with a dim placeholder hint below
// the suggested command. ESC cancels, Enter (empty) accepts, Enter with
// text refines. The suggested command itself is printed by `main` onto
// the line the spinner just vacated, so this module only owns the
// input area.

use anyhow::Result;
use std::fs::OpenOptions;
use std::io::{self, Read, Write};

use crate::tty::RawMode;

pub enum Decision {
    Accept,
    Refine(String),
    Cancel,
}

const PROMPT: &str = "› ";
const PLACEHOLDER: &str = "Type to refine, Enter to accept, Esc to cancel";

pub fn review() -> Result<Decision> {
    let _raw = RawMode::enter()?;
    let result = read_loop();

    // Clean up the input line based on outcome:
    //   - Refine: keep the typed text on screen as transcript context.
    //   - Accept/Cancel: erase the input row entirely.
    let mut err = io::stderr().lock();
    match &result {
        Ok(Decision::Refine(_)) => {
            let _ = writeln!(err);
        }
        _ => {
            let _ = write!(err, "\r\x1b[2K");
            let _ = err.flush();
        }
    }
    result
}

fn read_loop() -> Result<Decision> {
    let mut tty = OpenOptions::new().read(true).open("/dev/tty")?;
    let mut buf = String::new();
    redraw(&buf)?;

    let mut pending_esc = false;
    let mut in_seq = false;

    loop {
        let mut byte = [0u8; 1];
        let n = tty.read(&mut byte)?;

        if n == 0 {
            // VTIME timeout.
            if pending_esc {
                return Ok(Decision::Cancel);
            }
            // End of any multi-byte escape sequence — back to normal input.
            in_seq = false;
            continue;
        }

        let b = byte[0];

        // Swallow the body of an ongoing escape sequence (arrow keys, F-keys).
        if in_seq {
            continue;
        }

        if pending_esc {
            // ESC was followed by another byte → it was a sequence intro.
            pending_esc = false;
            in_seq = true;
            continue;
        }

        match b {
            0x1b => pending_esc = true,
            b'\r' | b'\n' => {
                return Ok(if buf.is_empty() {
                    Decision::Accept
                } else {
                    Decision::Refine(buf)
                });
            }
            0x03 => return Ok(Decision::Cancel),                  // Ctrl+C
            0x04 if buf.is_empty() => return Ok(Decision::Cancel), // Ctrl+D on empty
            0x7f | 0x08 => {
                if buf.pop().is_some() {
                    redraw(&buf)?;
                }
            }
            0x15 => {
                // Ctrl+U — kill line
                buf.clear();
                redraw(&buf)?;
            }
            0x20..=0x7e => {
                buf.push(b as char);
                redraw(&buf)?;
            }
            // Ignore other control bytes silently.
            _ => {}
        }
    }
}

/// Repaints the input line from scratch. With an empty buffer we show
/// the dim placeholder and rewind the cursor to where typed input
/// would begin, so the next keystroke naturally overwrites the hint.
fn redraw(buf: &str) -> io::Result<()> {
    let mut err = io::stderr().lock();
    // \r → column 0, \x1b[2K → clear entire line.
    write!(err, "\r\x1b[2K{PROMPT}{buf}")?;
    if buf.is_empty() {
        // Print placeholder dim, then rewind cursor by its width so a
        // typed character lands at the start of the placeholder.
        write!(
            err,
            "\x1b[2m{PLACEHOLDER}\x1b[0m\x1b[{}D",
            PLACEHOLDER.chars().count(),
        )?;
    }
    err.flush()
}

// Encoders for key-binding byte sequences.
//
// All three target shells use very similar escape conventions in their
// bind syntax, but with small differences (fish wants `\cx`, bash and
// zsh accept `\C-x`). We render per-shell to keep the output idiomatic.

#[derive(Copy, Clone, Debug)]
pub enum Shell {
    Zsh,
    Bash,
    Fish,
}

impl Shell {
    pub fn name(self) -> &'static str {
        match self {
            Shell::Zsh => "zsh",
            Shell::Bash => "bash",
            Shell::Fish => "fish",
        }
    }
}

impl std::fmt::Display for Shell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Encode bytes as a bind string for the given shell.
pub fn encode(shell: Shell, bytes: &[u8]) -> String {
    match shell {
        // zsh and bash share `\C-x` syntax; fish uses `\cx`.
        Shell::Zsh | Shell::Bash => encode_with_ctrl(bytes, CtrlStyle::Dash),
        Shell::Fish => encode_with_ctrl(bytes, CtrlStyle::Short),
    }
}

enum CtrlStyle {
    Dash,  // \C-x  (zsh, bash)
    Short, // \cx   (fish)
}

fn encode_with_ctrl(bytes: &[u8], style: CtrlStyle) -> String {
    let mut s = String::new();
    for &b in bytes {
        match b {
            0x1b => s.push_str("\\e"),
            0x09 => s.push_str("\\t"),
            0x0d => s.push_str("\\r"),
            // Ctrl+A..Z = 0x01..=0x1A (skip 0x09/0x0d already handled above).
            0x01..=0x1a => {
                let letter = (b'a' + b - 1) as char;
                match style {
                    CtrlStyle::Dash => s.push_str(&format!("\\C-{letter}")),
                    CtrlStyle::Short => s.push_str(&format!("\\c{letter}")),
                }
            }
            b'\\' => s.push_str("\\\\"),
            b'"' => s.push_str("\\\""),
            0x20..=0x7e => s.push(b as char),
            // Non-ASCII / weird bytes: hex escape, supported by all three.
            _ => s.push_str(&format!("\\x{b:02x}")),
        }
    }
    s
}

/// Best-effort human-readable description, e.g. "Alt+\" or "Ctrl+X Ctrl+L".
pub fn humanize(bytes: &[u8]) -> String {
    let mut parts = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        // Alt+<printable> arrives as ESC + byte.
        if b == 0x1b && i + 1 < bytes.len() && bytes[i + 1].is_ascii_graphic() {
            parts.push(format!("Alt+{}", bytes[i + 1] as char));
            i += 2;
        } else if (1..=26).contains(&b) {
            parts.push(format!("Ctrl+{}", (b'A' + b - 1) as char));
            i += 1;
        } else if b == 0x1b {
            parts.push("ESC".to_string());
            i += 1;
        } else if b.is_ascii_graphic() {
            parts.push((b as char).to_string());
            i += 1;
        } else {
            parts.push(format!("0x{b:02x}"));
            i += 1;
        }
    }
    parts.join(" ")
}

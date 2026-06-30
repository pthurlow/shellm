// Terminal-session context bundled into every prompt so the model knows
// where it is and what just happened. Keep collection cheap — this runs
// on every invocation. Anything that could be slow or sensitive is gated.

use std::env;
use std::fmt::Write;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// How many history entries to include. Small enough to fit a nano model.
const HISTORY_LINES: usize = 15;
/// How many entries of the cwd listing to include.
const LISTING_ENTRIES: usize = 20;
/// Bytes of history file to read from the tail. Plenty for HISTORY_LINES
/// even with long multi-line commands; bounded so we don't slurp MBs.
const HISTORY_TAIL_BYTES: u64 = 16 * 1024;

pub struct Options {
    pub include_history: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { include_history: true }
    }
}

pub struct TerminalContext {
    pub os: &'static str,
    pub arch: &'static str,
    pub hostname: Option<String>,
    pub user: Option<String>,
    pub shell: Option<String>,
    pub term_program: Option<String>,
    pub multiplexer: Option<&'static str>,
    pub ssh: bool,
    pub virtualenv: Option<String>,
    pub datetime: Option<String>,
    pub cwd: Option<String>,
    pub oldpwd: Option<String>,
    pub listing: Vec<String>,
    pub git: Option<GitInfo>,
    pub history: Vec<String>,
}

pub struct GitInfo {
    pub branch: String,
    pub dirty: bool,
    pub ahead_behind: Option<(u32, u32)>,
    pub last_commit: Option<String>,
}

pub fn collect(opts: &Options) -> TerminalContext {
    let cwd = env::current_dir().ok();
    TerminalContext {
        os: env::consts::OS,
        arch: env::consts::ARCH,
        hostname: hostname(),
        user: env::var("USER").ok(),
        shell: env::var("SHELL").ok(),
        term_program: env::var("TERM_PROGRAM").ok(),
        multiplexer: detect_multiplexer(),
        ssh: env::var_os("SSH_CONNECTION").is_some(),
        virtualenv: detect_virtualenv(),
        datetime: local_datetime(),
        cwd: cwd.as_ref().map(|p| p.display().to_string()),
        oldpwd: env::var("OLDPWD").ok(),
        listing: cwd.as_deref().map(list_dir).unwrap_or_default(),
        git: cwd.as_deref().and_then(git_info),
        history: if opts.include_history { read_history() } else { Vec::new() },
    }
}

impl TerminalContext {
    pub fn render(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "os: {} ({})", self.os, self.arch);
        if let Some(host) = &self.hostname {
            let _ = writeln!(s, "host: {host}");
        }
        if let Some(user) = &self.user {
            let _ = writeln!(s, "user: {user}");
        }
        if let Some(shell) = &self.shell {
            let _ = writeln!(s, "shell: {shell}");
        }
        if let Some(tp) = &self.term_program {
            let _ = writeln!(s, "term: {tp}");
        }
        if let Some(mux) = self.multiplexer {
            let _ = writeln!(s, "multiplexer: {mux}");
        }
        if self.ssh {
            let _ = writeln!(s, "ssh: yes");
        }
        if let Some(ve) = &self.virtualenv {
            let _ = writeln!(s, "virtualenv: {ve}");
        }
        if let Some(dt) = &self.datetime {
            let _ = writeln!(s, "datetime: {dt}");
        }
        if let Some(cwd) = &self.cwd {
            let _ = writeln!(s, "cwd: {cwd}");
        }
        if let Some(old) = &self.oldpwd {
            let _ = writeln!(s, "oldpwd: {old}");
        }

        if let Some(git) = &self.git {
            let _ = write!(s, "git: branch={}", git.branch);
            if git.dirty {
                let _ = write!(s, " dirty");
            }
            if let Some((ahead, behind)) = git.ahead_behind {
                if ahead > 0 || behind > 0 {
                    let _ = write!(s, " +{ahead}/-{behind}");
                }
            }
            if let Some(c) = &git.last_commit {
                let _ = write!(s, " last={c:?}");
            }
            let _ = writeln!(s);
        }

        if !self.listing.is_empty() {
            let _ = writeln!(s, "cwd_listing:");
            for entry in &self.listing {
                let _ = writeln!(s, "  {entry}");
            }
        }

        if !self.history.is_empty() {
            let _ = writeln!(s, "recent_commands:");
            for cmd in &self.history {
                let _ = writeln!(s, "  {cmd}");
            }
        }

        s
    }
}

// ---- collectors --------------------------------------------------------

fn hostname() -> Option<String> {
    // `hostname` env var is non-standard; the binary is universally present.
    let out = Command::new("hostname").output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn detect_multiplexer() -> Option<&'static str> {
    if env::var_os("TMUX").is_some() {
        Some("tmux")
    } else if env::var_os("STY").is_some() {
        Some("screen")
    } else if env::var_os("ZELLIJ").is_some() {
        Some("zellij")
    } else {
        None
    }
}

fn detect_virtualenv() -> Option<String> {
    if let Ok(v) = env::var("VIRTUAL_ENV") {
        return Some(format!("python:{v}"));
    }
    if let Ok(v) = env::var("CONDA_DEFAULT_ENV") {
        return Some(format!("conda:{v}"));
    }
    None
}

fn local_datetime() -> Option<String> {
    // Shell out to `date` to avoid pulling chrono just for one line.
    let out = Command::new("date")
        .arg("+%Y-%m-%d %H:%M:%S %Z")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn list_dir(path: &std::path::Path) -> Vec<String> {
    let mut entries: Vec<_> = match fs::read_dir(path) {
        Ok(rd) => rd.flatten().collect(),
        Err(_) => return Vec::new(),
    };
    entries.sort_by_key(|e| e.file_name());
    entries
        .into_iter()
        .filter(|e| {
            // Skip dotfiles to keep the listing focused; the model can ask.
            e.file_name().to_string_lossy().chars().next() != Some('.')
        })
        .take(LISTING_ENTRIES)
        .map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
            if is_dir { format!("{name}/") } else { name }
        })
        .collect()
}

fn git_info(cwd: &std::path::Path) -> Option<GitInfo> {
    let branch = git(cwd, &["rev-parse", "--abbrev-ref", "HEAD"])?;
    if branch.is_empty() {
        return None;
    }
    let status = git(cwd, &["status", "--porcelain"]).unwrap_or_default();
    let dirty = !status.is_empty();
    let ahead_behind = git(cwd, &["rev-list", "--left-right", "--count", "@{u}...HEAD"])
        .and_then(|s| {
            let mut parts = s.split_whitespace();
            let behind: u32 = parts.next()?.parse().ok()?;
            let ahead: u32 = parts.next()?.parse().ok()?;
            Some((ahead, behind))
        });
    let last_commit = git(cwd, &["log", "-1", "--pretty=%s"]);
    Some(GitInfo { branch, dirty, ahead_behind, last_commit })
}

fn git(cwd: &std::path::Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .current_dir(cwd)
        .args(args)
        // No timeout primitive in std; git on local repos is fast enough.
        // If this ever bites, swap to a thread-with-timeout helper.
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn read_history() -> Vec<String> {
    let Some(path) = history_path() else { return Vec::new(); };
    let Ok(meta) = fs::metadata(&path) else { return Vec::new(); };
    let size = meta.len();
    let start = size.saturating_sub(HISTORY_TAIL_BYTES);

    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = fs::File::open(&path) else { return Vec::new(); };
    if f.seek(SeekFrom::Start(start)).is_err() {
        return Vec::new();
    }
    let mut buf = Vec::with_capacity((size - start) as usize);
    if f.read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    // Best-effort UTF-8; zsh history can contain meta-encoded bytes.
    let text = String::from_utf8_lossy(&buf);

    text.lines()
        .filter_map(parse_history_line)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .take(HISTORY_LINES)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

fn history_path() -> Option<PathBuf> {
    if let Ok(p) = env::var("HISTFILE") {
        if !p.is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    let home = env::var("HOME").ok()?;
    let shell = env::var("SHELL").unwrap_or_default();
    let candidate = if shell.ends_with("zsh") {
        format!("{home}/.zsh_history")
    } else if shell.ends_with("bash") {
        format!("{home}/.bash_history")
    } else {
        // Try zsh then bash as fallback.
        let z = PathBuf::from(format!("{home}/.zsh_history"));
        if z.exists() { return Some(z); }
        format!("{home}/.bash_history")
    };
    Some(PathBuf::from(candidate))
}

/// Strip the zsh extended-history prefix (`: <ts>:<dur>;`) if present.
/// Bash entries pass through untouched.
fn parse_history_line(line: &str) -> Option<String> {
    let line = line.trim_end_matches('\\').trim();
    if line.is_empty() {
        return None;
    }
    if let Some(rest) = line.strip_prefix(": ") {
        if let Some((_meta, cmd)) = rest.split_once(';') {
            return Some(cmd.to_string());
        }
    }
    Some(line.to_string())
}


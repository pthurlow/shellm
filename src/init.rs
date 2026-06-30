// `shellm init` — interactively pick a key binding and write a shell
// integration file for the user's shell.

use anyhow::{Context, Result, bail};
use clap::Args;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::binding::{self, Shell};
use crate::keyread::{self, BindingInput};
use crate::llm::Backend;

// The default binding is Alt+\ — ESC followed by literal backslash.
const DEFAULT_BINDING: &[u8] = &[0x1b, b'\\'];

// Embed the canonical wrapper sources. These ship with `\e\\` as the
// bind target and `ollama` as the SHELLM_BACKEND value; we substitute
// both before write.
const ZSH_TEMPLATE: &str = include_str!("../shell/shellm.zsh");
const BASH_TEMPLATE: &str = include_str!("../shell/shellm.bash");
const FISH_TEMPLATE: &str = include_str!("../shell/shellm.fish");

// The literal token that appears in every template at the bind site.
// In the file it reads as four chars: `\`, `e`, `\`, `\`.
const TEMPLATE_BIND_TOKEN: &str = "\\e\\\\";

#[derive(Args, Debug)]
pub struct InitArgs {
    /// Force a specific shell (zsh, bash, fish) instead of detecting from $SHELL.
    #[arg(long)]
    pub shell: Option<String>,

    /// Don't touch ~/.zshrc or ~/.bashrc — just write the wrapper file
    /// and print the source line.
    #[arg(long)]
    pub no_rc: bool,
}

pub fn run(args: InitArgs) -> Result<()> {
    let shell = resolve_shell(args.shell.as_deref())?;
    eprintln!("Configuring shellm for \x1b[1m{shell}\x1b[0m.\n");

    let bytes = prompt_for_binding()?;
    let backend = prompt_for_backend()?;

    let path = write_wrapper(shell, &bytes, backend)?;
    eprintln!("Wrote {}", path.display());

    if args.no_rc {
        print_manual_instructions(shell, &path);
    } else {
        maybe_edit_rc(shell, &path)?;
    }
    Ok(())
}

// ---- shell detection ---------------------------------------------------

fn resolve_shell(override_: Option<&str>) -> Result<Shell> {
    if let Some(s) = override_ {
        return parse_shell(s);
    }
    let shell_var = env::var("SHELL").unwrap_or_default();
    let basename = shell_var
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("");
    if basename.is_empty() {
        bail!("could not detect shell from $SHELL — pass --shell zsh|bash|fish");
    }
    parse_shell(basename)
}

fn parse_shell(s: &str) -> Result<Shell> {
    match s {
        "zsh" => Ok(Shell::Zsh),
        "bash" => Ok(Shell::Bash),
        "fish" => Ok(Shell::Fish),
        other => bail!("unsupported shell: {other} (supported: zsh, bash, fish)"),
    }
}

// ---- binding capture ---------------------------------------------------

fn prompt_for_binding() -> Result<Vec<u8>> {
    loop {
        eprintln!("Press your desired key binding.");
        eprintln!("  \x1b[2m[Enter]\x1b[0m   accept default (Alt+\\)");
        eprintln!("  \x1b[2m[ESC]\x1b[0m     cancel");
        eprintln!("  Otherwise: press your binding, then ESC to finish.\n");
        eprint!("> ");
        io::stderr().flush().ok();

        let captured = keyread::read_binding()?;
        eprintln!(); // newline after raw-mode session

        let bytes = match captured {
            BindingInput::Default => DEFAULT_BINDING.to_vec(),
            BindingInput::Cancel => bail!("cancelled by user"),
            BindingInput::Captured(b) => b,
        };

        let human = binding::humanize(&bytes);
        let hex = bytes
            .iter()
            .map(|b| format!("0x{b:02x}"))
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("Captured: \x1b[1m{human}\x1b[0m  \x1b[2m({hex})\x1b[0m");
        eprint!("Use this binding? [Y/n/r=retry] ");
        io::stderr().flush().ok();

        let mut answer = String::new();
        io::stdin().read_line(&mut answer)?;
        match answer.trim().to_lowercase().as_str() {
            "" | "y" | "yes" => return Ok(bytes),
            "n" | "no" => bail!("cancelled by user"),
            "r" | "retry" => {
                eprintln!();
                continue;
            }
            other => {
                eprintln!("(unrecognized: {other:?} — try y/n/r)\n");
                continue;
            }
        }
    }
}

// ---- backend prompt ----------------------------------------------------

fn prompt_for_backend() -> Result<Backend> {
    loop {
        eprintln!("\nDefault LLM backend:");
        eprintln!(
            "  [\x1b[1m1\x1b[0m] ollama     \x1b[2m— local Ollama HTTP server, any platform\x1b[0m  \x1b[2m(default)\x1b[0m"
        );
        eprintln!(
            "  [\x1b[1m2\x1b[0m] llama-cpp  \x1b[2m— in-process llama.cpp on GGUF (HF cache)\x1b[0m"
        );
        eprint!("> ");
        io::stderr().flush().ok();
        let mut a = String::new();
        io::stdin().read_line(&mut a)?;
        match a.trim().to_lowercase().as_str() {
            "" | "1" | "ollama" => return Ok(Backend::Ollama),
            "2" | "llama-cpp" | "llamacpp" | "llama_cpp" => return Ok(Backend::LlamaCpp),
            other => {
                eprintln!("(unrecognized: {other:?} — pick 1 or 2)");
                continue;
            }
        }
    }
}

// ---- file writing ------------------------------------------------------

fn write_wrapper(shell: Shell, bytes: &[u8], backend: Backend) -> Result<PathBuf> {
    let (template, path) = match shell {
        Shell::Zsh => (ZSH_TEMPLATE, config_dir()?.join("shellm/shellm.zsh")),
        Shell::Bash => (BASH_TEMPLATE, config_dir()?.join("shellm/shellm.bash")),
        Shell::Fish => (
            FISH_TEMPLATE,
            config_dir()?.join("fish/conf.d/shellm.fish"),
        ),
    };

    let encoded = binding::encode(shell, bytes);

    // Both substitutions are no-ops when the user picked the same value
    // already present in the template (ollama / Alt+\), so we always
    // run them — keeps the code branchless.
    let rendered = template
        .replace(TEMPLATE_BIND_TOKEN, &encoded);
    let rendered = replace_backend(shell, &rendered, backend);

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    fs::write(&path, rendered).with_context(|| format!("writing {}", path.display()))?;
    Ok(path)
}

fn replace_backend(shell: Shell, content: &str, backend: Backend) -> String {
    // The templates ship with `ollama` as the SHELLM_BACKEND value. Each
    // shell has its own export syntax, so we anchor on the surrounding
    // characters that are unique enough to make the replacement safe.
    let (needle, replacement): (String, String) = match shell {
        Shell::Zsh | Shell::Bash => (
            r#"SHELLM_BACKEND="ollama""#.to_string(),
            format!(r#"SHELLM_BACKEND="{}""#, backend.name()),
        ),
        Shell::Fish => (
            "SHELLM_BACKEND ollama".to_string(),
            format!("SHELLM_BACKEND {}", backend.name()),
        ),
    };
    content.replace(&needle, &replacement)
}

fn config_dir() -> Result<PathBuf> {
    if let Ok(x) = env::var("XDG_CONFIG_HOME") {
        if !x.is_empty() {
            return Ok(PathBuf::from(x));
        }
    }
    let home = env::var("HOME").context("HOME not set")?;
    Ok(PathBuf::from(home).join(".config"))
}

// ---- rc-file integration -----------------------------------------------

fn maybe_edit_rc(shell: Shell, wrapper: &Path) -> Result<()> {
    // fish auto-loads from conf.d; nothing to edit.
    if matches!(shell, Shell::Fish) {
        eprintln!("\nfish auto-loads from conf.d. Start a new shell to activate,");
        eprintln!("or run: \x1b[1msource {}\x1b[0m", wrapper.display());
        return Ok(());
    }

    let rc = match shell {
        Shell::Zsh => home_path(".zshrc")?,
        Shell::Bash => home_path(".bashrc")?,
        Shell::Fish => unreachable!(),
    };

    let source_line = format!("source \"{}\"", wrapper.display());
    let existing = fs::read_to_string(&rc).unwrap_or_default();
    if existing.lines().any(|l| l.trim() == source_line) {
        eprintln!(
            "\n{} already sources the wrapper. Start a new shell to pick up changes.",
            rc.display()
        );
        return Ok(());
    }

    eprint!("\nAppend source line to {}? [Y/n] ", rc.display());
    io::stderr().flush().ok();
    let mut a = String::new();
    io::stdin().read_line(&mut a)?;
    if matches!(a.trim().to_lowercase().as_str(), "n" | "no") {
        print_manual_instructions(shell, wrapper);
        return Ok(());
    }

    let mut f = fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(&rc)
        .with_context(|| format!("opening {}", rc.display()))?;
    writeln!(f, "\n# shellm shell integration")?;
    writeln!(f, "{source_line}")?;
    eprintln!(
        "Appended to {}. Start a new shell, or run: \x1b[1msource {}\x1b[0m",
        rc.display(),
        rc.display()
    );
    Ok(())
}

fn print_manual_instructions(shell: Shell, wrapper: &Path) {
    let (rc, syntax) = match shell {
        Shell::Zsh => (".zshrc", format!("source \"{}\"", wrapper.display())),
        Shell::Bash => (".bashrc", format!("source \"{}\"", wrapper.display())),
        Shell::Fish => ("(auto-loaded from conf.d)", String::new()),
    };
    eprintln!("\nAdd this to ~/{rc}:");
    if !syntax.is_empty() {
        eprintln!("  {syntax}");
    }
}

fn home_path(name: &str) -> Result<PathBuf> {
    let home = env::var("HOME").context("HOME not set")?;
    Ok(PathBuf::from(home).join(name))
}

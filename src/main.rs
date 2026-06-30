// shellm: ask a local LLM for a shell command, review it, and hand it
// back to the parent shell for execution.
//
// UI/IO contract:
//   - All interactive prompts and model output go to STDERR.
//   - On accept, the final command is written to STDOUT (and only that).
//   - A shell wrapper function is expected to capture stdout and inject it
//     into the user's prompt buffer (zsh: `print -z`, bash: READLINE_LINE).

mod binding;
mod context;
mod init;
mod keyread;
mod llm;
mod spinner;
mod tty;
mod ui;

use anyhow::Result;
use clap::{Parser, Subcommand};

const DEFAULT_OLLAMA_URL: &str = "http://localhost:11434";

const SYSTEM_PROMPT: &str = "\
You are shellm, a shell-command assistant. Given a user request and \
some context about their terminal session, respond with a SINGLE shell \
command that accomplishes the request. Output ONLY the command — no \
explanation, no markdown fences, no backticks. Prefer safe, idiomatic \
commands for the user's detected shell and OS.";

#[derive(Parser, Debug)]
#[command(name = "shellm", about = "Ask a local LLM for a shell command")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    /// The natural-language prompt (when no subcommand is given).
    /// If your prompt literally starts with a subcommand name, use `--`
    /// to disambiguate: `shellm -- init a git repo`.
    #[arg(num_args = 0..)]
    prompt: Vec<String>,

    /// Which LLM backend to use. Falls back to $SHELLM_BACKEND if unset
    /// (the shell wrapper exports this after `shellm init`).
    #[arg(
        long,
        value_enum,
        default_value_t = llm::Backend::Ollama,
        env = "SHELLM_BACKEND",
        global = true
    )]
    backend: llm::Backend,

    /// Model identifier. Defaults are backend-specific:
    /// ollama → `ssfdre38/gemma4-nano:e2b`,
    /// llama-cpp → `unsloth/gemma-4-E2B-it-qat-mobile-GGUF`.
    #[arg(long, env = "SHELLM_MODEL", global = true)]
    model: Option<String>,

    /// Ollama base URL (only used when --backend=ollama).
    #[arg(long, default_value = DEFAULT_OLLAMA_URL, global = true)]
    ollama_url: String,

    /// Don't include shell history in the prompt (history may contain secrets).
    #[arg(long, global = true)]
    no_history: bool,

    /// Print the full system + user prompt sent to the LLM (to stderr).
    #[arg(long, global = true)]
    debug: bool,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Install shell integration with a chosen key binding.
    Init(init::InitArgs),
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // Make the debug flag visible to llm submodules without threading it
    // through every constructor. Set once, read freely.
    llm::DEBUG.store(cli.debug, std::sync::atomic::Ordering::Relaxed);
    match cli.command {
        Some(Command::Init(args)) => init::run(args),
        None => run_query(cli),
    }
}

fn run_query(cli: Cli) -> Result<()> {
    if cli.prompt.is_empty() {
        anyhow::bail!("no prompt given — try `shellm \"list files\"` or `shellm init`");
    }
    let user_prompt = cli.prompt.join(" ");

    // Enter raw mode for the whole run. The spinner phase wants to read
    // keystrokes from /dev/tty (without echo) to show a live preview of
    // the user's typing below the spinner; the review phase wants raw
    // mode for the same reasons it always did. One guard, one restore.
    // `.ok()` so non-tty contexts (piped stdin/stderr) don't bail.
    let _raw = tty::RawMode::enter().ok();

    // Save the cursor at invocation. On exit (any path — accept, cancel,
    // error, panic) the drop guard restores it and clears from there to
    // end of screen, so the shell's reset-prompt lands on the original
    // line with the new buffer, instead of below our transcript.
    let _cursor = CursorGuard::enter()?;

    let ctx = context::collect(&context::Options {
        include_history: !cli.no_history,
    });
    let model = cli
        .model
        .clone()
        .unwrap_or_else(|| cli.backend.default_model().to_string());

    // Newline so the loading spinner has a row of its own beneath
    // whatever the shell left on screen.
    use std::io::Write as _;
    {
        let mut e = std::io::stderr().lock();
        writeln!(e)?;
        e.flush()?;
    }

    // Run Client::new under a "loading" spinner so the llama.cpp model
    // load (weights-to-Metal) isn't a silent multi-second freeze. For
    // ollama this is essentially instant — the spinner ticks zero or
    // one times and disappears.
    let client = {
        let stats = spinner::Stats::with_stage(spinner::Stage::Loading);
        let spin = spinner::Spinner::start(model.clone(), stats.clone());
        let result =
            llm::Client::new(cli.backend, model.clone(), cli.ollama_url.clone(), &stats);
        spin.stop();
        result?
    };

    let mut current_prompt = user_prompt;

    loop {
        let full_prompt = build_prompt(&current_prompt, &ctx);
        if cli.debug {
            debug_dump(SYSTEM_PROMPT, &full_prompt);
        }

        // The previous spinner (loading on the first pass, or the
        // review's refine writeln on subsequent passes) already left
        // the cursor at col 0 of a fresh row. No extra newline.

        let command = {
            let stats = spinner::Stats::with_stage(spinner::Stage::Thinking);
            let spin = spinner::Spinner::start(model.clone(), stats.clone());
            let result = client.generate(SYSTEM_PROMPT, &full_prompt, &stats);
            spin.stop();
            result?
        };
        // Models occasionally return multiline output despite the system
        // prompt — take the first non-empty line.
        let command = command
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("")
            .to_string();

        // Spinner left its line cleared with the cursor at column 0; print
        // the suggested command onto that same line and drop down one.
        {
            let mut e = std::io::stderr().lock();
            writeln!(e, "{command}")?;
            e.flush()?;
        }

        match ui::review()? {
            ui::Decision::Accept => {
                // The shell wrapper picks this up from stdout.
                println!("{command}");
                return Ok(());
            }
            ui::Decision::Refine(refinement) => {
                // Re-prompt with the prior attempt visible to the model so
                // it can iterate rather than start from scratch.
                current_prompt = format!(
                    "Previous request: {current_prompt}\n\
                     Previous attempt: {command}\n\
                     Refinement: {refinement}"
                );
            }
            ui::Decision::Cancel => return Ok(()),
        }
    }
}

fn build_prompt(user_prompt: &str, ctx: &context::TerminalContext) -> String {
    format!(
        "# Terminal context\n{ctx}\n\n# User request\n{user_prompt}",
        ctx = ctx.render(),
    )
}

/// RAII guard that saves the cursor on entry and, on drop, restores it
/// and clears from there to end of screen. The shell can then redraw
/// its prompt on the original line with the accepted command in place
/// of the user's typed text, with nothing of ours left behind.
struct CursorGuard;

impl CursorGuard {
    fn enter() -> Result<Self> {
        use std::io::Write;
        let mut e = std::io::stderr().lock();
        // DEC save cursor (`ESC 7`). Position is screen-absolute; works
        // unless our own output causes the terminal to scroll, in which
        // case the restore lands on whatever row scrolled into that slot.
        write!(e, "\x1b7")?;
        e.flush()?;
        Ok(Self)
    }
}

impl Drop for CursorGuard {
    fn drop(&mut self) {
        use std::io::Write;
        let mut e = std::io::stderr().lock();
        // Restore cursor (`ESC 8`) and erase from cursor to end of screen.
        let _ = write!(e, "\x1b8\x1b[J");
        let _ = e.flush();
    }
}

fn debug_dump(system: &str, prompt: &str) {
    use std::io::Write;
    let stderr = std::io::stderr();
    let mut e = stderr.lock();
    // Dim the framing so the actual prompt content stands out.
    let _ = writeln!(e, "\x1b[2m--- system ---\x1b[0m");
    let _ = writeln!(e, "{system}");
    let _ = writeln!(e, "\x1b[2m--- prompt ---\x1b[0m");
    let _ = writeln!(e, "{prompt}");
    let _ = writeln!(e, "\x1b[2m--- end ---\x1b[0m");
}

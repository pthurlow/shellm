// LLM backend abstraction.
//
// Two backends today:
//   - Ollama:    a local HTTP server (default; works on any platform).
//   - LlamaCpp:  in-process llama.cpp on a GGUF file (Metal on macOS).
//
// Adding another backend means a new submodule + a new arm in `Backend`,
// `Client::new`, and `Client::generate`. The CLI exposes `--backend` and
// each backend supplies its own default model.

pub mod llama_cpp;
pub mod ollama;

use crate::spinner::Stats;
use anyhow::Result;
use clap::ValueEnum;
use std::sync::atomic::{AtomicBool, Ordering};

/// Global debug flag, mirrored from `--debug` once at startup. Atomic so
/// it can be read from anywhere without threading the flag through every
/// constructor — debug never toggles mid-run.
pub static DEBUG: AtomicBool = AtomicBool::new(false);

pub fn debug_enabled() -> bool {
    DEBUG.load(Ordering::Relaxed)
}

/// Write a debug line that survives the spinner: take the stderr lock
/// (the spinner takes it per-tick, so we won't fight), clear the current
/// row, write the message + newline. On the next tick the spinner
/// redraws on the row below this one and the log stays visible above.
pub fn dlog(args: std::fmt::Arguments) {
    if !debug_enabled() {
        return;
    }
    use std::io::Write;
    let stderr = std::io::stderr();
    let mut e = stderr.lock();
    let _ = write!(e, "\r\x1b[2K");
    let _ = writeln!(e, "\x1b[2m[shellm:debug]\x1b[0m {args}");
    let _ = e.flush();
}

/// Convenience macro: `ldebug!("opening session ({:?})", t.elapsed());`
#[macro_export]
macro_rules! ldebug {
    ($($arg:tt)*) => {
        $crate::llm::dlog(format_args!($($arg)*))
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "kebab-case")]
pub enum Backend {
    /// Local Ollama HTTP server (any platform with `ollama serve`).
    Ollama,
    /// In-process llama.cpp on GGUF files (Metal on Apple Silicon).
    /// Loads from the HuggingFace cache (~/.huggingface or ~/.cache/huggingface).
    LlamaCpp,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Ollama => "ollama",
            Backend::LlamaCpp => "llama-cpp",
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            Backend::Ollama => "ssfdre38/gemma4-nano:e2b",
            Backend::LlamaCpp => "unsloth/gemma-4-E2B-it-qat-mobile-GGUF",
        }
    }
}

pub enum Client {
    Ollama(ollama::Client),
    LlamaCpp(llama_cpp::Client),
}

impl Client {
    pub fn new(
        backend: Backend,
        model: String,
        ollama_url: String,
        stats: &Stats,
    ) -> Result<Self> {
        match backend {
            Backend::Ollama => Ok(Self::Ollama(ollama::Client::new(&ollama_url, &model))),
            Backend::LlamaCpp => Ok(Self::LlamaCpp(llama_cpp::Client::new(&model, stats)?)),
        }
    }

    pub fn generate(&self, system: &str, prompt: &str, stats: &Stats) -> Result<String> {
        match self {
            Self::Ollama(c) => c.generate(system, prompt, stats),
            Self::LlamaCpp(c) => c.generate(system, prompt, stats),
        }
    }
}

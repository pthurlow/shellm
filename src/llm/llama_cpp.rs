// In-process inference via llama.cpp (Metal acceleration on Apple Silicon).
//
// Models are resolved from the local HuggingFace cache. Identifiers use
// the form `org/repo:filename.gguf` — the filename is required because
// most GGUF repos ship several quantizations side by side. A raw path
// (`/abs/path/file.gguf` or `~/dir/file.gguf`) is also accepted.
//
// Lookup order for org/repo:
//   1. `~/.huggingface/hub/models--<org>--<repo>/snapshots/<hash>/<file>`
//   2. `~/.cache/huggingface/hub/...` (the default `huggingface_hub` cache)
//
// The backend is a process-wide singleton — llama.cpp's C state is too.
// We hold one `LlamaModel` per Client and create a fresh `LlamaContext`
// for each `generate` (chat continuity comes from re-tokenizing the
// accumulated history; this keeps the kv-cache from drifting between
// turns and matches how the rest of the backends work).

use anyhow::{Context, Result, anyhow, bail};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::time::Instant;

use llama_cpp_2::{
    LogOptions,
    context::params::LlamaContextParams,
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{AddBos, LlamaChatMessage, LlamaModel, params::LlamaModelParams},
    sampling::LlamaSampler,
    send_logs_to_tracing,
};

use crate::spinner::{Stage, Stats};
use crate::{ldebug, llm::debug_enabled};

const DEFAULT_CTX: u32 = 8192;
const MAX_NEW_TOKENS: i32 = 512;

/// llama.cpp uses process-wide globals; init the backend once.
static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();

fn backend() -> Result<&'static LlamaBackend> {
    if let Some(b) = BACKEND.get() {
        return Ok(b);
    }
    // Silence llama.cpp / ggml's C-side stderr (multi-page metal init
    // dump + model loader KV listing) by routing it into `tracing`
    // with no subscriber installed. Under `--debug` we skip this so
    // crash hints from the C layer reach the terminal directly.
    if !crate::llm::debug_enabled() {
        send_logs_to_tracing(LogOptions::default().with_logs_enabled(false));
    }
    let b = LlamaBackend::init().map_err(|e| anyhow!("init llama backend: {e:?}"))?;
    // If another caller raced ahead, our value is dropped harmlessly.
    let _ = BACKEND.set(b);
    Ok(BACKEND.get().expect("just set"))
}

pub struct Client {
    model_name: String,
    model: LlamaModel,
    /// Persistent chat history (user/assistant only — system is supplied
    /// per-call and merged at template time). Plain strings so we can
    /// rewrite into folded form if the template rejects a `system` role.
    /// std `Mutex` — we never hold it across an await.
    history: Mutex<Vec<(String, String)>>,
}

impl Client {
    pub fn new(model_name: &str, stats: &Stats) -> Result<Self> {
        stats.set_stage(Stage::Loading);
        let t_total = Instant::now();

        stats.set_detail("init backend");
        ldebug!("llama_cpp: init backend");
        let backend = backend()?;

        stats.set_detail("resolving path");
        let path = resolve_model_path(model_name)
            .with_context(|| format!("resolving GGUF for {model_name:?}"))?;
        ldebug!("llama_cpp: using {}", path.display());

        stats.set_detail("loading weights");
        ldebug!("llama_cpp: LlamaModel::load_from_file (Metal upload)");
        let t = Instant::now();
        let model_params = LlamaModelParams::default().with_n_gpu_layers(1000);
        let model = LlamaModel::load_from_file(backend, &path, &model_params)
            .map_err(|e| anyhow!("loading {}: {e:?}", path.display()))?;
        ldebug!("llama_cpp: model loaded in {:?}", t.elapsed());

        stats.set_detail("");
        ldebug!("llama_cpp: client ready ({:?} total)", t_total.elapsed());
        Ok(Self {
            model_name: model_name.to_string(),
            model,
            history: Mutex::new(Vec::new()),
        })
    }

    pub fn generate(
        &self,
        system: &str,
        prompt: &str,
        stats: &Stats,
    ) -> Result<String> {
        stats.set_stage(Stage::Thinking);
        stats.set_detail("");
        let t_total = Instant::now();
        ldebug!(
            "llama_cpp/{}: generate (system={} chars, prompt={} chars)",
            self.model_name,
            system.len(),
            prompt.len()
        );

        // Extend the conversation: push this turn's user message.
        // System is NOT stored — we splice it in (or fold it in) at
        // template-application time, since some models reject it as a
        // standalone role.
        let history: Vec<(String, String)> = {
            let mut hist = self.history.lock().expect("history poisoned");
            hist.push(("user".to_string(), prompt.to_string()));
            hist.clone()
        };

        // Dump the message shape before any template attempt so a
        // failure makes it obvious whether the problem is the messages
        // themselves vs the model's template engine.
        if debug_enabled() {
            ldebug!("llama_cpp: system={} chars", system.len());
            ldebug!(
                "llama_cpp: history has {} turn(s): {:?}",
                history.len(),
                history
                    .iter()
                    .map(|(r, c)| format!("{r}={}c", c.len()))
                    .collect::<Vec<_>>()
            );
        }

        let template = self
            .model
            .chat_template(None)
            .map_err(|e| anyhow!("chat template lookup: {e} ({e:?})"))?;
        ldebug!("llama_cpp: chat_template(None) loaded");

        // Cascade of fallbacks because llama.cpp's mini-jinja engine
        // doesn't handle every HF chat template. In particular Gemma's
        // template uses `raise_exception` and string concatenation that
        // it can't parse → -1 for any input. When that hits we render
        // the prompt ourselves.
        let formatted = apply_with_fallbacks(&self.model, &template, system, &history)?;
        ldebug!("llama_cpp: final prompt = {} chars", formatted.len());
        if debug_enabled() {
            let preview: String = formatted.chars().take(240).collect();
            ldebug!("llama_cpp: prompt preview: {preview:?}");
        }

        // Tokenize. Templates that pass through `apply_chat_template`
        // typically include the BOS token as text (e.g. `<bos>`), so we
        // pass `Never` to avoid doubling. Our manual Gemma render does
        // NOT include BOS text, so we add it as a token instead.
        let add_bos = if formatted.starts_with("<start_of_turn>") {
            AddBos::Always
        } else {
            AddBos::Never
        };
        ldebug!("llama_cpp: tokenizing with AddBos::{add_bos:?}");
        let tokens = self
            .model
            .str_to_token(&formatted, add_bos)
            .map_err(|e| anyhow!("tokenize: {e:?}"))?;
        ldebug!("llama_cpp: {} prompt tokens", tokens.len());

        ldebug!("llama_cpp: creating context (n_ctx={DEFAULT_CTX})");
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(std::num::NonZeroU32::new(DEFAULT_CTX));
        let mut ctx = self
            .model
            .new_context(backend()?, ctx_params)
            .map_err(|e| anyhow!("new_context: {e:?}"))?;
        ldebug!("llama_cpp: context ok (n_ctx={})", ctx.n_ctx());

        // Sanity check before we hand a too-large prompt to a too-small
        // kv-cache (segfaults rather than erroring cleanly otherwise).
        let n_ctx = ctx.n_ctx() as usize;
        if tokens.len() + MAX_NEW_TOKENS as usize > n_ctx {
            bail!(
                "prompt {} tokens + {} new exceeds n_ctx {n_ctx}",
                tokens.len(),
                MAX_NEW_TOKENS
            );
        }

        // Feed the prompt batch.
        let batch_cap = tokens.len().max(512);
        ldebug!("llama_cpp: building prompt batch (cap={batch_cap})");
        let mut batch = LlamaBatch::new(batch_cap, 1);
        let last = (tokens.len() as i32) - 1;
        for (i, token) in tokens.iter().enumerate() {
            let i = i as i32;
            batch
                .add(*token, i, &[0], i == last)
                .map_err(|e| anyhow!("batch add prompt at {i}: {e:?}"))?;
        }
        ldebug!("llama_cpp: decoding prompt ({} tokens)", batch.n_tokens());
        let t_decode = Instant::now();
        ctx.decode(&mut batch)
            .map_err(|e| anyhow!("decode prompt: {e:?}"))?;
        ldebug!("llama_cpp: prompt decoded in {:?}", t_decode.elapsed());

        // Generation loop — switch the spinner verb to "generating".
        stats.set_stage(Stage::Generating);
        let mut sampler = LlamaSampler::chain_simple([
            LlamaSampler::dist(1234),
            LlamaSampler::greedy(),
        ]);
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut output = String::new();
        let mut n_cur = batch.n_tokens();
        let t_gen = Instant::now();
        let mut first_token = true;

        for step in 0..MAX_NEW_TOKENS {
            let token = sampler.sample(&ctx, batch.n_tokens() - 1);
            sampler.accept(token);
            if self.model.is_eog_token(token) {
                ldebug!("llama_cpp: eog at step {step}");
                break;
            }

            let piece = self
                .model
                .token_to_piece(token, &mut decoder, true, None)
                .map_err(|e| anyhow!("token_to_piece at step {step}: {e:?}"))?;
            output.push_str(&piece);
            stats.output.store(output.len(), Ordering::Relaxed);
            if first_token {
                ldebug!("llama_cpp: time-to-first-token {:?}", t_gen.elapsed());
                first_token = false;
            }

            batch.clear();
            batch
                .add(token, n_cur, &[0], true)
                .map_err(|e| anyhow!("batch add at step {step}: {e:?}"))?;
            n_cur += 1;
            ctx.decode(&mut batch)
                .map_err(|e| anyhow!("decode at step {step}: {e:?}"))?;
        }

        ldebug!(
            "llama_cpp: generation done in {:?} ({} chars)",
            t_gen.elapsed(),
            output.len()
        );

        // Record the assistant turn so the next refine sees this context.
        {
            let mut hist = self.history.lock().expect("history poisoned");
            hist.push(("assistant".to_string(), output.clone()));
        }

        ldebug!("llama_cpp: generate total {:?}", t_total.elapsed());
        Ok(output)
    }
}

/// Cascade of template strategies. Tries the model's own chat template
/// in two configurations (with separate `system`, then folded), and
/// finally a hand-written Gemma-format render as a last resort. Each
/// failure is logged in detail under `--debug`.
fn apply_with_fallbacks(
    model: &LlamaModel,
    template: &llama_cpp_2::model::LlamaChatTemplate,
    system: &str,
    history: &[(String, String)],
) -> Result<String> {
    // Attempt 1: separate system message (Llama 3 / Qwen / etc.).
    let messages = build_messages(Some(system), history)?;
    match model.apply_chat_template(template, &messages, true) {
        Ok(s) => {
            ldebug!("llama_cpp: template ok (system as separate role)");
            return Ok(s);
        }
        Err(e) => {
            ldebug!(
                "llama_cpp: attempt 1 (system separate) failed: {e} (debug: {e:?})"
            );
        }
    }

    // Attempt 2: fold system into the first user message (Gemma-ish).
    let folded = build_messages_folded(system, history)?;
    match model.apply_chat_template(template, &folded, true) {
        Ok(s) => {
            ldebug!("llama_cpp: template ok (system folded into first user)");
            return Ok(s);
        }
        Err(e) => {
            ldebug!(
                "llama_cpp: attempt 2 (system folded) failed: {e} (debug: {e:?})"
            );
        }
    }

    // Attempt 3: render Gemma-format markers manually. llama.cpp's
    // mini-jinja engine doesn't parse Gemma's actual template (it uses
    // raise_exception + string concat features that aren't supported),
    // so a hand-rolled render is the only way through for these GGUFs.
    ldebug!("llama_cpp: falling back to manual Gemma-format render");
    Ok(render_gemma_manual(system, history))
}

/// Convert (role, content) tuples to `LlamaChatMessage`s, optionally
/// prepending a separate `system` message. Used for templates that
/// recognize a system role (Llama, Qwen, …).
fn build_messages(
    system: Option<&str>,
    history: &[(String, String)],
) -> Result<Vec<LlamaChatMessage>> {
    let mut out = Vec::with_capacity(history.len() + 1);
    if let Some(s) = system {
        out.push(make_msg("system", s)?);
    }
    for (role, content) in history {
        out.push(make_msg(role, content)?);
    }
    Ok(out)
}

/// Same as `build_messages` but for templates that reject a `system`
/// role (Gemma). The system text is merged into the first user message.
fn build_messages_folded(
    system: &str,
    history: &[(String, String)],
) -> Result<Vec<LlamaChatMessage>> {
    let mut out = Vec::with_capacity(history.len());
    let mut folded = false;
    for (role, content) in history {
        if !folded && role == "user" {
            let merged = format!("{system}\n\n{content}");
            out.push(make_msg("user", &merged)?);
            folded = true;
        } else {
            out.push(make_msg(role, content)?);
        }
    }
    Ok(out)
}

fn make_msg(role: &str, content: &str) -> Result<LlamaChatMessage> {
    LlamaChatMessage::new(role.to_string(), content.to_string())
        .map_err(|e| anyhow!("chat message ({role}): {e:?}"))
}

/// Hand-rolled Gemma chat format. Used when the model's template fails
/// to parse in llama.cpp's mini-jinja. Gemma's actual format is:
///
///   <start_of_turn>user
///   {content}<end_of_turn>
///   <start_of_turn>model
///   {content}<end_of_turn>
///   ...
///   <start_of_turn>model
///
/// (no system role; the system text is folded into the first user
/// turn, separated by a blank line).
fn render_gemma_manual(system: &str, history: &[(String, String)]) -> String {
    let mut out = String::new();
    let mut folded = false;
    for (role, content) in history {
        match role.as_str() {
            "user" => {
                let body = if !folded && !system.is_empty() {
                    folded = true;
                    format!("{system}\n\n{content}")
                } else {
                    content.clone()
                };
                out.push_str("<start_of_turn>user\n");
                out.push_str(&body);
                out.push_str("<end_of_turn>\n");
            }
            // Gemma calls the assistant role `model`; accept either.
            "assistant" | "model" => {
                out.push_str("<start_of_turn>model\n");
                out.push_str(content);
                out.push_str("<end_of_turn>\n");
            }
            _ => {}
        }
    }
    // Open the assistant turn so generation continues from here.
    out.push_str("<start_of_turn>model\n");
    out
}

/// Map a model identifier to a local GGUF file path.
fn resolve_model_path(spec: &str) -> Result<PathBuf> {
    // Absolute path or `~/...`: use as-is.
    if spec.starts_with('/') || spec.starts_with("~/") {
        let p = if let Some(rest) = spec.strip_prefix("~/") {
            PathBuf::from(std::env::var("HOME").context("HOME not set")?).join(rest)
        } else {
            PathBuf::from(spec)
        };
        if !p.exists() {
            bail!("model file not found: {}", p.display());
        }
        return Ok(p);
    }

    // Otherwise: `org/repo[:filename.gguf]`.
    let (repo, filename) = match spec.split_once(':') {
        Some((r, f)) => (r, Some(f)),
        None => (spec, None),
    };
    let (org, name) = repo
        .split_once('/')
        .ok_or_else(|| anyhow!("expected `org/repo[:file.gguf]`, got {spec:?}"))?;

    let home = std::env::var("HOME").context("HOME not set")?;
    let bases = [
        PathBuf::from(&home).join(".huggingface/hub"),
        PathBuf::from(&home).join(".cache/huggingface/hub"),
    ];
    let repo_dir = format!("models--{org}--{name}");

    for base in &bases {
        let snapshots_dir = base.join(&repo_dir).join("snapshots");
        let Ok(entries) = std::fs::read_dir(&snapshots_dir) else {
            continue;
        };
        for snap in entries.flatten() {
            let snap_path = snap.path();
            if !snap_path.is_dir() {
                continue;
            }
            if let Some(file) = filename {
                let p = snap_path.join(file);
                if p.exists() {
                    return Ok(p);
                }
            } else if let Ok(files) = std::fs::read_dir(&snap_path) {
                // No filename pinned — pick the first plausible LLM GGUF.
                // Skip multimodal projectors (mmproj-*.gguf) which share
                // the repo but aren't loadable as language models. Sort
                // for determinism so the choice doesn't depend on the
                // filesystem's directory order.
                let mut candidates: Vec<PathBuf> = files
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
                    .filter(|p| {
                        let stem = p
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        !stem.contains("mmproj") && !stem.starts_with("proj-")
                    })
                    .collect();
                candidates.sort();
                if let Some(p) = candidates.into_iter().next() {
                    return Ok(p);
                }
            }
        }
    }

    bail!(
        "no GGUF found for {spec:?}. \
         Tried {} and {}. \
         Download with `huggingface-cli download {org}/{name}{}` first.",
        bases[0].join(&repo_dir).display(),
        bases[1].join(&repo_dir).display(),
        filename
            .map(|f| format!(" {f}"))
            .unwrap_or_default(),
    )
}

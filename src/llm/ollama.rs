// Blocking streaming client for Ollama's /api/generate endpoint.
//
// Each streamed chunk is a newline-terminated JSON object; the final
// chunk carries `done: true`. We accumulate the `response` text pieces
// and update the shared char counter on every chunk so the spinner can
// reflect live progress. `reqwest::blocking::Response` implements `Read`
// so we drive the stream synchronously without an async runtime.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::sync::atomic::Ordering;

use crate::spinner::{Stage, Stats};

pub struct Client {
    base_url: String,
    model: String,
    http: reqwest::blocking::Client,
}

#[derive(Serialize)]
struct GenerateRequest<'a> {
    model: &'a str,
    system: &'a str,
    prompt: &'a str,
    stream: bool,
}

#[derive(Deserialize)]
struct GenerateChunk {
    #[serde(default)]
    response: String,
    #[serde(default)]
    done: bool,
}

impl Client {
    pub fn new(base_url: &str, model: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            model: model.to_string(),
            http: reqwest::blocking::Client::new(),
        }
    }

    pub fn generate(&self, system: &str, prompt: &str, stats: &Stats) -> Result<String> {
        let url = format!("{}/api/generate", self.base_url);
        let body = GenerateRequest {
            model: &self.model,
            system,
            prompt,
            stream: true,
        };

        // Until the first chunk arrives we genuinely don't know whether
        // ollama is loading the model (cold start, model evicted) or
        // already generating. Show "loading" — once any byte streams
        // back we'll flip to "generating".
        stats.set_stage(Stage::Loading);
        stats.set_detail("");

        let mut resp = self
            .http
            .post(&url)
            .json(&body)
            .send()
            .with_context(|| format!("POST {url}"))?
            .error_for_status()?;

        // Read the body progressively. Ollama splits each JSON object
        // onto its own line, but reads don't necessarily align with line
        // boundaries — we buffer and split on `\n`.
        let mut accumulated = String::new();
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk_buf = [0u8; 4096];
        let mut seen_chunk = false;
        loop {
            let n = resp
                .read(&mut chunk_buf)
                .context("reading ollama stream")?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk_buf[..n]);
            while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=nl).collect();
                let line = &line[..line.len() - 1]; // strip the trailing \n
                if line.is_empty() {
                    continue;
                }
                let chunk: GenerateChunk = serde_json::from_slice(line)
                    .with_context(|| {
                        format!(
                            "decoding ollama chunk: {:?}",
                            String::from_utf8_lossy(line)
                        )
                    })?;
                if !seen_chunk {
                    // First protocol chunk: server is past model-load.
                    // Switch the spinner verb to "generating".
                    stats.set_stage(Stage::Generating);
                    seen_chunk = true;
                }
                accumulated.push_str(&chunk.response);
                stats.output.store(accumulated.len(), Ordering::Relaxed);
                if chunk.done {
                    return Ok(accumulated);
                }
            }
        }
        // Stream ended without a `done: true` line — return whatever we have.
        Ok(accumulated)
    }
}

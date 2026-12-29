//! Text embeddings on the CPU (#390): a small model that stays resident beside the chat model, with its own threads
//! and no use of the GPU, so a search neither unloads the chat model nor waits behind it.

mod gemm;
mod model;

use anyhow::{Context, Result, ensure};
use malleus_chat::Chat;
use malleus_gguf::gguf::Gguf;
use rayon::prelude::*;
use std::path::Path;

pub use model::{Config, normalize};

/// `general.architecture` of an embedding model file, without the `malleus.` prefix.
pub const ARCH: &str = "qwen3_embedding";

pub struct Embedder {
    /// The id the API answers to: the file's stem.
    pub id: String,
    /// Longest input, in tokens, the closing one included.
    pub ctx: usize,
    chat: Chat,
    model: model::Model,
    pool: rayon::ThreadPool,
}

/// Whether the file at `path` is an embedding model: it belongs to `/v1/embeddings`, not to the chat catalog.
pub fn is_embedding(path: &Path) -> bool {
    Gguf::open(path).is_ok_and(|g| g.malleus_arch().is_ok_and(|a| a == ARCH))
}

impl Embedder {
    pub fn load(path: &Path, ctx: usize, threads: usize) -> Result<Self> {
        let g = Gguf::open(path).with_context(|| path.display().to_string())?;
        let arch = g.malleus_arch()?;
        ensure!(arch == ARCH, "{}: `{arch}` is not an embedding model", path.display());
        let cfg = Config::from_json(g.meta_str("malleus.hf_config")?)?;
        ensure!(ctx >= 2, "the embedding context must hold at least two tokens");
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .thread_name(|i| format!("malleus-embed-{i}"))
            .build()?;
        let ctx = ctx.min(cfg.max_positions);
        let model = pool.install(|| model::Model::load(&g, cfg))?;
        Ok(Embedder {
            id: path
                .file_stem()
                .and_then(|s| s.to_str())
                .context("the model file has no UTF-8 name")?
                .to_string(),
            ctx,
            chat: Chat::from_parts(g.meta_str("tokenizer.huggingface.json")?.as_bytes(), String::new())?,
            model,
            pool,
        })
    }

    pub fn dimensions(&self) -> usize {
        self.model.cfg.hidden
    }

    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    /// The tokens of a text, closed by the pooling token.
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        self.close(self.chat.encode(text)?)
    }

    /// Closes and checks an input: past the context it is an error, never a silent cut.
    pub fn close(&self, mut tokens: Vec<u32>) -> Result<Vec<u32>> {
        ensure!(!tokens.is_empty(), "the input is empty");
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= self.model.cfg.vocab) {
            anyhow::bail!("token id {t} is outside the vocabulary");
        }
        if tokens.last() != Some(&self.model.cfg.eos) {
            tokens.push(self.model.cfg.eos);
        }
        ensure!(
            tokens.len() <= self.ctx,
            "the input is {} tokens, past the limit of {}",
            tokens.len(),
            self.ctx
        );
        Ok(tokens)
    }

    /// One L2-normalized vector per sequence, in order.
    pub fn embed(&self, batch: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        self.pool
            .install(|| batch.par_iter().map(|t| self.model.embed(t)).collect())
    }
}

#![forbid(unsafe_code)]

mod models;
#[cfg(target_os = "linux")]
mod service;

/// `malleus service` writes a systemd user unit: on another system the command is there and says so.
#[cfg(not(target_os = "linux"))]
mod service {
    use std::path::PathBuf;

    #[allow(dead_code)]
    pub struct Install {
        pub name: String,
        pub models_dir: PathBuf,
        pub host: String,
        pub port: u16,
        pub api_key: Option<String>,
        pub ctx: Option<String>,
        pub force: bool,
        pub no_start: bool,
    }

    pub fn install(_: Install) -> anyhow::Result<()> {
        anyhow::bail!("`malleus service` installs a systemd user unit, and runs on Linux only")
    }

    pub fn uninstall(_: &str, _: bool) -> anyhow::Result<()> {
        anyhow::bail!("`malleus service` installs a systemd user unit, and runs on Linux only")
    }
}

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use malleus_gguf::TensorSource;
use malleus_gguf::gguf::Gguf;
use malleus_gguf::safetensors::SafeTensors;
use malleus_model::kernels::{Kernels, select_device};
use malleus_model::vision::{VisionConfig, VisionModel};
use malleus_model::{Config, Family, GEMV_MAX_T, LoadOptions, Model, Session, dense_w4a4};
use malleus_sched::{Catalog, ModelSpec};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// `malleus --version`: the version the build was made from (the git tag, set by `build.rs`) and the license with
/// where the source is. Apache-2.0 asks a redistribution to carry the attribution notices of `NOTICE`, so pointing at
/// them is the part of the notice that travels with the binary.
const LONG_VERSION: &str = concat!(
    env!("MALLEUS_BUILD_VERSION"),
    "\nCopyright 2026 DuckPage di Olimpi e Rusu S.n.c. and the Malleus contributors.\n",
    "License Apache-2.0 <https://www.apache.org/licenses/LICENSE-2.0>.\n",
    "Attribution notices: NOTICE. Third-party components: THIRD-PARTY-NOTICES.md.\n",
    "There is NO WARRANTY, to the extent permitted by law.\n",
    "Source: https://github.com/duckpage/malleus"
);

#[derive(Parser)]
#[command(name = "malleus", version, long_version = LONG_VERSION, about = "Malleus inference engine")]
struct Cli {
    /// The directory the model files live in: `pull` writes into it, `list`/`show`/`verify`/`remove` read it, and
    /// `serve`/`run` load from it. Default: `$MALLEUS_MODELS_DIR`, else `$XDG_DATA_HOME/malleus/models`.
    #[arg(long, global = true, value_name = "DIR")]
    dir: Option<PathBuf>,
    /// Backend: `cpu`, `hip` or `hip:N`. Default: `$MALLEUS_DEVICE`, else the build's default.
    #[arg(long, global = true, value_name = "DEVICE")]
    device: Option<String>,
    /// Debug: on the CPU, log every kernel launch once and keep going when one has no CPU implementation. The output
    /// of such a run is meaningless; the list of names, in launch order, is the point.
    #[arg(long, global = true)]
    trace_kernels: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum ServiceCmd {
    /// Write the unit and its settings file, then enable and start it
    Install {
        /// Instance name: the unit is `<name>.service`, its settings `~/.config/malleus/<name>.env`
        #[arg(long, default_value = "malleus")]
        name: String,
        /// Address the API listens on; anything but loopback gets an API key
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8090)]
        port: u16,
        /// Bearer token clients must send (default: none on loopback, a random one otherwise)
        #[arg(long)]
        api_key: Option<String>,
        /// Context in tokens, or `auto` (default: the server's)
        #[arg(long)]
        ctx: Option<String>,
        /// Rewrite the settings file too (it is kept by default, with whatever was edited in it)
        #[arg(long)]
        force: bool,
        /// Enable the unit without starting it
        #[arg(long)]
        no_start: bool,
    },
    /// Stop, disable and remove the unit; the models stay
    Uninstall {
        #[arg(long, default_value = "malleus")]
        name: String,
        /// Also remove the settings file
        #[arg(long)]
        purge: bool,
    },
}

#[derive(Subcommand)]
enum Cmd {
    /// List the models of the duckpage channel and the ones in the models directory
    List {
        /// Machine-readable output
        #[arg(long)]
        json: bool,
    },
    /// Download a model from the duckpage channel into the models directory
    Pull {
        /// The model (`inkling-2-mini-mls4`) or one of its files (`hy4-flash/hy4-flash-mls423`), optionally
        /// `@revision` to pin one; the file keeps its own name in the models directory
        model: String,
        /// The revision to fetch (a commit id, a tag or a branch); default: the channel's
        #[arg(long)]
        revision: Option<String>,
        /// Download again even when the file here is already the published one
        #[arg(long)]
        force: bool,
    },
    /// Delete a model from the models directory
    Remove {
        /// The model's name (`inkling-2-mini-mls4`) or the file itself
        model: String,
        /// Do not ask for confirmation
        #[arg(long, short = 'y')]
        yes: bool,
        /// Also delete a `.malleus` this CLI did not pull (one put there by hand)
        #[arg(long)]
        force: bool,
    },
    /// Print what a model file is: family, geometry, and where it came from
    Show {
        /// The model's name (`inkling-2-mini-mls4`) or the file itself
        model: String,
        /// Machine-readable output
        #[arg(long)]
        json: bool,
    },
    /// Hash the model files and compare them with what was recorded when they were pulled
    Verify {
        /// Only this model; default: every file in the models directory
        model: Option<String>,
        /// Also compare with the sha256 the channel publishes
        #[arg(long)]
        remote: bool,
    },
    /// Delete the partial downloads an interrupted `pull` left behind
    Prune,
    /// List the devices the backend has: `cpu`, or the GPUs
    Devices,
    /// Per-position perplexity, top-1 agreement and KL against scripts/eval_ref.py
    Eval {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        set: PathBuf,
        #[arg(long)]
        blobs: PathBuf,
        /// Tokens per forward call (prefill chunk)
        #[arg(long, default_value_t = 256)]
        chunk: usize,
    },
    /// Compare the engine against golden references produced by scripts/golden.py
    Golden {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        golden: PathBuf,
        #[arg(long)]
        blobs: PathBuf,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long)]
        greedy: bool,
        #[arg(long)]
        only: Option<String>,
        /// Feed the prompts one token at a time (the decode weights and kernels) instead of one prefill
        #[arg(long)]
        decode: bool,
        /// Feed the prompt in pieces of this many tokens, which is what a long prompt does in service: the attention
        /// then reads the session's cache instead of the chunk's own keys
        #[arg(long)]
        chunk: Option<usize>,
        /// Repeat the prompt cyclically up to at least this many tokens and compare the chunked run against the same
        /// prompt in one forward: the sliding cache's ring only wraps past a few thousand tokens, and no fixture is
        /// that long
        #[arg(long)]
        pad: Option<usize>,
    },
    /// Convert a safetensors bf16 model directory to an Malleus model file (.malleus)
    Convert {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Also store an MLS8 copy of the weights for the prefill (`<name>.prefill`): twice the file, ~35 GB more
        /// on the device for a 35B MoE, in exchange for reading the prompt at 8 bits instead of 4 (measured: eval
        /// top-1 93.87 -> 97.02 %). Off by default: a single MLS4 copy is the faster file.
        #[arg(long)]
        prefill_int8: bool,
        /// Deprecated: the single copy is the default now, this flag does nothing.
        #[arg(long, hide = true)]
        no_prefill_int8: bool,
        /// With `--prefill-int8`, leave the routed experts without their MLS8 copy: their prefill reads MLS4
        /// nibbles with int8 activations (W4A8), halving the bytes of the widest prefill block while the dense
        /// linears keep their W8A8 path.
        #[arg(long)]
        no_prefill_int8_experts: bool,
        /// Comma-separated layer indices whose FFN stays MLS8 in decode
        #[arg(long, value_delimiter = ',')]
        keep_int8_layers: Vec<usize>,
        /// Which attention projections to keep at MLS8 instead of 4 bits: `all`, or a comma list of `qkv`, `out`,
        /// `gate` (the published 4-bit layouts for this class of model leave only the routed experts at 4 bits)
        #[arg(long, value_name = "WHICH")]
        int8_attn: Option<String>,
        /// Directory with GPTQ-calibrated MLS4 tensors written by scripts/calibrate.py
        #[arg(long)]
        mls4_from: Option<PathBuf>,
        /// MoE layers whose gate/up are stored at 3 bit: `family` (the range its model document chose), `off`,
        /// or an inclusive `A-B`
        #[arg(long, default_value = "family")]
        expert_mls3: String,
        /// MoE layers whose routed gate/up are stored at 2 bit: `family` (Qwen3.8-Flash-Next: every routed expert
        /// of the main stack), `off`, or an inclusive `A-B`
        #[arg(long, default_value = "off")]
        expert_mls2: String,
        /// Also store the routed down projection at 2 bit instead of 4
        #[arg(long)]
        mls2_down: bool,
        /// Also store the hyper-connection mixing as MLS4 for decode, keeping the MLS8 copy for prefill
        #[arg(long)]
        hc_mls4: bool,
        /// Embedding models: keep the bf16 weights instead of quantizing them to MLS4
        #[arg(long)]
        embedding_bf16: bool,
    },
    /// Validate a safetensors checkpoint against the tensor map of its family, name by name: prints the geometry,
    /// the byte inventory and every tensor that is missing, extra or has the wrong shape or dtype (issue #83)
    Inspect {
        /// The safetensors directory to read
        #[arg(long)]
        model: PathBuf,
        /// Also run the vision tower on this image and print the grid, the token span and the feature statistics
        /// (the tower reads its 1 GB of weights and runs on the host)
        #[arg(long)]
        image: Option<PathBuf>,
    },
    /// Dequantise a checkpoint whose routed experts are packed (NVFP4 / MXFP8) into a bf16 safetensors
    /// directory: the file `convert` and the layer-by-layer reference read
    Dequant {
        /// The safetensors directory to read
        #[arg(long)]
        model: PathBuf,
        /// The safetensors directory to write
        #[arg(long)]
        out: PathBuf,
    },
    /// Rewrite a model file with a single weight copy: drop the MLS8 prefill copies, keep every other tensor
    /// byte-for-byte. For a file converted before `--prefill-int8` became opt-in (no bf16 source needed).
    Slim {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Keep the prefill copy of the tensors whose name contains one of these (comma-separated), e.g.
        /// `hyper_connection`: the prefill of that family has no 4-bit form yet and would lose quality
        #[arg(long, value_delimiter = ',')]
        keep: Vec<String>,
    },
    /// Rewrite a hy4 or NemoChonk model file with the routed experts of the planned layers in bands of 4, 3 and 2
    /// bits: each layer's experts reordered (most used first) with the router rows, every band at its width (#344)
    Band {
        /// The hy4 or NemoChonk model file to read (its routed experts are the 4-bit source)
        #[arg(long)]
        model: PathBuf,
        /// The banded model file to write
        #[arg(long)]
        out: PathBuf,
        /// JSON plan: `{"layers": {"<layer>": {"order": [...], "bands": [[experts, gate_up_bits, down_bits], ...]}}}`
        #[arg(long)]
        plan: PathBuf,
        /// The experts of the 3- and 2-bit bands: `scripts/calibrate.py --expert-low-widths` (hy4) or
        /// `scripts/nemochonk_expert_calibrate.py` (NemoChonk) output
        #[arg(long)]
        experts_from: Option<PathBuf>,
    },
    /// Split a model file in two: the tensors whose name matches the pattern go to one file, the rest to the
    /// other. For the lookup tables that are read a row at a time and are shared between builds.
    Split {
        #[arg(long)]
        model: PathBuf,
        /// The part that matches `--match` (e.g. the Engram tables)
        #[arg(long)]
        out: PathBuf,
        /// The rest of the model
        #[arg(long)]
        rest: PathBuf,
        /// Name fragment that selects the tensors that go to `--out`
        #[arg(long, default_value = ".engram.embed.weight")]
        r#match: String,
    },
    /// Start the OpenAI / Anthropic compatible API server
    Serve {
        /// Directory whose `*.malleus` files the server exposes by file stem (default: --dir, else
        /// `$MALLEUS_MODELS_DIR`, else `$XDG_DATA_HOME/malleus/models`)
        #[arg(long, env = "MALLEUS_MODELS_DIR")]
        models_dir: Option<PathBuf>,
        /// Catalog id to preload and use when a request omits `model` (default: the only model, if there is one)
        #[arg(long, env = "MALLEUS_DEFAULT_MODEL")]
        default_model: Option<String>,
        #[arg(long, env = "MALLEUS_HOST", default_value = "0.0.0.0")]
        host: String,
        #[arg(long, env = "MALLEUS_PORT", default_value_t = 8090)]
        port: u16,
        #[arg(long, env = "MALLEUS_API_KEY")]
        api_key: Option<String>,
        /// Context in tokens shared by the sessions, or `auto`: the largest that fits the memory, up to the default
        /// model's native window
        #[arg(long, env = "MALLEUS_CTX", default_value = "32768", value_parser = parse_ctx)]
        ctx: usize,
        /// Reasoning default when the request does not say (Qwen default: on)
        #[arg(long, env = "MALLEUS_DEFAULT_THINKING", default_value_t = true, action = clap::ArgAction::Set)]
        default_thinking: bool,
        #[arg(long, env = "MALLEUS_MAX_TOKENS", default_value_t = 8192)]
        max_tokens: usize,
        /// Id of the embedding model `/v1/embeddings` serves from the CPU, resident beside the chat model
        #[arg(long, env = "MALLEUS_EMBED_MODEL")]
        embed_model: Option<String>,
        /// Longest embedding input, in tokens
        #[arg(long, env = "MALLEUS_EMBED_CTX", default_value_t = 8192)]
        embed_ctx: usize,
        /// CPU threads of the embedding model (default: half the cores)
        #[arg(long, env = "MALLEUS_EMBED_THREADS")]
        embed_threads: Option<usize>,
    },
    /// Inspect a converted DFlash speculative draft: geometry, context layers, block and verify width
    DraftInfo {
        #[arg(long)]
        model: PathBuf,
    },
    /// Write the Latin-script token ids (one per line) for MALLEUS_DRAFT_VOCAB_FILE
    DraftVocab {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Run `serve` as a systemd user service, without a container: `install` or `uninstall`
    Service {
        #[command(subcommand)]
        action: ServiceCmd,
    },
    /// Exit 0 if the local server answers /health (for container health checks)
    Health {
        #[arg(long, env = "MALLEUS_PORT", default_value_t = 8090)]
        port: u16,
    },
    /// Measure prefill and decode speed on synthetic tokens
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, value_delimiter = ',', default_value = "512")]
        prompt: Vec<usize>,
        #[arg(long, default_value_t = 32)]
        decode: usize,
        #[arg(long, default_value_t = 512)]
        chunk: usize,
        /// Also time steps of this many tokens (speculative verify cost)
        #[arg(long)]
        verify: Option<usize>,
        /// Grow one session to these context depths and time `chunk` prefill tokens and `decode` tokens at each
        #[arg(long, value_delimiter = ',')]
        depth: Vec<usize>,
    },
    /// Compare the WMMA prefill GEMM against the reference MLS4 GEMM on random data
    KernelTest,
    /// Time the vision tower on one image (`MALLEUS_KTIME=1` for the time per kernel) and save or compare its rows;
    /// without `--model`, the tower's kernels alone on random data at its shapes, scalar against WMMA
    BenchVision {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        image: Option<PathBuf>,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        #[arg(long, default_value_t = 2048)]
        max_patches: usize,
        /// Write the merged rows (f32) to this file
        #[arg(long)]
        save: Option<PathBuf>,
        /// Compare the merged rows with a file written by `--save`
        #[arg(long)]
        against: Option<PathBuf>,
    },
    /// Check that a speculative verify is exact: the logits of 2..=6 tokens verified in one step against the same
    /// tokens fed one at a time, bit for bit. Exits non-zero when a row differs.
    SpecExact {
        #[arg(long)]
        model: PathBuf,
        /// A golden file (golden/<model>/golden.json): its token ids are the text
        #[arg(long)]
        golden: PathBuf,
        /// Which prompt of the golden file
        #[arg(long, default_value = "long-4500")]
        only: String,
        /// Tokens fed one at a time before the verify step (comma list: several depths)
        #[arg(long, value_delimiter = ',', default_value = "64")]
        prefix: Vec<usize>,
        /// Only this verify width (default: every width from 2)
        #[arg(long)]
        width: Option<usize>,
        /// Tokens generated twice after the first prefix, serially and through the speculative loop (drafts,
        /// verify, rollback), comparing every committed row (0: skip)
        #[arg(long, default_value_t = 96)]
        replay: usize,
        /// Repeat the prompt cyclically up to at least this many tokens: the depths where the log-scaled positions
        /// of the looped graph stop being 1 need a prompt longer than any fixture
        #[arg(long)]
        pad: Option<usize>,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
    },
    /// One pass over the weights for several sessions must give every row what the serial step gives it: the same
    /// prompt is advanced serially in one session and batched in `sessions - 1` others, comparing the argmax of every
    /// row at every step (issue #35).
    BatchExact {
        #[arg(long)]
        model: PathBuf,
        /// A golden file (golden/<model>/golden.json): its token ids are the prompt
        #[arg(long)]
        golden: PathBuf,
        /// Which prompt of the golden file
        #[arg(long, default_value = "long-context")]
        only: String,
        /// Sessions in the batch (one of them is the serial reference is not counted: 2 means one + one)
        #[arg(long, default_value_t = 2)]
        sessions: usize,
        /// Decode steps to compare
        #[arg(long, default_value_t = 32)]
        steps: usize,
        /// Prompt tokens to keep (the golden prompts are short; this only truncates)
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
    },
    /// Measure GPU memory bandwidth (read and copy)
    BenchBw {
        #[arg(long, default_value_t = 2.0)]
        gb: f64,
    },
    /// Generate a reply to a single user prompt (greedy)
    Run {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, short)]
        prompt: String,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long)]
        think: bool,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        /// Speculative decoding with this many MTP drafts per step (0: off)
        #[arg(long, default_value_t = 0)]
        spec: usize,
        /// Debug: read whitespace-separated token ids from a file instead of encoding the prompt text
        #[arg(long)]
        prompt_ids: Option<PathBuf>,
        /// Diagnostics (#10): write the logits of the last prefill position as raw f32, to measure how sensitive the
        /// model is to removing a block of context.
        #[arg(long)]
        dump_logits: Option<PathBuf>,
    },
    /// Run the DeepSeek-V4.1 host graph: the prompt is one prefill into the KV cache, then one step per token. The
    /// backbone is read block by block from the file, the Engram tables from their companion file.
    DeepseekRun {
        /// The backbone `.malleus` file (162.45 GB for the 2-bit build)
        #[arg(long)]
        model: PathBuf,
        /// The companion file that holds the two Engram tables
        #[arg(long)]
        engram: PathBuf,
        /// Prefix of the Engram state: reads `<prefix>-state.json` and `<prefix>-token-map.i32`
        #[arg(long)]
        engram_state: PathBuf,
        #[arg(long, short)]
        prompt: String,
        /// Tokens to generate
        #[arg(long, default_value_t = 8)]
        tokens: usize,
        /// Routed experts of one block to hold at once
        #[arg(long, default_value_t = 8)]
        experts: usize,
        /// Also report this many best next tokens of every step, with their logits
        #[arg(long, default_value_t = 0)]
        top: usize,
        /// Feed the prompt as it is instead of rendering it through the chat template (the model is an instruct one:
        /// a bare continuation is not the prompt it was trained on)
        #[arg(long)]
        raw: bool,
        /// Re-run the whole prefix at every token instead of stepping the cache: the reference the cached path is
        /// checked against, and the slowest sampler there is.
        #[arg(long)]
        full_prefill: bool,
        /// Hold every block's non-expert weights resident instead of reading them back from the file per step.
        #[arg(long)]
        no_blocks: bool,
        /// An image for the prompt: the placeholder token is expanded into the span its processor defines and the
        /// tower's rows replace its embeddings.
        #[arg(long)]
        image: Option<PathBuf>,
        /// Also run the DSpark draft after every committed token and report how many of its proposals the target
        /// itself chose (the acceptance rate of the first row).
        #[arg(long)]
        draft: bool,
        /// Speculative generation: the draft proposes a block, the block is verified and the rejected rows are
        /// given back to the cache. Implies --draft, and the text is the serial one by construction.
        #[arg(long)]
        spec: bool,
    },
}

/// A file is a converted Malleus model; a directory is an upstream safetensors model.
fn is_converted(p: &Path) -> bool {
    p.is_file()
}

/// What a `.malleus` file carries, class by class, and what of it has to stay resident. A lookup table read a
/// row at a time (the Engram tables) is counted apart from the weights the forward multiplies.
fn file_inventory(path: &Path) -> Result<()> {
    let g = Gguf::open(path)?;
    let cfg = Config::from_json(
        g.meta_str("malleus.hf_config")?,
        g.meta_str("malleus.generation_config").ok(),
    )?;
    for line in malleus_model::deepseek::describe(&cfg)? {
        println!("{line}");
    }
    let class = |n: &str| -> &'static str {
        if n.contains(".engram.embed.") {
            "engram table"
        } else if n.starts_with("vision.") || n.starts_with("aligner.") || n.starts_with("image_") {
            "vision"
        } else if n.starts_with("mtp.") {
            "dspark"
        } else if n.contains(".ffn.experts.") {
            "routed experts"
        } else if n.contains(".ffn.") {
            "moe"
        } else if n.contains(".attn.") || n.contains("_norm") {
            "attention"
        } else if n.ends_with(".scales") {
            "scales"
        } else {
            "embed+head"
        }
    };
    let mut classes: Vec<(&'static str, usize, u64)> = Vec::new();
    for t in g.tensors() {
        let c = class(&t.name);
        match classes.iter_mut().find(|(k, _, _)| *k == c) {
            Some((_, n, b)) => {
                *n += 1;
                *b += t.size as u64;
            }
            None => classes.push((c, 1, t.size as u64)),
        }
    }
    classes.sort_by_key(|c| std::cmp::Reverse(c.2));
    let total: u64 = classes.iter().map(|c| c.2).sum();
    let streamed: u64 = classes.iter().filter(|c| c.0 == "engram table").map(|c| c.2).sum();
    println!(
        "\n{}: {} tensors, {:.2} GB",
        path.display(),
        g.tensors().len(),
        total as f64 / 1e9
    );
    for (k, n, b) in &classes {
        println!("  {k:14} {n:6} tensors  {:8.2} GB", *b as f64 / 1e9);
    }
    println!(
        "  resident {:.2} GB, read by row {:.2} GB{}",
        (total - streamed) as f64 / 1e9,
        streamed as f64 / 1e9,
        if streamed == 0 {
            " (the Engram tables are expected in a companion file)"
        } else {
            ""
        }
    );
    Ok(())
}

/// Opens a converted model and checks that it is an Malleus file of a supported family.
/// Prints what the draft declares and proves the weights load: the checkpoint is 738 MB, so this is the cheap way to
/// check a conversion before the forward exists (issue #12).
fn draft_info(path: &Path) -> Result<()> {
    let g = Gguf::open(path)?;
    let arch = g.malleus_arch()?;
    anyhow::ensure!(arch == "dflash", "`{arch}` is not a DFlash draft");
    let cfg = g.meta_str("malleus.hf_config")?;
    malleus_model::dflash::ensure_is_draft(cfg)?;
    let k = malleus_model::kernels::Kernels::load(&malleus_model::kernels::select_device()?)?;
    let draft = malleus_model::dflash::DflashDraft::load(cfg, &g, &k)?;
    for line in draft.describe() {
        println!("{line}");
    }
    Ok(())
}

fn open_converted(path: &Path) -> Result<Gguf> {
    let g = Gguf::open(path)?;
    let arch = g.malleus_arch()?;
    // `qwen4exp` is what files of the Qwen4 graph were called before `qwen4`; they load the same way.
    anyhow::ensure!(
        matches!(
            arch,
            "qwen35"
                | "qwen4"
                | "qwen4exp"
                | "ling3"
                | "hy4"
                | "inkling2"
                | "deepseek_v41"
                | "nemochonk"
                | "muse_glimmer"
        ),
        "unsupported model family `{arch}`"
    );
    Ok(g)
}

/// What the run is about to ask the machine for, before it asks (see `malleus_model::memplan`).
///
/// The weights are exact (the file size, an upper bound when only the decode copies are loaded) and the
/// per-session state is exact (it mirrors `Model::new_session`); the working set of a chunk is a reserve
/// the caller sizes with `MALLEUS_MEM_RESERVE_GIB`. `load_model` prints what the run then measured.
///
/// `chunk` is the largest forward call the run makes (`None`: the scheduler's prefill chunk).
fn preflight(path: &Path, ctx: usize, chunk: Option<usize>) -> Result<()> {
    let Some((cfg, weights, tables)) = plan_model(path)? else {
        return Ok(());
    };
    let usage = plan_usage(&cfg, weights, tables, ctx, chunk);
    let info = malleus_model::memplan::MemInfo::read();
    // GTT in use with nobody holding the GPU: memory a process that ended did not give back. The bytes can still
    // add up and the allocations fail later, and a restart cannot fix it, so say it once and do not retry.
    if let Some((used, total)) = info.and_then(|i| i.gtt_stranded()) {
        eprintln!(
            "memory: {:.1} GiB of the {:.1} GiB GTT window are in use and no process holds the GPU: memory a previous \
             GPU process did not give back (an engine killed, a container removed with work in flight). Stopping \
             and starting again does not release it; a reboot does. Not starting, and not retrying.",
            used as f64 / (1u64 << 30) as f64,
            total as f64 / (1u64 << 30) as f64
        );
        std::process::exit(0);
    }
    let per_slot = (ctx / usage.sessions).max(1);
    malleus_model::memplan::check(&path.display().to_string(), per_slot, &usage, info)
}

/// The model's side of the plan: its config, the bytes it puts on the device and the tables it reads from disk.
/// `None` for a model that runs on the host (DeepSeek-V4.1), where the device plan does not apply.
fn plan_model(path: &Path) -> Result<Option<(Config, u64, u64)>> {
    let prefill_int8 = std::env::var("MALLEUS_PREFILL_WEIGHTS").map_or(true, |v| v != "none");
    if !is_converted(path) {
        let mut bytes = 0u64;
        for e in std::fs::read_dir(path)? {
            let e = e?;
            if e.file_type()?.is_file() {
                bytes += e.metadata()?.len();
            }
        }
        return Ok(Some((Config::from_hf(path)?, bytes, 0)));
    }
    let g = open_converted(path)?;
    let cfg = Config::from_json(
        g.meta_str("malleus.hf_config")?,
        g.meta_str("malleus.generation_config").ok(),
    )?;
    if cfg.family == Family::Deepseek41 {
        eprintln!(
            "memory: deepseek_v41 runs on the host (the backbone is streamed, the Engram tables are read by \
             row); it needs the host, not the device"
        );
        return Ok(None);
    }
    let weights = malleus_model::memplan::weights_on_device(&g, prefill_int8);
    let tables = malleus_model::memplan::tables_on_disk(&g);
    eprintln!(
        "memory: {:.1} GiB of the {:.1} GiB file go on the device (the hashed tables stay on disk)",
        weights as f64 / (1u64 << 30) as f64,
        std::fs::metadata(path)?.len() as f64 / (1u64 << 30) as f64
    );
    Ok(Some((cfg, weights, tables)))
}

/// What a run of `ctx` tokens asks: the weights, one session of `ctx / slots` per slot (the context is the budget of
/// all the sessions together, as for a batched server), the working set of a chunk, and the page cache of the tables.
fn plan_usage(
    cfg: &Config,
    weights: u64,
    tables: u64,
    ctx: usize,
    chunk: Option<usize>,
) -> malleus_model::memplan::Usage {
    let mtp = std::env::var("MALLEUS_MTP").map_or(true, |v| v != "0");
    let sessions = malleus_model::memplan::sessions();
    let per_slot = (ctx / sessions).max(1);
    // Mapped from the file (the CPU), the weights are page cache: they compete with the tables' cache, not with the
    // sessions, and the kernel drops and rereads them under pressure instead of failing an allocation.
    let weights = if malleus_model::memplan::cpu_maps_weights() {
        0
    } else {
        weights
    };
    malleus_model::memplan::Usage {
        weights,
        // Without a single known GPU the plan keeps the V row copy: the larger of the two sessions.
        session: malleus_model::memplan::session_bytes(cfg, per_slot, mtp, gpu_arch().as_deref().unwrap_or("")),
        sessions,
        reserve: malleus_model::memplan::reserve_bytes(
            cfg,
            chunk
                .unwrap_or_else(|| malleus_model::memplan::prefill_chunk(cfg))
                .min(ctx),
            std::env::var("MALLEUS_MOE_Y_HALF").is_ok_and(|v| v != "0"),
        ),
        host: malleus_model::memplan::host_reserve_bytes(tables),
    }
}

/// `MALLEUS_CTX=auto`: the largest context, a multiple of 1024 and at most the model's native window, whose plan
/// fits what the host has. Beyond the native window a model needs `MALLEUS_ROPE_YARN`, which is a choice, not a size.
fn auto_ctx(path: &Path, chunk: Option<usize>) -> Result<usize> {
    let (cfg, weights, tables) =
        plan_model(path)?.context("MALLEUS_CTX=auto plans the device memory; this model runs on the host")?;
    let info = malleus_model::memplan::MemInfo::read()
        .context("MALLEUS_CTX=auto needs the memory figures (the GTT window or /proc/meminfo)")?;
    // 5 % of what is free stays out of the plan: the free memory moves between this choice and the pre-flight of
    // the load (the file's first reads go to the page cache), and a context sized to the last megabyte is refused.
    let avail = malleus_model::memplan::available_for_a_run(info) / 20 * 19;
    let fits = |ctx: usize| plan_usage(&cfg, weights, tables, ctx, chunk).total() <= avail;
    let native = cfg.max_positions;
    let ctx = if fits(native) {
        native
    } else {
        ensure!(
            fits(1024),
            "MALLEUS_CTX=auto: not even 1024 tokens fit next to the weights ({:.1} GiB to plan with)",
            avail as f64 / (1u64 << 30) as f64
        );
        // fits(lo * 1024) holds, fits(hi * 1024) does not.
        let (mut lo, mut hi) = (1usize, native.div_ceil(1024));
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if fits(mid * 1024) { lo = mid } else { hi = mid }
        }
        lo * 1024
    };
    eprintln!(
        "context: auto, {ctx} tokens (native window {native}, {:.1} GiB to plan with)",
        avail as f64 / (1u64 << 30) as f64
    );
    Ok(ctx)
}

/// `MALLEUS_CTX`: a number of tokens, or `auto` (0 here, resolved against the memory when the model is known).
fn parse_ctx(s: &str) -> std::result::Result<usize, String> {
    if s.eq_ignore_ascii_case("auto") {
        return Ok(0);
    }
    match s.parse::<usize>() {
        Ok(0) => Err("the context must be at least 1 token, or `auto`".into()),
        Ok(n) => Ok(n),
        Err(e) => Err(format!("`{s}`: {e} (a number of tokens, or `auto`)")),
    }
}

/// The GPU target as the kernel driver reports it (`gfx_target_version` 110500 is gfx1150), read from sysfs so that
/// the profile can be applied before HIP starts its own threads. `None` unless exactly one supported GPU is there.
fn gpu_arch() -> Option<String> {
    let mut found = Vec::new();
    for e in std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes").ok()?.flatten() {
        let Ok(props) = std::fs::read_to_string(e.path().join("properties")) else {
            continue;
        };
        let Some(v) = props
            .lines()
            .find_map(|l| l.strip_prefix("gfx_target_version "))
            .and_then(|v| v.trim().parse::<u32>().ok())
        else {
            continue;
        };
        let arch = gfx_name(v);
        if malleus_model::kernels::SUPPORTED_ARCHS.contains(&arch.as_str()) {
            found.push(arch);
        }
    }
    (found.len() == 1).then(|| found.remove(0))
}

/// `gfx_target_version` (major * 10000 + minor * 100 + stepping) as a target name: 110500 is gfx1150.
fn gfx_name(v: u32) -> String {
    format!("gfx{}{}{:x}", v / 10000, (v / 100) % 100, v % 100)
}

/// Applies the run profile of `model` (`models::profile_env`) for this GPU: each variable becomes a default, and one
/// already in the environment is kept. The variables are given to a fresh image of this process (`exec`, same pid,
/// same arguments) rather than set in place: the engine reads the environment from many threads, and this crate has
/// no `unsafe`. `MALLEUS_PROFILE_APPLIED` marks the second image, which only reports.
fn apply_profile(model: &Path) -> Result<()> {
    let Some(arch) = gpu_arch() else {
        return Ok(());
    };
    let Some(models::Profile { repo, vars }) = models::profile_env(model, &arch)? else {
        return Ok(());
    };
    let applied = std::env::var_os("MALLEUS_PROFILE_APPLIED").is_some();
    let mut add = Vec::new();
    for (k, v) in vars {
        match std::env::var(&k) {
            Ok(set) if set == v => eprintln!("profile: {k}={v} ({repo}, {arch})"),
            Ok(set) => eprintln!("profile: {k}={set} from the environment (the {repo} profile says {v})"),
            Err(_) => add.push((k, v)),
        }
    }
    if add.is_empty() || applied {
        return Ok(());
    }
    let mut cmd = std::process::Command::new(std::env::current_exe()?);
    cmd.args(std::env::args_os().skip(1))
        .envs(add)
        .env("MALLEUS_PROFILE_APPLIED", "1");
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(cmd.exec()).context("starting again with the run profile")
    }
    // No exec in place elsewhere: the second image runs as a child, and its exit code is this process's.
    #[cfg(not(unix))]
    {
        let status = cmd.status().context("starting again with the run profile")?;
        std::process::exit(status.code().unwrap_or(1));
    }
}

/// The file the server loads first: `MALLEUS_DEFAULT_MODEL`, or the only model in the directory.
fn default_model_path(dir: &Path, default_model: Option<&str>) -> Option<PathBuf> {
    if let Some(id) = default_model {
        let p = dir.join(format!("{id}.malleus"));
        return p.exists().then_some(p);
    }
    let mut files = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "malleus") && !malleus_embed::is_embedding(p));
    match (files.next(), files.next()) {
        (Some(one), None) => Some(one),
        _ => None,
    }
}

fn load_model(path: &Path) -> Result<Model> {
    let arch = select_device()?;
    let k = Kernels::load(&arch)?;
    let t0 = Instant::now();
    let progress = |i: usize, n: usize| {
        if i.is_multiple_of(8) || i == n {
            eprint!("\rloading layers {i}/{n}");
        }
    };
    let prefill_int8 = std::env::var("MALLEUS_PREFILL_WEIGHTS").map_or(true, |v| v != "none");
    let with_vision = std::env::var("MALLEUS_VISION").map(|v| v != "0").unwrap_or(true);
    let load_vision = |m: &mut Model, src: &dyn malleus_gguf::TensorSource, cfg_json: &str| -> Result<()> {
        // Hy4-flash and Inkling-2 have towers of their own, loaded with their own weights; the DeepSeek-V4.1 host
        // graph has no vision span yet (issue #121).
        if matches!(
            m.cfg.family,
            Family::Hy4 | Family::Inkling2 | Family::Deepseek41 | Family::Nemochonk | Family::Muse
        ) {
            return Ok(());
        }
        if let Some(vc) = VisionConfig::from_json(cfg_json)?
            && with_vision
            && src.info("model.visual.patch_embed.proj.weight").is_some()
        {
            let v = VisionModel::load(vc, src, "model.visual.")?;
            m.weight_bytes += v.weight_bytes;
            m.vision = Some(v);
        }
        Ok(())
    };
    let m = if is_converted(path) {
        let g = open_converted(path)?;
        let cfg_json = g.meta_str("malleus.hf_config")?;
        let cfg = Config::from_json(cfg_json, g.meta_str("malleus.generation_config").ok())?;
        let mut opts = LoadOptions {
            hadamard_seed: g.meta_u64("malleus.hadamard_seed")?,
            prefill_int8,
            prefill_families: std::env::var("MALLEUS_PREFILL_INT8_FAMILIES")
                .map(|v| v.split(',').filter(|x| !x.is_empty()).map(String::from).collect())
                .unwrap_or_default(),
            mtp: std::env::var("MALLEUS_MTP").map_or(true, |v| v != "0"),
            ..Default::default()
        };
        if cfg.family == Family::Deepseek41 {
            opts.deepseek = Some(deepseek_files(path)?);
        }
        let mut m = Model::load(cfg, &g, &opts, k, &progress)?;
        load_vision(&mut m, &g, cfg_json)?;
        m
    } else {
        let st = SafeTensors::open_dir(path)?;
        let mut m = Model::load(Config::from_hf(path)?, &st, &LoadOptions::default(), k, &progress)?;
        load_vision(&mut m, &st, &std::fs::read_to_string(path.join("config.json"))?)?;
        m
    };
    eprintln!(
        "\nloaded {:.1} GB on {arch} in {:.0}s",
        m.weight_bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    let (free, total) = malleus_device::mem_get_info().unwrap_or((0, 0));
    eprintln!(
        "memory: {:.1} GB live on the device (peak {:.1}), GTT {:.1} GB free of {:.1}",
        malleus_device::device_bytes_live() as f64 / 1e9,
        malleus_device::device_bytes_peak() as f64 / 1e9,
        free as f64 / 1e9,
        total as f64 / 1e9
    );
    // What the file actually allows, not what the flags would prefer: a single-copy file has no MLS8 weights to
    // read, so the prefill runs on the MLS4 nibbles with int8 activations (W4A8).
    eprintln!(
        "dense prefill GEMMs: {}",
        if dense_w4a4() {
            "W4A4 (int4 WMMA on the MLS4 weights)"
        } else if m.prefill_copies {
            "W8A8 (fused MLS8 copies)"
        } else {
            "W4A8 (MLS4 weights, no MLS8 copies)"
        }
    );
    Ok(m)
}

fn draft_vocab(model: &Path, out: &Path) -> Result<()> {
    let chat = load_chat(model)?;
    let ids = chat.latin_vocab_ids();
    let mut text = String::with_capacity(ids.len() * 8);
    for id in &ids {
        text.push_str(&id.to_string());
        text.push('\n');
    }
    std::fs::write(out, text)?;
    eprintln!("{} Latin-script tokens -> {}", ids.len(), out.display());
    Ok(())
}

/// The bytes a source served, shared with the report: the streamer owns its sources, so the counter is a handle
/// the caller keeps.
#[derive(Clone, Default)]
struct Tally(std::sync::Arc<std::sync::atomic::AtomicU64>);

impl Tally {
    fn gb(&self) -> f64 {
        self.0.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9
    }
}

/// A source that counts the bytes it serves: a streamed run has to say what it read from disk, because that is the
/// number that decides whether the design works on this machine. It owns the source it wraps, because the streamer
/// that receives it holds it for the whole run.
struct Counting {
    inner: Arc<dyn malleus_gguf::TensorSource + Send + Sync>,
    bytes: Tally,
}

impl Counting {
    fn new(inner: Arc<dyn malleus_gguf::TensorSource + Send + Sync>) -> Self {
        Counting {
            inner,
            bytes: Tally::default(),
        }
    }

    /// The counter this source adds to, to be read from outside the streamer that owns it.
    fn tally(&self) -> Tally {
        self.bytes.clone()
    }
}

impl malleus_gguf::TensorSource for Counting {
    fn info(&self, name: &str) -> Option<&malleus_gguf::TensorInfo> {
        self.inner.info(name)
    }

    fn names(&self) -> Vec<&str> {
        self.inner.names()
    }

    fn read(&self, name: &str, start: usize, buf: &mut [u8]) -> std::io::Result<()> {
        self.bytes
            .0
            .fetch_add(buf.len() as u64, std::sync::atomic::Ordering::Relaxed);
        self.inner.read(name, start, buf)
    }
}

/// The image span of a prompt: the placeholder token expanded to the layout its processor defines
/// (`[START] ([IMAGE] * w + [NEW_LINE]) * h [END]`), and the rows the tower's aligner gave framed by the three
/// learned delimiters. `ids` is expanded in place; the span says where it started.
fn deepseek_image_span(
    src: &dyn malleus_gguf::TensorSource,
    c: &Config,
    ids: &mut Vec<u32>,
    path: &Path,
) -> Result<malleus_model::deepseek_text::Span> {
    let d = c.deepseek.as_ref().context("no deepseek config")?;
    let v = d.vision.as_ref().context("the config carries no vision tower")?;
    let token = d.image_token;
    ensure!(token != 0, "the config carries no image token");
    let at = ids
        .iter()
        .position(|&t| t == token)
        .with_context(|| format!("the prompt has no image token ({token})"))?;
    let t0 = Instant::now();
    let tower = malleus_model::deepseek_vision::VisionWeights::load(src, c, &|i, n| {
        if i == n || i.is_multiple_of(8) {
            eprint!("\rloading the vision tower {i}/{n}");
        }
    })?;
    eprintln!(
        "\nthe vision tower: {:.2} GB on the host in {:.0}s",
        tower.bytes() as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    let delimiters = malleus_model::deepseek_vision::ImageTokens::load(src, c)?;
    let bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
    let (patches, gh, gw, n_llm_h, n_llm_w) = malleus_model::deepseek_vision::preprocess(v, &bytes, 4 << 20)?;
    let (_vit, merged) = malleus_model::deepseek_vision::forward(&tower, &patches, gh, gw)?;
    let rows = malleus_model::deepseek_vision::span_embeddings(&delimiters, &merged, n_llm_h, n_llm_w, c.hidden)?;
    let span = malleus_model::deepseek_text::Span { at, rows };
    let len = span.len(c.hidden);
    ensure!(len > 0, "the tower gave an empty span");
    ids.splice(at..at + 1, std::iter::repeat_n(token, len));
    eprintln!("image: {gh}x{gw} patches, {n_llm_h}x{n_llm_w} token grid, a span of {len} positions at {at}");
    Ok(span)
}

/// The DeepSeek-V4.1 host run: the backbone streams block by block (162.45 GB against 122 GB of memory), the Engram
/// tables are read from their companion file, and every step says what it read and how long it took.
#[allow(clippy::too_many_arguments)]
fn deepseek_run(
    model: &Path,
    engram: &Path,
    state: &Path,
    prompt: &str,
    tokens: usize,
    experts: usize,
    top: usize,
    chat_template: bool,
    full_prefill: bool,
    blocks: bool,
    image: Option<&Path>,
    draft: bool,
    spec: bool,
) -> Result<()> {
    // A `.malleus` file carries its own config; a checkpoint directory is the release's own storage, which is the
    // reference this quantized file is measured against.
    let (c, weights): (Config, Arc<dyn malleus_gguf::TensorSource + Send + Sync>) = if is_converted(model) {
        let g = Gguf::open(model)?;
        let c = Config::from_json(
            g.meta_str("malleus.hf_config")?,
            g.meta_str("malleus.generation_config").ok(),
        )?;
        (c, Arc::new(g))
    } else {
        (Config::from_hf(model)?, Arc::new(SafeTensors::open_dir(model)?))
    };
    let table = Arc::new(Gguf::open(engram)?);
    let state = malleus_model::deepseek_engram::EngramState::from_json(
        &std::fs::read_to_string(format!("{}-state.json", state.display()))?,
        &std::fs::read(format!("{}-token-map.i32", state.display()))?,
    )?;
    let chat = load_chat(model)?;
    let text = if chat_template {
        // An image is a content block, not a token in the text: the template turns the block into the placeholder
        // token the processor expands, and refuses a placeholder typed into the text.
        let content = match image {
            Some(_) => serde_json::json!([
                { "type": "image", "image_url": { "url": "" } },
                { "type": "text", "text": prompt }
            ]),
            None => serde_json::json!(prompt),
        };
        chat.render(
            &serde_json::json!([{ "role": "user", "content": content }]),
            &malleus_chat::RenderOptions {
                add_generation_prompt: true,
                ..Default::default()
            },
        )?
    } else {
        prompt.to_string()
    };
    let mut ids = chat.encode(&text)?;
    eprintln!("{text:?}\n{} prompt tokens: {ids:?}", ids.len());
    let span = match image {
        Some(path) => Some(deepseek_image_span(weights.as_ref(), &c, &mut ids, path)?),
        None => None,
    };
    ensure!(
        span.is_none() || !full_prefill,
        "an image span is spliced into the cached prefill: drop --full-prefill"
    );
    // The draft reads its own 7.93 GB out of the same file, so it is loaded before the counters wrap it.
    let dspark = if draft {
        let d = malleus_model::deepseek_dspark::Dspark::load(weights.as_ref(), &c)?;
        eprintln!("the draft: a block of {} tokens", d.block());
        Some(d)
    } else {
        None
    };
    let backbone = Counting::new(weights);
    let tables = Counting::new(table);
    let (read_backbone, read_tables) = (backbone.tally(), tables.tally());
    let mut s = malleus_model::deepseek_text::Streamer::open(Box::new(backbone), &c)?
        .with_engram(Box::new(tables), state)
        .with_experts_held(experts);
    if blocks {
        s = s.with_blocks()?;
    }
    if let Some(d) = dspark {
        s = s.with_draft(d);
    }
    eprintln!(
        "resident {:.2} GB, up to {experts} experts of one block held",
        s.resident_bytes() as f64 / 1e9
    );
    // `MALLEUS_DEEPSEEK_ROUTER=<file>`: the router's choice over a prompt, per layer, and how much of it a resident
    // set of the experts would cover. The decision the expert format rests on (issue #134): a token takes six of 384
    // a layer, and what fraction of those six a fixed, calibrated subset covers is the difference between 2-3 tok/s
    // and something usable.
    if let Ok(path) = std::env::var("MALLEUS_DEEPSEEK_ROUTER") {
        let n: usize = std::env::var("MALLEUS_DEEPSEEK_ROUTER_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32);
        // The tail, not the head: the chat template's boilerplate is a page long and the user's text is what a
        // router measurement is about.
        let ids = &ids[ids.len().saturating_sub(n)..];
        let (layers, experts) = (c.n_layers, c.deepseek.as_ref().context("no deepseek config")?.experts);
        let top_k = c.deepseek.as_ref().unwrap().top_k;
        let mut counts = vec![vec![0u64; experts]; layers];
        let t0 = Instant::now();
        s.run_with(ids, |_, _| {}, &mut |name: &str, values: &[f32]| {
            if let Some(rest) = name.strip_prefix("ffn_ids")
                && let Ok(l) = rest.parse::<usize>()
                && l < layers
            {
                for &v in values {
                    counts[l][v as usize] += 1;
                }
            }
            Ok(())
        })?;
        let elapsed = t0.elapsed().as_secs_f64();
        let slots: u64 = ids.len() as u64 * top_k as u64;
        eprintln!(
            "router: {} positions, {slots} slots a layer, in {elapsed:.0}s",
            ids.len()
        );
        // The order of the experts by how often this prompt took them, per layer.
        let order: Vec<Vec<usize>> = counts
            .iter()
            .map(|c| {
                let mut o: Vec<usize> = (0..experts).collect();
                o.sort_by_key(|&e| std::cmp::Reverse(c[e]));
                o
            })
            .collect();
        for (l, c) in counts.iter().enumerate() {
            let unused = c.iter().filter(|&&v| v == 0).count();
            eprintln!("  layer {l:2}: {unused} of {experts} experts never taken");
        }
        // Coverage against a resident budget: `per_layer` experts of each layer's 384, the most used ones.
        let bytes_per_expert = 9.4e6; // MLS2, the file in use
        eprintln!("  per layer  resident GB  slots covered");
        for per_layer in [64usize, 128, 192, 232, 256, 280, 320, 384] {
            let mut covers = Vec::new();
            for (l, o) in order.iter().enumerate() {
                let taken: u64 = o[..per_layer].iter().map(|&e| counts[l][e]).sum();
                covers.push(taken as f64 / slots as f64);
            }
            covers.sort_by(|a, b| a.total_cmp(b));
            let median = covers[layers / 2];
            let gb = per_layer as f64 * bytes_per_expert * layers as f64 / 1e9;
            eprintln!("  {per_layer:9}  {gb:10.1}  {:5.1} %", median * 100.0);
        }
        let json = serde_json::json!({
            "positions": ids.len(),
            "top_k": top_k,
            "seconds": elapsed,
            "counts": counts,
            "order": order,
        });
        std::fs::write(&path, serde_json::to_string(&json)?)?;
        eprintln!("histogram written to {path}");
        return Ok(());
    }
    let t0 = Instant::now();
    let mut report = |_: usize, out: &[u32], row: &[f32]| {
        eprintln!(
            "  token {}: {:.1}s, {:.2} GB read",
            out.len(),
            t0.elapsed().as_secs_f64(),
            read_backbone.gb() + read_tables.gb(),
        );
        if top > 0 {
            let mut best: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            best.sort_by(|a, b| b.1.total_cmp(&a.1));
            let shown: Vec<String> = best
                .iter()
                .take(top)
                .map(|(id, v)| {
                    format!(
                        "{} {v:.2}",
                        chat.decode(&[*id as u32]).unwrap_or_default().escape_debug()
                    )
                })
                .collect();
            eprintln!("    {}", shown.join("  "));
        }
    };
    let experts_read;
    let out = if full_prefill {
        let out = s.generate(&ids, tokens, &mut report)?;
        experts_read = s.experts_read;
        out
    } else {
        // The prompt in one prefill into the cache, then one position per token.
        let mut cache = s.cache(experts);
        let out = if spec {
            s.generate_spec(&mut cache, &ids, tokens, span.as_ref(), &mut report)?
        } else {
            s.generate_cached_span(&mut cache, &ids, tokens, span.as_ref(), &mut report)?
        };
        experts_read = cache.experts_read;
        eprintln!(
            "cache: {} positions, {:.2} GB of experts held",
            cache.len(),
            cache.expert_bytes() as f64 / 1e9
        );
        out
    };
    println!("{}", chat.decode(&out)?);
    let stats = s.draft_stats();
    if stats.passes > 0 {
        eprintln!(
            "draft: {} passes, {} tokens proposed, {} accepted ({:.0} %)",
            stats.passes,
            stats.proposed,
            stats.matched,
            100.0 * stats.matched as f64 / stats.proposed.max(1) as f64
        );
    }
    eprintln!(
        "{} experts read, {:.2} GB read, {:.0}s total",
        experts_read,
        read_backbone.gb() + read_tables.gb(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// The three files the DeepSeek-V4.1 host graph reads: the backbone (the catalog entry), the companion file with
/// the Engram tables, and the prefix of the Engram state `scripts/deepseek_engram_state.py` writes.
///
/// `MALLEUS_DEEPSEEK_ENGRAM` and `MALLEUS_DEEPSEEK_ENGRAM_STATE` name the last two; without the first, the
/// backbone's sibling `-engram.malleus` is used (`deepseek-v41-flash-mls2.malleus` -> `deepseek-v41-flash-engram`).
fn deepseek_files(model: &Path) -> Result<malleus_model::DeepseekFiles> {
    let engram = match std::env::var("MALLEUS_DEEPSEEK_ENGRAM") {
        Ok(p) => PathBuf::from(p),
        Err(_) => {
            let stem = model
                .file_stem()
                .and_then(|s| s.to_str())
                .with_context(|| format!("{} has no UTF-8 file stem", model.display()))?;
            let base = stem.rsplit_once("-mls").map_or(stem, |(b, _)| b);
            model.with_file_name(format!("{base}-engram.malleus"))
        }
    };
    anyhow::ensure!(
        engram.is_file(),
        "deepseek_v41: no Engram table file {} (MALLEUS_DEEPSEEK_ENGRAM points at it)",
        engram.display()
    );
    let state = std::env::var("MALLEUS_DEEPSEEK_ENGRAM_STATE").map_err(|_| {
        anyhow::anyhow!(
            "deepseek_v41: MALLEUS_DEEPSEEK_ENGRAM_STATE must name the prefix of the Engram state \
             (<prefix>-state.json and <prefix>-token-map.i32)"
        )
    })?;
    Ok(malleus_model::DeepseekFiles {
        backbone: model.to_path_buf(),
        engram,
        state: PathBuf::from(state),
    })
}

fn load_chat(path: &Path) -> Result<malleus_chat::Chat> {
    if is_converted(path) {
        let g = open_converted(path)?;
        malleus_chat::Chat::from_parts(
            g.meta_str("tokenizer.huggingface.json")?.as_bytes(),
            g.meta_str("tokenizer.chat_template")?.to_string(),
        )
    } else {
        malleus_chat::Chat::load(path)
    }
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln() + m;
    x.iter().map(|&v| v as f64 - lse).collect()
}

/// The speculative verify against the serial step, bit for bit (`malleus spec-exact`).
///
/// A verify of `w` tokens has to give every one of them the logits it gets when the tokens are fed one at a
/// time: the drafts only propose, so the committed text must not depend on how many rows a step checked. The
/// verifies run first, so that with `MALLEUS_DUMP_DIR` set the last one-token step dumped is the reference of
/// row 0 (the reference then stops there, and only row 0 is compared).
/// The batched decode of several sessions must equal the serial decode of the same state, row by row.
///
/// One session is advanced serially, `sessions` others in one batched step of the same token; every row's argmax is
/// compared at every step, and the token the serial path chose is what the batch is fed next. A difference means the
/// row offsets or the shared buffers of `Model::decode_batch` are wrong, which is exactly the failure this engine
/// had while `decode_batch` was being written.
fn batch_exact(
    model: &Path,
    golden: &Path,
    only: &str,
    sessions: usize,
    steps: usize,
    limit: Option<usize>,
    ctx: usize,
) -> Result<()> {
    let g: serde_json::Value = serde_json::from_reader(std::fs::File::open(golden)?)?;
    let entry = g["text"]
        .as_array()
        .context("text")?
        .iter()
        .find(|e| e["id"].as_str() == Some(only))
        .with_context(|| format!("no prompt `{only}` in the golden file"))?;
    let mut ids: Vec<u32> = entry["input_ids"]
        .as_array()
        .context("ids")?
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    if let Some(n) = limit {
        ids.truncate(n);
    }
    ensure!(!ids.is_empty(), "empty prompt");
    ensure!(sessions >= 1, "--sessions must be at least 1");
    let m = load_model(model)?;
    ensure!(m.can_batch(), "this model has no batched decode");
    let argmax = |row: &[f32]| -> u32 {
        let mut best = 0usize;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        best as u32
    };
    let mut serial = m.new_session(ctx)?;
    let mut batched: Vec<Session> = (0..sessions).map(|_| m.new_session(ctx)).collect::<Result<_>>()?;
    // The prompt is the same for every session, and so is its first token.
    let first = m.forward_argmax(&mut serial, &ids)?;
    let mut tok = first;
    for s in batched.iter_mut() {
        let t = m.forward_argmax(s, &ids)?;
        ensure!(t == first, "the prefills disagree ({t} against {first})");
    }
    println!(
        "prompt {} tokens, first token {first}, {sessions} batched session(s)",
        ids.len()
    );
    for step in 0..steps {
        let row = m.forward(&mut serial, &[tok], None, 1)?;
        let want = argmax(&row);
        let mut runs: Vec<(&mut Session, u32)> = batched.iter_mut().map(|s| (s, tok)).collect();
        let rows = m.decode_batch(&mut runs)?;
        for (i, r) in rows.iter().enumerate() {
            ensure!(r.len() == row.len(), "row {i} is not a logits row");
            let got = argmax(r);
            ensure!(
                got == want,
                "step {step}: row {i} chose {got}, the serial step chose {want}"
            );
            let same = r.iter().zip(&row).all(|(a, b)| a.to_bits() == b.to_bits());
            println!(
                "step {step:3} row {i}: argmax {got} {}",
                if same {
                    "identical"
                } else {
                    "same argmax, logits differ"
                }
            );
        }
        tok = want;
    }
    println!("every step agrees with the serial decode");
    Ok(())
}

fn spec_exact(
    model: &Path,
    golden: &Path,
    only: &str,
    prefixes: &[usize],
    width: Option<usize>,
    replay: usize,
    pad: Option<usize>,
    ctx: usize,
) -> Result<()> {
    let g: serde_json::Value = serde_json::from_reader(std::fs::File::open(golden)?)?;
    let entry = g["text"]
        .as_array()
        .context("text")?
        .iter()
        .find(|e| e["id"].as_str() == Some(only))
        .with_context(|| format!("no prompt `{only}` in the golden file"))?;
    let mut ids: Vec<u32> = entry["input_ids"]
        .as_array()
        .context("ids")?
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    if let Some(n) = pad {
        ensure!(
            n > ids.len(),
            "--pad must be longer than the prompt, which is {} tokens",
            ids.len()
        );
        let base = ids.clone();
        while ids.len() < n {
            let take = (n - ids.len()).min(base.len());
            ids.extend_from_slice(&base[..take]);
        }
    }
    ensure!(ctx > ids.len(), "the prompt is longer than the context");
    let widths: Vec<usize> = match width {
        Some(w) => vec![w],
        None => (2..=GEMV_MAX_T).collect(),
    };
    ensure!(
        widths.iter().all(|w| (2..=GEMV_MAX_T).contains(w)),
        "verify width out of 2..={GEMV_MAX_T}"
    );
    let maxw = widths.iter().copied().max().unwrap_or(2);
    let m = load_model(model)?;
    ensure!(
        m.can_verify(),
        "this model cannot verify: it never checks more than one token"
    );
    let vocab = m.cfg.vocab;
    // Debug, for the state a verify leaves behind: MALLEUS_SPEC_STATE=serial|verify with MALLEUS_DUMP_DIR feeds
    // the prefix, then `width` tokens one at a time or in one verify, then one more token alone, whose per-layer
    // dumps (`X<layer>_*_t1`) are what two runs with the two values are compared on.
    if let Ok(mode) = std::env::var("MALLEUS_SPEC_STATE") {
        let (p, w) = (prefixes[0], maxw);
        ensure!(p + w < ids.len(), "prefix {p} out of the prompt");
        let mut sess = m.new_session(ctx)?;
        for &id in &ids[..p] {
            m.forward(&mut sess, &[id], None, 1)?;
        }
        if mode == "verify" {
            m.forward_verify(&mut sess, &ids[p..p + w])?;
        } else {
            for &id in &ids[p..p + w] {
                m.forward(&mut sess, &[id], None, 1)?;
            }
        }
        m.forward(&mut sess, &[ids[p + w]], None, 1)?;
        return Ok(());
    }
    let ref_rows = if std::env::var_os("MALLEUS_DUMP_DIR").is_some() {
        1
    } else {
        maxw
    };
    let mut bad = 0usize;
    for &prefix in prefixes {
        ensure!(
            prefix >= 1 && prefix + maxw <= ids.len(),
            "prefix {prefix} out of the prompt"
        );
        let mut ver = Vec::new();
        for &w in &widths {
            let mut sess = m.new_session(ctx)?;
            for &id in &ids[..prefix] {
                m.forward(&mut sess, &[id], None, 1)?;
            }
            ver.push(m.forward_verify(&mut sess, &ids[prefix..prefix + w])?);
        }
        let mut sess = m.new_session(ctx)?;
        let mut reference = Vec::with_capacity(ref_rows * vocab);
        for (i, &id) in ids[..prefix + ref_rows].iter().enumerate() {
            let l = m.forward(&mut sess, &[id], None, 1)?;
            if i >= prefix {
                reference.extend(l);
            }
        }
        for (&w, v) in widths.iter().zip(&ver) {
            for r in 0..w.min(ref_rows) {
                let (a, b) = (&reference[r * vocab..(r + 1) * vocab], &v[r * vocab..(r + 1) * vocab]);
                let diff = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let same_top = argmax(a) == argmax(b);
                bad += usize::from(diff > 0);
                println!(
                    "prefix {prefix:5} width {w} row {r}: {}{}",
                    if diff == 0 {
                        "identical".to_string()
                    } else {
                        format!("{diff} of {vocab} logits differ, max |d| {max:.3e}")
                    },
                    if same_top { "" } else { "  ARGMAX DIFFERS" }
                );
            }
        }
    }
    ensure!(bad == 0, "{bad} verify rows differ from the serial step");
    println!("every verify row is identical to the serial step");
    if replay > 0 && m.has_mtp() && std::env::var_os("MALLEUS_DUMP_DIR").is_none() {
        spec_replay(&m, &ids[..prefixes[0]], replay, ctx)?;
    }
    Ok(())
}

/// Greedy generation with the model's own draft head (`malleus run --spec N`), for the families whose generate path
/// has no speculative loop of its own. The loop is the one the server runs: draft a block, verify it in one pass,
/// keep the prefix that matches, roll back the rest. `wanted` is the token budget, and the accumulated counts come
/// back with the tokens so the caller can print what the drafts bought.
fn spec_generate(
    m: &Model,
    prompt: &[u32],
    wanted: usize,
    drafts: usize,
    pmin: f32,
) -> Result<(Vec<u32>, usize, usize, usize)> {
    let vocab = m.cfg.vocab;
    let ctx = prompt.len() + wanted + 1 + GEMV_MAX_T;
    let mut sess = m.new_session(ctx)?;
    // One forward for the prompt, as `inkling2_generate` does: a prompt that starts a session reads its own keys, and
    // splitting it into chunks only costs GEMM efficiency.
    let l = m.forward(&mut sess, prompt, None, 1)?;
    let mut next = argmax(&l) as u32;
    let (mut out, mut proposed, mut accepted, mut rounds) = (Vec::new(), 0usize, 0usize, 0usize);
    while out.len() < wanted {
        out.push(next);
        if m.cfg.eos.contains(&next) || out.len() == wanted {
            break;
        }
        let ds = malleus_sched::draft_tokens(m, &mut sess, &[next], drafts, pmin, None)?;
        let step: Vec<u32> = std::iter::once(next).chain(ds.iter().copied()).collect();
        let v = if step.len() > 1 {
            m.forward_verify(&mut sess, &step)?
        } else {
            m.forward(&mut sess, &step, None, 1)?
        };
        rounds += 1;
        proposed += ds.len();
        // Every row the verify computed is the serial step's logits, bit for bit (`spec-exact`), so the committed
        // prefix is the rows whose argmax is the draft of the next row.
        let mut acc = 0usize;
        while acc < ds.len() && out.len() + acc + 1 < wanted {
            // Row `acc` is the logits after committing `step[..=acc]`, so its argmax is the token the target would
            // write next: the draft `ds[acc]` is taken when the two agree.
            let row = &v[acc * vocab..(acc + 1) * vocab];
            if argmax(row) as u32 != ds[acc] {
                break;
            }
            acc += 1;
        }
        m.rollback(&mut sess, ds.len() - acc)?;
        accepted += acc;
        out.extend_from_slice(&ds[..acc]);
        // The next token is the one the last committed row predicts: the bonus when every draft was taken.
        let row = &v[acc * vocab..(acc + 1) * vocab];
        next = argmax(row) as u32;
    }
    Ok((out, proposed, accepted, rounds))
}

/// Generates `n` tokens after `prompt` twice, one token at a time and through the scheduler's speculative loop
/// (MTP drafts, verify, rollback of the rejected tail), and compares every committed row bit for bit: a single
/// verify can be exact and the state it leaves behind still be wrong.
fn spec_replay(m: &Model, prompt: &[u32], n: usize, ctx: usize) -> Result<()> {
    let vocab = m.cfg.vocab;
    let mut sess = m.new_session(ctx)?;
    let mut l = Vec::new();
    for &id in prompt {
        l = m.forward(&mut sess, &[id], None, 1)?;
    }
    // Serial: `rows[i]` is what token `toks[i]` produced, and `toks[i + 1]` its argmax.
    let mut toks = vec![argmax(&l) as u32];
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let l = m.forward(&mut sess, &[toks[i]], None, 1)?;
        toks.push(argmax(&l) as u32);
        rows.push(l);
    }
    let mut sess = m.new_session(ctx)?;
    for &id in prompt {
        m.forward(&mut sess, &[id], None, 1)?;
    }
    let max = std::env::var("MALLEUS_SPEC_DRAFTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5usize)
        .min(GEMV_MAX_T - 1);
    let pmin: f32 = std::env::var("MALLEUS_DRAFT_PMIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(malleus_sched::DEFAULT_DRAFT_PMIN);
    let (mut i, mut pend, mut rounds, mut rejected) = (0usize, vec![toks[0]], 0usize, 0usize);
    let (mut t_draft, mut t_verify, mut proposed) = (0f64, 0f64, 0usize);
    while i < n {
        let t0 = Instant::now();
        let ds = malleus_sched::draft_tokens(m, &mut sess, &pend, max.min(n - i), pmin, None)?;
        t_draft += t0.elapsed().as_secs_f64();
        proposed += ds.len();
        let step: Vec<u32> = std::iter::once(toks[i]).chain(ds.iter().copied()).collect();
        let t1 = Instant::now();
        let v = if step.len() > 1 {
            m.forward_verify(&mut sess, &step)?
        } else {
            m.forward(&mut sess, &step, None, 1)?
        };
        t_verify += t1.elapsed().as_secs_f64();
        rounds += 1;
        let mut acc = 0;
        loop {
            let (row, want) = (&v[acc * vocab..(acc + 1) * vocab], &rows[i + acc]);
            let diff = row.iter().zip(want).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            if diff > 0 {
                let max_d = row.iter().zip(want).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                anyhow::bail!(
                    "replay: token {} (round {rounds}, row {acc} of a {}-row verify, {rejected} drafts rejected \
                     so far): {diff} of {vocab} logits differ from the serial step, max |d| {max_d:.3e}",
                    i + acc,
                    step.len()
                );
            }
            if acc == ds.len() || i + acc + 1 >= n || ds[acc] != toks[i + acc + 1] {
                break;
            }
            acc += 1;
        }
        rejected += ds.len() - acc;
        m.rollback(&mut sess, ds.len() - acc)?;
        pend = ds[..acc].to_vec();
        pend.push(toks[i + acc + 1]);
        i += acc + 1;
    }
    println!("replay: {n} tokens in {rounds} rounds ({rejected} drafts rejected), every committed row identical");
    // The round's economics: what a draft costs, what the verify costs, and how much a round commits. A round costs
    // less than the tokens it commits only when the draft is cheap next to a serial step (#159).
    let per = |t: f64| t * 1e3 / rounds.max(1) as f64;
    println!(
        "rounds: draft {:.1} ms, verify {:.1} ms, {:.2} proposed a round, {:.2} committed a round ({:.0} % of the \
         drafts accepted) — {:.1} ms a committed token against {:.1} ms a serial step",
        per(t_draft),
        per(t_verify),
        proposed as f64 / rounds.max(1) as f64,
        n as f64 / rounds.max(1) as f64,
        100.0 * (proposed.saturating_sub(rejected)) as f64 / proposed.max(1) as f64,
        (t_draft + t_verify) * 1e3 / n.max(1) as f64,
        0.0,
    );
    Ok(())
}

fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b })
        .0
}

fn read_f32(p: &Path) -> Result<Vec<f32>> {
    let b = std::fs::read(p).with_context(|| p.display().to_string())?;
    Ok(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

fn eval(model: &Path, set: &Path, blobs: &Path, chunk: usize) -> Result<()> {
    let e: serde_json::Value = serde_json::from_reader(std::fs::File::open(set)?)?;
    let k = e["topk"].as_u64().context("topk")? as usize;
    let topk = std::fs::read(blobs.join("eval").join("topk.bin"))?;
    let m = load_model(model)?;
    let vocab = m.cfg.vocab;
    // Inkling-2's attention runs over the whole prompt in one forward: a chunk after the first is not supported
    // yet (issue #70), so the document goes in whole.
    let chunk = match m.cfg.family {
        Family::Inkling2 => usize::MAX,
        _ => chunk,
    };
    let u = |v: &serde_json::Value| -> Vec<u64> { v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect() };
    let (mut pos, mut tot) = (0usize, [0f64; 5]);
    for d in e["docs"].as_array().context("docs")? {
        let ids: Vec<u32> = u(&d["input_ids"]).into_iter().map(|x| x as u32).collect();
        let ref_arg = u(&d["argmax"]);
        let ref_nll: Vec<f64> = d["nll"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let mut sess = m.new_session(ids.len() + 1)?;
        let mut acc = [0f64; 5];
        let mut worst: Vec<(f64, usize, u32)> = Vec::with_capacity(ids.len() - 1);
        for (ci, c) in ids.chunks(chunk).enumerate() {
            let logits = m.forward(&mut sess, c, None, c.len())?;
            for (j, row) in logits.chunks_exact(vocab).enumerate() {
                let i = ci * chunk + j;
                let lp = log_softmax(row);
                let rec = &topk[(pos + i) * k * 8..(pos + i + 1) * k * 8];
                let (ri, rv) = rec.split_at(k * 4);
                let (mut kl, mut pr, mut po) = (0f64, 0f64, 0f64);
                for (a, b) in ri.as_chunks::<4>().0.iter().zip(rv.as_chunks::<4>().0) {
                    let (id, lr) = (i32::from_le_bytes(*a) as usize, f32::from_le_bytes(*b) as f64);
                    kl += lr.exp() * (lr - lp[id]);
                    pr += lr.exp();
                    po += lp[id].exp();
                }
                let (rr, ro) = ((1.0 - pr).max(1e-12), (1.0 - po).max(1e-12));
                kl += rr * (rr.ln() - ro.ln());
                // The worst positions and the token they are predicting, in token order: a damage that sits on the
                // chat markers reads differently from one spread over the prose.
                if i + 1 < ids.len() {
                    worst.push((kl, i, ids[i + 1]));
                }
                acc[0] += kl;
                acc[1] += (argmax(row) == ref_arg[i] as usize) as u8 as f64;
                if i + 1 < ids.len() {
                    acc[2] += -lp[ids[i + 1] as usize];
                    acc[3] += ref_nll[i];
                    acc[4] += 1.0;
                }
            }
        }
        let n = ids.len() as f64;
        println!(
            "{:14} ppl {:8.3} (ref {:8.3}, {:+.2}%)  top1 {:6.2}%  KL {:.5}",
            d["id"].as_str().unwrap_or("?"),
            (acc[2] / acc[4]).exp(),
            (acc[3] / acc[4]).exp(),
            ((acc[2] - acc[3]) / acc[4]).exp_m1() * 100.0,
            acc[1] / n * 100.0,
            acc[0] / n
        );
        if std::env::var_os("MALLEUS_EVAL_WORST").is_some() {
            worst.sort_by(|a, b| b.0.total_cmp(&a.0));
            let list: Vec<String> = worst
                .iter()
                .take(8)
                .map(|(kl, i, t)| format!("pos {i} -> {t} ({kl:.3})"))
                .collect();
            println!("  worst: {}", list.join(", "));
        }
        tot[0] += acc[0];
        tot[1] += acc[1];
        tot[2] += acc[2];
        tot[3] += acc[3];
        tot[4] += acc[4];
        pos += ids.len();
    }
    let n = pos as f64;
    println!(
        "TOTAL          ppl {:8.3} (ref {:8.3}, {:+.2}%)  top1 {:6.2}%  KL {:.5}",
        (tot[2] / tot[4]).exp(),
        (tot[3] / tot[4]).exp(),
        ((tot[2] - tot[3]) / tot[4]).exp_m1() * 100.0,
        tot[1] / n * 100.0,
        tot[0] / n
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn golden(
    model: &Path,
    golden: &Path,
    blobs: &Path,
    ctx: usize,
    greedy: bool,
    only: Option<&str>,
    decode: bool,
    chunk: Option<usize>,
    pad: Option<usize>,
) -> Result<()> {
    let g: serde_json::Value = serde_json::from_reader(std::fs::File::open(golden)?)?;
    let m = load_model(model)?;
    let vocab = m.cfg.vocab;
    let mut worst_kl: f64 = 0.0;
    let (mut top1_ok, mut top1_n, mut pos_ok, mut pos_n) = (0, 0, 0usize, 0usize);
    if let Some(n) = pad {
        // The chunked run against the same prompt in one forward: no fixture is long enough to wrap the sliding
        // cache's ring, and that is where a chunked prefill differs from the tiled kernel reading its own keys.
        let e = g["text"]
            .as_array()
            .context("text")?
            .iter()
            .find(|e| only.is_none_or(|o| o.split(',').any(|x| e["id"].as_str() == Some(x))))
            .context("no prompt to pad")?;
        let id = e["id"].as_str().unwrap_or("?");
        let base: Vec<u32> = e["input_ids"]
            .as_array()
            .context("ids")?
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let mut ids = base.clone();
        while ids.len() < n {
            let take = (n - ids.len()).min(base.len());
            ids.extend_from_slice(&base[..take]);
        }
        let mut one = m.new_session(ctx)?;
        let a = m.forward(&mut one, &ids, None, ids.len())?;
        let mut pieces = m.new_session(ctx)?;
        let mut b = Vec::with_capacity(ids.len() * vocab);
        for part in ids.chunks(chunk.unwrap_or(malleus_model::inkling2::PREFILL_CHUNK)) {
            b.extend(m.forward(&mut pieces, part, None, part.len())?);
        }
        let (pa, pb): (Vec<usize>, Vec<usize>) = (
            a.chunks_exact(vocab).map(argmax).collect(),
            b.chunks_exact(vocab).map(argmax).collect(),
        );
        let agree = pa.iter().zip(&pb).filter(|(x, y)| x == y).count();
        let (la, lb) = (
            log_softmax(&a[(ids.len() - 1) * vocab..]),
            log_softmax(&b[(ids.len() - 1) * vocab..]),
        );
        let kl: f64 = la.iter().zip(&lb).map(|(r, o)| r.exp() * (r - o)).sum();
        println!(
            "{id} padded to {} tokens: chunked against one forward, argmax {agree}/{}, last-row KL {kl:.6}",
            ids.len(),
            ids.len()
        );
        return Ok(());
    }
    for e in g["text"].as_array().context("text")? {
        let id = e["id"].as_str().unwrap_or("?");
        if only.is_some_and(|o| !o.split(',').any(|x| x == id)) {
            continue;
        }
        let ids: Vec<u32> = e["input_ids"]
            .as_array()
            .context("ids")?
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let ref_argmax: Vec<usize> = e["argmax"]
            .as_array()
            .context("argmax")?
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let mut sess = m.new_session(ctx)?;
        let t0 = Instant::now();
        let logits = if decode {
            let mut l = Vec::with_capacity(ids.len() * vocab);
            for &id in &ids {
                l.extend(m.forward(&mut sess, &[id], None, 1)?);
            }
            l
        } else if let Some(n) = chunk {
            // The pieces of a prompt, as a long prompt runs in service: every piece but the first continues the
            // session, so its attention reads the cache. Each piece returns its own rows, so the comparison sees the
            // whole prompt.
            let mut l = Vec::with_capacity(ids.len() * vocab);
            for part in ids.chunks(n) {
                l.extend(m.forward(&mut sess, part, None, part.len())?);
            }
            l
        } else {
            m.forward(&mut sess, &ids, None, ids.len())?
        };
        let dt = t0.elapsed().as_secs_f64();
        let ours: Vec<usize> = logits.chunks_exact(vocab).map(argmax).collect();
        let agree = ours.iter().zip(&ref_argmax).filter(|(a, b)| a == b).count();
        pos_ok += agree;
        pos_n += ids.len();
        let last = &logits[(ids.len() - 1) * vocab..];
        let rl = read_f32(&blobs.join("text").join(id).join("logits_last.f32"))?;
        let (lp_ref, lp_our) = (log_softmax(&rl), log_softmax(last));
        let kl: f64 = lp_ref.iter().zip(&lp_our).map(|(r, o)| r.exp() * (r - o)).sum();
        worst_kl = worst_kl.max(kl);
        let t1 = argmax(last) == argmax(&rl);
        top1_ok += t1 as usize;
        top1_n += 1;
        print!(
            "{id:14} T={:4} prefill {:6.2}s ({:5.1} tok/s)  pos-argmax {agree}/{}  last top1 {}  KL {kl:.5}",
            ids.len(),
            dt,
            ids.len() as f64 / dt,
            ids.len(),
            if t1 { "ok" } else { "MISMATCH" }
        );
        if greedy && let Some(refg) = e["greedy"].as_array() {
            let mut refg: Vec<u32> = refg.iter().map(|v| v.as_u64().unwrap() as u32).collect();
            if let Some(i) = refg.iter().position(|t| m.cfg.eos.contains(t)) {
                refg.truncate(i + 1);
            }
            let mut next = argmax(last) as u32;
            let mut out = vec![];
            let t0 = Instant::now();
            for _ in 0..refg.len() {
                out.push(next);
                if m.cfg.eos.contains(&next) {
                    break;
                }
                let l = m.forward(&mut sess, &[next], None, 1)?;
                next = argmax(&l) as u32;
            }
            let dt = t0.elapsed().as_secs_f64();
            let same = out.iter().zip(&refg).take_while(|(a, b)| a == b).count();
            print!(
                "  greedy {same}/{} identical, decode {:.2} tok/s",
                refg.len(),
                out.len() as f64 / dt
            );
        }
        println!();
    }
    if let Some(imgs) = g["images"].as_array() {
        let img_dir = golden.parent().context("golden dir")?.join("images");
        for e in imgs {
            let id = e["id"].as_str().unwrap_or("?");
            if only.is_some_and(|o| !o.split(',').any(|x| x == id)) {
                continue;
            }
            golden_image(&m, e, &img_dir, &blobs.join("images").join(id), ctx, greedy)?;
        }
    }
    println!(
        "SUMMARY: last-token top1 {top1_ok}/{top1_n}, all-position argmax {pos_ok}/{pos_n} ({:.2}%), worst KL {worst_kl:.5}",
        100.0 * pos_ok as f64 / pos_n.max(1) as f64
    );
    Ok(())
}

fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

fn golden_image(m: &Model, e: &serde_json::Value, img_dir: &Path, blob: &Path, ctx: usize, greedy: bool) -> Result<()> {
    use malleus_model::image_pre::{PreConfig, decode, preprocess_inkling2, preprocess_rgb};
    let id = e["id"].as_str().unwrap_or("?");
    let bytes = std::fs::read(img_dir.join(format!("{id}.png")))?;
    let (rgb, h, w) = decode(&bytes, &PreConfig::default())?;
    // Inkling-2 (issue #74): its tower is not wired yet, so this checks the preprocessing alone — the padding rule,
    // the patch grid and the channel-last patch layout — against the `pixel_values` the reference processor wrote.
    if m.cfg.family == Family::Inkling2 {
        let pc = PreConfig {
            patch: 40,
            merge: 1,
            temporal: 1,
            max_pixels: 4 << 20,
            ..Default::default()
        };
        let pre = preprocess_inkling2(&rgb, h, w, &pc)?;
        let grid: Vec<usize> = e["grid_thw"]
            .as_array()
            .context("grid")?
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect();
        let ref_px = read_f32(&blob.join("pixel_values.f32"))?;
        let px_ok = grid.len() == 3 && [pre.grid_t, pre.grid_h, pre.grid_w] == grid[..];
        let (n, max) = if px_ok && ref_px.len() == pre.pixels.len() {
            (
                pre.pixels.len(),
                pre.pixels
                    .iter()
                    .zip(&ref_px)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max),
            )
        } else {
            (pre.pixels.len(), f32::NAN)
        };
        print!(
            "img {id:14} {:3}x{h:<4} grid [{},{},{}] px {n} max|d| {max:.3e}{}",
            w,
            pre.grid_t,
            pre.grid_h,
            pre.grid_w,
            if px_ok { "" } else { "  (grid: MISMATCH)" }
        );
        // The tower against the two tensors the reference produced, then the whole prompt: the image rows replace
        // the placeholders the processor expanded, and the next token must be the reference's (issue #74).
        let vis = m.inkling2_vision().context("inkling2 has no vision tower")?;
        let t0 = Instant::now();
        let (vit, merged) = vis.encode(m, &pre)?;
        let dt = t0.elapsed().as_secs_f64();
        let vit_a = vit.download::<f32>(vit.len() / 4)?;
        let mg_a = merged.download::<f32>(merged.len() / 4)?;
        let (rv, rm) = (
            read_f32(&blob.join("vit_out.f32"))?,
            read_f32(&blob.join("merger_out.f32"))?,
        );
        print!(
            "  tower {dt:5.2}s vit rel {:.2e} merger rel {:.2e}",
            rel_err(&vit_a, &rv),
            rel_err(&mg_a, &rm)
        );
        let i = m.cfg.inkling2.as_ref().context("inkling2 config")?;
        let image_token = vis.image_token;
        let ids: Vec<u32> = e["input_ids"]
            .as_array()
            .context("ids")?
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let rows = merged.len() / (4 * m.cfg.hidden);
        let start = ids.iter().position(|&t| t == image_token).context("no image token")?;
        ensure!(
            ids.iter().filter(|&&t| t == image_token).count() == rows,
            "{id}: the prompt carries {} image tokens for {rows} rows",
            ids.iter().filter(|&&t| t == image_token).count()
        );
        let mut sess = m.new_session(ctx)?;
        let logits = m.forward_mm(&mut sess, &ids, None, 1, &[(start, &merged)])?;
        let rl = read_f32(&blob.join("logits_last.f32"))?;
        // The reference's head covers the real vocabulary, not the padded one: compare the rows that exist.
        let ours = &logits[..i.unpadded_vocab.min(logits.len())];
        let (lp_ref, lp_our) = (log_softmax(&rl), log_softmax(ours));
        let kl: f64 = lp_ref.iter().zip(&lp_our).map(|(r, o)| r.exp() * (r - o)).sum();
        print!(
            "  prompt {} tok: top1 {} KL {kl:.5}",
            ids.len(),
            if argmax(ours) == argmax(&rl) { "ok" } else { "MISMATCH" }
        );
        // The last token is nearly deterministic here, so the KL says little: the greedy continuation over the same
        // prompt is what tells whether the image rows landed where the reference put them.
        if greedy && let Some(refg) = e["greedy"].as_array() {
            let mut refg: Vec<u32> = refg.iter().map(|v| v.as_u64().unwrap() as u32).collect();
            if let Some(i) = refg.iter().position(|t| m.cfg.eos.contains(t)) {
                refg.truncate(i + 1);
            }
            let mut next = argmax(ours) as u32;
            let mut out = Vec::new();
            let t0 = Instant::now();
            for _ in 0..refg.len() {
                out.push(next);
                if m.cfg.eos.contains(&next) {
                    break;
                }
                let l = m.forward(&mut sess, &[next], None, 1)?;
                next = argmax(&l[..i.unpadded_vocab.min(l.len())]) as u32;
            }
            let dt = t0.elapsed().as_secs_f64();
            let same = out.iter().zip(&refg).take_while(|(a, b)| a == b).count();
            print!(
                "  greedy {same}/{} identical, decode {:.2} tok/s",
                refg.len(),
                out.len() as f64 / dt
            );
        }
        println!();
        return Ok(());
    }
    let v = m.vision.as_ref().context("model has no vision tower")?;
    let pc = PreConfig {
        max_pixels: 16777216,
        ..Default::default()
    };
    let pre = preprocess_rgb(&rgb, h, w, &pc)?;
    let grid: Vec<usize> = e["grid_thw"]
        .as_array()
        .context("grid")?
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect();
    let ref_px = read_f32(&blob.join("pixel_values.f32"))?;
    let px_ok = [pre.grid_t, pre.grid_h, pre.grid_w] == grid[..];
    let px_err = if px_ok && ref_px.len() == pre.pixels.len() {
        pre.pixels
            .iter()
            .zip(&ref_px)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    } else {
        f32::NAN
    };
    let t0 = Instant::now();
    let (vit, merged) = v.encode(&m.k, &pre)?;
    let enc_s = t0.elapsed().as_secs_f64();
    let vit = vit.download::<f32>(vit.len() / 4)?;
    let mg = merged.download::<f32>(merged.len() / 4)?;
    let vit_err = rel_err(&vit, &read_f32(&blob.join("vit_out.f32"))?);
    let mg_err = rel_err(&mg, &read_f32(&blob.join("merger_out.f32"))?);
    let ids: Vec<u32> = e["input_ids"]
        .as_array()
        .context("ids")?
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let image_token = 248056u32;
    let start = ids.iter().position(|&t| t == image_token).context("no image token")?;
    let mm = v.cfg.merge;
    let (pos, _) = malleus_model::mrope::positions(&ids, image_token, &[(pre.grid_h / mm, pre.grid_w / mm)], 0)?;
    let mut sess = m.new_session(ctx)?;
    let logits = m.forward_mm(&mut sess, &ids, Some(&pos), 1, &[(start, &merged)])?;
    let rl = read_f32(&blob.join("logits_last.f32"))?;
    let (lp_ref, lp_our) = (log_softmax(&rl), log_softmax(&logits));
    let kl: f64 = lp_ref.iter().zip(&lp_our).map(|(r, o)| r.exp() * (r - o)).sum();
    print!(
        "img {id:14} grid {:?} px max|d| {px_err:.4} vit rel {vit_err:.4} merger rel {mg_err:.4} encode {enc_s:.2}s top1 {} KL {kl:.5}",
        grid,
        if argmax(&logits) == argmax(&rl) {
            "ok"
        } else {
            "MISMATCH"
        }
    );
    if greedy && let Some(refg) = e["greedy"].as_array() {
        let mut refg: Vec<u32> = refg.iter().map(|v| v.as_u64().unwrap() as u32).collect();
        if let Some(i) = refg.iter().position(|t| m.cfg.eos.contains(t)) {
            refg.truncate(i + 1);
        }
        let mut next = argmax(&logits) as u32;
        let mut out = vec![];
        for _ in 0..refg.len() {
            out.push(next);
            if m.cfg.eos.contains(&next) {
                break;
            }
            let p = [[sess.next_pos as i32; 3]];
            let l = m.forward(&mut sess, &[next], Some(&p), 1)?;
            next = argmax(&l) as u32;
        }
        let same = out.iter().zip(&refg).take_while(|(a, b)| a == b).count();
        print!("  greedy {same}/{}", refg.len());
    }
    println!();
    Ok(())
}

/// The file a `--model` names: a path when the argument is one, else a model of the models directory, so a pulled
/// `inkling-2-mini-mls4` runs without its path.
fn model_path(layout: &models::Layout, said: &Path) -> Result<PathBuf> {
    if said.is_file() {
        return Ok(said.to_path_buf());
    }
    let name = said.to_string_lossy();
    if let Ok(path) = layout.path(&name)
        && path.is_file()
    {
        return Ok(path);
    }
    bail!(
        "no model file {} and no model `{}` in the models directory {}",
        said.display(),
        said.display(),
        layout.dir().display()
    )
}

fn run(
    layout: &models::Layout,
    model: &Path,
    prompt: &str,
    max_tokens: usize,
    think: bool,
    ctx: usize,
    max_drafts: usize,
    prompt_ids: Option<&Path>,
    dump_logits: Option<&Path>,
) -> Result<()> {
    let model = model_path(layout, model)?;
    // Held for the whole run, like `serve` holds it: a `remove` must not take the file out from under a process that
    // is reading it.
    let _in_use = models::lock_shared(&model).ok();
    let model = model.as_path();
    apply_profile(model)?;
    preflight(model, ctx, None)?;
    let spec = max_drafts > 0;
    let pmin: f32 = std::env::var("MALLEUS_DRAFT_PMIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(malleus_sched::DEFAULT_DRAFT_PMIN);
    let chat = load_chat(model)?;
    let m = load_model(model)?;
    // Inkling-2's looped graph keeps its own cache (one slot per physical layer and pass), so it takes the prompt
    // here and generates on its own path instead of the generic one.
    if m.cfg.family == Family::Inkling2 {
        // `--prompt-ids` keeps the tokens the caller wrote: the depth diagnostics of issue #175 need the same ids
        // with one token more or one less, which no text re-encodes to.
        let ids: Vec<u32> = match prompt_ids {
            Some(path) => std::fs::read_to_string(path)?
                .split_whitespace()
                .map(|x| x.parse::<u32>())
                .collect::<std::result::Result<_, _>>()?,
            None => {
                let msgs = serde_json::json!([{ "role": "user", "content": prompt }]);
                let opts = malleus_chat::RenderOptions {
                    enable_thinking: Some(think),
                    ..Default::default()
                };
                chat.encode(&chat.render(&msgs, &opts)?)?
            }
        };
        eprintln!("inkling2: prompt {} tok", ids.len());
        // `MALLEUS_STEP_LOGITS=<dir>`: the logits of every decode step, for the depth diagnostics (issue #175).
        let steps = std::env::var_os("MALLEUS_STEP_LOGITS").map(PathBuf::from);
        let t0 = Instant::now();
        let out = if max_drafts > 0 {
            let pmin: f32 = std::env::var("MALLEUS_DRAFT_PMIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(malleus_sched::DEFAULT_DRAFT_PMIN);
            let (out, proposed, accepted, rounds) = spec_generate(&m, &ids, max_tokens, max_drafts, pmin)?;
            let taken = 100 * accepted / proposed.max(1);
            eprintln!("spec: {rounds} rounds, {proposed} drafts proposed, {accepted} accepted ({taken} %)");
            out
        } else {
            m.inkling2_generate(&ids, max_tokens, dump_logits, steps.as_deref())?
        };
        let dt = t0.elapsed().as_secs_f64();
        eprintln!("{} tok in {dt:.2}s ({:.2} tok/s)", out.len(), out.len() as f64 / dt);
        if prompt_ids.is_some() {
            println!("ids: {out:?}");
            return Ok(());
        }
        let mut dec = malleus_chat::StreamDecoder::new();
        for tok in &out {
            print!("{}", dec.push(&chat, *tok)?);
        }
        println!();
        return Ok(());
    }
    if let Some(path) = prompt_ids {
        let ids: Vec<u32> = std::fs::read_to_string(path)?
            .split_whitespace()
            .map(|x| x.parse::<u32>())
            .collect::<std::result::Result<_, _>>()?;
        let mut sess = m.new_session(ctx)?;
        // The rope extension the request needs (prompt + the tokens asked for): factor 1 is the native rotation.
        m.set_session_rope(&mut sess, m.rope_factor_for(ids.len() + max_tokens)?)?;
        let chunk = std::env::var("MALLEUS_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(32768)
            .max(64);
        let t0 = Instant::now();
        let mut last = Vec::new();
        for part in ids.chunks(chunk) {
            last = m.forward(&mut sess, part, None, 1)?;
        }
        let dt = t0.elapsed().as_secs_f64();
        if let Some(path) = dump_logits
            && !last.is_empty()
        {
            let mut bytes = Vec::with_capacity(last.len() * 4);
            for v in &last {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(path, &bytes)?;
            eprintln!("logit dell'ultima posizione in {}", path.display());
        }
        if let Some(path) = std::env::var_os("MALLEUS_ATTN_MASS") {
            m.dump_attn_mass(std::path::Path::new(&path))?;
            eprintln!("attention masses written to {}", std::path::Path::new(&path).display());
        }
        println!(
            "prompt {} tok, TTFT {:.2}s ({:.1} tok/s)",
            ids.len(),
            dt,
            ids.len() as f64 / dt
        );
        if max_tokens > 1 && !last.is_empty() {
            let mut next = argmax(&last) as u32;
            let gpu_argmax = std::env::var("MALLEUS_ARGMAX_GPU").map_or(true, |v| v != "0");
            let mut out = Vec::with_capacity(max_tokens);
            for _ in 0..max_tokens {
                out.push(next);
                if m.cfg.eos.contains(&next) {
                    break;
                }
                next = if gpu_argmax {
                    m.forward_argmax(&mut sess, &[next])?
                } else {
                    argmax(&m.forward(&mut sess, &[next], None, 1)?) as u32
                };
            }
            println!("ids: {out:?}");
        }
        return Ok(());
    }
    let prompts: Vec<String> = match prompt.strip_prefix('@') {
        Some(f) => std::fs::read_to_string(f)?
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.replace("\\n", "\n"))
            .collect(),
        None => vec![prompt.to_string()],
    };
    let mut sess = m.new_session(ctx)?;
    let (mut steps, mut accepted, mut tot_n, mut tot_s) = (0usize, 0usize, 0usize, 0f64);
    let (mut t_draft, mut t_verify, mut vsteps) = (0f64, 0f64, 0usize);
    for prompt in &prompts {
        m.reset_session(&mut sess)?;
        let msgs = serde_json::json!([{ "role": "user", "content": prompt }]);
        let opts = malleus_chat::RenderOptions {
            enable_thinking: Some(think),
            ..Default::default()
        };
        let ids = chat.encode(&chat.render(&msgs, &opts)?)?;
        if m.set_session_rope(&mut sess, m.rope_factor_for(ids.len() + max_tokens)?)? {
            m.reset_session(&mut sess)?;
        }
        let t0 = Instant::now();
        let l = m.forward(&mut sess, &ids, None, 1)?;
        let ttft = t0.elapsed().as_secs_f64();
        if let Some(path) = dump_logits {
            let mut bytes = Vec::with_capacity(l.len() * 4);
            for v in &l {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(path, &bytes)?;
        }
        let mut next = argmax(&l) as u32;
        let mut dec = malleus_chat::StreamDecoder::new();
        let t1 = Instant::now();
        let mut n = 0;
        use std::io::Write;
        let mut pend = vec![next];
        // Tokens in the session plus the pending one (prompt lookup drafts).
        let mut hist = ids.clone();
        let lookup = std::env::var("MALLEUS_LOOKUP").map_or(true, |v| v != "0");
        let v = m.cfg.vocab;
        let (s0, a0) = (steps, accepted);
        while n < max_tokens && !m.cfg.eos.contains(&next) {
            print!("{}", dec.push(&chat, next)?);
            std::io::stdout().flush()?;
            n += 1;
            if !spec {
                next = if std::env::var("MALLEUS_ARGMAX_GPU").map_or(true, |v| v != "0") {
                    m.forward_argmax(&mut sess, &[next])?
                } else {
                    argmax(&m.forward(&mut sess, &[next], None, 1)?) as u32
                };
                continue;
            }
            let ta = Instant::now();
            hist.push(next);
            // `run` has the prompt as one string, so there is no tool-result text to draft from.
            const NO_SOURCES: &[Vec<u32>] = &[];
            let ds = malleus_sched::draft_tokens(
                &m,
                &mut sess,
                &pend,
                max_drafts,
                pmin,
                lookup.then_some((&hist[..], NO_SOURCES)),
            )?;
            hist.pop();
            let nd = ds.len();
            let tb = Instant::now();
            let toks: Vec<u32> = std::iter::once(next).chain(ds.iter().copied()).collect();
            let l = m.forward_verify(&mut sess, &toks)?;
            t_draft += (tb - ta).as_secs_f64();
            t_verify += tb.elapsed().as_secs_f64();
            steps += nd;
            vsteps += 1;
            let mut acc = 0;
            while acc < nd && argmax(&l[acc * v..(acc + 1) * v]) as u32 == ds[acc] {
                acc += 1;
            }
            accepted += acc;
            m.rollback(&mut sess, nd - acc)?;
            let y = argmax(&l[acc * v..(acc + 1) * v]) as u32;
            let mut stop = false;
            for &d in &ds[..acc] {
                if n >= max_tokens || m.cfg.eos.contains(&d) {
                    stop = true;
                    break;
                }
                print!("{}", dec.push(&chat, d)?);
                n += 1;
            }
            if stop {
                break;
            }
            hist.push(next);
            hist.extend_from_slice(&ds[..acc]);
            pend = ds[..acc].to_vec();
            pend.push(y);
            next = y;
        }
        println!();
        let dt = t1.elapsed().as_secs_f64();
        tot_n += n;
        tot_s += dt;
        eprintln!(
            "prompt {} tok, TTFT {:.2}s ({:.1} tok/s), decode {n} tok at {:.2} tok/s{}",
            ids.len(),
            ttft,
            ids.len() as f64 / ttft,
            n as f64 / dt,
            if spec {
                format!(", MTP {}/{} drafts accepted", accepted - a0, steps - s0)
            } else {
                String::new()
            }
        );
    }
    if prompts.len() > 1 || spec {
        eprintln!(
            "total: {tot_n} tok at {:.2} tok/s{}",
            tot_n as f64 / tot_s,
            if spec {
                format!(
                    ", MTP {accepted}/{steps} accepted ({:.1}%)",
                    100.0 * accepted as f64 / steps.max(1) as f64
                )
            } else {
                String::new()
            }
        );
        if spec {
            let k = 1e3 / vsteps.max(1) as f64;
            eprintln!(
                "per step: draft {:.1} ms, verify {:.1} ms, {:.2} tokens",
                t_draft * k,
                t_verify * k,
                tot_n as f64 / vsteps.max(1) as f64
            );
        }
    }
    if malleus_model::expert_cache::enabled() {
        let (hits, misses, bytes) = malleus_model::expert_cache::stats();
        let total = hits + misses;
        eprintln!(
            "expert cache: {:.2}% of the pairs hit ({} / {total}), {misses} experts read, {:.2} GB from disk",
            if total > 0 {
                100.0 * hits as f64 / total as f64
            } else {
                0.0
            },
            hits,
            bytes as f64 / 1e9
        );
    }
    Ok(())
}

fn bench_vision(
    model: &Path,
    image: &Path,
    runs: usize,
    max_patches: usize,
    save: Option<&Path>,
    against: Option<&Path>,
) -> Result<()> {
    use malleus_model::image_pre::{PreConfig, decode, preprocess_nemochonk, preprocess_rgb};
    let m = load_model(model)?;
    let (rgb, h, w) = decode(&std::fs::read(image)?, &PreConfig::default())?;
    // NemoChonk's tower (#359): the rows it puts in the prompt, image rows and break/end embeddings
    if let Some(v) = m.nemochonk_vision() {
        let g = &v.g;
        let (mean, std) = (
            malleus_model::nemochonk_vision::MEAN,
            malleus_model::nemochonk_vision::STD,
        );
        let pre = preprocess_nemochonk(&rgb, h, w, g.patch, g.merge, g.max_side, max_patches, mean, std)?;
        println!(
            "image {w}x{h}: grid {}x{}, {} patches",
            pre.grid_h,
            pre.grid_w,
            pre.n_patches()
        );
        let mut rows = None;
        for r in 0..runs.max(1) {
            if r + 1 == runs.max(1) {
                malleus_device::ktime::section("encode", 1)?;
            }
            let t0 = Instant::now();
            rows = Some(v.encode(&m, &pre)?);
            println!("encode {r}: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        malleus_device::ktime::section("end", 1)?;
        malleus_device::ktime::report(20)?;
        let (buf, n) = rows.context("no encode")?;
        let out = buf.download::<f32>(buf.len() / 4)?;
        println!("{n} prompt rows");
        if let Some(p) = save {
            // the pixels too, so a reference can run the tower on the same input
            let px: Vec<u8> = pre.pixels.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(p.with_extension("pixels"), px)?;
            std::fs::write(p, out.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        if let Some(p) = against {
            let r = read_f32(p)?;
            anyhow::ensure!(r.len() == out.len(), "{} values against {}", out.len(), r.len());
            println!("against {}: rel {:.3e}", p.display(), rel_err(&out, &r));
        }
        return Ok(());
    }
    let v = m.vision.as_ref().context("model has no generic vision tower")?;
    let pc = PreConfig {
        max_pixels: max_patches * v.cfg.patch * v.cfg.patch,
        ..Default::default()
    };
    let pre = preprocess_rgb(&rgb, h, w, &pc)?;
    println!(
        "image {w}x{h}: grid {}x{}, {} patches",
        pre.grid_h,
        pre.grid_w,
        pre.n_patches()
    );
    let mut merged = None;
    for r in 0..runs.max(1) {
        // The first encode pays the allocations; the time per kernel is the last one's.
        if r + 1 == runs.max(1) {
            malleus_device::ktime::section("encode", 1)?;
        }
        let t0 = Instant::now();
        merged = Some(v.encode(&m.k, &pre)?.1);
        println!("encode {r}: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    }
    malleus_device::ktime::section("end", 1)?;
    malleus_device::ktime::report(20)?;
    let mg = merged.context("no encode")?;
    let mg = mg.download::<f32>(mg.len() / 4)?;
    if let Some(p) = save {
        std::fs::write(p, mg.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    if let Some(p) = against {
        let r = read_f32(p)?;
        anyhow::ensure!(r.len() == mg.len(), "{} values against {}", mg.len(), r.len());
        let max = mg.iter().zip(&r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!(
            "against {}: max|d| {max:.3e}, rel {:.3e}",
            p.display(),
            rel_err(&mg, &r)
        );
    }
    Ok(())
}

/// The Qwen vision tower's kernels at 1976 patches (depth 27, hidden 1152, 4304, 16 heads of 72), random data:
/// the time of each and of one image, scalar against WMMA, and how far apart the two outputs are.
fn bench_vision_kernels(runs: usize) -> Result<()> {
    use malleus_device::{Arg, DeviceBuffer, Stream};
    let k = Kernels::load(&select_device()?)?;
    let s = Stream::null();
    let runs = runs.max(1);
    let mut seed = 12345u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    let timed = |f: &dyn Fn() -> std::result::Result<(), malleus_device::DeviceError>| -> Result<f64> {
        f()?;
        s.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..runs {
            f()?;
        }
        s.synchronize()?;
        Ok(t0.elapsed().as_secs_f64() * 1e3 / runs as f64)
    };
    let (p, h, inter, heads, hd) = (1976usize, 1152usize, 4304usize, 16usize, 72usize);
    let gemms = [
        ("patch_embed", p, h, 1536, 1),
        ("qkv", p, 3 * h, h, 27),
        ("proj", p, h, h, 27),
        ("fc1", p, inter, h, 27),
        ("fc2", p, h, inter, 27),
        ("merger_fc1", p / 4, 4 * h, 4 * h, 1),
        ("merger_fc2", p / 4, 2048, 4 * h, 1),
    ];
    let (mut old_ms, mut new_ms) = (0f64, 0f64);
    println!(
        "{:12} {:>5} {:>5} {:>5} {:>10} {:>10} {:>10}",
        "kernel", "T", "N", "K", "scalar ms", "wmma ms", "rel"
    );
    for (name, t, n, kd, layers) in gemms {
        let x = DeviceBuffer::from_slice(&(0..t * kd).map(|_| rnd()).collect::<Vec<f32>>())?;
        let w: Vec<u16> = (0..n * kd)
            .map(|_| half::bf16::from_f32(rnd() * 0.05).to_bits())
            .collect();
        let w = DeviceBuffer::from_slice(&w)?;
        let (o1, o2) = (DeviceBuffer::zeroed(t * n * 4)?, DeviceBuffer::zeroed(t * n * 4)?);
        let a: [Arg; 7] = [
            (&o1).into(),
            (&x).into(),
            (&w).into(),
            t.into(),
            n.into(),
            kd.into(),
            0i32.into(),
        ];
        let b: [Arg; 10] = [
            (&o2).into(),
            (&x).into(),
            (&w).into(),
            t.into(),
            n.into(),
            kd.into(),
            kd.into(),
            n.into(),
            0i32.into(),
            0i32.into(),
        ];
        let ms_a = timed(&|| {
            let grid = (n.div_ceil(8) as u32, t.div_ceil(8) as u32, 1);
            k.get("gemm_bf16").launch(grid, (256, 1, 1), 0, &s, &a)
        })?;
        let ms_b = timed(&|| {
            let grid = (n.div_ceil(64) as u32, t.div_ceil(64) as u32, 1);
            k.get("gemm_bf16_wmma_h").launch(grid, (256, 1, 1), 0, &s, &b)
        })?;
        let (r1, r2) = (o1.download::<f32>(t * n)?, o2.download::<f32>(t * n)?);
        println!(
            "{name:12} {t:5} {n:5} {kd:5} {ms_a:10.2} {ms_b:10.2} {:10.3e}",
            rel_err(&r2, &r1)
        );
        old_ms += ms_a * layers as f64;
        new_ms += ms_b * layers as f64;
    }
    let qkv = DeviceBuffer::from_slice(&(0..p * 3 * h).map(|_| rnd() * 2.0).collect::<Vec<f32>>())?;
    let (o1, o2) = (DeviceBuffer::zeroed(p * h * 4)?, DeviceBuffer::zeroed(p * h * 4)?);
    let scale = 1.0 / (hd as f32).sqrt();
    let a: [Arg; 6] = [
        (&o1).into(),
        (&qkv).into(),
        p.into(),
        heads.into(),
        hd.into(),
        scale.into(),
    ];
    let b: [Arg; 6] = [
        (&o2).into(),
        (&qkv).into(),
        p.into(),
        heads.into(),
        hd.into(),
        scale.into(),
    ];
    let ms_a = timed(&|| {
        k.get("vision_attention")
            .launch((p as u32, heads as u32, 1), (256, 1, 1), 0, &s, &a)
    })?;
    let ms_b = timed(&|| {
        let grid = (p.div_ceil(64) as u32, heads as u32, 1);
        k.get("vision_attention_wmma").launch(grid, (128, 1, 1), 0, &s, &b)
    })?;
    let (r1, r2) = (o1.download::<f32>(p * h)?, o2.download::<f32>(p * h)?);
    println!(
        "{:12} {p:5} {:5} {hd:5} {ms_a:10.2} {ms_b:10.2} {:10.3e}",
        "attention",
        heads,
        rel_err(&r2, &r1)
    );
    old_ms += ms_a * 27.0;
    new_ms += ms_b * 27.0;
    println!("one image, GEMMs and attention: {old_ms:.0} ms scalar, {new_ms:.0} ms WMMA");
    Ok(())
}

fn bench_bw(gb: f64) -> Result<()> {
    use malleus_device::{Arg, DeviceBuffer, Event, Stream};
    let arch = select_device()?;
    let k = Kernels::load(&arch)?;
    let bytes = (gb * 1e9) as usize / 16 * 16;
    let n = (bytes / 16) as u64;
    let a = DeviceBuffer::zeroed(bytes)?;
    let b = DeviceBuffer::zeroed(bytes)?;
    let out = DeviceBuffer::zeroed(16)?;
    let s = Stream::null();
    for grid in [256u32, 1024, 4096] {
        let mut best = (0.0f64, 0.0f64);
        for _ in 0..5 {
            let (e0, e1) = (Event::new()?, Event::new()?);
            e0.record(&s)?;
            k.get("bw_read").launch(
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &s,
                &[(&a).into(), Arg::U64(n), (&out).into()],
            )?;
            e1.record(&s)?;
            best.0 = best.0.max(bytes as f64 / (e1.elapsed_ms(&e0)? as f64 * 1e6));
            e0.record(&s)?;
            k.get("bw_copy").launch(
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &s,
                &[(&b).into(), (&a).into(), Arg::U64(n)],
            )?;
            e1.record(&s)?;
            best.1 = best.1.max(2.0 * bytes as f64 / (e1.elapsed_ms(&e0)? as f64 * 1e6));
        }
        println!(
            "{arch} grid {grid:5}: read {:6.1} GB/s, copy (r+w) {:6.1} GB/s",
            best.0, best.1
        );
    }
    Ok(())
}

type ChatMap = HashMap<Arc<str>, Arc<malleus_chat::Chat>>;

/// Builds the catalog the server exposes and loads each model's tokenizer once. Every entry comes from a
/// `*.malleus` file directly under `MALLEUS_MODELS_DIR`; a broken file is skipped with a warning. The default is
/// `MALLEUS_DEFAULT_MODEL` when set, otherwise the only model when the directory holds exactly one.
///
/// Embedding models are not chat models and stay out of it; with `embeddings` served, it may be empty.
fn build_catalog(
    models_dir: &Path,
    ctx: usize,
    default_model: Option<String>,
    embeddings: bool,
) -> Result<(Arc<Catalog>, ChatMap)> {
    let dir = models_dir
        .canonicalize()
        .with_context(|| format!("models directory {}", models_dir.display()))?;
    let paths = malleus_sched::catalog::files_in(&dir)?;
    if paths.is_empty() {
        bail!("no models found under {}", dir.display());
    }
    let mut specs: Vec<ModelSpec> = Vec::new();
    let mut chats: ChatMap = HashMap::new();
    for path in paths {
        if malleus_embed::is_embedding(&path) {
            continue;
        }
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .with_context(|| format!("{} has no UTF-8 file stem", path.display()))?
            .to_string();
        let converted = if is_converted(&path) {
            open_converted(&path).ok()
        } else {
            None
        };
        // A DeepSeek-V4.1 companion carries only the two Engram tables: it is a file the backbone's graph reads
        // beside it, not a model, and serving it would try to stream it as a backbone.
        if let Some(g) = &converted {
            let family = g
                .meta_str("malleus.hf_config")
                .ok()
                .and_then(|cfg| Config::from_json(cfg, g.meta_str("malleus.generation_config").ok()).ok())
                .map(|c| c.family);
            if family == Some(Family::Deepseek41) && g.info("embed.weight").is_none() {
                eprintln!(
                    "skipping {}: the Engram companion of a deepseek_v41 backbone",
                    path.display()
                );
                continue;
            }
        }
        let chat = match load_chat(&path) {
            Ok(chat) => chat,
            Err(e) => {
                eprintln!("warning: skipping {}: {e:#}", path.display());
                continue;
            }
        };
        let mut eos = vec![];
        for t in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = chat.token_id(t) {
                eos.push(id);
            }
        }
        // The model's own end tokens (generation_config): Hy4 ends a turn with `<｜hy_end:opensource｜>`, which the
        // two Qwen names above do not cover, so the server never stopped on it.
        if let Some(g) = &converted
            && let Ok(cfg) = g.meta_str("malleus.hf_config")
            && let Ok(c) = Config::from_json(cfg, g.meta_str("malleus.generation_config").ok())
        {
            for id in c.eos {
                if !eos.contains(&id) {
                    eos.push(id);
                }
            }
        }
        // The sampling a request gets when it sets none: the model's own `generation_config`, then the operator's
        // `MALLEUS_TEMPERATURE` & co. on top.
        let sampling = converted
            .as_ref()
            .and_then(|g| g.meta_str("malleus.generation_config").ok())
            .map(malleus_sched::catalog::SamplingDefaults::from_generation_config)
            .unwrap_or_default()
            .with_env();
        eprintln!("sampling defaults for {id}: {sampling:?}");
        let spec = ModelSpec {
            id: Arc::from(id.as_str()),
            path,
            ctx,
            eos: Arc::from(eos),
            sampling,
        };
        chats.insert(spec.id.clone(), Arc::new(chat));
        specs.push(spec);
    }
    if specs.is_empty() && embeddings && default_model.is_none() {
        return Ok((Arc::new(Catalog::empty()), chats));
    }
    if specs.is_empty() {
        bail!("no loadable models found under {}", dir.display());
    }
    let default_id = match default_model {
        Some(id) => Some(id),
        None if specs.len() == 1 => Some(specs[0].id.to_string()),
        None => None,
    };
    let catalog = Arc::new(Catalog::new(specs, default_id.as_deref())?);
    Ok((catalog, chats))
}

/// The embedding model of `serve` (#390).
struct EmbedArgs {
    id: String,
    ctx: usize,
    threads: Option<usize>,
}

fn load_embedder(dir: &Path, a: &EmbedArgs) -> Result<Arc<malleus_embed::Embedder>> {
    let path = malleus_sched::catalog::files_in(dir)?
        .into_iter()
        .find(|p| p.file_stem().and_then(|s| s.to_str()) == Some(&a.id))
        .with_context(|| format!("embedding model `{}` is not in {}", a.id, dir.display()))?;
    let threads = a
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2)));
    let t0 = Instant::now();
    let e = malleus_embed::Embedder::load(&path, a.ctx, threads)?;
    eprintln!(
        "embeddings: {} on {} CPU threads, {} dimensions, up to {} tokens an input (loaded in {:.1}s)",
        e.id,
        e.threads(),
        e.dimensions(),
        e.ctx,
        t0.elapsed().as_secs_f64()
    );
    Ok(Arc::new(e))
}

fn serve(
    models_dir: Option<PathBuf>,
    default_model: Option<String>,
    host: String,
    port: u16,
    api_key: Option<String>,
    ctx: usize,
    default_thinking: bool,
    max_tokens: usize,
    embed: Option<EmbedArgs>,
) -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()?;
    let mut stopped = stop_on_signal(&rt)?;
    let models_dir = models::Layout::resolve(models_dir.as_deref())?;
    // The default model's run profile and the automatic context are settled here, before the catalog, the engine
    // and the runtime read the environment.
    let first = default_model_path(models_dir.dir(), default_model.as_deref());
    if let Some(p) = &first {
        apply_profile(p)?;
    }
    // Before the automatic context and the chat model: their memory plan must see what this one took.
    let embedder = embed.as_ref().map(|a| load_embedder(models_dir.dir(), a)).transpose()?;
    let ctx = if ctx == 0 {
        let p = first
            .as_ref()
            .context("MALLEUS_CTX=auto sizes the context for the default model: set MALLEUS_DEFAULT_MODEL")?;
        auto_ctx(p, None)?
    } else {
        ctx
    };
    let (catalog, chats) = build_catalog(models_dir.dir(), ctx, default_model, embedder.is_some())?;
    // Shared locks on every model of the directory, held for as long as this process serves: `malleus remove` and a
    // `pull` that would replace a file take the same lock exclusively and so refuse one that is loaded.
    let _in_use = models::lock_all(&models_dir)?;
    // The catalog default is loaded before `Engine::start` returns, preserving the old startup pre-flight. Without
    // one the first request loads its model and pays that cost.
    let initial = catalog.default();
    let load = move |spec: &ModelSpec| {
        preflight(&spec.path, spec.ctx, None)?;
        load_model(&spec.path)
    };
    let (engine, gpu) = match malleus_sched::Engine::start(initial, load) {
        Ok(started) => started,
        // Asked to stop while the model was loading: that is not a failure.
        Err(_) if malleus_device::stopping() => return Ok(()),
        Err(e) => return Err(e),
    };
    let cfg = malleus_api::Config {
        api_key,
        default_thinking,
        max_tokens_default: max_tokens,
    };
    let app = malleus_api::router(engine, catalog.clone(), chats, embedder, cfg);
    let default = catalog
        .default()
        .map(|s| format!(", default {}", s.id))
        .unwrap_or_else(|| ", no default: requests must name a model".to_string());
    let served = rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
        eprintln!(
            "serving {} model(s) on {host}:{port} (ctx {ctx}{default})",
            catalog.entries().len()
        );
        let mut stop = stopped.clone();
        let server = axum::serve(listener, app).with_graceful_shutdown(async move {
            let _ = stop.wait_for(|s| *s).await;
        });
        tokio::select! {
            r = server => r?,
            // A stream with no end (`/models/sse`) must not hold the process.
            _ = async {
                let _ = stopped.wait_for(|s| *s).await;
                tokio::time::sleep(STOP_DRAIN).await;
            } => {}
        }
        Ok(())
    });
    gpu.stop();
    // Not dropped: that would wait for an embedding batch still on its blocking thread.
    rt.shutdown_background();
    served
}

/// How long the open answers get to deliver their last event once a stop is asked for.
const STOP_DRAIN: Duration = Duration::from_secs(1);
/// The whole shutdown fits in the 10 s a container runtime waits before it kills.
const STOP_LIMIT: Duration = Duration::from_secs(8);

/// Listens for SIGTERM and Ctrl-C from before the model loads: in a container the server is PID 1, which ignores a
/// SIGTERM it has no handler for, and a `podman stop` then ends in SIGKILL.
fn stop_on_signal(rt: &tokio::runtime::Runtime) -> Result<tokio::sync::watch::Receiver<bool>> {
    let (tx, rx) = tokio::sync::watch::channel(false);
    let _in_rt = rt.enter();
    #[cfg(unix)]
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    #[cfg(unix)]
    let mut int = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
    rt.spawn(async move {
        #[cfg(unix)]
        tokio::select! {
            _ = int.recv() => {}
            _ = term.recv() => {}
        }
        #[cfg(not(unix))]
        let _ = tokio::signal::ctrl_c().await;
        eprintln!("shutting down");
        malleus_device::request_stop();
        let _ = tx.send(true);
        tokio::time::sleep(STOP_LIMIT).await;
        eprintln!(
            "shutting down: the GPU is still busy after {}s, leaving now",
            STOP_LIMIT.as_secs()
        );
        malleus_device::exit_now(0);
    });
    Ok(rx)
}

fn health(port: u16) -> Result<()> {
    use std::io::{Read, Write};
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port))?;
    s.set_read_timeout(Some(std::time::Duration::from_secs(5)))?;
    s.write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n")?;
    let mut buf = String::new();
    s.read_to_string(&mut buf)?;
    anyhow::ensure!(
        buf.starts_with("HTTP/1.1 200") || buf.starts_with("HTTP/1.0 200"),
        "unhealthy: {}",
        buf.lines().next().unwrap_or("")
    );
    Ok(())
}

fn bench(model: &Path, prompts: &[usize], decode: usize, chunk: usize, verify: Option<usize>) -> Result<()> {
    apply_profile(model)?;
    let ctx = prompts.iter().copied().max().unwrap_or(512) + decode * (1 + verify.unwrap_or(1)) + 1;
    preflight(model, ctx, Some(chunk))?;
    let m = load_model(model)?;
    let max = prompts.iter().copied().max().unwrap_or(512) + decode * (1 + verify.unwrap_or(1)) + 1;
    let mut sess = m.new_session(max)?;
    let gpu_argmax = std::env::var("MALLEUS_ARGMAX_GPU").map_or(true, |v| v != "0");
    for &n in prompts {
        m.reset_session(&mut sess)?;
        let ids: Vec<u32> = (0..n as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
        malleus_device::ktime::section(&format!("pp{n}"), 1)?;
        let t0 = Instant::now();
        let mut l = vec![];
        let pieces: Vec<&[u32]> = ids.chunks(chunk).collect();
        for (i, c) in pieces.iter().enumerate() {
            if let Some(next) = pieces.get(i + 1)
                && std::env::var("MALLEUS_NGRAM_PREFETCH").map_or(true, |v| v != "0")
            {
                m.prefetch_next_piece(&sess, c, next);
            }
            l = m.forward(&mut sess, c, None, 1)?;
        }
        let pp = t0.elapsed().as_secs_f64();
        let mut next = argmax(&l) as u32;
        malleus_device::ktime::section(&format!("tg{decode} after pp{n}"), decode)?;
        let t1 = Instant::now();
        for _ in 0..decode {
            next = if gpu_argmax {
                m.forward_argmax(&mut sess, &[next])?
            } else {
                argmax(&m.forward(&mut sess, &[next], None, 1)?) as u32
            };
        }
        let tg = t1.elapsed().as_secs_f64();
        println!(
            "pp{n}: {:.1} tok/s ({pp:.2}s)   tg{decode}: {:.2} tok/s",
            n as f64 / pp,
            decode as f64 / tg
        );
        if let Some(v) = verify {
            malleus_device::ktime::section(&format!("verify {v} after pp{n}"), decode)?;
            let toks = vec![next; v];
            let t2 = Instant::now();
            for _ in 0..decode {
                m.forward(&mut sess, &toks, None, v)?;
            }
            let ms = t2.elapsed().as_secs_f64() * 1e3 / decode as f64;
            println!(
                "  verify {v} tokens: {ms:.1} ms/step (decode {:.1} ms/token)",
                tg * 1e3 / decode as f64
            );
        }
    }
    malleus_device::ktime::section("end", 1)?;
    malleus_device::ktime::report(30)?;
    Ok(())
}

fn bench_depth(model: &Path, depths: &[usize], decode: usize, chunk: usize) -> Result<()> {
    apply_profile(model)?;
    let m = load_model(model)?;
    let max = depths.iter().copied().max().unwrap_or(0) + depths.len() * (chunk + decode) + 1;
    let mut sess = m.new_session(max)?;
    let gpu_argmax = std::env::var("MALLEUS_ARGMAX_GPU").map_or(true, |v| v != "0");
    let (start, mut len) = (Instant::now(), 0usize);
    let tok = |i: usize| 1000 + (i as u32 * 7919) % 50000;
    // The first depth is the reference: what is asked here is how little the two rates degrade as the context
    // grows, not what they are in absolute terms, so the ratio goes next to the number.
    let mut ref_pp = 0f64;
    let mut ref_tg = 0f64;
    println!(
        "| depth | pp{chunk} tok/s | pp vs {base} | tg{decode} tok/s | tg vs {base} | fill tok/s | elapsed s |\n|---|---|---|---|---|---|---|",
        base = depths.first().copied().unwrap_or(0)
    );
    for &d in depths {
        let (t0, from) = (Instant::now(), len);
        malleus_device::ktime::section(&format!("fill to {d}"), 1)?;
        while len < d {
            let ids: Vec<u32> = (len..d.min(len + chunk)).map(tok).collect();
            m.forward(&mut sess, &ids, None, 1)?;
            len += ids.len();
        }
        let fill = (len - from) as f64 / t0.elapsed().as_secs_f64().max(1e-9);
        let ids: Vec<u32> = (len..len + chunk).map(tok).collect();
        malleus_device::ktime::section(&format!("pp{chunk} at {d}"), 1)?;
        let t1 = Instant::now();
        let l = m.forward(&mut sess, &ids, None, 1)?;
        let pp = chunk as f64 / t1.elapsed().as_secs_f64();
        len += chunk;
        let mut next = argmax(&l) as u32;
        malleus_device::ktime::section(&format!("tg{decode} at {d}"), decode)?;
        let t2 = Instant::now();
        for _ in 0..decode {
            next = if gpu_argmax {
                m.forward_argmax(&mut sess, &[next])?
            } else {
                argmax(&m.forward(&mut sess, &[next], None, 1)?) as u32
            };
        }
        let tg = decode as f64 / t2.elapsed().as_secs_f64();
        len += decode;
        if ref_pp == 0.0 {
            ref_pp = pp;
            ref_tg = tg;
        }
        println!(
            "| {d} | {pp:.1} | {:.0} % | {tg:.2} | {:.0} % | {fill:.1} | {:.0} |",
            pp / ref_pp * 100.0,
            tg / ref_tg * 100.0,
            start.elapsed().as_secs_f64()
        );
    }
    malleus_device::ktime::section("end", 1)?;
    malleus_device::ktime::report(30)?;
    Ok(())
}

fn kernel_test() -> Result<()> {
    use malleus_device::{Arg, DeviceBuffer, Stream};
    let arch = select_device()?;
    let k = Kernels::load(&arch)?;
    let s = Stream::null();
    let mut seed = 12345u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    let signs = DeviceBuffer::from_slice(&malleus_gguf::quant::hadamard_signs(malleus_gguf::quant::HADAMARD_SEED))?;
    let (n, kd) = (256usize, 1024usize);
    let q: Vec<u8> = (0..n * kd / 2).map(|_| ((rnd() + 1.0) * 127.9) as u8).collect();
    let sc: Vec<u16> = (0..n * kd / 128)
        .map(|_| half::f16::from_f32(0.01 + 0.01 * rnd().abs()).to_bits())
        .collect();
    let (qd, scd) = (DeviceBuffer::from_slice(&q)?, DeviceBuffer::from_slice(&sc)?);
    for t in [5usize, 24, 50, 130, 700] {
        let x: Vec<f32> = (0..t * kd).map(|_| rnd() * 3.0).collect();
        let xd = DeviceBuffer::from_slice(&x)?;
        let xr = DeviceBuffer::alloc(t * kd * 4)?;
        let xh = DeviceBuffer::alloc(t * kd * 2)?;
        let (o1, o2) = (DeviceBuffer::zeroed(t * n * 4)?, DeviceBuffer::zeroed(t * n * 4)?);
        let chunks = (t * kd / 128) as u32;
        k.get("hadamard128").launch(
            (chunks, 1, 1),
            (128, 1, 1),
            0,
            &s,
            &[(&xr).into(), (&xd).into(), (&signs).into(), kd.into()],
        )?;
        k.get("gemm_mls4").launch(
            (n.div_ceil(16) as u32, t.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            &s,
            &[
                (&o1).into(),
                (&xr).into(),
                (&qd).into(),
                (&scd).into(),
                t.into(),
                n.into(),
                kd.into(),
                0i32.into(),
            ],
        )?;
        k.get("hadamard128_h").launch(
            (chunks, 1, 1),
            (128, 1, 1),
            0,
            &s,
            &[(&xh).into(), (&xd).into(), (&signs).into(), kd.into()],
        )?;
        for (name, bm) in [("gemm_wmma_m32", 32usize), ("gemm_wmma_m64", 64), ("gemm_wmma", 128)] {
            o2.memset(0, &s)?;
            let args: [Arg; 9] = [
                (&o2).into(),
                (&xh).into(),
                (&qd).into(),
                (&scd).into(),
                t.into(),
                n.into(),
                kd.into(),
                0i32.into(),
                0i32.into(),
            ];
            k.get(name).launch(
                (n.div_ceil(128) as u32, t.div_ceil(bm) as u32, 1),
                (256, 1, 1),
                0,
                &s,
                &args,
            )?;
            s.synchronize()?;
            let (a, b) = (o1.download::<f32>(t * n)?, o2.download::<f32>(t * n)?);
            println!("T={t:4} {name:14} rel err {:.2e}", rel_err(&b, &a));
        }
        let xq = DeviceBuffer::alloc(t * kd)?;
        let xsc = DeviceBuffer::alloc(t * kd / 128 * 4)?;
        k.get("rot_quant_i8").launch(
            (chunks, 1, 1),
            (128, 1, 1),
            0,
            &s,
            &[(&xq).into(), (&xsc).into(), (&xd).into(), (&signs).into(), kd.into()],
        )?;
        // The same MLS4 weights with int4 activations: gemm_a8_impl shares one body with gemm_w4a8, so both
        // operand widths are checked against the same reference. W4A4 quantizes the activations to 4 bits, so its
        // error is expected to sit about an order above W4A8 rather than near it.
        let xq4 = DeviceBuffer::alloc(t * kd / 2)?;
        let xsc4 = DeviceBuffer::alloc(t * kd / 128 * 4)?;
        k.get("rot_quant_i4").launch(
            (chunks, 1, 1),
            (128, 1, 1),
            0,
            &s,
            &[(&xq4).into(), (&xsc4).into(), (&xd).into(), (&signs).into(), kd.into()],
        )?;
        for (name, x, xs, bm) in [
            ("gemm_w4a8_m32", &xq, &xsc, 32usize),
            ("gemm_w4a8_m64", &xq, &xsc, 64),
            ("gemm_w4a8", &xq, &xsc, 128),
            ("gemm_w4a4_m32", &xq4, &xsc4, 32),
            ("gemm_w4a4_m64", &xq4, &xsc4, 64),
            ("gemm_w4a4", &xq4, &xsc4, 128),
        ] {
            o2.memset(0, &s)?;
            let args: [Arg; 9] = [
                (&o2).into(),
                x.into(),
                xs.into(),
                (&qd).into(),
                (&scd).into(),
                t.into(),
                n.into(),
                kd.into(),
                0i32.into(),
            ];
            k.get(name).launch(
                ((n.div_ceil(128) * t.div_ceil(bm)) as u32, 1, 1),
                (256, 1, 1),
                0,
                &s,
                &args,
            )?;
            s.synchronize()?;
            let (a, b) = (o1.download::<f32>(t * n)?, o2.download::<f32>(t * n)?);
            println!("T={t:4} {name:16} rel err {:.2e}", rel_err(&b, &a));
        }
        // The grouped MoE GEMMs on one expert that holds every row: offs [0, t], one tile per BM rows. Both operand
        // widths share moe_a4_impl, so this covers the W4A8 path and the W4A4 one; the GLU epilogue is the same code
        // with a different tail.
        let offs = DeviceBuffer::from_slice(&[0i32, t as i32])?;
        for (name, x, xs, bm) in [
            ("moe_w4a8_m32", &xq, &xsc, 32usize),
            ("moe_w4a8", &xq, &xsc, 64),
            ("moe_w4a8_m128", &xq, &xsc, 128),
            ("moe_w4a4_m32", &xq4, &xsc4, 32),
            ("moe_w4a4", &xq4, &xsc4, 64),
            ("moe_w4a4_m128", &xq4, &xsc4, 128),
        ] {
            let nt = t.div_ceil(bm);
            let tv: Vec<i32> = (0..nt).flat_map(|i| [0i32, (i * bm) as i32]).collect();
            let (tiles, ntl) = (DeviceBuffer::from_slice(&tv)?, DeviceBuffer::from_slice(&[nt as i32])?);
            o2.memset(0, &s)?;
            let args: [Arg; 10] = [
                (&o2).into(),
                x.into(),
                xs.into(),
                (&qd).into(),
                (&scd).into(),
                (&offs).into(),
                (&tiles).into(),
                (&ntl).into(),
                n.into(),
                kd.into(),
            ];
            k.get(name)
                .launch(((nt * n.div_ceil(128)) as u32, 1, 1), (256, 1, 1), 0, &s, &args)?;
            s.synchronize()?;
            let (a, b) = (o1.download::<f32>(t * n)?, o2.download::<f32>(t * n)?);
            println!("T={t:4} {name:16} rel err {:.2e}", rel_err(&b, &a));
        }
    }
    // MLS2 (2-bit) GEMV/GEMM against a host reference built from the same quantizer: the kernel's own rounding is
    // the only thing under test, so the weights are generated, rotated and quantized here, then dequantized back.
    {
        use malleus_gguf::quant::{self, BLOCK, INT2_GROUP_BYTES, Int2Grid};
        let (n2, kd2) = (256usize, 1024usize);
        let signs2 = quant::hadamard_signs(malleus_gguf::quant::HADAMARD_SEED);
        let (mut q2, mut sc2, mut wdeq) = (
            vec![0u8; n2 * kd2 / 4],
            vec![0u16; n2 * kd2 / BLOCK],
            vec![0f32; n2 * kd2],
        );
        for r in 0..n2 {
            let mut row: Vec<f32> = (0..kd2).map(|_| rnd()).collect();
            quant::rotate_row(&mut row, &signs2);
            for (g, grp) in row.as_chunks::<BLOCK>().0.iter().enumerate() {
                let (bits, sc) = quant::quantize_group_int2(grp, Int2Grid::E2m1);
                let at = r * (kd2 / 4) + g * INT2_GROUP_BYTES;
                q2[at..at + INT2_GROUP_BYTES].copy_from_slice(&bits);
                sc2[r * (kd2 / BLOCK) + g] = half::f16::from_f32(sc).to_bits();
                let mut dq = [0f32; BLOCK];
                quant::dequant_int2(&bits, sc, Int2Grid::E2m1, &mut dq);
                wdeq[r * kd2 + g * BLOCK..r * kd2 + (g + 1) * BLOCK].copy_from_slice(&dq);
            }
        }
        let (qd2, scd2) = (DeviceBuffer::from_slice(&q2)?, DeviceBuffer::from_slice(&sc2)?);
        for (t, name) in [(1usize, "gemv_mls2"), (5, "gemm_mls2"), (24, "gemm_mls2")] {
            let x: Vec<f32> = (0..t * kd2).map(|_| rnd() * 3.0).collect();
            let mut xr = x.clone();
            for row in xr.chunks_mut(kd2) {
                quant::rotate_row(row, &signs2);
            }
            let xd = DeviceBuffer::from_slice(&xr)?;
            let out = DeviceBuffer::zeroed(t * n2 * 4)?;
            let grid = if t == 1 {
                (n2.div_ceil(32) as u32, 1, 1)
            } else {
                (n2.div_ceil(16) as u32, t.div_ceil(8) as u32, 1)
            };
            k.get(name).launch(
                grid,
                (256, 1, 1),
                0,
                &s,
                &[
                    (&out).into(),
                    (&xd).into(),
                    (&qd2).into(),
                    (&scd2).into(),
                    t.into(),
                    n2.into(),
                    kd2.into(),
                    0i32.into(),
                ],
            )?;
            let mut reference = vec![0f32; t * n2];
            for a in 0..t {
                for r in 0..n2 {
                    reference[a * n2 + r] = (0..kd2).map(|kk| xr[a * kd2 + kk] * wdeq[r * kd2 + kk]).sum();
                }
            }
            let got = out.download::<f32>(t * n2)?;
            println!("T={t:4} {name:16} rel err {:.2e}", rel_err(&got, &reference));
            assert!(
                rel_err(&got, &reference) < 1e-3,
                "{name} disagree with the host reference"
            );
        }
        // The grouped W2A8 prefill kernel on one expert that owns every row, against the same host reference with
        // the activation quantized exactly as the kernel sees it.
        for (t, bm) in [(5usize, 64usize), (24, 64), (130, 64), (130, 128)] {
            let x: Vec<f32> = (0..t * kd2).map(|_| rnd() * 3.0).collect();
            let xd = DeviceBuffer::from_slice(&x)?;
            let (xq, xsc) = (DeviceBuffer::zeroed(t * kd2)?, DeviceBuffer::zeroed(t * kd2 / 128 * 4)?);
            k.get("rot_quant_i8").launch(
                ((t * kd2 / 128) as u32, 1, 1),
                (128, 1, 1),
                0,
                &s,
                &[(&xq).into(), (&xsc).into(), (&xd).into(), (&signs).into(), kd2.into()],
            )?;
            let nt = t.div_ceil(bm);
            let tv: Vec<i32> = (0..nt).flat_map(|i| [0i32, (i * bm) as i32]).collect();
            let (tiles, ntl) = (DeviceBuffer::from_slice(&tv)?, DeviceBuffer::from_slice(&[nt as i32])?);
            let offs = DeviceBuffer::from_slice(&[0i32, t as i32])?;
            let out = DeviceBuffer::zeroed(t * n2 * 4)?;
            let args: [Arg; 10] = [
                (&out).into(),
                (&xq).into(),
                (&xsc).into(),
                (&qd2).into(),
                (&scd2).into(),
                (&offs).into(),
                (&tiles).into(),
                (&ntl).into(),
                n2.into(),
                kd2.into(),
            ];
            k.get(if bm == 128 { "moe_w2a8_m128" } else { "moe_w2a8" }).launch(
                ((nt * n2.div_ceil(128)) as u32, 1, 1),
                (256, 1, 1),
                0,
                &s,
                &args,
            )?;
            let xi: Vec<i8> = xq.download(t * kd2)?;
            let xs: Vec<f32> = xsc.download(t * kd2 / 128)?;
            let mut reference = vec![0f32; t * n2];
            for a in 0..t {
                for r in 0..n2 {
                    reference[a * n2 + r] = (0..kd2)
                        .map(|kk| xi[a * kd2 + kk] as f32 * xs[a * (kd2 / 128) + kk / 128] * wdeq[r * kd2 + kk])
                        .sum();
                }
            }
            let got = out.download::<f32>(t * n2)?;
            let err = rel_err(&got, &reference);
            println!("T={t:4} moe_w2a8(bm={bm:3}) rel err {err:.2e}");
            assert!(err < 1e-3, "moe_w2a8 disagrees with the host reference");
        }
    }
    // Expert bands (#344): six experts stored as MLS4 [0, 2), MLS3 [2, 4) and MLS2 [4, 6), each band in its own
    // buffer. Each band kernel runs over every tile; it must match the host reference on its experts' rows and leave
    // the other rows untouched.
    {
        use malleus_gguf::quant::{self, BLOCK, Int2Grid};
        let (n, kd, ne) = (256usize, 1024usize, 6usize);
        let rows_of = [3usize, 70, 0, 130, 5, 40];
        let mut offs_v = vec![0i32];
        for r in rows_of {
            offs_v.push(offs_v.last().unwrap() + r as i32);
        }
        let p = *offs_v.last().unwrap() as usize;
        let signs3 = quant::hadamard_signs(quant::HADAMARD_SEED);
        let bits_of = |e: usize| [4usize, 4, 3, 3, 2, 2][e];
        let rb = |b: usize| kd * b / 8;
        let mut wdeq = vec![0f32; ne * n * kd];
        let mut qe: Vec<Vec<u8>> = vec![];
        let mut se: Vec<Vec<u16>> = vec![];
        for e in 0..ne {
            let b = bits_of(e);
            let (mut q, mut sc) = (vec![0u8; n * rb(b)], vec![0u16; n * kd / BLOCK]);
            for r in 0..n {
                let mut row: Vec<f32> = (0..kd).map(|_| rnd()).collect();
                quant::rotate_row(&mut row, &signs3);
                for (g, grp) in row.as_chunks::<BLOCK>().0.iter().enumerate() {
                    let gb = BLOCK * b / 8;
                    let at = r * rb(b) + g * gb;
                    let mut dq = [0f32; BLOCK];
                    let s = match b {
                        4 => {
                            let (bits, s) = quant::quantize_group_int4(grp);
                            q[at..at + gb].copy_from_slice(&bits);
                            quant::dequant_int4(&bits, s, &mut dq);
                            s
                        }
                        3 => {
                            let (bits, s) = quant::quantize_group_int3(grp);
                            q[at..at + gb].copy_from_slice(&bits);
                            quant::dequant_int3(&bits, s, &mut dq);
                            s
                        }
                        _ => {
                            let (bits, s) = quant::quantize_group_int2(grp, Int2Grid::E2m1);
                            q[at..at + gb].copy_from_slice(&bits);
                            quant::dequant_int2(&bits, s, Int2Grid::E2m1, &mut dq);
                            s
                        }
                    };
                    // The kernels read the fp16 scale: the reference uses the same rounded value.
                    let s16 = half::f16::from_f32(s);
                    let k = s16.to_f32() / s;
                    sc[r * (kd / BLOCK) + g] = s16.to_bits();
                    let w = &mut wdeq[(e * n + r) * kd + g * BLOCK..(e * n + r) * kd + (g + 1) * BLOCK];
                    for (o, d) in w.iter_mut().zip(dq) {
                        *o = d * k;
                    }
                }
            }
            qe.push(q);
            se.push(sc);
        }
        let x: Vec<f32> = (0..p * kd).map(|_| rnd() * 3.0).collect();
        let xd = DeviceBuffer::from_slice(&x)?;
        let (xq, xsc) = (DeviceBuffer::zeroed(p * kd)?, DeviceBuffer::zeroed(p * kd / 128 * 4)?);
        k.get("rot_quant_i8").launch(
            ((p * kd / 128) as u32, 1, 1),
            (128, 1, 1),
            0,
            &s,
            &[(&xq).into(), (&xsc).into(), (&xd).into(), (&signs).into(), kd.into()],
        )?;
        let xi: Vec<i8> = xq.download(p * kd)?;
        let xs: Vec<f32> = xsc.download(p * kd / 128)?;
        let owner = |row: usize| (0..ne).find(|&e| row < offs_v[e + 1] as usize).unwrap();
        let mut reference = vec![0f32; p * n];
        for a in 0..p {
            let e = owner(a);
            for r in 0..n {
                reference[a * n + r] = (0..kd)
                    .map(|kk| xi[a * kd + kk] as f32 * xs[a * (kd / 128) + kk / 128] * wdeq[(e * n + r) * kd + kk])
                    .sum();
            }
        }
        let offs = DeviceBuffer::from_slice(&offs_v)?;
        for (bm, suffix) in [(64usize, ""), (32, "_m32"), (128, "_m128")] {
            let mut tv = vec![];
            for (e, &rows) in rows_of.iter().enumerate() {
                for r0 in (0..rows).step_by(bm) {
                    tv.extend([e as i32, r0 as i32]);
                }
            }
            let nt = tv.len() / 2;
            let (tiles, ntl) = (DeviceBuffer::from_slice(&tv)?, DeviceBuffer::from_slice(&[nt as i32])?);
            for (lo, hi, b) in [(0usize, 2usize, 4usize), (2, 4, 3), (4, 6, 2)] {
                let q: Vec<u8> = qe[lo..hi].concat();
                let sc: Vec<u16> = se[lo..hi].concat();
                let (qd, scd) = (DeviceBuffer::from_slice(&q)?, DeviceBuffer::from_slice(&sc)?);
                let out = DeviceBuffer::zeroed(p * n * 4)?;
                let name = format!("moe_w{b}a8{suffix}_band");
                k.get(&name).launch(
                    ((nt * n.div_ceil(128)) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &s,
                    &[
                        (&out).into(),
                        (&xq).into(),
                        (&xsc).into(),
                        (&qd).into(),
                        (&scd).into(),
                        (&offs).into(),
                        (&tiles).into(),
                        (&ntl).into(),
                        n.into(),
                        kd.into(),
                        (lo as i32).into(),
                        (hi as i32).into(),
                    ],
                )?;
                let got = out.download::<f32>(p * n)?;
                let (r0, r1) = (offs_v[lo] as usize * n, offs_v[hi] as usize * n);
                let err = rel_err(&got[r0..r1], &reference[r0..r1]);
                let stray = got[..r0].iter().chain(&got[r1..]).filter(|v| **v != 0.0).count();
                println!("P={p:4} {name:20} rel err {err:.2e}, {stray} values outside the band");
                assert!(err < 1e-3 && stray == 0, "{name} disagrees with the host reference");
            }
        }
        // The decode/verify GEMVs of the same bands on rotated fp32 rows: a tile of up to 6 rows per expert, the
        // pairs in expert order. A verify row (grp) must equal the single-row step (grp1) bit for bit.
        let rows_v = [1usize, 3, 0, 6, 2, 5];
        let mut offv = vec![0i32];
        for r in rows_v {
            offv.push(offv.last().unwrap() + r as i32);
        }
        let pv = *offv.last().unwrap() as usize;
        let xr: Vec<f32> = (0..pv * kd)
            .map(|_| rnd() * 3.0)
            .collect::<Vec<_>>()
            .chunks(kd)
            .flat_map(|r| {
                let mut r = r.to_vec();
                quant::rotate_row(&mut r, &signs3);
                r
            })
            .collect();
        let xrd = DeviceBuffer::from_slice(&xr)?;
        let tv: Vec<i32> = (0..ne).filter(|&e| rows_v[e] > 0).flat_map(|e| [e as i32, 0]).collect();
        let nt = tv.len() / 2;
        let (tiles, ntl) = (DeviceBuffer::from_slice(&tv)?, DeviceBuffer::from_slice(&[nt as i32])?);
        let (offd, perm) = (
            DeviceBuffer::from_slice(&offv)?,
            DeviceBuffer::from_slice(&(0..pv as i32).collect::<Vec<_>>())?,
        );
        let ownv = |row: usize| (0..ne).find(|&e| row < offv[e + 1] as usize).unwrap();
        let mut refv = vec![0f32; pv * n];
        for a in 0..pv {
            let e = ownv(a);
            for r in 0..n {
                refv[a * n + r] = (0..kd).map(|kk| xr[a * kd + kk] * wdeq[(e * n + r) * kd + kk]).sum();
            }
        }
        for (lo, hi, b) in [(0usize, 2usize, 4usize), (2, 4, 3), (4, 6, 2)] {
            let q: Vec<u8> = qe[lo..hi].concat();
            let sc: Vec<u16> = se[lo..hi].concat();
            let (qd, scd) = (DeviceBuffer::from_slice(&q)?, DeviceBuffer::from_slice(&sc)?);
            let mut outs = vec![];
            for (kind, one) in [("gu", ""), ("gu", "1"), ("dn", "")] {
                let out = DeviceBuffer::zeroed(pv * n * 4)?;
                let mut a: Vec<Arg> = vec![
                    (&out).into(),
                    (&xrd).into(),
                    (&qd).into(),
                    (&scd).into(),
                    (&offd).into(),
                    (&perm).into(),
                    (&tiles).into(),
                    (&ntl).into(),
                ];
                if kind == "gu" {
                    a.push(1i32.into());
                }
                a.extend::<[Arg; 4]>([n.into(), kd.into(), (lo as i32).into(), (hi as i32).into()]);
                let name = format!("moe_{kind}_grp{one}_w{b}");
                k.get(&name)
                    .launch((n.div_ceil(32) as u32, nt as u32, 1), (256, 1, 1), 0, &s, &a)?;
                outs.push((name, out.download::<f32>(pv * n)?));
            }
            let (r0, r1) = (offv[lo] as usize * n, offv[hi] as usize * n);
            for (name, got) in [&outs[0], &outs[2]] {
                let err = rel_err(&got[r0..r1], &refv[r0..r1]);
                println!("P={pv:4} {name:20} rel err {err:.2e}");
                assert!(err < 1e-3, "{name} disagrees with the host reference");
            }
            // grp1 computes the first row of each expert's tile: it must be the verify's row exactly.
            for e in lo..hi {
                if rows_v[e] == 0 {
                    continue;
                }
                let at = offv[e] as usize * n;
                assert!(
                    outs[0].1[at..at + n] == outs[1].1[at..at + n],
                    "{} and {} differ on expert {e}'s first row",
                    outs[0].0,
                    outs[1].0
                );
            }
            println!("        {} == {} on every expert's first row", outs[1].0, outs[0].0);
        }
    }
    // The one-wave rotation + quantizer must produce the same bytes as the 128-thread shared-memory one, which is
    // the reference the converter's host rotation agrees with: same arithmetic, same order, so the bytes are equal
    // rather than close.
    {
        let (rows, kw) = (8usize, 1024usize);
        let x: Vec<f32> = (0..rows * kw).map(|_| rnd() * 3.0).collect();
        let xd = DeviceBuffer::from_slice(&x)?;
        let chunks = (rows * kw / 128) as u32;
        for (old, new, i4) in [
            ("rot_quant_i8", "rot_quant_i8_w", false),
            ("rot_quant_i4", "rot_quant_i4_w", true),
        ] {
            let nb = if i4 { rows * kw / 2 } else { rows * kw };
            let (qa, qb) = (DeviceBuffer::zeroed(nb)?, DeviceBuffer::zeroed(nb)?);
            let (sa, sb) = (
                DeviceBuffer::zeroed(chunks as usize * 4)?,
                DeviceBuffer::zeroed(chunks as usize * 4)?,
            );
            for (name, q, sc, block) in [(old, &qa, &sa, 128u32), (new, &qb, &sb, 32)] {
                k.get(name).launch(
                    (chunks, 1, 1),
                    (block, 1, 1),
                    0,
                    &s,
                    &[q.into(), sc.into(), (&xd).into(), (&signs).into(), kw.into()],
                )?;
            }
            s.synchronize()?;
            let (a, b) = (qa.download::<u8>(nb)?, qb.download::<u8>(nb)?);
            let (fa, fb) = (
                sa.download::<f32>(chunks as usize)?,
                sb.download::<f32>(chunks as usize)?,
            );
            let diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            let sdiff = fa.iter().zip(&fb).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            println!("{new:16} vs {old:12} bytes diff {diff} / {nb}, scale diff {sdiff} / {chunks}");
            assert_eq!((diff, sdiff), (0, 0), "{new} must match {old} byte for byte");
        }
    }
    // ---- Inkling-2 (issue #62): the short convolution, the per-head transforms, the relative bias and the
    // attention, each against a replica of the reference arithmetic on the host.
    {
        let (t, c, heads, dim) = (6usize, 256usize, 2usize, 128usize);
        let x: Vec<f32> = (0..t * c).map(|_| rnd()).collect();
        let w: Vec<u16> = (0..c * 4)
            .map(|_| half::bf16::from_f32(rnd() * 0.1).to_bits())
            .collect();
        let past: Vec<f32> = (0..3 * c).map(|_| rnd()).collect();
        let xd = DeviceBuffer::from_slice(&x)?;
        let wd = DeviceBuffer::from_slice(&w)?;
        let pd = DeviceBuffer::from_slice(&past)?;
        let yd = DeviceBuffer::zeroed(t * c * 4)?;
        k.get("inkling2_sconv").launch(
            ((t * c).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            &s,
            &[
                (&yd).into(),
                (&xd).into(),
                (&wd).into(),
                Arg::U64(0),
                (&pd).into(),
                t.into(),
                c.into(),
                heads.into(),
                (5.0f32.sqrt()).into(),
            ],
        )?;
        s.synchronize()?;
        let got = yd.download::<f32>(t * c)?;
        let mut want = vec![0f32; t * c];
        for tt in 0..t {
            for cc in 0..c {
                let mut acc = 0f32;
                for lag in 0..4 {
                    let pp = tt as isize - lag as isize;
                    let vv = if pp >= 0 {
                        x[pp as usize * c + cc]
                    } else {
                        past[(pp + 3) as usize * c + cc]
                    };
                    acc += half::bf16::from_bits(w[cc * 4 + (3 - lag)]).to_f32() * vv;
                }
                want[tt * c + cc] = (x[tt * c + cc] + acc) / 5.0f32.sqrt();
            }
        }
        println!("inkling2_sconv     rel err {:.2e}", rel_err(&want, &got));
        // `dim` 16 is the relative-bias stream: narrower than the block, the case the shared-memory reduction used
        // to read past.
        for dim in [dim, 16usize] {
            for (name, scaled, tau) in [("inkling2_l2_clip", true, true), ("inkling2_l2_clip", true, false)] {
                let rows = t * heads;
                let xa: Vec<f32> = (0..rows * dim).map(|_| rnd() * 4.0).collect();
                let sc: Vec<f32> = (0..heads * dim).map(|_| 1.0 + 0.2 * rnd()).collect();
                let ta: Vec<f32> = (0..t).map(|_| 1.0 + 0.1 * rnd().abs()).collect();
                let xad = DeviceBuffer::from_slice(&xa)?;
                let scd = DeviceBuffer::from_slice(&sc)?;
                let tad = DeviceBuffer::from_slice(&ta)?;
                let yo = DeviceBuffer::zeroed(rows * dim * 4)?;
                let thr = 8.0f32;
                let tau_arg: Arg = if tau { (&tad).into() } else { Arg::U64(0) };
                k.get(name).launch(
                    (rows as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    &s,
                    &[
                        (&yo).into(),
                        (&xad).into(),
                        (&scd).into(),
                        tau_arg,
                        t.into(),
                        heads.into(),
                        dim.into(),
                        thr.into(),
                    ],
                )?;
                s.synchronize()?;
                let got = yo.download::<f32>(rows * dim)?;
                let mut want = vec![0f32; rows * dim];
                for r in 0..rows {
                    let v: Vec<f32> = (0..dim).map(|i| xa[r * dim + i] * sc[(r % heads) * dim + i]).collect();
                    let norm = v.iter().map(|q| q * q).sum::<f32>().sqrt();
                    let kk = (thr / (norm + 1e-6)).min(1.0) * if tau { ta[r / heads] } else { 1.0 };
                    for i in 0..dim {
                        want[r * dim + i] = v[i] * kk;
                    }
                }
                println!(
                    "{name:18} tau={tau:<5} dim={dim:3} rel err {:.2e} (scaled={scaled})",
                    rel_err(&want, &got)
                );
            }
        }
        let rows = t * heads;
        let xa: Vec<f32> = (0..rows * dim).map(|_| rnd() * 3.0).collect();
        let xad = DeviceBuffer::from_slice(&xa)?;
        let yo = DeviceBuffer::zeroed(rows * dim * 4)?;
        k.get("inkling2_rms_unnorm").launch(
            (rows as u32, 1, 1),
            (128, 1, 1),
            0,
            &s,
            &[(&yo).into(), (&xad).into(), rows.into(), dim.into(), 1e-6f32.into()],
        )?;
        s.synchronize()?;
        let got = yo.download::<f32>(rows * dim)?;
        let mut want = vec![0f32; rows * dim];
        for r in 0..rows {
            let ms = (0..dim).map(|i| xa[r * dim + i] * xa[r * dim + i]).sum::<f32>() / dim as f32;
            for i in 0..dim {
                want[r * dim + i] = xa[r * dim + i] / (ms + 1e-6).sqrt();
            }
        }
        println!("inkling2_rms_unnorm rel err {:.2e}", rel_err(&want, &got));
        // The same with a width below the block: the relative-bias-shaped case.
        let (rw, dw) = (rows, 16usize);
        let xw: Vec<f32> = (0..rw * dw).map(|_| rnd() * 3.0).collect();
        let xwd = DeviceBuffer::from_slice(&xw)?;
        let yw = DeviceBuffer::zeroed(rw * dw * 4)?;
        k.get("inkling2_rms_unnorm").launch(
            (rw as u32, 1, 1),
            (128, 1, 1),
            0,
            &s,
            &[(&yw).into(), (&xwd).into(), rw.into(), dw.into(), 1e-6f32.into()],
        )?;
        s.synchronize()?;
        let got = yw.download::<f32>(rw * dw)?;
        let mut want = vec![0f32; rw * dw];
        for r in 0..rw {
            let ms = (0..dw).map(|i| xw[r * dw + i] * xw[r * dw + i]).sum::<f32>() / dw as f32;
            for i in 0..dw {
                want[r * dw + i] = xw[r * dw + i] / (ms + 1e-6).sqrt();
            }
        }
        println!("inkling2_rms_unnorm dim=16 rel err {:.2e}", rel_err(&want, &got));
        // Relative bias and attention: one sliding-shaped case with a whole window.
        // Relative bias and attention: the bias is computed inside the attention now, from `rel` and `proj`.
        let (t2, h2, nkv2, drel, extent) = (5usize, 2usize, 1usize, 4usize, 3usize);
        let rel: Vec<f32> = (0..t2 * h2 * drel).map(|_| rnd()).collect();
        let proj: Vec<f32> = (0..drel * extent).map(|_| rnd()).collect();
        let reld = DeviceBuffer::from_slice(&rel)?;
        let projd = DeviceBuffer::from_slice(&proj)?;
        // What the replica below expects the bias to be, for the assertions.
        let mut bias = vec![0f32; h2 * t2 * t2];
        for hh in 0..h2 {
            for qq in 0..t2 {
                for ss in 0..t2 {
                    let d = qq as isize - ss as isize;
                    if d >= 0 && (d as usize) < extent {
                        let mut acc = 0f32;
                        for i in 0..drel {
                            acc += rel[(qq * h2 + hh) * drel + i] * proj[i * extent + d as usize];
                        }
                        bias[(hh * t2 + qq) * t2 + ss] = acc;
                    }
                }
            }
        }
        let qa: Vec<f32> = (0..t2 * h2 * dim).map(|_| rnd()).collect();
        let ka: Vec<f32> = (0..t2 * nkv2 * dim).map(|_| rnd()).collect();
        let va: Vec<f32> = (0..t2 * nkv2 * dim).map(|_| rnd()).collect();
        let ga: Vec<f32> = (0..t2 * h2 * dim).map(|_| rnd() * 3.0).collect();
        let sa: Vec<f32> = (0..t2 * h2).map(|_| rnd()).collect();
        let (qad, kad, vad, gad, sad) = (
            DeviceBuffer::from_slice(&qa)?,
            DeviceBuffer::from_slice(&ka)?,
            DeviceBuffer::from_slice(&va)?,
            DeviceBuffer::from_slice(&ga)?,
            DeviceBuffer::from_slice(&sa)?,
        );
        let oa = DeviceBuffer::zeroed(t2 * h2 * dim * 4)?;
        let scale = 1.0f32 / (dim as f32).sqrt();
        k.get("inkling2_attn").launch(
            ((t2.div_ceil(16) * h2) as u32, 1, 1),
            (128, 1, 1),
            0,
            &s,
            &[
                (&oa).into(),
                (&qad).into(),
                (&kad).into(),
                (&vad).into(),
                (&reld).into(),
                (&projd).into(),
                (&sad).into(),
                (&gad).into(),
                t2.into(),
                h2.into(),
                nkv2.into(),
                dim.into(),
                drel.into(),
                extent.into(),
                0.into(),
                scale.into(),
            ],
        )?;
        s.synchronize()?;
        let got = oa.download::<f32>(t2 * h2 * dim)?;
        let mut want = vec![0f32; t2 * h2 * dim];
        for tt in 0..t2 {
            for hh in 0..h2 {
                let kh = hh / (h2 / nkv2);
                let mut sc = vec![0f32; tt + 1];
                let mut mx = sa[tt * h2 + hh];
                for ss in 0..=tt {
                    let mut acc = 0f32;
                    for i in 0..dim {
                        acc += qa[(tt * h2 + hh) * dim + i] * ka[(ss * nkv2 + kh) * dim + i];
                    }
                    sc[ss] = acc * scale + bias[(hh * t2 + tt) * t2 + ss];
                    mx = mx.max(sc[ss]);
                }
                let sum: f32 = sc.iter().map(|v| (v - mx).exp()).sum::<f32>() + (sa[tt * h2 + hh] - mx).exp();
                for i in 0..dim {
                    let mut acc = 0f32;
                    for ss in 0..=tt {
                        acc += (sc[ss] - mx).exp() / sum * va[(ss * nkv2 + kh) * dim + i];
                    }
                    let g = ga[(tt * h2 + hh) * dim + i];
                    want[(tt * h2 + hh) * dim + i] = acc / (1.0 + (-g).exp());
                }
            }
        }
        println!("inkling2_attn      rel err {:.2e}", rel_err(&want, &got));
        // The same with a sliding window and two KV heads: the block is four query rows, so partial tiles, the
        // window's per-row start and the causal mask inside a chunk all have to hold.
        let (t3, h3, nkv3, w3) = (7usize, 4usize, 2usize, 3usize);
        let q3: Vec<f32> = (0..t3 * h3 * dim).map(|_| rnd()).collect();
        let k3: Vec<f32> = (0..t3 * nkv3 * dim).map(|_| rnd()).collect();
        let v3: Vec<f32> = (0..t3 * nkv3 * dim).map(|_| rnd()).collect();
        let g3: Vec<f32> = (0..t3 * h3 * dim).map(|_| rnd() * 3.0).collect();
        let s3: Vec<f32> = (0..t3 * h3).map(|_| rnd()).collect();
        let (drel3, extent3) = (4usize, 5usize);
        let rel3: Vec<f32> = (0..t3 * h3 * drel3).map(|_| rnd()).collect();
        let proj3: Vec<f32> = (0..drel3 * extent3).map(|_| rnd()).collect();
        let rel3d = DeviceBuffer::from_slice(&rel3)?;
        let proj3d = DeviceBuffer::from_slice(&proj3)?;
        // The bias the replica expects for every (row, key) of the windowed case.
        let bias3: Vec<f32> = (0..h3 * t3 * t3)
            .map(|e| {
                let (hh, qq, ss) = (e / (t3 * t3), (e / t3) % t3, e % t3);
                let d = qq as isize - ss as isize;
                if d >= 0 && (d as usize) < extent3 {
                    (0..drel3)
                        .map(|i| rel3[(qq * h3 + hh) * drel3 + i] * proj3[i * extent3 + d as usize])
                        .sum()
                } else {
                    0f32
                }
            })
            .collect();
        let (q3d, k3d, v3d, g3d, s3d) = (
            DeviceBuffer::from_slice(&q3)?,
            DeviceBuffer::from_slice(&k3)?,
            DeviceBuffer::from_slice(&v3)?,
            DeviceBuffer::from_slice(&g3)?,
            DeviceBuffer::from_slice(&s3)?,
        );
        let o3 = DeviceBuffer::zeroed(t3 * h3 * dim * 4)?;
        k.get("inkling2_attn").launch(
            ((t3.div_ceil(16) * h3) as u32, 1, 1),
            (128, 1, 1),
            0,
            &s,
            &[
                (&o3).into(),
                (&q3d).into(),
                (&k3d).into(),
                (&v3d).into(),
                (&rel3d).into(),
                (&proj3d).into(),
                (&s3d).into(),
                (&g3d).into(),
                t3.into(),
                h3.into(),
                nkv3.into(),
                dim.into(),
                drel3.into(),
                extent3.into(),
                w3.into(),
                scale.into(),
            ],
        )?;
        s.synchronize()?;
        let got3 = o3.download::<f32>(t3 * h3 * dim)?;
        let mut want3 = vec![0f32; t3 * h3 * dim];
        for tt in 0..t3 {
            let w0 = (tt + 1).saturating_sub(w3);
            for hh in 0..h3 {
                let kh = hh / (h3 / nkv3);
                let sc: Vec<f32> = (w0..=tt)
                    .map(|ss| {
                        let mut acc = 0f32;
                        for i in 0..dim {
                            acc += q3[(tt * h3 + hh) * dim + i] * k3[(ss * nkv3 + kh) * dim + i];
                        }
                        acc * scale + bias3[(hh * t3 + tt) * t3 + ss]
                    })
                    .collect();
                let mx = sc.iter().copied().fold(s3[tt * h3 + hh], f32::max);
                let sum: f32 = sc.iter().map(|x| (x - mx).exp()).sum::<f32>() + (s3[tt * h3 + hh] - mx).exp();
                for i in 0..dim {
                    let mut acc = 0f32;
                    for (j, ss) in (w0..=tt).enumerate() {
                        acc += (sc[j] - mx).exp() / sum * v3[(ss * nkv3 + kh) * dim + i];
                    }
                    let g = g3[(tt * h3 + hh) * dim + i];
                    want3[(tt * h3 + hh) * dim + i] = acc / (1.0 + (-g).exp());
                }
            }
        }
        println!("inkling2_attn win  rel err {:.2e}", rel_err(&want3, &got3));
        // Attention residual: 4 states, 3 queries, 2304 wide, at 2 positions.
        let (tr, nr, hd, nqr) = (2usize, 4usize, 2304usize, 3usize);
        let xr: Vec<f32> = (0..tr * nr * hd).map(|_| rnd()).collect();
        let qr: Vec<f32> = (0..nqr * hd).map(|_| rnd()).collect();
        let (xrd, qrd) = (DeviceBuffer::from_slice(&xr)?, DeviceBuffer::from_slice(&qr)?);
        let ord = DeviceBuffer::zeroed(tr * nqr * hd * 4)?;
        k.get("inkling2_attn_res").launch(
            ((tr * nqr) as u32, 1, 1),
            (256, 1, 1),
            0,
            &s,
            &[
                (&ord).into(),
                (&qrd).into(),
                (&xrd).into(),
                tr.into(),
                nr.into(),
                hd.into(),
                nqr.into(),
                1e-6f32.into(),
            ],
        )?;
        s.synchronize()?;
        let got = ord.download::<f32>(tr * nqr * hd)?;
        let mut want = vec![0f32; tr * nqr * hd];
        for tt in 0..tr {
            for qi in 0..nqr {
                let mut sc = vec![0f32; nr];
                let mut fac = vec![0f32; nr];
                for j in 0..nr {
                    let row = &xr[(j * tr + tt) * hd..(j * tr + tt + 1) * hd];
                    let ms = row.iter().map(|v| v * v).sum::<f32>() / hd as f32;
                    fac[j] = 1.0 / (ms + 1e-6).sqrt();
                    sc[j] = row
                        .iter()
                        .zip(&qr[qi * hd..(qi + 1) * hd])
                        .map(|(v, qv)| v * fac[j] * qv)
                        .sum::<f32>()
                        / (hd as f32).sqrt();
                }
                let mx = sc.iter().cloned().fold(f32::MIN, f32::max);
                let sum: f32 = sc.iter().map(|v| (v - mx).exp()).sum();
                for i in 0..hd {
                    let mut acc = 0f32;
                    for j in 0..nr {
                        acc += (sc[j] - mx).exp() / sum * xr[(j * tr + tt) * hd + i] * fac[j];
                    }
                    want[(tt * nqr + qi) * hd + i] = acc;
                }
            }
        }
        println!("inkling2_attn_res  rel err {:.2e}", rel_err(&want, &got));
        // The decode path's three kernels against the same arithmetic at one token.
        let pdc = DeviceBuffer::from_slice(&past)?;
        let ydc = DeviceBuffer::zeroed(c * 4)?;
        let x1 = DeviceBuffer::from_slice(&x[..c])?;
        k.get("inkling2_sconv_dec").launch(
            (c.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            &s,
            &[
                (&ydc).into(),
                (&x1).into(),
                (&wd).into(),
                Arg::U64(0),
                (&pdc).into(),
                c.into(),
                heads.into(),
                (5.0f32.sqrt()).into(),
            ],
        )?;
        s.synchronize()?;
        let got = ydc.download::<f32>(c)?;
        let gotp = pdc.download::<f32>(3 * c)?;
        let mut want = vec![0f32; c];
        for cc in 0..c {
            let mut acc = 0f32;
            for lag in 0..4 {
                let vv = if lag == 0 { x[cc] } else { past[(3 - lag) * c + cc] };
                acc += half::bf16::from_bits(w[cc * 4 + (3 - lag)]).to_f32() * vv;
            }
            want[cc] = (x[cc] + acc) / 5.0f32.sqrt();
        }
        let mut wantp = past.clone();
        for cc in 0..c {
            wantp[cc] = past[c + cc];
            wantp[c + cc] = past[2 * c + cc];
            wantp[2 * c + cc] = x[cc];
        }
        println!(
            "inkling2_sconv_dec rel err {:.2e}, history rel err {:.2e}",
            rel_err(&want, &got),
            rel_err(&wantp, &gotp)
        );
        // The relative-bias tile: for every head and every distance inside `extent`, the `drel` taps of `rel`
        // against that column of `proj`. This kernel used to produce `[heads, nk]` for one query (bias, rel, proj,
        // pos, k0, nk, heads, d_rel, extent); #158 made it `[heads, extent]`, and this check still launched it with
        // the old argument list: the three extra arguments were ignored, so the kernel ran with heads=pos, d_rel=k0
        // and extent=nk (a 129 % error here) and wrote its tile past a buffer sized for `[heads, nk]`.
        let (k0b, nkb) = (1usize, 4usize);
        let relb: Vec<f32> = (0..h2 * drel).map(|_| rnd()).collect();
        let relbd = DeviceBuffer::from_slice(&relb)?;
        let biasd = DeviceBuffer::zeroed(h2 * extent * 4)?;
        k.get("inkling2_rel_bias_dec").launch(
            ((h2 * extent).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            &s,
            &[
                (&biasd).into(),
                (&relbd).into(),
                (&projd).into(),
                h2.into(),
                drel.into(),
                extent.into(),
            ],
        )?;
        s.synchronize()?;
        let biast = biasd.download::<f32>(h2 * extent)?;
        let mut wantb = vec![0f32; h2 * extent];
        for hh in 0..h2 {
            for d in 0..extent {
                wantb[hh * extent + d] = (0..drel).map(|i| relb[hh * drel + i] * proj[i * extent + d]).sum();
            }
        }
        println!("inkling2_rel_bias_dec rel err {:.2e}", rel_err(&wantb, &biast));
        // One query per head over the `nkb` keys from row `k0b`, the last of them at the query's own position, with
        // the bias tile above. The cache is int8 with one scale per (position, KV head) since #131: this check still
        // launched the fp16 signature (out, q, k, v, bias, sink, gate, k0, nk, heads, nkv, dim, ring, scale) against
        // a kernel that takes (out, q, k, ksc, v, vsc, bias, sink, gate, k0, nk, heads, nkv, dim, ring, extent,
        // scale) — so `nk` arrived holding the address of the sink buffer and the kernel walked off the cache.
        let per_kv: Vec<f32> = (0..(k0b + nkb) * nkv2).map(|_| 1.0 / 127.0).collect();
        let quant = |x: f32, sc: f32| (x / sc).round().clamp(-127.0, 127.0) as i8;
        let row_scale = |e: usize| per_kv[(e / (nkv2 * dim)) * nkv2 + (e / dim) % nkv2];
        let ki: Vec<i8> = (0..(k0b + nkb) * nkv2 * dim)
            .map(|e| quant(ka[e], row_scale(e)))
            .collect();
        let vi: Vec<i8> = (0..(k0b + nkb) * nkv2 * dim)
            .map(|e| quant(va[e], row_scale(e)))
            .collect();
        let (kid, vid) = (DeviceBuffer::from_slice(&ki)?, DeviceBuffer::from_slice(&vi)?);
        let kvsc = DeviceBuffer::from_slice(&per_kv)?;
        let od = DeviceBuffer::zeroed(h2 * dim * 4)?;
        k.get("inkling2_attn_dec").launch(
            (h2 as u32, 1, 1),
            (256, 1, 1),
            0,
            &s,
            &[
                (&od).into(),
                (&qad).into(),
                (&kid).into(),
                (&kvsc).into(),
                (&vid).into(),
                (&kvsc).into(),
                (&biasd).into(),
                (&sad).into(),
                (&gad).into(),
                k0b.into(),
                nkb.into(),
                h2.into(),
                nkv2.into(),
                dim.into(),
                // No ring: the cache of this check is linear, so position `p` is row `p`.
                0i32.into(),
                extent.into(),
                scale.into(),
            ],
        )?;
        s.synchronize()?;
        let got = od.download::<f32>(h2 * dim)?;
        let mut want = vec![0f32; h2 * dim];
        for hh in 0..h2 {
            let kh = hh / (h2 / nkv2);
            // The distance counts back from the last key of the slice, and the tile is zero past `extent`.
            let sc: Vec<f32> = (0..nkb)
                .map(|at| {
                    let row = k0b + at;
                    let ks = per_kv[row * nkv2 + kh];
                    let dot: f32 = (0..dim)
                        .map(|i| qa[hh * dim + i] * ki[(row * nkv2 + kh) * dim + i] as f32 * ks)
                        .sum();
                    let dpos = nkb - 1 - at;
                    dot * scale + if dpos < extent { wantb[hh * extent + dpos] } else { 0.0 }
                })
                .collect();
            // The sink is one more split of weight exp(sink - max) with a zero output.
            let mx = sc.iter().copied().fold(sa[hh], f32::max);
            let sum: f32 = sc.iter().map(|v| (v - mx).exp()).sum::<f32>() + (sa[hh] - mx).exp();
            for i in 0..dim {
                let mut acc = 0f32;
                for (at, sc_at) in sc.iter().enumerate() {
                    let row = k0b + at;
                    let vs = per_kv[row * nkv2 + kh];
                    acc += (sc_at - mx).exp() / sum * (vi[(row * nkv2 + kh) * dim + i] as f32 * vs);
                }
                let g = ga[hh * dim + i];
                want[hh * dim + i] = acc / (1.0 + (-g).exp());
            }
        }
        println!("inkling2_attn_dec  rel err {:.2e}", rel_err(&want, &got));
        // Router and expert activation.
        let (er, topk, rs) = (128usize, 8usize, 8.0f32);
        let lg: Vec<f32> = (0..t * er).map(|_| rnd() * 3.0).collect();
        let bs: Vec<f32> = (0..er).map(|_| rnd() * 0.1).collect();
        let (lgd, bsd) = (DeviceBuffer::from_slice(&lg)?, DeviceBuffer::from_slice(&bs)?);
        let ids = DeviceBuffer::zeroed(t * topk * 4)?;
        let wts = DeviceBuffer::zeroed(t * topk * 4)?;
        k.get("inkling2_moe_route").launch(
            (t as u32, 1, 1),
            (256, 1, 1),
            0,
            &s,
            &[
                (&ids).into(),
                (&wts).into(),
                (&lgd).into(),
                (&bsd).into(),
                er.into(),
                topk.into(),
                rs.into(),
            ],
        )?;
        s.synchronize()?;
        let gid = ids.download::<i32>(t * topk)?;
        let gw = wts.download::<f32>(t * topk)?;
        let mut wid = vec![0i32; t * topk];
        let mut ww = vec![0f32; t * topk];
        for tt in 0..t {
            let mut order: Vec<usize> = (0..er).collect();
            order.sort_by(|&a, &b| {
                let sa = 1.0f32 / (1.0 + (-lg[tt * er + a]).exp()) + bs[a];
                let sb = 1.0f32 / (1.0 + (-lg[tt * er + b]).exp()) + bs[b];
                sb.partial_cmp(&sa).unwrap().then(a.cmp(&b))
            });
            let sel: Vec<usize> = order[..topk].to_vec();
            let mut sum = 0f32;
            for &e in &sel {
                sum += 1.0 / (1.0 + (-lg[tt * er + e]).exp());
            }
            for (j, &e) in sel.iter().enumerate() {
                wid[tt * topk + j] = e as i32;
                ww[tt * topk + j] = (1.0 / (1.0 + (-lg[tt * er + e]).exp())) / sum * rs;
            }
        }
        let ids_ok = gid == wid;
        println!(
            "inkling2_moe_route ids equal={ids_ok} weights rel err {:.2e}",
            rel_err(&ww, &gw)
        );
        // Activation: I = 512, 3 pairs, against the host formula.
        let (ii, np) = (512usize, 3usize);
        let gu: Vec<f32> = (0..np * 2 * ii).map(|_| rnd() * 8.0).collect();
        let gud = DeviceBuffer::from_slice(&gu)?;
        let act = DeviceBuffer::zeroed(np * ii * 4)?;
        k.get("inkling2_moe_act").launch(
            ((np * ii / 128) as u32, 1, 1),
            (128, 1, 1),
            0,
            &s,
            &[
                (&act).into(),
                (&gud).into(),
                (&signs).into(),
                ii.into(),
                4.0f32.into(),
                25.0f32.into(),
            ],
        )?;
        s.synchronize()?;
        let ga = act.download::<f32>(np * ii)?;
        let mut wa = vec![0f32; np * ii];
        let sgn = malleus_gguf::quant::hadamard_signs(malleus_gguf::quant::HADAMARD_SEED);
        for p in 0..np {
            let mut row = vec![0f32; ii];
            for b in 0..ii / 128 {
                let mut blk = [0f32; 128];
                for i in 0..128 {
                    let pos = b * 128 + i;
                    let g = gu[p * 2 * ii + 2 * pos];
                    let u = gu[p * 2 * ii + 2 * pos + 1];
                    blk[i] = (g / 4.0).tanh() * 4.0 / (1.0 + (-g).exp()) * (u / 25.0).tanh() * 25.0 * sgn[i] as f32;
                }
                for h in [1usize, 2, 4, 8, 16, 32, 64] {
                    let mut next = blk;
                    for i in 0..128 {
                        next[i] = if i & h == 0 {
                            blk[i] + blk[i ^ h]
                        } else {
                            blk[i ^ h] - blk[i]
                        };
                    }
                    blk = next;
                }
                for i in 0..128 {
                    row[b * 128 + i] = blk[i] * 0.088_388_35;
                }
            }
            wa[p * ii..(p + 1) * ii].copy_from_slice(&row);
        }
        println!("inkling2_moe_act   rel err {:.2e}", rel_err(&wa, &ga));
        // Loop controller: hidden 512, rank 8, two tokens.
        let (hc, rk, tc) = (512usize, 8usize, 2usize);
        let cur: Vec<f32> = (0..tc * hc).map(|_| rnd()).collect();
        let msg: Vec<f32> = (0..tc * hc).map(|_| rnd()).collect();
        let dn: Vec<u16> = (0..rk * 2 * hc)
            .map(|_| half::bf16::from_f32(rnd() * 0.05).to_bits())
            .collect();
        let gw: Vec<u16> = (0..hc * rk)
            .map(|_| half::bf16::from_f32(rnd() * 0.05).to_bits())
            .collect();
        let fw: Vec<u16> = (0..hc * rk)
            .map(|_| half::bf16::from_f32(rnd() * 0.05).to_bits())
            .collect();
        let (curd, msgd) = (DeviceBuffer::from_slice(&cur)?, DeviceBuffer::from_slice(&msg)?);
        let (dnd, gwd, fwd) = (
            DeviceBuffer::from_slice(&dn)?,
            DeviceBuffer::from_slice(&gw)?,
            DeviceBuffer::from_slice(&fw)?,
        );
        let outc = DeviceBuffer::zeroed(tc * hc * 4)?;
        k.get("inkling2_control").launch(
            (tc as u32, 1, 1),
            (256, 1, 1),
            0,
            &s,
            &[
                (&outc).into(),
                (&curd).into(),
                (&msgd).into(),
                (&dnd).into(),
                (&gwd).into(),
                (&fwd).into(),
                hc.into(),
                rk.into(),
                1e-6f32.into(),
            ],
        )?;
        s.synchronize()?;
        let got = outc.download::<f32>(tc * hc)?;
        let mut want = vec![0f32; tc * hc];
        for tt in 0..tc {
            let c = &cur[tt * hc..(tt + 1) * hc];
            let m = &msg[tt * hc..(tt + 1) * hc];
            let fc = 1.0 / ((c.iter().map(|v| v * v).sum::<f32>() / hc as f32) + 1e-6).sqrt();
            let fm = 1.0 / ((m.iter().map(|v| v * v).sum::<f32>() / hc as f32) + 1e-6).sqrt();
            let mut gate = vec![0f32; rk];
            for j in 0..rk {
                let mut acc = 0f32;
                for i in 0..hc {
                    acc += half::bf16::from_bits(dn[j * 2 * hc + i]).to_f32() * c[i] * fc;
                    acc += half::bf16::from_bits(dn[j * 2 * hc + hc + i]).to_f32() * m[i] * fm;
                }
                gate[j] = acc;
            }
            for i in 0..hc {
                let mut g = 0f32;
                let mut f = 0f32;
                for j in 0..rk {
                    g += half::bf16::from_bits(gw[i * rk + j]).to_f32() * gate[j];
                    f += half::bf16::from_bits(fw[i * rk + j]).to_f32() * gate[j];
                }
                want[tt * hc + i] = c[i] * (1.0 - f.tanh()) + g.tanh() * m[i];
            }
        }
        println!("inkling2_control   rel err {:.2e}", rel_err(&want, &got));
        inkling2_attn_ab(&k, &s, &mut rnd)?;
        // The tower's two new kernels (issue #74): the axial RoPE and the attention, each against a host replica.
        {
            let (p, hh, d) = (37usize, 16usize, 64usize);
            let x0: Vec<f32> = (0..p * hh * d).map(|_| rnd()).collect();
            let hw: Vec<i32> = (0..p * 2).map(|i| if i == 0 { 0 } else { (i as i32) + 1 }).collect();
            let xd = DeviceBuffer::from_slice(&x0)?;
            let hwd = DeviceBuffer::from_slice(&hw)?;
            k.get("inkling2_vision_rope").launch(
                (p as u32, hh as u32, 1),
                (d.next_power_of_two().clamp(32, 128) as u32, 1, 1),
                0,
                &s,
                &[
                    (&xd).into(),
                    (&hwd).into(),
                    p.into(),
                    hh.into(),
                    d.into(),
                    10000f32.into(),
                ],
            )?;
            s.synchronize()?;
            let got = xd.download::<f32>(p * hh * d)?;
            let mut want = x0.clone();
            let half = d / 2;
            for r in 0..p {
                for h in 0..hh {
                    for dd in 0..d {
                        let axis = if dd < half { 1 } else { 0 };
                        let e = dd % half;
                        let pos = hw[r * 2 + axis] as f32;
                        let inv = 1.0 / 10000f64.powf((2 * (e / 2)) as f64 / half as f64);
                        let a = pos as f64 * inv;
                        let (c, si) = (a.cos() as f32, a.sin() as f32);
                        let base = (r * hh + h) * d;
                        let (x1, x2) = (x0[base + (dd & !1)], x0[base + (dd | 1)]);
                        want[base + dd] = if dd & 1 == 1 {
                            x2 * c + x1 * si
                        } else {
                            x1 * c - x2 * si
                        };
                    }
                }
            }
            println!("inkling2_vis_rope rel err {:.2e}", rel_err(&want, &got));
            // The attention: out = softmax(q k^T / sqrt(D)) v, one image, no mask.
            let (q0, k0, v0): (Vec<f32>, Vec<f32>, Vec<f32>) = (
                (0..p * hh * d).map(|_| rnd()).collect(),
                (0..p * hh * d).map(|_| rnd()).collect(),
                (0..p * hh * d).map(|_| rnd()).collect(),
            );
            let (qd, kd, vd, ad) = (
                DeviceBuffer::from_slice(&q0)?,
                DeviceBuffer::from_slice(&k0)?,
                DeviceBuffer::from_slice(&v0)?,
                DeviceBuffer::zeroed(p * hh * d * 4)?,
            );
            let scale = 1.0 / (d as f32).sqrt();
            k.get("inkling2_vision_attn").launch(
                (p as u32, hh as u32, 1),
                (256, 1, 1),
                0,
                &s,
                &[
                    (&ad).into(),
                    (&qd).into(),
                    (&kd).into(),
                    (&vd).into(),
                    p.into(),
                    hh.into(),
                    d.into(),
                    scale.into(),
                ],
            )?;
            s.synchronize()?;
            let got = ad.download::<f32>(p * hh * d)?;
            let mut want = vec![0f32; p * hh * d];
            for r in 0..p {
                for h in 0..hh {
                    fn row(x: &[f32], j: usize, h: usize, d: usize, hh: usize) -> &[f32] {
                        &x[(j * hh + h) * d..(j * hh + h) * d + d]
                    }
                    let mut sc = vec![0f32; p];
                    for (j, s_j) in sc.iter_mut().enumerate() {
                        *s_j = row(&q0, r, h, d, hh)
                            .iter()
                            .zip(row(&k0, j, h, d, hh))
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * scale;
                    }
                    let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let e: Vec<f32> = sc.iter().map(|x| (x - m).exp()).collect();
                    let l: f32 = e.iter().sum();
                    for c in 0..d {
                        want[(r * hh + h) * d + c] = (0..p).map(|j| e[j] * row(&v0, j, h, d, hh)[c]).sum::<f32>() / l;
                    }
                }
            }
            println!("inkling2_vis_attn rel err {:.2e}", rel_err(&want, &got));
            // The layer scale: x += lambda[i % n] * y.
            let (rows, n) = (5usize, 6usize);
            let x0: Vec<f32> = (0..rows * n).map(|_| rnd()).collect();
            let y0: Vec<f32> = (0..rows * n).map(|_| rnd()).collect();
            let lam: Vec<u16> = (0..n)
                .map(|_| half::bf16::from_f32(0.1 + 0.05 * rnd().abs()).to_bits())
                .collect();
            let (xd0, yd0, ld0) = (
                DeviceBuffer::from_slice(&x0)?,
                DeviceBuffer::from_slice(&y0)?,
                DeviceBuffer::from_slice(&lam)?,
            );
            k.get("inkling2_vision_scale_add").launch(
                ((rows * n).div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                &s,
                &[(&xd0).into(), (&yd0).into(), (&ld0).into(), (rows * n).into(), n.into()],
            )?;
            s.synchronize()?;
            let got = xd0.download::<f32>(rows * n)?;
            let want: Vec<f32> = (0..rows * n)
                .map(|i| x0[i] + half::bf16::from_bits(lam[i % n]).to_f32() * y0[i])
                .collect();
            println!("inkling2_vis_scale rel err {:.2e}", rel_err(&want, &got));
        }
    }
    router_nan_test(&k, &s)?;
    Ok(())
}

/// The routers on non-finite rows: ids in range and distinct, finite rows unchanged (#335).
fn router_nan_test(k: &Kernels, s: &malleus_device::Stream) -> Result<()> {
    use malleus_device::DeviceBuffer;
    let (e, topk) = (256usize, 8usize);
    let mut seed = 777u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    // Rows: all NaN, the first half NaN, all -inf, finite with ties, finite.
    let mut rows: Vec<Vec<f32>> = vec![
        vec![f32::NAN; e + 1],
        (0..=e)
            .map(|i| if i < e / 2 { f32::NAN } else { rnd() * 3.0 })
            .collect(),
        vec![f32::NEG_INFINITY; e + 1],
        (0..=e).map(|i| ((i * 7) % 5) as f32).collect(),
        (0..=e).map(|_| rnd() * 3.0).collect(),
    ];
    rows[2][e] = 0.0;
    let t = rows.len();
    let flat: Vec<f32> = rows.concat();
    let lg = DeviceBuffer::from_slice(&flat)?;
    let bias = DeviceBuffer::from_slice(&vec![0f32; e])?;
    // Top-k by `key`, ties to the lower index.
    let top = |r: &[f32], key: &dyn Fn(f32) -> f32| -> Vec<i32> {
        let mut o: Vec<usize> = (0..e).collect();
        o.sort_by(|&a, &b| key(r[b]).total_cmp(&key(r[a])).then(a.cmp(&b)));
        o[..topk].iter().map(|&x| x as i32).collect()
    };
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let ident = |x: f32| x;
    for (name, stride, shared) in [
        ("moe_route", topk + 1, true),
        ("moe_route_w", topk + 1, true),
        ("moe_route_g", topk + 1, true),
        ("inkling2_moe_route", topk, false),
    ] {
        let ids = DeviceBuffer::zeroed(t * stride * 4)?;
        let w = DeviceBuffer::zeroed(t * stride * 4)?;
        let f = k.get(name);
        match name {
            "moe_route" | "moe_route_w" => f.launch(
                (t as u32, 1, 1),
                (if name == "moe_route" { 256 } else { 32 }, 1, 1),
                0,
                s,
                &[(&ids).into(), (&w).into(), (&lg).into(), e.into(), topk.into()],
            )?,
            // One group: the group pick is the identity.
            "moe_route_g" => f.launch(
                (t as u32, 1, 1),
                (256, 1, 1),
                0,
                s,
                &[
                    (&ids).into(),
                    (&w).into(),
                    (&lg).into(),
                    (&bias).into(),
                    e.into(),
                    topk.into(),
                    1usize.into(),
                    1usize.into(),
                    1.0f32.into(),
                    (e + 1).into(),
                    1i32.into(),
                ],
            )?,
            _ => {
                // inkling2_moe_route reads [T, E] rows.
                let packed: Vec<f32> = rows.iter().flat_map(|r| r[..e].iter().copied()).collect();
                let lp = DeviceBuffer::from_slice(&packed)?;
                f.launch(
                    (t as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    s,
                    &[
                        (&ids).into(),
                        (&w).into(),
                        (&lp).into(),
                        (&bias).into(),
                        e.into(),
                        topk.into(),
                        1.0f32.into(),
                    ],
                )?;
                s.synchronize()?;
            }
        }
        s.synchronize()?;
        let got = ids.download::<i32>(t * stride)?;
        for (r, row) in rows.iter().enumerate() {
            let routed = &got[r * stride..r * stride + topk];
            let mut seen = routed.to_vec();
            seen.sort_unstable();
            seen.dedup();
            anyhow::ensure!(
                routed.iter().all(|&x| (0..e as i32).contains(&x)) && seen.len() == topk,
                "{name} row {r}: routed ids {routed:?} out of range or repeated"
            );
            if shared {
                anyhow::ensure!(
                    got[r * stride + topk] == e as i32,
                    "{name} row {r}: shared slot is not {e}"
                );
            }
            // The NaN half ranks below every finite logit.
            let key: &dyn Fn(f32) -> f32 = if name == "moe_route_g" || name == "inkling2_moe_route" {
                &sig
            } else {
                &ident
            };
            let want = match r {
                1 => {
                    let mut o: Vec<usize> = (e / 2..e).collect();
                    o.sort_by(|&a, &b| key(row[b]).total_cmp(&key(row[a])).then(a.cmp(&b)));
                    Some(o[..topk].iter().map(|&x| x as i32).collect::<Vec<_>>())
                }
                3 | 4 => Some(top(row, key)),
                _ => None,
            };
            if let Some(want) = want {
                anyhow::ensure!(routed == &want[..], "{name} row {r}: chose {routed:?}, want {want:?}");
            }
        }
        println!("{name:<18} non-finite rows: ids in range, finite rows unchanged");
    }
    Ok(())
}

/// The prefill attention: the fp32 tile against the WMMA one on the same rows, then the cache-reading tile against the
/// last rows of a run that carried the same keys in its own buffers. The WMMA kernels read Q, K and V through fp16, so
/// the two differ by that rounding and by nothing else.
fn inkling2_attn_ab(k: &Kernels, s: &malleus_device::Stream, rnd: &mut impl FnMut() -> f32) -> Result<()> {
    use malleus_device::DeviceBuffer;
    let (heads, nkv, dim, d_rel, extent) = (24usize, 8usize, 128usize, 16usize, 1024usize);
    let verbose = std::env::var_os("MALLEUS_ATTN_AB_VERBOSE").is_some();
    let timed = std::env::var_os("MALLEUS_ATTN_AB_TIME").is_some();

    // One tile of `t` rows: `cache` is (k, v, k-scale, v-scale, rows, ring, pos) when the keys come from the session
    // (int8 codes with one scale per (position, KV head) since #131), `(k, v)` are the chunk's own otherwise.
    // Everything is per call, so the launcher stays one line.
    #[allow(clippy::too_many_arguments)]
    fn tile(
        k: &Kernels,
        s: &malleus_device::Stream,
        name: &str,
        out: &DeviceBuffer,
        q: &DeviceBuffer,
        (kk, vv): (&DeviceBuffer, &DeviceBuffer),
        cache: Option<(
            &DeviceBuffer,
            &DeviceBuffer,
            &DeviceBuffer,
            &DeviceBuffer,
            usize,
            usize,
            usize,
        )>,
        rel: &DeviceBuffer,
        proj: &DeviceBuffer,
        sink: &DeviceBuffer,
        gate: &DeviceBuffer,
        t: usize,
        window: usize,
    ) -> Result<()> {
        let (heads, nkv, dim, d_rel, extent) = (24usize, 8usize, 128usize, 16usize, 1024usize);
        // Without a cache the two scale pointers are never read: the kernel's non-cached arm quantizes nothing.
        let (ck, cv, cks, cvs, rows, ring, pos) = cache.unwrap_or((kk, vv, kk, vv, 0, 0, 0));
        // The fp32 kernel is the one the tile replaced: no cache, and its own argument list.
        if name == "inkling2_attn" {
            k.get(name).launch(
                ((t.div_ceil(16) * heads) as u32, 1, 1),
                (128, 1, 1),
                0,
                s,
                &[
                    out.into(),
                    q.into(),
                    kk.into(),
                    vv.into(),
                    rel.into(),
                    proj.into(),
                    sink.into(),
                    gate.into(),
                    t.into(),
                    heads.into(),
                    nkv.into(),
                    dim.into(),
                    d_rel.into(),
                    extent.into(),
                    window.into(),
                    (1.0f32 / (dim as f32).sqrt()).into(),
                ],
            )?;
            return Ok(());
        }
        k.get(name).launch(
            ((t.div_ceil(16) * heads) as u32, 1, 1),
            (128, 1, 1),
            0,
            s,
            &[
                out.into(),
                q.into(),
                kk.into(),
                vv.into(),
                ck.into(),
                cv.into(),
                cks.into(),
                cvs.into(),
                rows.into(),
                ring.into(),
                pos.into(),
                rel.into(),
                proj.into(),
                sink.into(),
                gate.into(),
                t.into(),
                heads.into(),
                nkv.into(),
                dim.into(),
                d_rel.into(),
                extent.into(),
                window.into(),
                (1.0f32 / (dim as f32).sqrt()).into(),
            ],
        )?;
        Ok(())
    }

    for (t, window) in [
        (1usize, 0usize),
        (16, 0),
        (16, 4),
        (48, 0),
        (48, 40),
        (160, 1024),
        (33, 0),
        (4096, 0),
        (4096, 1024),
        (16384, 0),
    ] {
        let q: Vec<f32> = (0..t * heads * dim).map(|_| rnd()).collect();
        let kk: Vec<f32> = (0..t * nkv * dim).map(|_| rnd()).collect();
        let vv: Vec<f32> = (0..t * nkv * dim).map(|_| rnd()).collect();
        let rel: Vec<f32> = (0..t * heads * d_rel).map(|_| rnd()).collect();
        let proj: Vec<f32> = (0..d_rel * extent).map(|_| rnd() * 0.1).collect();
        let sink: Vec<f32> = (0..t * heads).map(|_| rnd()).collect();
        let gate: Vec<f32> = (0..t * heads * dim).map(|_| rnd()).collect();
        let (qa, ka, va) = (
            DeviceBuffer::from_slice(&q)?,
            DeviceBuffer::from_slice(&kk)?,
            DeviceBuffer::from_slice(&vv)?,
        );
        let (ra, pa) = (DeviceBuffer::from_slice(&rel)?, DeviceBuffer::from_slice(&proj)?);
        let (sa, ga) = (DeviceBuffer::from_slice(&sink)?, DeviceBuffer::from_slice(&gate)?);
        let (o1, o2) = (
            DeviceBuffer::zeroed(t * heads * dim * 4)?,
            DeviceBuffer::zeroed(t * heads * dim * 4)?,
        );
        tile(
            k,
            s,
            "inkling2_attn",
            &o1,
            &qa,
            (&ka, &va),
            None,
            &ra,
            &pa,
            &sa,
            &ga,
            t,
            window,
        )?;
        tile(
            k,
            s,
            "inkling2_attn_wmma",
            &o2,
            &qa,
            (&ka, &va),
            None,
            &ra,
            &pa,
            &sa,
            &ga,
            t,
            window,
        )?;
        s.synchronize()?;
        let a = o1.download::<f32>(t * heads * dim)?;
        let b = o2.download::<f32>(t * heads * dim)?;
        let bad = a
            .iter()
            .zip(&b)
            .position(|(x, y)| (x - y).abs() > 1e-2 * x.abs().max(1.0));
        let at = bad.map_or(String::new(), |i| {
            format!(
                "  first diff t={} h={} d={}",
                i / (heads * dim),
                (i / dim) % heads,
                i % dim
            )
        });
        println!(
            "inkling2_attn T={t:4} window={window:5} rel err {:.2e}{at}",
            rel_err(&b, &a)
        );
        if verbose {
            let show = |v: &[f32]| {
                v.iter()
                    .take(6)
                    .map(|x| format!("{x:+.4}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            println!("  fp32 t0h0: {}", show(&a[..]));
            println!("  wmma t0h0: {}", show(&b[..]));
        }
        if timed {
            for name in ["inkling2_attn", "inkling2_attn_wmma"] {
                for _ in 0..2 {
                    tile(k, s, name, &o2, &qa, (&ka, &va), None, &ra, &pa, &sa, &ga, t, window)?;
                }
                s.synchronize()?;
                let t0 = std::time::Instant::now();
                for _ in 0..3 {
                    tile(k, s, name, &o2, &qa, (&ka, &va), None, &ra, &pa, &sa, &ga, t, window)?;
                }
                s.synchronize()?;
                println!("  {name:22} {:7.1} ms", t0.elapsed().as_secs_f64() * 1e3 / 3.0);
            }
        }
    }
    // The cache-reading tile. A chunk of `tt` rows from `pos` of a run of `n` rows must give the last `tt` rows the
    // same run gave when it carried its keys itself; the second shape is a sliding layer whose ring wraps inside the
    // chunk, so the first visible key is not at row 0.
    // (rows of the run, first row of the chunk, rows of the chunk, window, ring). A ring must hold `window + chunk`
    // keys or the chunk overwrites keys its own first rows still see, which the scheduler never asks for.
    for (n, pos, tt, window, ring) in [
        (64usize, 32usize, 32usize, 0usize, 0usize),
        (100, 60, 32, 24, 0),
        (100, 60, 32, 24, 100),
        (100, 60, 32, 24, 60),
    ] {
        // A ring only makes sense for the chunk itself: a whole run does not fit in one, and filling it with keys the
        // session has not written yet would clobber keys the first rows still see.
        let steps: Vec<(usize, usize)> = if ring > 0 {
            vec![(1, pos)]
        } else {
            vec![(0, 0), (1, pos)]
        };
        for (step, pos) in steps {
            let tt = if step == 0 { n } else { tt };
            let q: Vec<f32> = (0..n * heads * dim).map(|_| rnd()).collect();
            let kk: Vec<f32> = (0..n * nkv * dim).map(|_| rnd()).collect();
            let vv: Vec<f32> = (0..n * nkv * dim).map(|_| rnd()).collect();
            let rel: Vec<f32> = (0..n * heads * d_rel).map(|_| rnd()).collect();
            let proj: Vec<f32> = (0..d_rel * extent).map(|_| rnd() * 0.1).collect();
            let sink: Vec<f32> = (0..n * heads).map(|_| rnd()).collect();
            let gate: Vec<f32> = (0..n * heads * dim).map(|_| rnd()).collect();
            let (qa, ka, va) = (
                DeviceBuffer::from_slice(&q)?,
                DeviceBuffer::from_slice(&kk)?,
                DeviceBuffer::from_slice(&vv)?,
            );
            let (ra, pa) = (DeviceBuffer::from_slice(&rel)?, DeviceBuffer::from_slice(&proj)?);
            let (sa, ga) = (DeviceBuffer::from_slice(&sink)?, DeviceBuffer::from_slice(&gate)?);
            let rows = if ring > 0 { ring } else { n };
            // The session's cache is int8 with one scale per (position, KV head) since #131: the scale is the row's
            // largest magnitude over 127, so what is compared is the tile's arithmetic, not the quantization.
            let (mut ck, mut cv) = (vec![0i8; rows * nkv * dim], vec![0i8; rows * nkv * dim]);
            let (mut cks, mut cvs) = (vec![0f32; rows * nkv], vec![0f32; rows * nkv]);
            // Only the keys the session has written when the chunk runs: the chunk's own last position at most.
            for p in 0..(pos + tt) {
                let at = if ring > 0 { p % ring } else { p };
                for kh in 0..nkv {
                    let quant = |src: &[f32], dst: &mut [i8], sc: &mut f32, at: usize| {
                        let peak = (0..dim)
                            .map(|i| src[(p * nkv + kh) * dim + i].abs())
                            .fold(0f32, f32::max);
                        let scale = (peak / 127.0).max(1e-8);
                        *sc = scale;
                        for i in 0..dim {
                            dst[(at * nkv + kh) * dim + i] =
                                (src[(p * nkv + kh) * dim + i] / scale).round().clamp(-127.0, 127.0) as i8;
                        }
                    };
                    quant(&kk, &mut ck, &mut cks[at * nkv + kh], at);
                    quant(&vv, &mut cv, &mut cvs[at * nkv + kh], at);
                }
            }
            let (cka, cva) = (DeviceBuffer::from_slice(&ck)?, DeviceBuffer::from_slice(&cv)?);
            let (cksa, cvsa) = (DeviceBuffer::from_slice(&cks)?, DeviceBuffer::from_slice(&cvs)?);
            let full = DeviceBuffer::zeroed(n * heads * dim * 4)?;
            tile(
                k,
                s,
                "inkling2_attn_wmma",
                &full,
                &qa,
                (&ka, &va),
                None,
                &ra,
                &pa,
                &sa,
                &ga,
                n,
                window,
            )?;
            let full32 = DeviceBuffer::zeroed(n * heads * dim * 4)?;
            tile(
                k,
                s,
                "inkling2_attn",
                &full32,
                &qa,
                (&ka, &va),
                None,
                &ra,
                &pa,
                &sa,
                &ga,
                n,
                window,
            )?;
            // The chunk: its own buffers are rows [pos, n) of the run, and `pos` says where they sit in the session.
            let chunk = DeviceBuffer::zeroed(tt * heads * dim * 4)?;
            // The slices are locals: the launch is asynchronous, so a temporary buffer would be freed while the kernel
            // still reads it.
            let (qc, rc) = (
                DeviceBuffer::from_slice(&q[pos * heads * dim..(pos + tt) * heads * dim])?,
                DeviceBuffer::from_slice(&rel[pos * heads * d_rel..(pos + tt) * heads * d_rel])?,
            );
            let (sc, gc) = (
                DeviceBuffer::from_slice(&sink[pos * heads..(pos + tt) * heads])?,
                DeviceBuffer::from_slice(&gate[pos * heads * dim..(pos + tt) * heads * dim])?,
            );
            tile(
                k,
                s,
                "inkling2_attn_wmma_cached",
                &chunk,
                &qc,
                (&ka, &va),
                Some((&cka, &cva, &cksa, &cvsa, rows, ring, pos)),
                &rc,
                &pa,
                &sc,
                &gc,
                tt,
                window,
            )?;
            s.synchronize()?;
            let want = full.download::<f32>(n * heads * dim)?;
            let got = chunk.download::<f32>(tt * heads * dim)?;
            let want = &want[pos * heads * dim..];
            let bad = want
                .iter()
                .zip(&got)
                .position(|(x, y)| (x - y).abs() > 1e-2 * x.abs().max(1.0));
            let at = bad.map_or(String::new(), |i| {
                format!(
                    "  first diff row={} h={} d={}",
                    i / (heads * dim),
                    (i / dim) % heads,
                    i % dim
                )
            });
            let want32 = full32.download::<f32>(n * heads * dim)?;
            println!(
                "inkling2_attn cached pos={pos:3} window={window:5} ring={ring:3} rel err {:.2e} (fp32 {:.2e}){at}",
                rel_err(&got, want),
                rel_err(&got, &want32[pos * heads * dim..])
            );
            if verbose {
                let show = |v: &[f32], at: usize| {
                    v[at..at + 8]
                        .iter()
                        .map(|x| format!("{x:+.4}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                for (name, v) in [("want", want), ("got ", &got[..])] {
                    println!("  {name} r0h0 d48..55 {}", show(v, 48));
                    println!("  {name} r0h0 d56..63 {}", show(v, 56));
                }
                for r in 0..tt.min(3) {
                    let row = &got[r * heads * dim..(r + 1) * heads * dim];
                    let want_row = &want[r * heads * dim..(r + 1) * heads * dim];
                    println!(
                        "  row {:3} (pos {:3}) rel err {:.2e}",
                        r,
                        pos + r,
                        rel_err(row, want_row)
                    );
                }
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    // One backend per process: `--device cpu|hip[:N]`, else `MALLEUS_DEVICE`, else the build's default (the `hip`
    // feature). The flag and the variable are read by the same function, so they cannot disagree.
    let cli = Cli::parse();
    malleus_device::set_trace_kernels(cli.trace_kernels);
    malleus_device::init_from(cli.device.as_deref())?;
    let dir = cli.dir.as_deref();
    match cli.cmd {
        Cmd::List { json } => models::list(&models::Layout::resolve(dir)?, json)?,
        Cmd::Pull { model, revision, force } => {
            models::pull(&models::Layout::resolve(dir)?, &model, revision.as_deref(), force)?
        }
        Cmd::Remove { model, yes, force } => models::remove(&models::Layout::resolve(dir)?, &model, yes, force)?,
        Cmd::Show { model, json } => models::show(&models::Layout::resolve(dir)?, &model, json)?,
        Cmd::Verify { model, remote } => models::verify(&models::Layout::resolve(dir)?, model.as_deref(), remote)?,
        Cmd::Prune => models::prune(&models::Layout::resolve(dir)?)?,
        Cmd::Devices => {
            for d in malleus_device::devices()? {
                println!("{} {} {}", d.index, d.arch, d.name);
            }
            let (f, t) = malleus_device::mem_info()?;
            println!("memory: {:.1} GB free / {:.1} GB", f as f64 / 1e9, t as f64 / 1e9);
        }
        Cmd::BenchBw { gb } => bench_bw(gb)?,
        Cmd::KernelTest => kernel_test()?,
        Cmd::BenchVision {
            model,
            image,
            runs,
            max_patches,
            save,
            against,
        } => match (model, image) {
            (Some(model), Some(image)) => {
                bench_vision(&model, &image, runs, max_patches, save.as_deref(), against.as_deref())?
            }
            (None, None) => bench_vision_kernels(runs)?,
            _ => anyhow::bail!("bench-vision takes --model and --image together, or neither"),
        },
        Cmd::Bench {
            model,
            decode,
            chunk,
            depth,
            ..
        } if !depth.is_empty() => bench_depth(&model, &depth, decode, chunk)?,
        Cmd::Bench {
            model,
            prompt,
            decode,
            chunk,
            verify,
            ..
        } => bench(&model, &prompt, decode, chunk, verify)?,
        Cmd::Serve {
            models_dir,
            default_model,
            host,
            port,
            api_key,
            ctx,
            default_thinking,
            max_tokens,
            embed_model,
            embed_ctx,
            embed_threads,
        } => serve(
            models_dir.or_else(|| dir.map(Path::to_path_buf)),
            default_model,
            host,
            port,
            api_key,
            ctx,
            default_thinking,
            max_tokens,
            embed_model.filter(|id| !id.is_empty()).map(|id| EmbedArgs {
                id,
                ctx: embed_ctx,
                threads: embed_threads,
            }),
        )?,
        Cmd::DraftInfo { model } => draft_info(&model)?,
        Cmd::DraftVocab { model, out } => draft_vocab(&model, &out)?,
        Cmd::Health { port } => health(port)?,
        Cmd::Service { action } => match action {
            ServiceCmd::Install {
                name,
                host,
                port,
                api_key,
                ctx,
                force,
                no_start,
            } => service::install(service::Install {
                name,
                models_dir: models::Layout::resolve(dir)?.dir().to_path_buf(),
                host,
                port,
                api_key,
                ctx,
                force,
                no_start,
            })?,
            ServiceCmd::Uninstall { name, purge } => service::uninstall(&name, purge)?,
        },
        Cmd::Convert {
            model,
            out,
            prefill_int8,
            no_prefill_int8,
            no_prefill_int8_experts,
            keep_int8_layers,
            int8_attn,
            mls4_from,
            expert_mls3,
            expert_mls2,
            mls2_down,
            hc_mls4,
            embedding_bf16,
        } => {
            let mls3_layers = match expert_mls3.as_str() {
                "family" => malleus_convert::Mls3Layers::Family,
                "off" => malleus_convert::Mls3Layers::Off,
                s => {
                    let (a, b) = s.split_once('-').ok_or_else(|| {
                        anyhow::anyhow!("--expert-mls3 `{s}`: expected `family`, `off` or an inclusive `A-B`")
                    })?;
                    malleus_convert::Mls3Layers::Range(a.trim().parse()?, b.trim().parse()?)
                }
            };
            let mls2_layers = match expert_mls2.as_str() {
                "family" => malleus_convert::Mls2Layers::Family,
                "off" => malleus_convert::Mls2Layers::Off,
                s => {
                    let (a, b) = s.split_once('-').ok_or_else(|| {
                        anyhow::anyhow!("--expert-mls2 `{s}`: expected `family`, `off` or an inclusive `A-B`")
                    })?;
                    malleus_convert::Mls2Layers::Range(a.trim().parse()?, b.trim().parse()?)
                }
            };
            if no_prefill_int8 {
                eprintln!("note: --no-prefill-int8 is the default now, the flag does nothing");
            }
            let int8_attn = match &int8_attn {
                Some(spec) => malleus_convert::Int8Attn::parse(spec)?,
                None => malleus_convert::Int8Attn::default(),
            };
            let opts = malleus_convert::Options {
                prefill_int8,
                no_prefill_int8_experts,
                keep_int8_layers,
                int8_attn,
                mls4_from,
                mls3_layers,
                mls2_layers,
                mls2_down,
                hc_mls4,
                embedding_bf16,
            };
            if out.extension().and_then(|e| e.to_str()) != Some(malleus_gguf::gguf::EXTENSION) {
                eprintln!(
                    "note: Malleus model files use the .{} extension",
                    malleus_gguf::gguf::EXTENSION
                );
            }
            let t0 = Instant::now();
            malleus_convert::convert(&model, &out, &opts, &|m| eprintln!("{m}"))?;
            eprintln!("converted in {:.0}s", t0.elapsed().as_secs_f64());
        }
        Cmd::Inspect { model, image } => {
            if is_converted(&model) {
                file_inventory(&model)?;
                return Ok(());
            }
            let c = Config::from_hf(&model)?;
            for line in malleus_model::deepseek::describe(&c)? {
                println!("{line}");
            }
            let src = SafeTensors::open_dir(&model)?;
            let mut bad = false;
            for line in malleus_model::deepseek::check(&src, &c)? {
                bad |= line.starts_with('!');
                println!("{line}");
            }
            if bad {
                bail!("the checkpoint does not match the tensor map");
            }
            if let Some(path) = image {
                let t0 = Instant::now();
                let w = malleus_model::deepseek_vision::VisionWeights::load(&src, &c, &|_, _| {})?;
                println!("vision: {:.1} MB of weights on the host", w.bytes() as f64 / 1e6);
                let (rgb, h, wd) = (std::fs::read(&path)?, 0, 0);
                let _ = (h, wd);
                let v = c
                    .deepseek
                    .as_ref()
                    .and_then(|d| d.vision.as_ref())
                    .context("no vision")?;
                let (patches, gh, gw, nh, nw) = malleus_model::deepseek_vision::preprocess(v, &rgb, 4 << 20)?;
                let span = malleus_model::deepseek_vision::num_image_tokens(nh, nw);
                println!(
                    "\n{}: {}x{} patches -> {}x{} tokens ({span} positions)",
                    path.display(),
                    gh,
                    gw,
                    nh,
                    nw
                );
                let (_vit, merged) = malleus_model::deepseek_vision::forward(&w, &patches, gh, gw)?;
                let mean = merged.iter().map(|x| x.abs()).sum::<f32>() / merged.len() as f32;
                let rms = (merged.iter().map(|x| x * x).sum::<f32>() / merged.len() as f32).sqrt();
                println!(
                    "  merged [{} x {}]: mean |f| {mean:.3}, rms {rms:.3}, {:.1}s",
                    nh * nw,
                    c.hidden,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        Cmd::Dequant { model, out } => {
            let t0 = Instant::now();
            let s = malleus_convert::dequant::dequantize(&model, &out)?;
            eprintln!(
                "{} tensors, {:.1} GB, {} experts dequantised, {} companions folded, in {} shard(s)",
                s.tensors,
                s.bytes as f64 / 1e9,
                s.experts,
                s.dropped,
                s.shards.len()
            );
            if s.amax_ratio.1 > 0.0 {
                eprintln!(
                    "amax / max|w| over the NVFP4 experts: {:.3} .. {:.3}",
                    s.amax_ratio.0, s.amax_ratio.1
                );
            }
            eprintln!("dequantised in {:.0}s", t0.elapsed().as_secs_f64());
        }
        Cmd::Slim {
            model,
            out,
            keep: keep_families,
        } => {
            if out.extension().and_then(|e| e.to_str()) != Some(malleus_gguf::gguf::EXTENSION) {
                eprintln!(
                    "note: Malleus model files use the .{} extension",
                    malleus_gguf::gguf::EXTENSION
                );
            }
            let g = open_converted(&model)?;
            // The prefill copy is a pair: the int8 weights and their row scales. Both go, or the loader would see
            // half a copy and ignore it.
            let keep = |n: &str| {
                let prefill = n.ends_with(".prefill") || n.ends_with(".prefill.scales");
                !prefill || keep_families.iter().any(|f| n.contains(f.as_str()))
            };
            let dropped: u64 = g
                .tensors()
                .iter()
                .filter(|t| !keep(&t.name))
                .map(|t| t.size as u64)
                .sum();
            anyhow::ensure!(
                dropped > 0,
                "nothing to drop from {}: already a single-copy file, or --keep covers every copy",
                model.display()
            );
            let t0 = Instant::now();
            let (kept, removed) = malleus_gguf::gguf::rewrite_keeping(&g, &g.metadata, &out, &keep)?;
            let size = std::fs::metadata(&out)?.len();
            eprintln!(
                "single copy: {kept} tensors kept, {removed} dropped ({:.2} GB), {:.2} GB written in {:.0}s",
                dropped as f64 / 1e9,
                size as f64 / 1e9,
                t0.elapsed().as_secs_f64()
            );
            if out
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.contains("mls8"))
            {
                eprintln!(
                    "warning: {} says mls8 but carries a single MLS4 copy: name it `<model>-mls4.malleus`",
                    out.display()
                );
            }
        }
        Cmd::Band {
            model,
            out,
            plan,
            experts_from,
        } => {
            let t0 = Instant::now();
            let p = malleus_convert::band::read_plan(&plan)?;
            let saved = malleus_convert::band::band(&model, &out, &p, experts_from.as_deref(), &|m| eprintln!("{m}"))?;
            eprintln!(
                "{} layers banded, {:.2} GB saved, {:.2} GB written in {:.0}s",
                p.len(),
                saved as f64 / 1e9,
                std::fs::metadata(&out)?.len() as f64 / 1e9,
                t0.elapsed().as_secs_f64()
            );
        }
        Cmd::Split {
            model,
            out,
            rest,
            r#match,
        } => {
            // A split does not care which family the file is: it copies tensors.
            let g = Gguf::open(&model)?;
            let is_part = |n: &str| n.contains(r#match.as_str());
            let part: u64 = g
                .tensors()
                .iter()
                .filter(|t| is_part(&t.name))
                .map(|t| t.size as u64)
                .sum();
            let all: u64 = g.tensors().iter().map(|t| t.size as u64).sum();
            anyhow::ensure!(part > 0, "no tensor matches `{match}` in {}", model.display());
            anyhow::ensure!(
                part < all,
                "every tensor matches `{match}`: the split would leave an empty model"
            );
            let t0 = Instant::now();
            let (a, _) = malleus_gguf::gguf::rewrite_keeping(&g, &g.metadata, &out, &is_part)?;
            let (b, _) = malleus_gguf::gguf::rewrite_keeping(&g, &g.metadata, &rest, &|n| !is_part(n))?;
            eprintln!(
                "{a} tensors ({:.2} GB) to {}, {b} tensors ({:.2} GB) to {}, in {:.0}s",
                part as f64 / 1e9,
                out.display(),
                (all - part) as f64 / 1e9,
                rest.display(),
                t0.elapsed().as_secs_f64()
            );
        }
        Cmd::Run {
            model,
            prompt,
            max_tokens,
            think,
            ctx,
            spec,
            prompt_ids,
            dump_logits,
        } => run(
            &models::Layout::resolve(dir)?,
            &model,
            &prompt,
            max_tokens,
            think,
            ctx,
            spec,
            prompt_ids.as_deref(),
            dump_logits.as_deref(),
        )?,
        Cmd::DeepseekRun {
            model,
            engram,
            engram_state,
            prompt,
            tokens,
            experts,
            top,
            raw,
            full_prefill,
            no_blocks,
            image,
            draft,
            spec,
        } => deepseek_run(
            &model,
            &engram,
            &engram_state,
            &prompt,
            tokens,
            experts,
            top,
            !raw,
            full_prefill,
            !no_blocks,
            image.as_deref(),
            draft || spec,
            spec,
        )?,
        Cmd::Eval {
            model,
            set,
            blobs,
            chunk,
        } => {
            apply_profile(&model)?;
            eval(&model, &set, &blobs, chunk)?
        }
        Cmd::Golden {
            model,
            golden: g,
            blobs,
            ctx,
            greedy,
            only,
            decode,
            chunk,
            pad,
        } => {
            apply_profile(&model)?;
            golden(&model, &g, &blobs, ctx, greedy, only.as_deref(), decode, chunk, pad)?
        }
        Cmd::SpecExact {
            model,
            golden: g,
            only,
            prefix,
            width,
            replay,
            pad,
            ctx,
        } => {
            apply_profile(&model)?;
            spec_exact(&model, &g, &only, &prefix, width, replay, pad, ctx)?
        }
        Cmd::BatchExact {
            model,
            golden: g,
            only,
            sessions,
            steps,
            limit,
            ctx,
        } => {
            apply_profile(&model)?;
            batch_exact(&model, &g, &only, sessions, steps, limit, ctx)?
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{gfx_name, parse_ctx};

    #[test]
    fn the_driver_version_names_the_target() {
        assert_eq!(gfx_name(110500), "gfx1150");
        assert_eq!(gfx_name(110501), "gfx1151");
        assert_eq!(gfx_name(90012), "gfx90c");
    }

    #[test]
    fn the_context_is_a_number_or_auto() {
        assert_eq!(parse_ctx("auto"), Ok(0));
        assert_eq!(parse_ctx("AUTO"), Ok(0));
        assert_eq!(parse_ctx("262144"), Ok(262144));
        assert!(parse_ctx("0").is_err());
        assert!(parse_ctx("256k").is_err());
    }
}

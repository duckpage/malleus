//! NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano), text graph on the GPU (#359).
//!
//! The graph, as `scripts/nemochonk_ref.py` writes it out: three residual streams read and written by every
//! sublayer; blocks of one mixer (Gated DeltaProduct or sparse MQA) and at most one FFN (dense or latent MoE). This
//! first version is written for the golden: simple kernels (`nemochonk.hip`), the routing on the host, a dense MQA up
//! to the indexer's top-k. The speed work comes once it matches the reference.

use anyhow::{Context, Result, bail, ensure};
use malleus_device::{Arg, DeviceBuffer};
use malleus_gguf::{DType, TensorSource};
use serde_json::Value;

use crate::config::{Config, Family, MixerKind};
use crate::engine::{Act, Model};
use crate::session::{Session, f32s};
use crate::upload::Uploader;
use crate::weights::Linear;

/// The geometry `params.json` gives.
#[derive(Clone, Debug)]
pub struct Geometry {
    pub hidden: usize,
    pub vocab: usize,
    pub eps: f32,
    pub max_forget: f32,
    /// Per block: the mixer's sublayer index and whether it is a GDP (else sparse MQA); the FFN's sublayer and kind.
    pub blocks: Vec<BlockSpec>,
    pub gdp_heads: usize,
    pub gdp_dk: usize,
    pub gdp_dv: usize,
    pub householder: usize,
    pub mqa_heads: usize,
    pub mqa_dim: usize,
    pub index_topk: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_eps: f32,
    pub experts: usize,
    pub top_k: usize,
    pub routed_scale: f32,
    pub latent: usize,
    pub expert_hidden: usize,
    pub dense_hidden: usize,
    pub clamp: f32,
    /// The vision tower, when the release has one.
    pub vision: Option<crate::nemochonk_vision::VisionGeometry>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense(usize),
    Moe,
}

#[derive(Clone, Copy, Debug)]
pub struct BlockSpec {
    pub mixer: usize,
    pub gdp: bool,
    pub ffn: FfnKind,
}

impl Geometry {
    pub fn parse(p: &Value) -> Result<Self> {
        let u = |v: &Value, k: &str| -> Result<usize> {
            v[k].as_u64()
                .map(|x| x as usize)
                .with_context(|| format!("params: {k}"))
        };
        let pattern = p["hybrid_layer_pattern"]
            .as_str()
            .context("params: hybrid_layer_pattern")?;
        let mut blocks: Vec<BlockSpec> = Vec::new();
        for (i, c) in pattern.chars().enumerate() {
            match c {
                'M' | '*' => blocks.push(BlockSpec {
                    mixer: i,
                    gdp: c == 'M',
                    ffn: FfnKind::None,
                }),
                '-' | 'E' => {
                    let b = blocks.last_mut().context("params: the pattern starts with an FFN")?;
                    ensure!(
                        b.ffn == FfnKind::None,
                        "params: two FFNs after the mixer at {}",
                        b.mixer
                    );
                    b.ffn = if c == 'E' { FfnKind::Moe } else { FfnKind::Dense(i) };
                }
                other => bail!("params: unknown sublayer {other:?} at {i}"),
            }
        }
        let (g, d, m) = (&p["gdp"], &p["dsa"], &p["moe"]);
        let wide = &p["residual"]["wide_residual"];
        ensure!(
            u(wide, "num_residuals")? == 3,
            "params: the kernels read three residual streams"
        );
        ensure!(
            u(g, "n_qk_heads")? == u(g, "n_v_heads")?,
            "params: GDP heads must match"
        );
        ensure!(
            p["n_kv_heads"].as_u64() == Some(1),
            "params: the sparse attention is MQA"
        );
        Ok(Self {
            hidden: u(p, "dim")?,
            vocab: u(p, "vocab_size")?,
            eps: p["norm_eps"].as_f64().context("params: norm_eps")? as f32,
            max_forget: wide["retention"]["max_forget"].as_f64().context("params: max_forget")? as f32,
            blocks,
            gdp_heads: u(g, "n_qk_heads")?,
            gdp_dk: u(g, "qk_head_dim")?,
            gdp_dv: u(g, "v_head_dim")?,
            householder: u(g, "num_householder")?,
            mqa_heads: u(p, "n_heads")?,
            mqa_dim: u(p, "head_dim")?,
            index_topk: u(d, "topk")?,
            index_heads: u(d, "n_heads")?,
            index_dim: u(d, "head_dim")?,
            index_eps: d["norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            experts: u(m, "num_experts")?,
            top_k: u(m, "num_experts_per_tok")?,
            routed_scale: m["routed_scale"].as_f64().context("params: routed_scale")? as f32,
            latent: u(m, "expert_latent_dim")?,
            expert_hidden: u(m, "expert_hidden_dim")?,
            dense_hidden: u(p, "hidden_dim")?,
            clamp: p["squared_relu_tanh_clamp_scale"].as_f64().context("params: clamp")? as f32,
            vision: crate::nemochonk_vision::VisionGeometry::parse(&p["vision_encoder"])?,
        })
    }

    fn qkv_width(&self) -> usize {
        let (h, nh) = (self.gdp_heads, self.householder);
        h * self.gdp_dk + h * nh * self.gdp_dk + h * nh * self.gdp_dv
    }
}

/// The engine's `Config` for the file: the generic fields the scheduler and the API read, the rest in `Geometry`.
pub(crate) fn config(cfg: &Value) -> Result<Config> {
    let g = Geometry::parse(cfg)?;
    let n = g.blocks.len();
    let kind: Vec<MixerKind> = g
        .blocks
        .iter()
        .map(|b| if b.gdp { MixerKind::Delta } else { MixerKind::Attn })
        .collect();
    Ok(Config {
        hidden: g.hidden,
        n_layers: n,
        inter: g.dense_hidden,
        vocab: g.vocab,
        n_heads: g.mqa_heads,
        n_kv: 1,
        head_dim: g.mqa_dim,
        lin_nk: g.gdp_heads,
        lin_nv: g.gdp_heads,
        lin_dk: g.gdp_dk,
        lin_dv: g.gdp_dv,
        conv_k: 4,
        eps: g.eps,
        rope_theta: 0.0,
        rot_dim: 0,
        max_positions: cfg["max_position_embeddings"].as_u64().unwrap_or(1 << 20) as usize,
        mrope_section: [0; 3],
        full_attn: kind.iter().map(|k| *k == MixerKind::Attn).collect(),
        // `</s>`: the end of an assistant turn.
        eos: vec![2],
        moe: None,
        hc: None,
        ple: None,
        indexer: None,
        gate_sigmoid: false,
        family: Family::Nemochonk,
        kind,
        mla: None,
        kda_lower_bound: 0.0,
        norm_one_plus_w: false,
        mrope: false,
        dense_ffn: 0,
        swiglu: None,
        hy4: None,
        inkling2: None,
        deepseek: None,
        nemochonk: Some(g),
        muse: None,
    })
}

/// A residual connection: three read logits, and for a sublayer that writes, three write and retention logits.
struct Conn {
    read: DeviceBuffer,
    write: Option<(DeviceBuffer, DeviceBuffer)>,
}

// One per block, built once at load: the size of the larger variant costs nothing.
#[allow(clippy::large_enum_variant)]
enum Mixer {
    Gdp {
        wq: Linear,
        wk: Linear,
        wv: Linear,
        gate: Linear,
        decay: Linear,
        beta: Linear,
        wo: Linear,
        conv: [DeviceBuffer; 3],
        a_log: DeviceBuffer,
        dt_bias: DeviceBuffer,
        o_norm: DeviceBuffer,
    },
    Mqa(Mqa),
}

/// A sparse MQA mixer: 16 query heads, one K/V head of 256, and its indexer.
struct Mqa {
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    ix: Indexer,
}

/// The sparse attention's indexer: a LayerNorm'd query of `index_heads` x 128, a LayerNorm'd key of 128 cached per
/// position, and a weight per head.
struct Indexer {
    q_norm: (DeviceBuffer, DeviceBuffer),
    wq: Linear,
    wk: Linear,
    k_norm: (DeviceBuffer, DeviceBuffer),
    weights: DeviceBuffer,
}

// One per block, built once at load: the size of the larger variant costs nothing.
#[allow(clippy::large_enum_variant)]
enum Ffn {
    None,
    Dense {
        conn: Conn,
        norm: DeviceBuffer,
        w1: Linear,
        w2: Linear,
    },
    Moe(Box<Moe>),
}

struct Moe {
    conn: Conn,
    norm: DeviceBuffer,
    shortcut: Conn,
    shortcut_norm: DeviceBuffer,
    x: Experts,
}

/// A latent MoE: the router and the latent projections read the shortcut, the shared expert the feed-forward input.
struct Experts {
    gate: Linear,
    bias: DeviceBuffer,
    down: Linear,
    up: Linear,
    latent_norm: DeviceBuffer,
    shared_w1: Linear,
    shared_w2: Linear,
    /// The routed experts in bands of consecutive experts (#382); one MXFP4 band for a file without bands.
    bands: Vec<ExpertBand>,
}

/// The experts `lo .. hi` of a layer, each projection at its width.
struct ExpertBand {
    lo: usize,
    hi: usize,
    w1: BandStack,
    w2: BandStack,
}

/// One projection of a band: `bits` 4 is the release's MXFP4 (`[n, rows, K/2]` e2m1 pairs, `[n, rows, K/32]` e8m0),
/// 3 and 2 are MLS3 and MLS2 on rotated inputs (`[n, rows, K]` codes, `[n, rows, K/128]` fp16).
struct BandStack {
    bits: usize,
    q: DeviceBuffer,
    s: DeviceBuffer,
}

impl BandStack {
    /// The slotwise and the SIMD grouped kernel of this width.
    fn kernels(&self) -> (&'static str, &'static str) {
        match self.bits {
            4 => ("nc_mx4_slots_h", "nc_moe_mx4_simd"),
            3 => ("nc_mls3_slots_h", "nc_moe_mls3_simd"),
            _ => ("nc_mls2_slots_h", "nc_moe_mls2_simd"),
        }
    }
}

impl Experts {
    /// The file without bands: one MXFP4 stack, which keeps the matrix-core kernels it always ran.
    fn plain(&self) -> bool {
        self.bands.len() == 1 && self.bands[0].w1.bits == 4 && self.bands[0].w2.bits == 4
    }

    /// The first expert whose projection (0: w1, 1: w2) reads rotated inputs, if any: the loader keeps the 4-bit
    /// bands of each projection first, so the rotated rows are those of the experts from here on.
    fn rotated_from(&self, proj: usize) -> Option<usize> {
        self.bands
            .iter()
            .find(|b| (if proj == 0 { &b.w1 } else { &b.w2 }).bits < 4)
            .map(|b| b.lo)
    }
}

struct Block {
    spec: BlockSpec,
    conn: Conn,
    norm: DeviceBuffer,
    mixer: Mixer,
    ffn: Ffn,
}

pub(crate) struct Weights {
    pub g: Geometry,
    blocks: Vec<Block>,
    readout: DeviceBuffer,
    norm: DeviceBuffer,
    /// The buffers of a forward, kept between calls and grown only when a call has more tokens: allocating them per
    /// call cost a host round trip each and a synchronization to free them.
    bufs: std::sync::Mutex<Option<Step>>,
    /// The indexer's scores [T, context], grown with the context.
    scores: std::sync::Mutex<Option<DeviceBuffer>>,
    /// The head's rows, GEMM scratch and logits, for up to `.0` rows of logits.
    head: std::sync::Mutex<Option<(usize, [DeviceBuffer; 5])>>,
    mtp: Option<Mtp>,
    pub(crate) vision: Option<crate::nemochonk_vision::Vision>,
}

/// The MTP head (depth 3 by reapplication): `[norm_e(embed(token)) | norm_h(h)]` projected to the hidden size, one
/// layer of sparse MQA and latent MoE on a single residual stream, the final norm, and the shared head.
struct Mtp {
    norm_e: DeviceBuffer,
    norm_h: DeviceBuffer,
    linear: Linear,
    attn_norm: DeviceBuffer,
    attn: Mqa,
    ffn_norm: DeviceBuffer,
    shortcut_norm: DeviceBuffer,
    x: Experts,
    norm: DeviceBuffer,
}

/// The rows of a verify the speculative state keeps: a verify is at most this wide.
const SPEC_ROWS: usize = crate::weights::GEMV_MAX_T;

/// A session's speculative state. The MTP runs one row behind the target: a row's hidden state goes through the
/// head with the token that follows it, so the last row of a call waits for the next call (or for the draft's
/// `bonus`). A verify's rows wait for the rollback, which says how many of them stay.
pub(crate) struct Spec {
    /// The MTP layer's K, V and indexer key per position.
    kv: (DeviceBuffer, DeviceBuffer),
    ikb: DeviceBuffer,
    /// Positions of the MTP cache that hold committed rows.
    len: usize,
    /// Rows waiting for the head: their hidden states, and the tokens that follow all but the last.
    h: DeviceBuffer,
    pend: usize,
    pend_next: Vec<u32>,
    /// The last MTP output, the hidden state the next chained draft reads.
    out: DeviceBuffer,
    /// A verify in flight: its width and tokens, and per GDP layer the states after each of its rows.
    verify: Option<Vec<u32>>,
    gdp_snap: Vec<DeviceBuffer>,
    conv_snap: Vec<DeviceBuffer>,
    /// A call's hidden rows while the head runs on the buffers they came from, and the pending rows' next tokens.
    hold: DeviceBuffer,
    tok: DeviceBuffer,
}

/// What a prompt snapshot keeps of the MTP state: its cache rows are positional like the KV, so the committed length
/// and the rows still waiting for the head are enough to put it back in line with the session (#385).
pub(crate) struct SpecSnap {
    len: usize,
    pend: usize,
    pend_next: Vec<u32>,
    h: DeviceBuffer,
}

impl SpecSnap {
    pub(crate) fn bytes(&self) -> usize {
        self.h.len()
    }
}

impl Spec {
    /// Every row the MTP cache holds is one the session holds, and outside a verify the pending rows close the gap.
    fn check(&self, sess_len: usize) {
        debug_assert!(
            self.len <= sess_len && (self.verify.is_some() || self.len + self.pend == sess_len),
            "nemochonk MTP out of line: {} + {} pending against a session of {sess_len}",
            self.len,
            self.pend
        );
    }

    /// Back to an empty session.
    pub(crate) fn reset(&mut self) {
        self.len = 0;
        self.pend = 0;
        self.pend_next.clear();
        self.verify = None;
    }

    pub(crate) fn new_snap(&self) -> Result<SpecSnap> {
        Ok(SpecSnap {
            len: 0,
            pend: 0,
            pend_next: Vec::new(),
            h: DeviceBuffer::alloc(self.h.len())?,
        })
    }

    pub(crate) fn save(&self, snap: &mut SpecSnap, st: &malleus_device::Stream) -> Result<()> {
        ensure!(self.verify.is_none(), "snapshot during a nemochonk verify");
        crate::session::copy_state(&mut snap.h, &self.h, st)?;
        snap.len = self.len;
        snap.pend = self.pend;
        snap.pend_next = self.pend_next.clone();
        Ok(())
    }

    pub(crate) fn restore(&mut self, snap: &SpecSnap, sess_len: usize, st: &malleus_device::Stream) -> Result<()> {
        crate::session::copy_state(&mut self.h, &snap.h, st)?;
        self.len = snap.len;
        self.pend = snap.pend;
        self.pend_next = snap.pend_next.clone();
        self.verify = None;
        self.check(sess_len);
        Ok(())
    }
}

/// Whether drafting uses the MTP head: the file carries it and `MALLEUS_NC_MTP=1` (opt-in until it is measured).
pub(crate) fn has_draft(model: &Model) -> bool {
    model.nemochonk.as_ref().is_some_and(|w| w.mtp.is_some()) && std::env::var("MALLEUS_NC_MTP").is_ok_and(|v| v == "1")
}

/// Chained drafts per block (`MALLEUS_NC_MTP_DEPTH`): the head was trained to depth 3, but a third draft is rarely
/// taken and widens a verify that reads more experts per row; 2 served fastest on gfx1151 (#371).
fn mtp_depth() -> usize {
    std::env::var("MALLEUS_NC_MTP_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
}

fn conn(src: &dyn TensorSource, up: &mut Uploader, prefix: &str, writes: bool) -> Result<Conn> {
    let read = if src.info(&format!("{prefix}.reader.read_logit")).is_some() {
        up.tensor(src, &format!("{prefix}.reader.read_logit"), &[3])?
    } else {
        up.tensor(src, &format!("{prefix}.read_logit"), &[3])?
    };
    let write = if writes {
        Some((
            up.tensor(src, &format!("{prefix}.writer.write_logit"), &[3])?,
            up.tensor(src, &format!("{prefix}.writer.discount.retention_logit"), &[3])?,
        ))
    } else {
        None
    };
    Ok(Conn { read, write })
}

fn f32_vec(src: &dyn TensorSource, name: &str, n: usize) -> Result<Vec<f32>> {
    let info = src.info(name).with_context(|| format!("missing tensor {name}"))?;
    let raw = src.read_all(name)?;
    Ok(match info.dtype {
        DType::F32 => raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        DType::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::bf16::from_le_bytes(*b).to_f32())
            .collect(),
        d => bail!("{name}: {d:?} is not a vector"),
    })
    .and_then(|v: Vec<f32>| {
        ensure!(v.len() == n, "{name}: {} values, expected {n}", v.len());
        Ok(v)
    })
}

fn load_mqa(src: &dyn TensorSource, up: &mut Uploader, a: &str, g: &Geometry) -> Result<Mqa> {
    let (hd, nq, d, ih, idim) = (g.hidden, g.mqa_heads, g.mqa_dim, g.index_heads, g.index_dim);
    let ix = format!("{a}.indexer");
    let pair = |up: &mut Uploader, n: &str, len: usize| -> Result<(DeviceBuffer, DeviceBuffer)> {
        Ok((
            up.tensor(src, &format!("{ix}.{n}.weight"), &[len])?,
            up.tensor(src, &format!("{ix}.{n}.bias"), &[len])?,
        ))
    };
    Ok(Mqa {
        wq: up.linear(src, &format!("{a}.wq"), nq * d, hd)?,
        wk: up.linear(src, &format!("{a}.wk"), d, hd)?,
        wv: up.linear(src, &format!("{a}.wv"), d, hd)?,
        wo: up.linear(src, &format!("{a}.wo"), hd, nq * d)?,
        ix: Indexer {
            q_norm: pair(up, "q_input_norm", hd)?,
            wq: up.linear(src, &format!("{ix}.wq_b"), ih * idim, hd)?,
            wk: up.linear(src, &format!("{ix}.wk"), idim, hd)?,
            k_norm: pair(up, "k_norm", idim)?,
            weights: up.tensor(src, &format!("{ix}.weights_proj.weight"), &[ih, hd])?,
        },
    })
}

fn load_experts(src: &dyn TensorSource, up: &mut Uploader, p: &str, g: &Geometry) -> Result<Experts> {
    let (hd, e, l, eh) = (g.hidden, g.experts, g.latent, g.expert_hidden);
    let stack = |name: &str, n: usize, rows: usize, k: usize, up: &mut Uploader| -> Result<BandStack> {
        let info = src.info(name).with_context(|| format!("missing tensor {name}"))?;
        Ok(match info.dtype {
            DType::F4E2M1 => BandStack {
                bits: 4,
                q: up.typed(src, name, DType::F4E2M1, &[n, rows, k / 2])?,
                s: up.typed(src, &format!("{name}.scales"), DType::F8E8M0, &[n, rows, k / 32])?,
            },
            dt @ (DType::Mls3 | DType::Mls2) => BandStack {
                bits: if dt == DType::Mls3 { 3 } else { 2 },
                q: up.typed(src, name, dt, &[n, rows, k])?,
                s: up.typed(src, &format!("{name}.scales"), DType::F16, &[n, rows, k / 128])?,
            },
            dt => bail!("{name}: experts in {dt:?}, expected MXFP4, MLS3 or MLS2"),
        })
    };
    let (w1n, w2n) = (format!("{p}.experts.w1"), format!("{p}.experts.w2"));
    let mut bands = Vec::new();
    if src.info(&w1n).is_some() {
        bands.push(ExpertBand {
            lo: 0,
            hi: e,
            w1: stack(&w1n, e, eh, l, up)?,
            w2: stack(&w2n, e, l, eh, up)?,
        });
    } else {
        // A banded file (`malleus band`): `.band0`, `.band1`, ... in expert order.
        let mut lo = 0;
        while let Some(info) = src.info(&format!("{w1n}.band{}", bands.len())) {
            let (i, n) = (bands.len(), *info.shape.first().context("expert band shape")?);
            bands.push(ExpertBand {
                lo,
                hi: lo + n,
                w1: stack(&format!("{w1n}.band{i}"), n, eh, l, up)?,
                w2: stack(&format!("{w2n}.band{i}"), n, l, eh, up)?,
            });
            lo += n;
        }
        ensure!(
            !bands.is_empty() && lo == e,
            "{p}: the expert bands cover {lo} of {e} experts"
        );
        for proj in 0..2 {
            let bits: Vec<usize> = bands
                .iter()
                .map(|b| if proj == 0 { b.w1.bits } else { b.w2.bits })
                .collect();
            ensure!(
                bits.windows(2).all(|w| w[0] == 4 || w[1] < 4),
                "{p}: a 4-bit band after a 3- or 2-bit one ({bits:?}); the rotated rows must be the last experts"
            );
        }
    }
    Ok(Experts {
        gate: up.linear(src, &format!("{p}.gate"), e, hd)?,
        bias: DeviceBuffer::from_slice(&f32_vec(src, &format!("{p}.router_biases"), e)?)?,
        down: up.linear(src, &format!("{p}.routed_expert_down_proj"), l, hd)?,
        up: up.linear(src, &format!("{p}.routed_expert_up_proj"), hd, l)?,
        latent_norm: up.tensor(src, &format!("{p}.routed_expert_norm.weight"), &[l])?,
        shared_w1: up.linear(src, &format!("{p}.shared_experts.w1"), eh, hd)?,
        shared_w2: up.linear(src, &format!("{p}.shared_experts.w2"), hd, eh)?,
        bands,
    })
}

impl Weights {
    pub(crate) fn load(
        src: &dyn TensorSource,
        g: Geometry,
        up: &mut Uploader,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Self> {
        let hd = g.hidden;
        let mut blocks = Vec::with_capacity(g.blocks.len());
        for (bi, spec) in g.blocks.iter().enumerate() {
            let p = format!("layers.{}", spec.mixer);
            let a = format!("{p}.attention");
            let mixer = if spec.gdp {
                let (h, nh, dk, dv) = (g.gdp_heads, g.householder, g.gdp_dk, g.gdp_dv);
                Mixer::Gdp {
                    wq: up.linear(src, &format!("{a}.wq"), h * dk, hd)?,
                    wk: up.linear(src, &format!("{a}.wk"), h * nh * dk, hd)?,
                    wv: up.linear(src, &format!("{a}.wv"), h * nh * dv, hd)?,
                    gate: up.linear(src, &format!("{a}.wo_gate"), h * dv, hd)?,
                    decay: up.linear(src, &format!("{a}.w_decay"), h, hd)?,
                    beta: up.linear(src, &format!("{a}.w_beta"), h * nh, hd)?,
                    wo: up.linear(src, &format!("{a}.wo"), hd, h * dv)?,
                    conv: [
                        up.tensor(src, &format!("{a}.q_conv1d.weight"), &[h * dk, 4])?,
                        up.tensor(src, &format!("{a}.k_conv1d.weight"), &[h * nh * dk, 4])?,
                        up.tensor(src, &format!("{a}.v_conv1d.weight"), &[h * nh * dv, 4])?,
                    ],
                    a_log: up.tensor(src, &format!("{a}.decay.A_log"), &[h])?,
                    dt_bias: up.tensor(src, &format!("{a}.decay.dt_bias"), &[h])?,
                    o_norm: up.tensor(src, &format!("{a}.o_norm.weight"), &[h * dv])?,
                }
            } else {
                Mixer::Mqa(load_mqa(src, up, &a, &g)?)
            };
            let ffn = match spec.ffn {
                FfnKind::None => Ffn::None,
                FfnKind::Dense(i) => {
                    let f = format!("layers.{i}");
                    Ffn::Dense {
                        conn: conn(src, up, &format!("{f}.ffn_connection"), true)?,
                        norm: up.tensor(src, &format!("{f}.ffn_norm.weight"), &[hd])?,
                        w1: up.linear(src, &format!("{f}.ffn.ffn.w1"), g.dense_hidden, hd)?,
                        w2: up.linear(src, &format!("{f}.ffn.ffn.w2"), hd, g.dense_hidden)?,
                    }
                }
                FfnKind::Moe => Ffn::Moe(Box::new(Moe {
                    conn: conn(src, up, &format!("{p}.ffn_connection"), true)?,
                    norm: up.tensor(src, &format!("{p}.ffn_norm.weight"), &[hd])?,
                    shortcut: conn(src, up, &format!("{p}.shortcut_moe_reader"), false)?,
                    shortcut_norm: up.tensor(src, &format!("{p}.shortcut_moe_pre_norm.weight"), &[hd])?,
                    x: load_experts(src, up, &p, &g)?,
                })),
            };
            blocks.push(Block {
                spec: *spec,
                conn: conn(src, up, &format!("{p}.attention_connection"), true)?,
                norm: up.tensor(src, &format!("{p}.attention_norm.weight"), &[hd])?,
                mixer,
                ffn,
            });
            progress(bi + 1, g.blocks.len());
        }
        let mtp = if src.info("mtp_linear.weight").is_some() {
            let p = "mtp_layers.0";
            Some(Mtp {
                norm_e: up.tensor(src, "mtp_norm_e.weight", &[hd])?,
                norm_h: up.tensor(src, "mtp_norm_h.weight", &[hd])?,
                linear: up.linear(src, "mtp_linear", hd, 2 * hd)?,
                attn_norm: up.tensor(src, &format!("{p}.attention_norm.weight"), &[hd])?,
                attn: load_mqa(src, up, &format!("{p}.attention"), &g)?,
                ffn_norm: up.tensor(src, &format!("{p}.ffn_norm.weight"), &[hd])?,
                shortcut_norm: up.tensor(src, &format!("{p}.shortcut_moe_pre_norm.weight"), &[hd])?,
                x: load_experts(src, up, p, &g)?,
                norm: up.tensor(src, "mtp_norm.weight", &[hd])?,
            })
        } else {
            None
        };
        let vision = match g.vision.clone() {
            Some(vg) if src.info("vision_encoder.ln_pre.weight").is_some() => {
                Some(crate::nemochonk_vision::Vision::load(src, vg, g.hidden, up)?)
            }
            _ => None,
        };
        Ok(Self {
            mtp,
            vision,
            readout: up.tensor(src, "wide_residual_readout.read_logit", &[3])?,
            norm: up.tensor(src, "norm.weight", &[hd])?,
            g,
            blocks,
            bufs: std::sync::Mutex::new(None),
            scores: std::sync::Mutex::new(None),
            head: std::sync::Mutex::new(None),
        })
    }
}

/// The session: per sparse-attention block its K and V (`kv_cache`) and its indexer keys `[max_ctx, 128]` f32, per
/// GDP block its convolution history `[qkv_width, 3]` and its recurrent state `[heads, dv, dk]`.
pub(crate) fn new_session(model: &Model, max_ctx: usize) -> Result<Session> {
    let w = model.nemochonk.as_ref().context("no nemochonk weights")?;
    let g = &w.g;
    let mut s = Session {
        max_ctx,
        rope: None,
        rope_factor: 1.0,
        mscale: 1.0,
        len: 0,
        next_pos: 0,
        kv: Vec::new(),
        conv: Vec::new(),
        rec: Vec::new(),
        attn_part: f32s(1)?,
        mla_part: None,
        conv_snap: Vec::new(),
        dn_rec: Vec::new(),
        dn_np: 0,
        dn_par: 0,
        snap_t: 0,
        mtp_kv: Vec::new(),
        mtp_len: 0,
        mtp_h: None,
        mtp_pos: Vec::new(),
        mtp_out: None,
        mtp_out_pos: [0; 3],
        mtp_chain: 0,
        ple_state: None,
        ngram_ctx: Vec::new(),
        idx_kb: Vec::new(),
        idx_tk: Vec::new(),
        idx_tp: Vec::new(),
        idx_scores: None,
        idx_sel: None,
        idx_sel_part: None,
        idx_sel_cache: Vec::new(),
        idx_cache_len: 0,
        mtp_idx: None,
        idx_list: None,
        ple_snap: None,
        ngram_prev: Vec::new(),
        inkling2: None,
        hy4_spec: None,
        hy4_draft: Default::default(),
        ix_tk: Vec::new(),
        ix_gk: Vec::new(),
        ix_pooled: Vec::new(),
        ix_pos: None,
        nemochonk: None,
    };
    if has_draft(model) {
        let gdp = w.blocks.iter().filter(|b| b.spec.gdp).count();
        let state = g.gdp_heads * g.gdp_dv * g.gdp_dk;
        s.nemochonk = Some(Box::new(Spec {
            kv: kv_cache(max_ctx, g.mqa_dim)?,
            ikb: DeviceBuffer::alloc(max_ctx * g.index_dim * 2)?,
            len: 0,
            h: f32s(SPEC_ROWS * g.hidden)?,
            pend: 0,
            pend_next: Vec::new(),
            out: f32s(g.hidden)?,
            verify: None,
            gdp_snap: (0..gdp).map(|_| f32s(SPEC_ROWS * state)).collect::<Result<_, _>>()?,
            conv_snap: (0..gdp)
                .map(|_| f32s(SPEC_ROWS * g.qkv_width() * 3))
                .collect::<Result<_, _>>()?,
            hold: f32s(g.hidden)?,
            tok: DeviceBuffer::alloc((SPEC_ROWS + 1) * 4)?,
        }));
    }
    for b in &w.blocks {
        if b.spec.gdp {
            s.conv.push(DeviceBuffer::zeroed(g.qkv_width() * 3 * 4)?);
            s.rec.push(DeviceBuffer::zeroed(g.gdp_heads * g.gdp_dv * g.gdp_dk * 4)?);
        } else {
            s.kv.push(kv_cache(max_ctx, g.mqa_dim)?);
            // the indexer keys are fp16 (#371)
            s.idx_kb.push(DeviceBuffer::alloc(max_ctx * g.index_dim * 2)?);
        }
    }
    Ok(s)
}

/// One sparse-attention cache of `max_ctx` rows, fp16: K blocked by 32 keys (the row count rounded up to them) and V
/// row-major, as the gather attention reads them.
fn kv_cache(max_ctx: usize, d: usize) -> Result<(DeviceBuffer, DeviceBuffer)> {
    Ok((
        DeviceBuffer::alloc(max_ctx.div_ceil(32) * 32 * d * 2)?,
        DeviceBuffer::alloc(max_ctx * d * 2)?,
    ))
}

/// Bytes of one session of `ctx` positions.
pub(crate) fn session_bytes(cfg: &Config, ctx: usize) -> u64 {
    let mqa = cfg.kind.iter().filter(|k| **k == MixerKind::Attn).count() as u64;
    let gdp = cfg.kind.len() as u64 - mqa;
    let per_gdp = (cfg.lin_nk * cfg.lin_dk * 4 + cfg.lin_nv * cfg.lin_dv * 3) as u64 * 3 * 4
        + (cfg.lin_nv * cfg.lin_dv * cfg.lin_dk * 4) as u64;
    // K and V, and the indexer's fp16 key of 128; the MTP layer's cache is one more, and its verify snapshots are fixed
    let spec = (SPEC_ROWS as u64) * gdp * ((cfg.lin_nv * cfg.lin_dv * cfg.lin_dk) as u64 * 4 + per_gdp);
    (mqa + 1) * (2 * cfg.head_dim * 2 + 128 * 2) as u64 * (ctx as u64 + 32) + gdp * per_gdp + spec
}

/// Up to this many rows (a decode step, a speculative verify) the sparse attention splits each query's keys over
/// blocks of GATHER_SPLIT_KEYS: one query alone would otherwise run on one block of one CU (#371). The serial step
/// and the verify rows take the same path, so `spec-exact` stays bit-identical.
const GATHER_SPLIT_ROWS: usize = 16;
/// Rows a top-k spreads over many blocks (a step or a verify), from this many keys, and the per-row workspace of
/// `nc_ix_topk_hist` (NC_TKW in the kernel).
const TOPK_SPLIT_ROWS: usize = 16;
const TOPK_SPLIT_KEYS: usize = 16384;
const TOPK_WS_WORDS: usize = 256 + 4 + 2 * 256;
const GATHER_SPLIT_KEYS: usize = 64;

/// How many splits a query's key list needs: it holds at most `index_topk` keys.
fn gather_splits(g: &Geometry) -> usize {
    g.index_topk.div_ceil(GATHER_SPLIT_KEYS)
}

/// The buffers of a forward of up to `cap` rows.
struct Step {
    cap: usize,
    tok: DeviceBuffer,
    // the routed experts: per (token, slot) pair its expert and weight, the expert-sorted order and its tiles, the
    // int8 inputs, the hidden rows and the expert outputs
    r_ids: DeviceBuffer,
    r_wts: DeviceBuffer,
    acc: DeviceBuffer,
    hidden: DeviceBuffer,
    yout: DeviceBuffer,
    offs: DeviceBuffer,
    perm: DeviceBuffer,
    pos: DeviceBuffer,
    tiles: DeviceBuffer,
    ntiles: DeviceBuffer,
    xq: DeviceBuffer,
    xs: DeviceBuffer,
    xg: DeviceBuffer,
    xgs: DeviceBuffer,
    hh: DeviceBuffer,
    // the indexer's selection and per-head weights
    ix_sel: DeviceBuffer,
    ix_wts: DeviceBuffer,
    // the keys each query reads, and the list 0, 1, ... of the queries that read every earlier key
    ix_cnt: DeviceBuffer,
    ix_tk: DeviceBuffer,
    ix_all: DeviceBuffer,
    // the sparse attention's per-split partials, for a forward of at most GATHER_SPLIT_ROWS rows
    attn_part: DeviceBuffer,
    s: DeviceBuffer,
    x: DeviceBuffer,
    sc: DeviceBuffer,
    f: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    c: DeviceBuffer,
    d: DeviceBuffer,
    e: DeviceBuffer,
    u: DeviceBuffer,
    u2: DeviceBuffer,
    xr: DeviceBuffer,
    xh: DeviceBuffer,
    xsc: DeviceBuffer,
}

impl Step {
    fn new(g: &Geometry, t: usize) -> Result<Self> {
        let widest = g
            .dense_hidden
            .max(g.qkv_width())
            .max(g.mqa_heads * g.mqa_dim)
            .max(g.experts);
        let kmax = g.dense_hidden.max(g.mqa_heads * g.mqa_dim);
        let (p, l, eh) = (t * g.top_k, g.latent, g.expert_hidden);
        Ok(Self {
            cap: t,
            tok: DeviceBuffer::alloc(t * 4)?,
            r_ids: DeviceBuffer::alloc(p * 4)?,
            r_wts: f32s(p)?,
            acc: f32s(t * l)?,
            hidden: f32s(p * eh)?,
            yout: f32s(p * l)?,
            offs: DeviceBuffer::alloc((g.experts + 1) * 4)?,
            perm: DeviceBuffer::alloc(p * 4)?,
            pos: DeviceBuffer::alloc(p * 4)?,
            tiles: DeviceBuffer::alloc((p.div_ceil(SIMD_MOE_ROWS) + 3 * g.experts + 1) * 8)?,
            ntiles: DeviceBuffer::alloc(8)?,
            xq: DeviceBuffer::alloc(t * l)?,
            xs: f32s(t * l / 128)?,
            xg: DeviceBuffer::alloc(p * l)?,
            xgs: f32s(p * l / 128)?,
            hh: DeviceBuffer::alloc(p * eh * 2)?,
            ix_sel: DeviceBuffer::alloc(t * g.index_topk * 4)?,
            ix_wts: f32s(t * g.index_heads)?,
            ix_cnt: DeviceBuffer::alloc(t * 4)?,
            // the passes leave it zeroed for the next call; it starts so
            ix_tk: DeviceBuffer::zeroed(t.min(TOPK_SPLIT_ROWS) * TOPK_WS_WORDS * 4)?,
            ix_all: {
                let mut b = DeviceBuffer::alloc(g.index_topk * 4)?;
                b.upload(&(0..g.index_topk as i32).collect::<Vec<_>>())?;
                b
            },
            attn_part: f32s(t.min(GATHER_SPLIT_ROWS) * g.mqa_heads * gather_splits(g) * (g.mqa_dim + 2))?,
            s: f32s(t * 3 * g.hidden)?,
            x: f32s(t * g.hidden)?,
            sc: f32s(t * g.hidden)?,
            f: f32s(t * g.hidden)?,
            a: f32s(t * widest)?,
            b: f32s(t * widest)?,
            c: f32s(t * widest)?,
            d: f32s(t * widest)?,
            e: f32s(t * widest)?,
            u: f32s(t * g.hidden)?,
            u2: f32s(t * g.hidden)?,
            xr: f32s(t * kmax)?,
            xh: DeviceBuffer::alloc(t * kmax * 2)?,
            xsc: f32s(t * kmax.div_ceil(128))?,
        })
    }
}

fn ptr(b: &DeviceBuffer, byte_off: usize) -> Arg {
    Arg::Ptr(b.addr() + byte_off as u64)
}

/// One call over `tokens`; `verify`: the drafts of a speculative step, whose GDP states are kept per row so that
/// `rollback` can drop the rejected ones.
/// `inserts`: rows `[start, start + n)` of the input embeddings replaced by an image's rows ([n, hidden] f32).
pub(crate) fn forward(
    model: &Model,
    sess: &mut Session,
    tokens: &[u32],
    n_logits: usize,
    verify: bool,
    inserts: &[(usize, &DeviceBuffer)],
) -> Result<Vec<f32>> {
    let w = model.nemochonk.as_ref().context("no nemochonk weights")?;
    let g = &w.g;
    let t = tokens.len();
    ensure!(t > 0 && n_logits >= 1 && n_logits <= t, "bad nemochonk step");
    ensure!(
        sess.len + t <= sess.max_ctx,
        "context full ({} + {t} > {})",
        sess.len,
        sess.max_ctx
    );
    let st = &model.stream;
    let k = &model.k;
    let hd = g.hidden;
    let pos0 = sess.len;
    ensure!(
        !verify || (sess.nemochonk.is_some() && t <= SPEC_ROWS),
        "nemochonk: a verify of {t} rows without the MTP state"
    );
    let mut bufs = step_bufs(w, t)?;
    let sp = bufs.as_mut().context("nemochonk buffers")?;
    let ids: Vec<i32> = tokens.iter().map(|&v| v as i32).collect();
    sp.tok.upload(&ids)?;
    let sp = &*sp;
    let ids = &sp.tok;
    k.get("embed_bf16").launch(
        (t as u32, 1, 1),
        (256, 1, 1),
        0,
        st,
        &[(&sp.x).into(), (&model.embed).into(), ids.into(), hd.into()],
    )?;
    for &(start, buf) in inserts {
        let n = buf.len() / (hd * 4);
        ensure!(
            start + n <= t,
            "nemochonk: an image of {n} rows at {start} past the {t}-row call"
        );
        sp.x.copy_from_shared(start * hd * 4, buf, 0, n * hd * 4, st)?;
    }
    model.ew(
        st,
        "nc_streams_init",
        t * hd,
        &[(&sp.s).into(), (&sp.x).into(), t.into(), hd.into()],
    )?;
    let gemm = |out: &DeviceBuffer, x: &DeviceBuffer, l: &Linear| -> Result<()> {
        model.gemm(st, &sp.xr, &sp.xh, &sp.xsc, out, Act::X(x), l, t, false)
    };
    let read = |out: &DeviceBuffer, c: &Conn, norm: &DeviceBuffer| -> Result<()> {
        k.get("nc_wide_read").launch(
            (t as u32, 1, 1),
            (256, 1, 1),
            0,
            st,
            &[
                out.into(),
                (&sp.s).into(),
                (&c.read).into(),
                norm.into(),
                hd.into(),
                g.eps.into(),
            ],
        )?;
        Ok(())
    };
    let write = |c: &Conn, u: &DeviceBuffer, u2: Option<&DeviceBuffer>| -> Result<()> {
        let (wl, rl) = c.write.as_ref().context("a read-only connection cannot write")?;
        let u2 = u2.map_or(Arg::Ptr(0), |b| b.into());
        model.ew(
            st,
            "nc_wide_write",
            t * hd,
            &[
                (&sp.s).into(),
                u.into(),
                u2,
                wl.into(),
                rl.into(),
                g.max_forget.into(),
                t.into(),
                hd.into(),
            ],
        )
    };
    let relu2 = |x: &DeviceBuffer, n: usize| -> Result<()> {
        model.ew(st, "nc_relu2", n, &[x.into(), g.clamp.into(), n.into()])
    };
    // `MALLEUS_NC_DUMP=<dir>`: the streams after every block, for a bisection against the reference's `--dump`.
    let dump = std::env::var("MALLEUS_NC_DUMP").ok();
    let (mut gi, mut mi) = (0usize, 0usize);
    for (bi, b) in w.blocks.iter().enumerate() {
        read(&sp.x, &b.conn, &b.norm)?;
        if let Ffn::Moe(m) = &b.ffn {
            read(&sp.sc, &m.shortcut, &m.shortcut_norm)?;
        }
        match &b.mixer {
            Mixer::Gdp {
                wq,
                wk,
                wv,
                gate,
                decay,
                beta,
                wo,
                conv,
                a_log,
                dt_bias,
                o_norm,
            } => {
                let (h, nh, dk, dv) = (g.gdp_heads, g.householder, g.gdp_dk, g.gdp_dv);
                let qw = g.qkv_width();
                let widths = [h * dk, h * nh * dk, h * nh * dv];
                let conv_state = &sess.conv[gi];
                let snaps = sess.nemochonk.as_deref().filter(|_| verify);
                let csnap = snaps.map_or(Arg::Ptr(0), |sp| (&sp.conv_snap[gi]).into());
                let gsnap = snaps.map_or(Arg::Ptr(0), |sp| (&sp.gdp_snap[gi]).into());
                // q, k and v one after the other into `b`, convolved into one row of `qw` in `a`.
                let mut off = 0;
                for (lin, (cw, wd)) in [wq, wk, wv].into_iter().zip(conv.iter().zip(widths)) {
                    gemm(&sp.b, &sp.x, lin)?;
                    // a prefill splits its rows into chunks of 64; a verify keeps one chunk for its snapshots
                    let chunks = if verify { 1 } else { (t / 64).max(1) };
                    k.get("nc_conv_silu").launch(
                        (wd.div_ceil(256) as u32, chunks as u32, 1),
                        (256, 1, 1),
                        0,
                        st,
                        &[
                            ptr(&sp.a, off * 4),
                            (&sp.b).into(),
                            ptr(conv_state, off * 3 * 4),
                            cw.into(),
                            t.into(),
                            wd.into(),
                            wd.into(),
                            qw.into(),
                            csnap,
                            off.into(),
                            qw.into(),
                        ],
                    )?;
                    off += wd;
                }
                gemm(&sp.c, &sp.x, gate)?;
                gemm(&sp.d, &sp.x, decay)?;
                gemm(&sp.e, &sp.x, beta)?;
                // four lanes a state row and the norms off the token chain, where the geometry allows (#371)
                let gdp4 =
                    nh <= 3 && dv == 64 && g.gdp_dk == 128 && std::env::var("NC_GDP4").map_or(true, |v| v != "0");
                k.get(if gdp4 { "nc_gdp4" } else { "nc_gdp" }).launch(
                    (h as u32, 1, 1),
                    (if gdp4 { 256 } else { dv as u32 }, 1, 1),
                    0,
                    st,
                    &[
                        (&sp.b).into(),
                        (&sess.rec[gi]).into(),
                        (&sp.a).into(),
                        qw.into(),
                        (&sp.d).into(),
                        (&sp.e).into(),
                        a_log.into(),
                        dt_bias.into(),
                        t.into(),
                        h.into(),
                        nh.into(),
                        gsnap,
                    ],
                )?;
                k.get("nc_gated_norm").launch(
                    ((t * h) as u32, 1, 1),
                    (dv as u32, 1, 1),
                    0,
                    st,
                    &[
                        (&sp.a).into(),
                        (&sp.b).into(),
                        (&sp.c).into(),
                        (h * dv).into(),
                        o_norm.into(),
                        h.into(),
                        dv.into(),
                        g.eps.into(),
                    ],
                )?;
                gemm(&sp.u, &sp.a, wo)?;
                gi += 1;
            }
            Mixer::Mqa(a) => {
                let (kc, vc) = &sess.kv[mi];
                mqa(model, w, sp, a, (kc, vc, &sess.idx_kb[mi]), t, pos0, sess.max_ctx)?;
                mi += 1;
            }
        }
        write(&b.conn, &sp.u, None)?;
        match &b.ffn {
            Ffn::None => {}
            Ffn::Dense { conn, norm, w1, w2 } => {
                read(&sp.f, conn, norm)?;
                gemm(&sp.a, &sp.f, w1)?;
                relu2(&sp.a, t * g.dense_hidden)?;
                gemm(&sp.u, &sp.a, w2)?;
                write(conn, &sp.u, None)?;
            }
            Ffn::Moe(m) => {
                read(&sp.f, &m.conn, &m.norm)?;
                moe(model, sp, g, &m.x, t)?;
                write(&m.conn, &sp.u, Some(&sp.u2))?;
            }
        }
        if let Some(dir) = &dump {
            st.synchronize()?;
            let v: Vec<f32> = sp.s.download(t * 3 * hd)?;
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/{bi:02}.f32"), bytes)?;
        }
    }
    // The head reads the last `n_logits` rows.
    k.get("nc_wide_read").launch(
        (t as u32, 1, 1),
        (256, 1, 1),
        0,
        st,
        &[
            (&sp.x).into(),
            (&sp.s).into(),
            (&w.readout).into(),
            (&w.norm).into(),
            hd.into(),
            g.eps.into(),
        ],
    )?;
    let mut head = w.head.lock().unwrap_or_else(|e| e.into_inner());
    if head.as_ref().is_none_or(|(n, _)| *n < n_logits) {
        *head = None;
        *head = Some((
            n_logits,
            [
                f32s(n_logits * hd)?,
                f32s(n_logits * g.vocab)?,
                f32s(n_logits * hd)?,
                DeviceBuffer::alloc(n_logits * hd * 2)?,
                f32s(n_logits * hd / 128)?,
            ],
        ));
    }
    let [rows, logits, xr, xh, xsc] = &mut head.as_mut().context("nemochonk head")?.1;
    rows.copy_from(0, &sp.x, (t - n_logits) * hd * 4, n_logits * hd * 4, st)?;
    model.gemm(st, xr, xh, xsc, logits, Act::X(rows), &model.lm_head, n_logits, false)?;
    if let Some(spec) = sess.nemochonk.as_deref_mut() {
        let mtp = w.mtp.as_ref().context("nemochonk: MTP state without the head")?;
        if verify {
            // the rows wait for the rollback, which says how many of them are kept
            spec.h.copy_from(0, &sp.x, 0, t * hd * 4, st)?;
            spec.verify = Some(tokens.to_vec());
            spec.pend = 0;
            spec.pend_next.clear();
        } else {
            flush(model, w, mtp, spec, sp, tokens, sess.max_ctx)?;
        }
    }
    st.synchronize()?;
    sess.len += t;
    sess.next_pos += t as i64;
    if let Some(spec) = sess.nemochonk.as_deref() {
        spec.check(sess.len);
    }
    Ok(logits.download(n_logits * g.vocab)?)
}

fn gemm(model: &Model, sp: &Step, out: &DeviceBuffer, x: &DeviceBuffer, l: &Linear, t: usize) -> Result<()> {
    model.gemm(&model.stream, &sp.xr, &sp.xh, &sp.xsc, out, Act::X(x), l, t, false)
}

/// A sparse MQA mixer over `t` rows at positions `pos0..`: reads `sp.x`, writes `sp.u`, appends to `cache` (K, V and
/// the indexer key).
/// Debug (`NC_IXW_CHECK`): the share of each row's selection the f32 scores would also pick, against `sel`.
#[allow(clippy::too_many_arguments)]
fn ix_check(
    model: &Model,
    sp: &Step,
    ikc: &DeviceBuffer,
    sel: &DeviceBuffer,
    wts: &DeviceBuffer,
    ih: usize,
    pos0: usize,
    t: usize,
    n: usize,
    topk: usize,
) -> Result<()> {
    let (st, k) = (&model.stream, &model.k);
    let scores = f32s(t * n)?;
    let reference = DeviceBuffer::alloc(t * topk * 4)?;
    const KT: usize = 8;
    k.get("nc_ix_score_t").launch(
        (n.div_ceil(32 * KT) as u32, t.div_ceil(16) as u32, 1),
        (512, 1, 1),
        0,
        st,
        &[
            (&scores).into(),
            (&sp.e).into(),
            wts.into(),
            ikc.into(),
            ih.into(),
            pos0.into(),
            n.into(),
            t.into(),
            KT.into(),
        ],
    )?;
    k.get("nc_ix_topk").launch(
        (t as u32, 1, 1),
        (1024, 1, 1),
        0,
        st,
        &[
            (&reference).into(),
            (&scores).into(),
            pos0.into(),
            n.into(),
            topk.into(),
        ],
    )?;
    st.synchronize()?;
    let (a, b) = (sel.download::<i32>(t * topk)?, reference.download::<i32>(t * topk)?);
    let (mut sum, mut min, mut rows) = (0f64, 1f64, 0usize);
    for r in 0..t {
        if pos0 + r < topk {
            continue;
        }
        let mut x: Vec<i32> = a[r * topk..(r + 1) * topk].to_vec();
        let mut y: Vec<i32> = b[r * topk..(r + 1) * topk].to_vec();
        x.sort_unstable();
        y.sort_unstable();
        let (mut i, mut j, mut c) = (0, 0, 0usize);
        while i < topk && j < topk {
            match x[i].cmp(&y[j]) {
                std::cmp::Ordering::Equal => (c, i, j) = (c + 1, i + 1, j + 1),
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        let f = c as f64 / topk as f64;
        sum += f;
        min = min.min(f);
        rows += 1;
    }
    if rows > 0 {
        eprintln!(
            "ixw-check pos0 {pos0} rows {rows}: overlap mean {:.5} min {:.5}",
            sum / rows as f64,
            min
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mqa(
    model: &Model,
    w: &Weights,
    sp: &Step,
    a: &Mqa,
    cache: (&DeviceBuffer, &DeviceBuffer, &DeviceBuffer),
    t: usize,
    pos0: usize,
    max_ctx: usize,
) -> Result<()> {
    let (g, st, k) = (&w.g, &model.stream, &model.k);
    let (hd, nq, d) = (g.hidden, g.mqa_heads, g.mqa_dim);
    ensure!(
        d == 256 && nq <= 16,
        "nemochonk: the gather attention takes 256-dim heads, at most 16 a K/V head"
    );
    let (kc, vc, ikc) = cache;
    // The indexer: its keys are cached from the first position; its selection is needed only once a query
    // sees more than `topk` keys.
    let (ih, idim) = (g.index_heads, g.index_dim);
    gemm(model, sp, &sp.e, &sp.x, &a.ix.wk, t)?;
    k.get("nc_ix_key").launch(
        (t as u32, 1, 1),
        (idim as u32, 1, 1),
        0,
        st,
        &[
            ikc.into(),
            (&sp.e).into(),
            (&a.ix.k_norm.0).into(),
            (&a.ix.k_norm.1).into(),
            pos0.into(),
            g.index_eps.into(),
        ],
    )?;
    let sel = if pos0 + t > g.index_topk {
        let n = pos0 + t;
        let mut sg = w.scores.lock().unwrap_or_else(|e| e.into_inner());
        if sg.as_ref().is_none_or(|b| b.len() < t * n * 4) {
            // an earlier layer of this forward may still be reading the old one
            st.synchronize()?;
            *sg = None;
            // room for more of the context at this width, so a long prompt grows it a few times only
            *sg = Some(f32s(t * (n + 8 * t).min(max_ctx))?);
        }
        let scores = sg.as_ref().context("indexer scores")?;
        let (sel, wts) = (&sp.ix_sel, &sp.ix_wts);
        k.get("nc_ix_prep").launch(
            (t as u32, 1, 1),
            (256, 1, 1),
            0,
            st,
            &[
                (&sp.f).into(),
                wts.into(),
                (&sp.x).into(),
                (&a.ix.q_norm.0).into(),
                (&a.ix.q_norm.1).into(),
                (&a.ix.weights).into(),
                hd.into(),
                ih.into(),
                ((idim as f32).powf(-0.5) * (ih as f32).powf(-0.5)).into(),
                g.index_eps.into(),
            ],
        )?;
        gemm(model, sp, &sp.e, &sp.f, &a.ix.wq, t)?;
        // a prompt chunk scores on the matrix cores, 32 rows a block; a step or a verify, one row
        if model.matrix_cores()
            && t >= 16
            && ih == 4
            && idim == 128
            && std::env::var("NC_IXW").map_or(true, |v| v != "0")
        {
            k.get("nc_ix_score_wmma").launch(
                (n.div_ceil(256) as u32, t.div_ceil(32) as u32, 1),
                (256, 1, 1),
                0,
                st,
                &[
                    scores.into(),
                    (&sp.e).into(),
                    wts.into(),
                    ikc.into(),
                    pos0.into(),
                    n.into(),
                    t.into(),
                ],
            )?;
        } else if t >= 16 && std::env::var("NC_IXT").map_or(true, |v| v != "0") {
            const KT: usize = 8;
            k.get("nc_ix_score_t").launch(
                (n.div_ceil(32 * KT) as u32, t.div_ceil(16) as u32, 1),
                (512, 1, 1),
                0,
                st,
                &[
                    scores.into(),
                    (&sp.e).into(),
                    wts.into(),
                    ikc.into(),
                    ih.into(),
                    pos0.into(),
                    n.into(),
                    t.into(),
                    KT.into(),
                ],
            )?;
        } else {
            k.get("nc_ix_score").launch(
                (t as u32, n.div_ceil(64) as u32, 1),
                (256, 1, 1),
                0,
                st,
                &[
                    scores.into(),
                    (&sp.e).into(),
                    wts.into(),
                    ikc.into(),
                    ih.into(),
                    pos0.into(),
                    n.into(),
                ],
            )?;
        }
        if t <= TOPK_SPLIT_ROWS && n >= TOPK_SPLIT_KEYS && std::env::var("NC_IXTK").map_or(true, |v| v != "0") {
            // a step or a verify: the select over many blocks a row, not one CU a row (#371)
            let nb = n.div_ceil(2048).min(256);
            let span = n.div_ceil(nb);
            let grid = (nb as u32, t as u32, 1);
            let topk = g.index_topk;
            for shift in [24i32, 16, 8, 0] {
                k.get("nc_ix_topk_hist").launch(
                    grid,
                    (256, 1, 1),
                    0,
                    st,
                    &[
                        (&sp.ix_tk).into(),
                        scores.into(),
                        pos0.into(),
                        n.into(),
                        topk.into(),
                        shift.into(),
                        span.into(),
                    ],
                )?;
            }
            k.get("nc_ix_topk_count").launch(
                grid,
                (256, 1, 1),
                0,
                st,
                &[
                    (&sp.ix_tk).into(),
                    scores.into(),
                    pos0.into(),
                    n.into(),
                    topk.into(),
                    span.into(),
                ],
            )?;
            k.get("nc_ix_topk_write").launch(
                grid,
                (256, 1, 1),
                0,
                st,
                &[
                    sel.into(),
                    (&sp.ix_tk).into(),
                    scores.into(),
                    pos0.into(),
                    n.into(),
                    topk.into(),
                    span.into(),
                ],
            )?;
            if std::env::var_os("NC_IXTK_CHECK").is_some() {
                // debug: the one-block select on the same scores must give the same list
                let reference = DeviceBuffer::alloc(t * topk * 4)?;
                k.get("nc_ix_topk").launch(
                    (t as u32, 1, 1),
                    (1024, 1, 1),
                    0,
                    st,
                    &[(&reference).into(), scores.into(), pos0.into(), n.into(), topk.into()],
                )?;
                st.synchronize()?;
                let (a, b) = (sel.download::<i32>(t * topk)?, reference.download::<i32>(t * topk)?);
                ensure!(a == b, "nc_ix_topk_*: selection differs from nc_ix_topk at {n} keys");
            }
        } else {
            k.get("nc_ix_topk").launch(
                (t as u32, 1, 1),
                (1024, 1, 1),
                0,
                st,
                &[sel.into(), scores.into(), pos0.into(), n.into(), g.index_topk.into()],
            )?;
        }
        if t >= 16 && ih == 4 && std::env::var_os("NC_IXW_CHECK").is_some() {
            ix_check(model, sp, ikc, sel, wts, ih, pos0, t, n, g.index_topk)?;
        }
        Some(sel)
    } else {
        None
    };
    gemm(model, sp, &sp.a, &sp.x, &a.wq, t)?;
    gemm(model, sp, &sp.b, &sp.x, &a.wk, t)?;
    gemm(model, sp, &sp.c, &sp.x, &a.wv, t)?;
    k.get("nc_kv_store").launch(
        (t as u32, 1, 1),
        (d as u32, 1, 1),
        0,
        st,
        &[kc.into(), vc.into(), (&sp.b).into(), (&sp.c).into(), pos0.into()],
    )?;
    k.get("nc_gather_cnt").launch(
        (t.div_ceil(256) as u32, 1, 1),
        (256, 1, 1),
        0,
        st,
        &[(&sp.ix_cnt).into(), t.into(), pos0.into(), g.index_topk.into()],
    )?;
    // all 16 query heads of a row share its one K/V head: they are the rows of the WMMA tiles (#359)
    let (list, stride) = sel.map_or((&sp.ix_all, 0), |s| (s, g.index_topk));
    let ctx_pad = max_ctx.div_ceil(32) * 32;
    let scale = (d as f32).powf(-0.5);
    // the WMMA kernel is four waves of 32; the vector one on a target without matrix cores, a thread a head dim (#382)
    let mc = model.matrix_cores();
    let (gq1, gq1s, gather_threads): (&str, &str, u32) = if mc {
        ("attention_gather_q1", "attention_gather_q1s", 128)
    } else {
        ("attention_gather_q1v", "attention_gather_q1sv", 256)
    };
    if t <= GATHER_SPLIT_ROWS {
        let ns = gather_splits(g);
        k.get(gq1s).launch(
            (t as u32, 1, ns as u32),
            (gather_threads, 1, 1),
            0,
            st,
            &[
                (&sp.attn_part).into(),
                (&sp.a).into(),
                kc.into(),
                vc.into(),
                list.into(),
                (&sp.ix_cnt).into(),
                t.into(),
                pos0.into(),
                ctx_pad.into(),
                nq.into(),
                1usize.into(),
                stride.into(),
                1usize.into(),
                scale.into(),
                GATHER_SPLIT_KEYS.into(),
                ns.into(),
            ],
        )?;
        k.get("attention_combine").launch(
            ((t * nq) as u32, 1, 1),
            (d as u32, 1, 1),
            0,
            st,
            &[(&sp.d).into(), (&sp.attn_part).into(), ns.into()],
        )?;
    } else {
        k.get(gq1).launch(
            (t as u32, 1, 1),
            (gather_threads, 1, 1),
            0,
            st,
            &[
                (&sp.d).into(),
                (&sp.a).into(),
                kc.into(),
                vc.into(),
                list.into(),
                (&sp.ix_cnt).into(),
                t.into(),
                pos0.into(),
                ctx_pad.into(),
                nq.into(),
                1usize.into(),
                stride.into(),
                1usize.into(),
                scale.into(),
            ],
        )?;
    }
    gemm(model, sp, &sp.u, &sp.d, &a.wo, t)?;
    Ok(())
}

/// A latent MoE over `t` rows: the shared expert reads `sp.f` into `sp.u`, the routed experts the shortcut `sp.sc`
/// into `sp.u2`.
fn moe(model: &Model, sp: &Step, g: &Geometry, x: &Experts, t: usize) -> Result<()> {
    gemm(model, sp, &sp.a, &sp.f, &x.shared_w1, t)?;
    model.ew(
        &model.stream,
        "nc_relu2",
        t * g.expert_hidden,
        &[(&sp.a).into(), g.clamp.into(), (t * g.expert_hidden).into()],
    )?;
    gemm(model, sp, &sp.u, &sp.a, &x.shared_w2, t)?;
    routed(model, sp, g, x, t)
}

/// The forward buffers, grown to `t` rows when a call needs more.
fn step_bufs(w: &Weights, t: usize) -> Result<std::sync::MutexGuard<'_, Option<Step>>> {
    let mut bufs = w.bufs.lock().unwrap_or_else(|e| e.into_inner());
    if bufs.as_ref().is_none_or(|b| b.cap < t) {
        *bufs = None;
        *bufs = Some(Step::new(&w.g, t)?);
    }
    Ok(bufs)
}

/// The MTP rows a call makes ready: the row pending from before with this call's first token, then this call's rows
/// but the last with the tokens that follow them; the last row waits. `sp.x` holds this call's hidden rows.
fn flush(
    model: &Model,
    w: &Weights,
    mtp: &Mtp,
    spec: &mut Spec,
    sp: &Step,
    tokens: &[u32],
    max_ctx: usize,
) -> Result<()> {
    let (st, hd, t) = (&model.stream, w.g.hidden, tokens.len());
    if spec.hold.len() < t * hd * 4 {
        spec.hold = f32s(t * hd)?;
    }
    spec.hold.copy_from(0, &sp.x, 0, t * hd * 4, st)?;
    if spec.pend > 0 {
        let mut ids: Vec<i32> = spec.pend_next.iter().map(|&v| v as i32).collect();
        ids.push(tokens[0] as i32);
        spec.tok.upload(&ids)?;
        let k = spec.pend;
        mtp_rows(
            model,
            w,
            mtp,
            spec,
            sp,
            &spec.h,
            (&spec.tok).into(),
            k,
            spec.len,
            max_ctx,
            false,
        )?;
        spec.len += k;
    }
    if t > 1 {
        mtp_rows(
            model,
            w,
            mtp,
            spec,
            sp,
            &spec.hold,
            ptr(&sp.tok, 4),
            t - 1,
            spec.len,
            max_ctx,
            false,
        )?;
        spec.len += t - 1;
    }
    spec.h.copy_from(0, &spec.hold, (t - 1) * hd * 4, hd * 4, st)?;
    spec.pend = 1;
    spec.pend_next.clear();
    Ok(())
}

/// The MTP head over `k` rows of hidden states `h` paired with the tokens at `ids`, at positions `pos0..` of its
/// cache. The last row's output goes to `spec.out`; with `logits`, also its greedy token.
#[allow(clippy::too_many_arguments)]
fn mtp_rows(
    model: &Model,
    w: &Weights,
    m: &Mtp,
    spec: &Spec,
    sp: &Step,
    h: &DeviceBuffer,
    ids: Arg,
    k: usize,
    pos0: usize,
    max_ctx: usize,
    logits: bool,
) -> Result<Option<u32>> {
    let (g, st, kk) = (&w.g, &model.stream, &model.k);
    let hd = g.hidden;
    ensure!(pos0 + k <= max_ctx, "nemochonk MTP: context full");
    let norm = |out: Arg, x: Arg, wt: &DeviceBuffer, rows: usize| -> Result<()> {
        kk.get("nc_rmsnorm").launch(
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            st,
            &[out, x, wt.into(), hd.into(), g.eps.into()],
        )?;
        Ok(())
    };
    let add = |y: &DeviceBuffer, a: &DeviceBuffer| -> Result<()> {
        model.ew(st, "nc_add", k * hd, &[y.into(), a.into(), (k * hd).into()])
    };
    // h is read first: it may be one of the buffers below
    norm((&sp.c).into(), h.into(), &m.norm_h, k)?;
    kk.get("embed_bf16").launch(
        (k as u32, 1, 1),
        (256, 1, 1),
        0,
        st,
        &[(&sp.f).into(), (&model.embed).into(), ids, hd.into()],
    )?;
    norm((&sp.b).into(), (&sp.f).into(), &m.norm_e, k)?;
    model.ew(
        st,
        "nc_cat2",
        k * 2 * hd,
        &[(&sp.d).into(), (&sp.b).into(), (&sp.c).into(), k.into(), hd.into()],
    )?;
    // one residual stream in `sp.s`: x, + attention, + feed-forward
    gemm(model, sp, &sp.s, &sp.d, &m.linear, k)?;
    norm((&sp.x).into(), (&sp.s).into(), &m.attn_norm, k)?;
    norm((&sp.sc).into(), (&sp.s).into(), &m.shortcut_norm, k)?;
    mqa(
        model,
        w,
        sp,
        &m.attn,
        (&spec.kv.0, &spec.kv.1, &spec.ikb),
        k,
        pos0,
        max_ctx,
    )?;
    add(&sp.s, &sp.u)?;
    norm((&sp.f).into(), (&sp.s).into(), &m.ffn_norm, k)?;
    moe(model, sp, g, &m.x, k)?;
    add(&sp.s, &sp.u)?;
    add(&sp.s, &sp.u2)?;
    norm((&spec.out).into(), ptr(&sp.s, (k - 1) * hd * 4), &m.norm, 1)?;
    if !logits {
        return Ok(None);
    }
    let mut head = w.head.lock().unwrap_or_else(|e| e.into_inner());
    if head.as_ref().is_none_or(|(n, _)| *n < 1) {
        *head = None;
        *head = Some((
            1,
            [
                f32s(hd)?,
                f32s(g.vocab)?,
                f32s(hd)?,
                DeviceBuffer::alloc(hd * 2)?,
                f32s(hd / 128)?,
            ],
        ));
    }
    let [top, lg, xr, xh, xsc] = &head.as_ref().context("nemochonk head")?.1;
    // the argmax on the device, one word back, on the drafts' own head when there is one
    let lm = model.draft_head.as_ref().unwrap_or(&model.lm_head);
    model.gemm(st, xr, xh, xsc, lg, Act::X(&spec.out), lm, 1, false)?;
    kk.get("logits_top1")
        .launch((1, 1, 1), (1024, 1, 1), 0, st, &[top.into(), lg.into(), lm.n.into()])?;
    st.synchronize()?;
    let t: Vec<f32> = top.download(1)?;
    Ok(Some(t[0].to_bits()))
}

/// Up to `n` greedy drafts after `bonus`, the token the target just produced: the pending rows go through the head
/// with their next tokens (the last with `bonus`), then the head is reapplied to its own output.
pub(crate) fn draft(model: &Model, sess: &mut Session, bonus: u32, n: usize) -> Result<Vec<u32>> {
    let w = model.nemochonk.as_ref().context("no nemochonk weights")?;
    let mtp = w.mtp.as_ref().context("nemochonk: no MTP head")?;
    let max_ctx = sess.max_ctx;
    let spec = sess.nemochonk.as_deref_mut().context("nemochonk: no MTP state")?;
    if spec.pend == 0 {
        return Ok(Vec::new());
    }
    // the block follows the drafts accepted lately, and stops while a verify would not pay
    let n = crate::hy4::draft_len(sess, n.min(mtp_depth()).min(SPEC_ROWS - 1));
    if n == 0 {
        return Ok(Vec::new());
    }
    let spec = sess.nemochonk.as_deref_mut().context("nemochonk: no MTP state")?;
    let mut bufs = step_bufs(w, SPEC_ROWS + 1)?;
    let sp = bufs.as_mut().context("nemochonk buffers")?;
    let mut ids: Vec<i32> = spec.pend_next.iter().map(|&v| v as i32).collect();
    ids.push(bonus as i32);
    sp.tok.upload(&ids)?;
    let k = spec.pend;
    let sp_ref = &*sp;
    let d = mtp_rows(
        model,
        w,
        mtp,
        spec,
        sp_ref,
        &spec.h,
        (&sp_ref.tok).into(),
        k,
        spec.len,
        max_ctx,
        true,
    )?;
    spec.len += k;
    spec.pend = 0;
    spec.pend_next.clear();
    let mut out = vec![d.context("MTP draft")?];
    // the chained rows write the cache past its committed length: the next rows overwrite them
    while out.len() < n {
        sp.tok.upload(&[*out.last().unwrap_or(&bonus) as i32])?;
        let sp_ref = &*sp;
        let pos = spec.len + out.len() - 1;
        let d = mtp_rows(
            model,
            w,
            mtp,
            spec,
            sp_ref,
            &spec.out,
            (&sp_ref.tok).into(),
            1,
            pos,
            max_ctx,
            true,
        )?;
        out.push(d.context("MTP draft")?);
    }
    Ok(out)
}

/// Drops the last `n` rows of the preceding verify: the GDP states go back to those after the last kept row, the
/// caches are positional, and the kept rows wait for the head with the tokens that follow them.
pub(crate) fn rollback(model: &Model, sess: &mut Session, n: usize) -> Result<()> {
    let w = model.nemochonk.as_ref().context("no nemochonk weights")?;
    let g = &w.g;
    let spec = sess.nemochonk.as_deref_mut().context("nemochonk: no MTP state")?;
    // a round whose draft came back empty ran a plain step, which already flushed the MTP rows
    if n == 0 && spec.verify.is_none() {
        crate::hy4::draft_fared(sess, 0);
        return Ok(());
    }
    let toks = spec.verify.take().context("nemochonk: rollback without a verify")?;
    let t = toks.len();
    ensure!(n < t, "nemochonk: rollback of {n} rows after a {t}-row verify");
    let keep = t - n;
    if n > 0 {
        let st = &model.stream;
        let (sb, cb) = (g.gdp_heads * g.gdp_dv * g.gdp_dk * 4, g.qkv_width() * 3 * 4);
        for (i, (rec, conv)) in sess.rec.iter_mut().zip(sess.conv.iter_mut()).enumerate() {
            rec.copy_from(0, &spec.gdp_snap[i], (keep - 1) * sb, sb, st)?;
            conv.copy_from(0, &spec.conv_snap[i], (keep - 1) * cb, cb, st)?;
        }
        st.synchronize()?;
    }
    sess.len -= n;
    sess.next_pos -= n as i64;
    spec.pend = keep;
    spec.pend_next = toks[1..keep].to_vec();
    spec.check(sess.len);
    crate::hy4::draft_fared(sess, n);
    Ok(())
}

/// From this many tokens the routed experts run as two grouped GEMMs over the expert-sorted pairs; below it, one
/// launch over every (token, slot) pair per projection, whose weight reads a few tokens do not amortize anyway.
const GROUPED_T: usize = 16;

/// The routed half of a MoE block into `sp.u2`: the router on the device, then the chosen experts.
fn routed(model: &Model, sp: &Step, g: &Geometry, m: &Experts, t: usize) -> Result<()> {
    let st = &model.stream;
    let (e, l, topk) = (g.experts, g.latent, g.top_k);
    model.gemm(st, &sp.xr, &sp.xh, &sp.xsc, &sp.b, Act::X(&sp.sc), &m.gate, t, false)?;
    model.gemm(st, &sp.xr, &sp.xh, &sp.xsc, &sp.c, Act::X(&sp.sc), &m.down, t, false)?;
    let (ids, wts) = (&sp.r_ids, &sp.r_wts);
    model.k.get("nc_route").launch(
        (t as u32, 1, 1),
        (256, 1, 1),
        0,
        st,
        &[
            ids.into(),
            wts.into(),
            (&sp.b).into(),
            (&m.bias).into(),
            e.into(),
            topk.into(),
            g.routed_scale.into(),
        ],
    )?;
    let acc = &sp.acc;
    // `MALLEUS_NC_GROUPED=0`: the per-pair path at every size, for an A/B of the grouped GEMMs.
    let grouped_on = std::env::var("MALLEUS_NC_GROUPED").map_or(true, |v| v != "0");
    // A banded file takes the SIMD grouped GEMMs on every target for now: the matrix-core ones read MXFP4 only.
    if grouped_on && t >= GROUPED_T && model.matrix_cores() && m.plain() {
        grouped(model, sp, g, m, t)?;
    } else if grouped_on && t >= GROUPED_T {
        grouped_simd(model, sp, g, m, t)?;
    } else {
        slotwise(model, sp, g, m, t)?;
    }
    model.k.get("nc_rmsnorm").launch(
        (t as u32, 1, 1),
        (256, 1, 1),
        0,
        st,
        &[
            (&sp.e).into(),
            acc.into(),
            (&m.latent_norm).into(),
            l.into(),
            g.eps.into(),
        ],
    )?;
    model.gemm(st, &sp.xr, &sp.xh, &sp.xsc, &sp.u2, Act::X(&sp.e), &m.up, t, false)
}

/// Every (token, slot) pair of both projections, one launch a band each, then the ordered sum into `acc`. The MLS
/// bands read the latent rotated into `yout` (free until the down projection writes it) and the hidden rows of their
/// pairs rotated in place.
fn slotwise(model: &Model, sp: &Step, g: &Geometry, m: &Experts, t: usize) -> Result<()> {
    let st = &model.stream;
    let (l, eh, topk) = (g.latent, g.expert_hidden, g.top_k);
    let r = t * topk;
    let (lat, ids, wts, acc) = (&sp.c, &sp.r_ids, &sp.r_wts, &sp.acc);
    let (hidden, slots) = (&sp.hidden, &sp.yout);
    let rows = 32;
    let launch =
        |b: &ExpertBand, w: &BandStack, out: &DeviceBuffer, x: &DeviceBuffer, n: usize, k: usize, mode: i32| {
            model.k.get(w.kernels().0).launch(
                (n.div_ceil(rows) as u32, r as u32, 1),
                (256, 1, 1),
                0,
                st,
                &[
                    out.into(),
                    x.into(),
                    ids.into(),
                    wts.into(),
                    (&w.q).into(),
                    (&w.s).into(),
                    r.into(),
                    n.into(),
                    k.into(),
                    mode.into(),
                    g.clamp.into(),
                    topk.into(),
                    b.lo.into(),
                    b.hi.into(),
                ],
            )
        };
    if m.rotated_from(0).is_some() {
        model.k.get("hadamard128").launch(
            ((t * l / 128) as u32, 1, 1),
            (128, 1, 1),
            0,
            st,
            &[slots.into(), lat.into(), (&model.signs).into(), l.into()],
        )?;
    }
    for b in &m.bands {
        let x = if b.w1.bits < 4 { slots } else { lat };
        launch(b, &b.w1, hidden, x, eh, l, 1)?;
    }
    if let Some(from) = m.rotated_from(1) {
        rotate_rows(model, hidden, eh, r, Some(ids), &sp.offs, from)?;
    }
    for b in &m.bands {
        launch(b, &b.w2, slots, hidden, l, eh, 3)?;
    }
    model.ew(
        st,
        "nc_slot_sum",
        t * l,
        &[acc.into(), slots.into(), t.into(), l.into(), topk.into()],
    )
}

/// The Hadamard rotation of the rows an MLS band reads, in place: `ids` gives each row's expert (slot order), or the
/// rows are sorted by expert, in fp16, and `offs` says where expert `from` starts.
fn rotate_rows(
    model: &Model,
    x: &DeviceBuffer,
    k: usize,
    rows: usize,
    ids: Option<&DeviceBuffer>,
    offs: &DeviceBuffer,
    from: usize,
) -> Result<()> {
    let name = if ids.is_some() { "nc_rot_rows" } else { "nc_rot_rows_h" };
    model.k.get(name).launch(
        ((k / 128) as u32, rows as u32, 1),
        (128, 1, 1),
        0,
        &model.stream,
        &[
            x.into(),
            (&model.signs).into(),
            k.into(),
            ids.map_or(Arg::U64(0), |b| b.into()),
            offs.into(),
            from.into(),
        ],
    )?;
    Ok(())
}

/// The grouped MoE without matrix cores (#382): the pairs sorted by expert in tiles of 16, the latent rows gathered
/// in that order in fp16 (into `yout`, free until the second projection writes it), both projections tile by tile with each
/// expert's weights streamed once a tile, and the weighted combine into `acc`.
fn grouped_simd(model: &Model, sp: &Step, g: &Geometry, m: &Experts, t: usize) -> Result<()> {
    let (lat, ids, wts, acc) = (&sp.c, &sp.r_ids, &sp.r_wts, &sp.acc);
    let (offs, perm, pos, tiles, ntiles) = (&sp.offs, &sp.perm, &sp.pos, &sp.tiles, &sp.ntiles);
    let st = &model.stream;
    let (e, l, eh, topk) = (g.experts, g.latent, g.expert_hidden, g.top_k);
    let p = t * topk;
    let bt = SIMD_MOE_ROWS;
    model.k.get("moe_sort").launch(
        (1, 1, 1),
        (1024, 1, 1),
        0,
        st,
        &[
            offs.into(),
            perm.into(),
            pos.into(),
            tiles.into(),
            ntiles.into(),
            ids.into(),
            p.into(),
            e.into(),
            bt.into(),
            0i32.into(),
            0i32.into(),
        ],
    )?;
    let (hidden, y) = (&sp.hidden, &sp.yout);
    model.k.get("nc_gather_h").launch(
        (p as u32, 1, 1),
        (256, 1, 1),
        0,
        st,
        &[y.into(), lat.into(), perm.into(), topk.into(), p.into(), l.into()],
    )?;
    // at most one partial tile an expert on top of the full ones
    let nt = p / bt + e;
    let launch =
        |w: &BandStack, b: &ExpertBand, out: &DeviceBuffer, x: &DeviceBuffer, n: usize, k: usize, mode: i32| {
            model.k.get(w.kernels().1).launch(
                (nt as u32, n.div_ceil(512) as u32, 1),
                (256, 1, 1),
                0,
                st,
                &[
                    out.into(),
                    x.into(),
                    (&w.q).into(),
                    (&w.s).into(),
                    offs.into(),
                    tiles.into(),
                    ntiles.into(),
                    n.into(),
                    k.into(),
                    mode.into(),
                    g.clamp.into(),
                    b.lo.into(),
                    b.hi.into(),
                ],
            )
        };
    if let Some(from) = m.rotated_from(0) {
        rotate_rows(model, y, l, p, None, offs, from)?;
    }
    for b in &m.bands {
        launch(&b.w1, b, hidden, y, eh, l, 1)?;
    }
    if let Some(from) = m.rotated_from(1) {
        rotate_rows(model, hidden, eh, p, None, offs, from)?;
    }
    for b in &m.bands {
        launch(&b.w2, b, y, hidden, l, eh, 0)?;
    }
    model.k.get("moe_combine").launch(
        (t as u32, l.div_ceil(1024) as u32, 1),
        (256, 1, 1),
        0,
        st,
        &[
            acc.into(),
            y.into(),
            wts.into(),
            pos.into(),
            topk.into(),
            l.into(),
            0i32.into(),
        ],
    )?;
    Ok(())
}

/// Tile rows of `nc_moe_mx4_simd` (`NC_GT_ROWS` in the kernel).
const SIMD_MOE_ROWS: usize = 16;

/// The pairs sorted by expert, the latent rows quantized to int8 per 128-group (the MXFP4 experts are not rotated)
/// and gathered in that order, a grouped GEMM per projection with the clamped squared ReLU between, and the weighted
/// combine back into each token's row of `acc`.
fn grouped(model: &Model, sp: &Step, g: &Geometry, m: &Experts, t: usize) -> Result<()> {
    let (lat, ids, wts, acc) = (&sp.c, &sp.r_ids, &sp.r_wts, &sp.acc);
    let (offs, perm, pos, tiles, ntiles) = (&sp.offs, &sp.perm, &sp.pos, &sp.tiles, &sp.ntiles);
    let st = &model.stream;
    let (e, l, eh, topk) = (g.experts, g.latent, g.expert_hidden, g.top_k);
    let p = t * topk;
    let bm = crate::engine::MOE_BM;
    let off2 = p.div_ceil(bm) + 1;
    model.k.get("moe_sort").launch(
        (1, 1, 1),
        (1024, 1, 1),
        0,
        st,
        &[
            offs.into(),
            perm.into(),
            pos.into(),
            tiles.into(),
            ntiles.into(),
            ids.into(),
            p.into(),
            e.into(),
            bm.into(),
            (bm / 2).into(),
            off2.into(),
        ],
    )?;
    let quant = |q: &DeviceBuffer, s: &DeviceBuffer, x: &DeviceBuffer, rows: usize, k: usize| -> Result<()> {
        model.k.get("nc_quant_i8_g").launch(
            ((rows * k / 128) as u32, 1, 1),
            (32, 1, 1),
            0,
            st,
            &[q.into(), s.into(), x.into()],
        )?;
        Ok(())
    };
    let (xq, xs, xg, xgs) = (&sp.xq, &sp.xs, &sp.xg, &sp.xgs);
    quant(xq, xs, lat, t, l)?;
    model.k.get("moe_gather_g").launch(
        (p as u32, 1, 1),
        (128, 1, 1),
        0,
        st,
        &[
            xg.into(),
            xgs.into(),
            xq.into(),
            xs.into(),
            perm.into(),
            topk.into(),
            l.into(),
        ],
    )?;
    // the full 64-row tiles, then each expert's remainder on 32-row tiles
    let gemm =
        |out: &DeviceBuffer, x: &DeviceBuffer, xs: &DeviceBuffer, w: &BandStack, n: usize, k: usize| -> Result<()> {
            for (name, tl, cnt, nt) in [
                ("moe_mx4a8", tiles.addr(), ntiles.addr(), p / bm),
                (
                    "moe_mx4a8_m32",
                    tiles.addr() + 8 * off2 as u64,
                    ntiles.addr() + 4,
                    2 * e,
                ),
            ] {
                model.k.get(name).launch(
                    ((nt * n.div_ceil(128)).max(1) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    st,
                    &[
                        out.into(),
                        x.into(),
                        xs.into(),
                        (&w.q).into(),
                        (&w.s).into(),
                        offs.into(),
                        Arg::U64(tl),
                        Arg::U64(cnt),
                        n.into(),
                        k.into(),
                    ],
                )?;
            }
            Ok(())
        };
    let (hidden, hh, y) = (&sp.hidden, &sp.hh, &sp.yout);
    gemm(hidden, xg, xgs, &m.bands[0].w1, eh, l)?;
    // the second projection reads the hidden rows in fp16: int8 per 128-group cannot carry the squared ReLU
    model.ew(
        st,
        "nc_relu2_half",
        p * eh,
        &[hh.into(), hidden.into(), g.clamp.into(), (p * eh).into()],
    )?;
    for (name, tl, cnt, nt) in [
        ("moe_mx4h", tiles.addr(), ntiles.addr(), p / bm),
        ("moe_mx4h_m32", tiles.addr() + 8 * off2 as u64, ntiles.addr() + 4, 2 * e),
    ] {
        model.k.get(name).launch(
            ((nt * l.div_ceil(128)).max(1) as u32, 1, 1),
            (256, 1, 1),
            0,
            st,
            &[
                y.into(),
                hh.into(),
                (&m.bands[0].w2.q).into(),
                (&m.bands[0].w2.s).into(),
                offs.into(),
                Arg::U64(tl),
                Arg::U64(cnt),
                l.into(),
                eh.into(),
            ],
        )?;
    }
    model.k.get("moe_combine").launch(
        (t as u32, l.div_ceil(1024) as u32, 1),
        (256, 1, 1),
        0,
        st,
        &[
            acc.into(),
            y.into(),
            wts.into(),
            pos.into(),
            topk.into(),
            l.into(),
            0i32.into(),
        ],
    )?;
    Ok(())
}

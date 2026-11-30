//! DeepSeek-V4.1 on the device (issue #128): one block of the stack, and the harness that compares it against the
//! host graph stage by stage.
//!
//! The host graph (`crate::deepseek_text`) is the specification, gated against the release's own implementation on
//! real weights (issues #83, #121). A kernel is written against it, one stage at a time, one position at a time —
//! which is what a decode step runs. Three increments live here, each with its gate:
//!
//! - `WindowAttn`: the attention of a *window* layer (layer 0: no compressor, no indexer). The shapes are
//!   `deepseek_text::Attn`: 64 heads of 512, `q_lora` 1280, 8 output groups of 1024, a 128-row ring of raw latents and
//!   a learned sink per head.
//! - `BlockDev::step_attention`: the attention half of the block around it — the sub-layer's hyper-connections (the
//!   mixes, the collapse of the streams, the write back, Sinkhorn included).
//! - `BlockDev::step`: the whole block — the FFN half on top: its own hyper-connections, the router (sqrt-softplus,
//!   the steering bias, the top-k, the renormalisation), the shared expert and the six routed experts of the position,
//!   each read from the file at 2 bits and 9.4 MB. Layer 0 is the block that can run alone: the indexed layers read a
//!   compressed KV their source layers publish, and layer 1 carries an Engram table.
//!
//! The attention reads 127 MB of weights a position for one layer (5.1 GB over the stack, the number the issue starts
//! from) and runs at 1.2 ms against a 0.55 ms memory wall: it is launch-bound at twenty launches a step, the shape the
//! other families hit before their decode was fused. A block is ~60 launches and reads 6 x 9.4 MB of experts per
//! position; the router's selection comes back to the host because the weights are on disk, which is the one round trip
//! a served path would overlap with the previous position.
//!
//! What is *not* here yet: the Engram gather, the compressor and the two-level indexer of the indexed layers, the MTP
//! stages (kept at the release's FP8, so they need a format of their own), the prefill (this path takes one position at
//! a time) and the loops around the block. The gate is the host graph itself: the same quantized weights, the same
//! input, a cosine per stage.

use anyhow::{Context, Result, bail, ensure};
use malleus_device::{Arg, DeviceBuffer, Stream};
use malleus_gguf::TensorSource;

use crate::config::Config;
use crate::engine::{Act, Model};
use crate::upload::Uploader;
use crate::weights::{Linear, Weights};

/// One layer's window attention on the device: the five projections, the four norms, the learned sink and the ring
/// of raw latents a position reads. `step` runs one position and leaves its result in `out`.
pub struct WindowAttn {
    pub heads: usize,
    pub hd: usize,
    pub rope: usize,
    pub groups: usize,
    pub o_lora: usize,
    pub window: usize,
    pub hidden: usize,
    pub q_lora: usize,
    /// The stages a step fills, in order: the normed input, the low-rank query after its norm, the queries after
    /// RoPE, the shared key after RoPE, the sparse attention's output, the same rotated back, the grouped
    /// projection's input and the layer's output. The harness reads them; the hot path only writes them.
    pub xn: DeviceBuffer,
    pub qr: DeviceBuffer,
    pub q: DeviceBuffer,
    pub kv: DeviceBuffer,
    pub att: DeviceBuffer,
    pub or: DeviceBuffer,
    pub g: DeviceBuffer,
    pub out: DeviceBuffer,
    attn_norm: DeviceBuffer,
    q_norm: DeviceBuffer,
    kv_norm: DeviceBuffer,
    sink: DeviceBuffer,
    inv: DeviceBuffer,
    wq_a: Linear,
    wq_b: Linear,
    wkv: Linear,
    /// `wo_a` is block-diagonal over `groups`: one `Linear` per block, each `o_lora` rows wide.
    wo_a: Vec<Linear>,
    wo_b: Linear,
    /// The slices a block of the output projection reads (`or`) and writes (`g`): a GEMV takes whole buffers.
    or_g: Vec<DeviceBuffer>,
    g_g: Vec<DeviceBuffer>,
    /// The ring: `window` rows of `hd` raw latents, key and value at once, at slot `pos % window`.
    ring: DeviceBuffer,
    /// GEMM scratch of the widest input a projection takes (`wo_b`, 8192 wide) for one token. A block reuses it for
    /// its FFN half: the widest input there is the same.
    pub(crate) xr: DeviceBuffer,
    pub(crate) xh: DeviceBuffer,
    pub(crate) xsc: DeviceBuffer,
    eps: f32,
}

/// A buffer and disjoint windows into it. A GEMV takes a whole buffer, so a projection that reads or writes a slice
/// of one needs the slice as a buffer of its own; the windows keep the allocation alive (`into_views`).
fn windows(b: DeviceBuffer, parts: &[(usize, usize)]) -> (DeviceBuffer, Vec<DeviceBuffer>) {
    let mut all = Vec::with_capacity(parts.len() + 1);
    all.push((0, b.len()));
    all.extend_from_slice(parts);
    let mut v = b.into_views(&all);
    let whole = v.remove(0);
    (whole, v)
}

impl WindowAttn {
    /// Loads one layer's attention from a `.malleus` file. Only the attention is read: the shared expert, the router
    /// and the 384 routed experts of the block stay on disk.
    pub fn load(src: &dyn TensorSource, c: &Config, layer: usize) -> Result<Self> {
        let d = c.deepseek.as_ref().context("no deepseek config")?;
        let (heads, hd, rope, ql) = (d.heads, d.head_dim, d.rope, d.q_lora);
        let (groups, o_lora, window) = (d.o_groups, d.o_lora, d.window);
        ensure!(
            hd % 256 == 0 && hd <= 4 * 256,
            "the window kernel reads a {hd}-wide head with 256 threads"
        );
        ensure!(window <= 128, "the window kernel keeps at most 128 scores a head");
        ensure!(
            heads.is_multiple_of(groups),
            "{heads} heads do not split into {groups} output groups"
        );
        let p = |s: &str| format!("layers.{layer}.{s}");
        let vector = |s: &str, n: usize| -> Result<DeviceBuffer> {
            Ok(DeviceBuffer::from_slice(&crate::deepseek_text::load_vector(
                src,
                &p(s),
                n,
            )?)?)
        };
        let mut up = Uploader::new()?;
        // A decode step reads the decode weights: no MLS8 prefill copy.
        up.use_prefill = false;
        let wq_a = up.linear(src, &p("attn.wq_a"), ql, c.hidden)?;
        let wq_b = up.linear(src, &p("attn.wq_b"), heads * hd, ql)?;
        let wkv = up.linear(src, &p("attn.wkv"), hd, c.hidden)?;
        let wo_b = up.linear(src, &p("attn.wo_b"), c.hidden, groups * o_lora)?;
        let per_group = heads * hd / groups;
        let mut wo_a = Vec::with_capacity(groups);
        for g in 0..groups {
            wo_a.push(up.linear_rows(src, &p("attn.wo_a"), groups * o_lora, per_group, g * o_lora, o_lora)?);
        }
        // The window layers rotate at the plain base; an indexed layer would use the longer theta with YaRN.
        let r = &d.rope_params;
        let inv = if d.compress_ratios[layer] > 0 {
            crate::deepseek_text::rope_inv(
                rope,
                r.compress_theta,
                r.original_seq,
                r.factor,
                r.beta_fast,
                r.beta_slow,
            )
        } else {
            crate::deepseek_text::rope_inv(rope, r.theta, 0, 1.0, 0.0, 0.0)
        };
        let (or, or_g) = windows(
            DeviceBuffer::zeroed(heads * hd * 4)?,
            &(0..groups)
                .map(|g| (g * per_group * 4, per_group * 4))
                .collect::<Vec<_>>(),
        );
        let (g, g_g) = windows(
            DeviceBuffer::zeroed(groups * o_lora * 4)?,
            &(0..groups).map(|i| (i * o_lora * 4, o_lora * 4)).collect::<Vec<_>>(),
        );
        let widest = c.hidden.max(ql).max(groups * o_lora);
        Ok(WindowAttn {
            heads,
            hd,
            rope,
            groups,
            o_lora,
            window,
            hidden: c.hidden,
            q_lora: ql,
            xn: DeviceBuffer::zeroed(c.hidden * 4)?,
            qr: DeviceBuffer::zeroed(ql * 4)?,
            q: DeviceBuffer::zeroed(heads * hd * 4)?,
            kv: DeviceBuffer::zeroed(hd * 4)?,
            att: DeviceBuffer::zeroed(heads * hd * 4)?,
            or,
            g,
            out: DeviceBuffer::zeroed(c.hidden * 4)?,
            attn_norm: vector("attn_norm.weight", c.hidden)?,
            q_norm: vector("attn.q_norm.weight", ql)?,
            kv_norm: vector("attn.kv_norm.weight", hd)?,
            sink: vector("attn.attn_sink", heads)?,
            inv: DeviceBuffer::from_slice(&inv)?,
            wq_a,
            wq_b,
            wkv,
            wo_a,
            wo_b,
            or_g,
            g_g,
            ring: DeviceBuffer::zeroed(window * hd * 4)?,
            xr: DeviceBuffer::alloc(widest * 4)?,
            xh: DeviceBuffer::alloc(widest * 2)?,
            xsc: DeviceBuffer::alloc(widest.div_ceil(128) * 4)?,
            eps: d.eps,
        })
    }

    /// Bytes the device holds for this layer.
    pub fn bytes(&self) -> usize {
        fn lin(l: &Linear) -> usize {
            match &l.w {
                Weights::Bf16(b) => b.len(),
                Weights::Mls1 { q, sc }
                | Weights::Mls2 { q, sc }
                | Weights::Mls3 { q, sc }
                | Weights::Mls4 { q, sc }
                | Weights::Mls8 { q, sc } => q.len() + sc.len(),
            }
        }
        lin(&self.wq_a)
            + lin(&self.wq_b)
            + lin(&self.wkv)
            + lin(&self.wo_b)
            + self.wo_a.iter().map(lin).sum::<usize>()
            + self.ring.len()
            + self.q.len()
            + self.att.len()
            + self.g.len()
            + self.out.len()
    }

    /// Forgets the ring: a new sequence starts with an empty window.
    pub fn reset(&mut self) -> Result<()> {
        self.ring.memset(0, &Stream::null())?;
        Ok(Stream::null().synchronize()?)
    }

    /// One position: `x` is the block's input (`hidden` values, before `attn_norm`), `pos` its absolute position in
    /// the sequence. The window and the RoPE phase both read `pos`, so a cached sequence continues where it was.
    /// The projections of one position: the normed input, the low-rank query and the queries, the shared key, and the
    /// rotation of both. Leaves `xn`, `qr`, `q` and `kv` for whatever attention the layer runs.
    pub fn project(&mut self, m: &Model, x: &DeviceBuffer, pos: usize) -> Result<()> {
        let s = &m.stream;
        let k = &m.k;
        let norm = |out: &DeviceBuffer, x: &DeviceBuffer, w: &DeviceBuffer, n: usize| -> Result<()> {
            k.get("dsv_rmsnorm").launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                s,
                &[out.into(), x.into(), w.into(), n.into(), self.eps.into()],
            )?;
            Ok(())
        };
        norm(&self.xn, x, &self.attn_norm, self.hidden)?;
        m.gemm(
            s,
            &self.xr,
            &self.xh,
            &self.xsc,
            &self.qr,
            Act::X(&self.xn),
            &self.wq_a,
            1,
            false,
        )?;
        norm(&self.qr, &self.qr, &self.q_norm, self.q_lora)?;
        m.gemm(
            s,
            &self.xr,
            &self.xh,
            &self.xsc,
            &self.q,
            Act::X(&self.qr),
            &self.wq_b,
            1,
            false,
        )?;
        m.gemm(
            s,
            &self.xr,
            &self.xh,
            &self.xsc,
            &self.kv,
            Act::X(&self.xn),
            &self.wkv,
            1,
            false,
        )?;
        norm(&self.kv, &self.kv, &self.kv_norm, self.hd)?;
        // One rotation for the query heads and the shared key: the same phase, the same table.
        let rotary = ((self.heads + 1) * self.rope / 2).div_ceil(256) as u32;
        k.get("dsv_rope").launch(
            (rotary, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.q).into(),
                (&self.kv).into(),
                (&self.inv).into(),
                1i32.into(),
                self.heads.into(),
                self.hd.into(),
                self.rope.into(),
                1i32.into(),
                pos.into(),
                1i32.into(),
                1i32.into(),
            ],
        )?;
        Ok(())
    }

    /// The row of this position goes into the ring: key and value at once, at slot `pos % window`.
    pub fn ring_write(&mut self, m: &Model, pos: usize) -> Result<()> {
        self.ring
            .copy_from((pos % self.window) * self.hd * 4, &self.kv, 0, self.hd * 4, &m.stream)?;
        Ok(())
    }

    /// The window attention of one position: the ring is read back with the learned sink.
    pub fn attend(&mut self, m: &Model, pos: usize) -> Result<()> {
        let (s, k) = (&m.stream, &m.k);
        let scale = 1.0 / (self.hd as f32).sqrt();
        k.get("dsv_win_attn").launch(
            (self.heads as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.att).into(),
                (&self.q).into(),
                (&self.ring).into(),
                (&self.sink).into(),
                self.heads.into(),
                self.hd.into(),
                self.window.into(),
                pos.into(),
                scale.into(),
            ],
        )?;
        Ok(())
    }

    /// The grouped output projection of one position, from the attention's `att` to `out`.
    pub fn output(&mut self, m: &Model, pos: usize) -> Result<()> {
        let (s, k) = (&m.stream, &m.k);
        // The output projection rotates the heads back before it groups them. `dsv_rope` rotates in place, so the raw
        // attention output is copied out first and stays readable for the gate.
        self.or.copy_from(0, &self.att, 0, self.att.len(), s)?;
        k.get("dsv_rope").launch(
            (((self.heads * self.rope / 2).div_ceil(256)) as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.or).into(),
                (&self.kv).into(),
                (&self.inv).into(),
                1i32.into(),
                self.heads.into(),
                self.hd.into(),
                self.rope.into(),
                0i32.into(),
                pos.into(),
                1i32.into(),
                (-1i32).into(),
            ],
        )?;
        for g in 0..self.groups {
            m.gemm(
                s,
                &self.xr,
                &self.xh,
                &self.xsc,
                &self.g_g[g],
                Act::X(&self.or_g[g]),
                &self.wo_a[g],
                1,
                false,
            )?;
        }
        m.gemm(
            s,
            &self.xr,
            &self.xh,
            &self.xsc,
            &self.out,
            Act::X(&self.g),
            &self.wo_b,
            1,
            false,
        )?;
        Ok(())
    }

    /// One position of a window layer: the projections, the window attention and the output projection.
    pub fn step(&mut self, m: &Model, x: &DeviceBuffer, pos: usize) -> Result<()> {
        self.project(m, x, pos)?;
        self.ring_write(m, pos)?;
        self.attend(m, pos)?;
        self.output(m, pos)
    }
}

/// The hyper-connections of one sub-layer on the device: one projection of the flattened streams into the three
/// coefficient sets, plus the Sinkhorn rounds that make `comb` doubly stochastic. A block has two of these.
struct HcDev {
    hc: usize,
    hidden: usize,
    /// The projection of the streams, and the coefficient sets it splits into: `pre` (the collapse), `post` (the
    /// write back) and `comb` (the old streams' share).
    pub mix: DeviceBuffer,
    pub pre: DeviceBuffer,
    pub post: DeviceBuffer,
    pub comb: DeviceBuffer,
    f: DeviceBuffer,
    base: DeviceBuffer,
    scale: DeviceBuffer,
    iters: usize,
    eps: f32,
}

impl HcDev {
    /// `which` is `hc_attn` or `hc_ffn`: the two sub-layers of a block have their own weights.
    fn load(src: &dyn TensorSource, c: &Config, layer: usize, which: &str) -> Result<Self> {
        let d = c.deepseek.as_ref().context("no deepseek config")?;
        let (hc, hidden) = (d.hc_mult, c.hidden);
        ensure!(
            hc * hc <= 64,
            "the hyper-connection kernel keeps a {hc}x{hc} matrix in shared memory"
        );
        let p = |s: &str| format!("layers.{layer}.{which}_{s}");
        let mixes = (2 + hc) * hc;
        Ok(HcDev {
            hc,
            hidden,
            mix: DeviceBuffer::zeroed(mixes * 4)?,
            pre: DeviceBuffer::zeroed(hc * 4)?,
            post: DeviceBuffer::zeroed(hc * 4)?,
            comb: DeviceBuffer::zeroed(hc * hc * 4)?,
            f: DeviceBuffer::from_slice(&crate::deepseek_text::load_mat(src, &p("fn"), mixes, hc * hidden)?)?,
            base: DeviceBuffer::from_slice(&crate::deepseek_text::load_vector(src, &p("base"), mixes)?)?,
            scale: DeviceBuffer::from_slice(&crate::deepseek_text::load_vector(src, &p("scale"), 3)?)?,
            iters: d.hc_iters,
            eps: d.hc_eps,
        })
    }

    /// The mixes and the coefficient sets of the streams `h`, one position.
    fn mixes(&mut self, m: &Model, h: &DeviceBuffer) -> Result<()> {
        let (s, k) = (&m.stream, &m.k);
        let (hc, hidden) = (self.hc, self.hidden);
        let mixes = (2 + hc) * hc;
        k.get("dsv_hc_mixes").launch(
            (mixes as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.mix).into(),
                h.into(),
                (&self.f).into(),
                mixes.into(),
                (hc * hidden).into(),
                self.eps.into(),
            ],
        )?;
        k.get("dsv_hc_coef").launch(
            (1, 1, 1),
            (32, 1, 1),
            0,
            s,
            &[
                (&self.pre).into(),
                (&self.post).into(),
                (&self.comb).into(),
                (&self.mix).into(),
                (&self.base).into(),
                (&self.scale).into(),
                hc.into(),
                self.eps.into(),
                self.iters.into(),
            ],
        )?;
        Ok(())
    }
}

/// The routed experts of one layer, read from the file a few at a time: the 384 of a block do not fit beside the rest
/// of the backbone, and a position takes six, which it uses in a row. `hold` is how many stay on the device.
struct ExpertCache {
    up: Uploader,
    hold: usize,
    map: std::collections::HashMap<usize, Box<(Linear, Linear, Linear)>>,
}

impl ExpertCache {
    fn new(hold: usize) -> Result<Self> {
        Ok(ExpertCache {
            up: Uploader::new()?,
            hold: hold.max(1),
            map: std::collections::HashMap::new(),
        })
    }

    /// The three projections of expert `id`, read from the file when they are not held.
    fn get(
        &mut self,
        src: &dyn TensorSource,
        c: &Config,
        layer: usize,
        id: usize,
    ) -> Result<&(Linear, Linear, Linear)> {
        if !self.map.contains_key(&id) {
            if self.map.len() >= self.hold {
                self.map.clear();
            }
            let d = c.deepseek.as_ref().context("no deepseek config")?;
            let p = |s: &str| format!("layers.{layer}.ffn.experts.{id}.{s}");
            self.up.use_prefill = false;
            let w = Box::new((
                self.up.linear(src, &p("w1"), d.moe_inter, c.hidden)?,
                self.up.linear(src, &p("w2"), c.hidden, d.moe_inter)?,
                self.up.linear(src, &p("w3"), d.moe_inter, c.hidden)?,
            ));
            self.map.insert(id, w);
        }
        Ok(&self.map[&id])
    }
}

/// One block on the device: the attention half (the sub-layer's hyper-connections, the collapse, `WindowAttn`, the
/// write back over the streams) and the FFN half (its own hyper-connections, the collapse, the router, the shared
/// expert and the six routed experts the position takes, read from the file at 2 bits).
/// The attention of a layer: a window layer reads its ring alone, an indexed one reads the ring and the compressed
/// latent it pools. Everything else in a block is the same, so `BlockDev` holds one of these and asks it for the
/// projections, the attention and the output projection.
pub enum Attn {
    Window(Box<WindowAttn>),
    Indexed(Box<CompressedAttn>),
}

impl Attn {
    fn window(&self) -> &WindowAttn {
        match self {
            Attn::Window(a) => a,
            Attn::Indexed(a) => &a.attn,
        }
    }

    /// The projections, the attention and the output projection of one position; `att` keeps the raw attention
    /// output and `out` the layer's.
    fn run(
        &mut self,
        m: &Model,
        x: &DeviceBuffer,
        pos: usize,
        lat: &mut Latent,
        sel: &mut Selection,
        cand: Option<&mut Candidates>,
    ) -> Result<()> {
        match self {
            Attn::Window(a) => a.step(m, x, pos),
            Attn::Indexed(a) => a.step(m, x, pos, lat, sel, cand),
        }
    }

    fn reset(&mut self) -> Result<()> {
        match self {
            Attn::Window(a) => a.reset(),
            Attn::Indexed(a) => a.reset(),
        }
    }
}

pub struct BlockDev {
    layer: usize,
    pub attn: Attn,
    pub hc: usize,
    pub hidden: usize,
    pub inter: usize,
    pub experts: usize,
    pub top_k: usize,
    /// The attention sub-layer's input, and the FFN's: the collapse over the streams.
    pub x: DeviceBuffer,
    pub xf: DeviceBuffer,
    pub xn: DeviceBuffer,
    /// The router's scores and the selection it made.
    pub scores: DeviceBuffer,
    pub ids: DeviceBuffer,
    pub wts: DeviceBuffer,
    /// The gate and up products of one expert, the SwiGLU between them, and the FFN's output.
    pub gate: DeviceBuffer,
    pub up: DeviceBuffer,
    pub act: DeviceBuffer,
    pub ffn: DeviceBuffer,
    /// The streams after the attention and after the FFN.
    pub h1: DeviceBuffer,
    pub h_out: DeviceBuffer,
    a_hc: HcDev,
    f_hc: HcDev,
    ffn_norm: DeviceBuffer,
    router: Linear,
    bias: DeviceBuffer,
    shared: (Linear, Linear, Linear),
    cache: ExpertCache,
    /// Every routed expert of this layer on the device (`w1`, `w2`, `w3` a piece), when the loop is resident.
    stack: Option<Vec<(Linear, Linear, Linear)>>,
    /// The collapse weights of the previous sub-layer, one per stream.
    pre_mix: DeviceBuffer,
    route_scale: f32,
    renorm: bool,
    limit: f32,
    eps: f32,
}

impl BlockDev {
    /// One block. `resident` reads every routed expert of the layer onto the device (2.1 GB at 1.25 bpw) instead of
    /// leaving them in the file for the positions that select them: a gate does not need them, a served step does.
    pub fn load(src: &dyn TensorSource, c: &Config, layer: usize, resident: bool) -> Result<Self> {
        let d = c.deepseek.as_ref().context("no deepseek config")?;
        let (hc, hidden, inter) = (d.hc_mult, c.hidden, d.moe_inter);
        let p = |s: &str| format!("layers.{layer}.{s}");
        // A layer with a compressor reads a compressed latent as well; the window layers read their ring alone.
        let attn = if d.compress_ratios[layer] > 0 {
            Attn::Indexed(Box::new(CompressedAttn::load(src, c, layer)?))
        } else {
            Attn::Window(Box::new(WindowAttn::load(src, c, layer)?))
        };
        let a_hc = HcDev::load(src, c, layer, "hc_attn")?;
        let f_hc = HcDev::load(src, c, layer, "hc_ffn")?;
        let mut up = Uploader::new()?;
        up.use_prefill = false;
        let shared = (
            up.linear(src, &p("ffn.shared_experts.w1"), inter, hidden)?,
            up.linear(src, &p("ffn.shared_experts.w2"), hidden, inter)?,
            up.linear(src, &p("ffn.shared_experts.w3"), inter, hidden)?,
        );
        let router = up.linear(src, &p("ffn.gate"), d.experts, hidden)?;
        let stack = if resident {
            let mut v = Vec::with_capacity(d.experts);
            for e in 0..d.experts {
                v.push((
                    up.linear(src, &p(&format!("ffn.experts.{e}.w1")), inter, hidden)?,
                    up.linear(src, &p(&format!("ffn.experts.{e}.w2")), hidden, inter)?,
                    up.linear(src, &p(&format!("ffn.experts.{e}.w3")), inter, hidden)?,
                ));
            }
            Some(v)
        } else {
            None
        };
        let vector = |s: &str, n: usize| -> Result<DeviceBuffer> {
            Ok(DeviceBuffer::from_slice(&crate::deepseek_text::load_vector(
                src,
                &p(s),
                n,
            )?)?)
        };
        Ok(BlockDev {
            layer,
            hc,
            hidden,
            inter,
            experts: d.experts,
            top_k: d.top_k,
            x: DeviceBuffer::zeroed(hidden * 4)?,
            xf: DeviceBuffer::zeroed(hidden * 4)?,
            xn: DeviceBuffer::zeroed(hidden * 4)?,
            scores: DeviceBuffer::zeroed(d.experts * 4)?,
            ids: DeviceBuffer::zeroed(d.top_k * 4)?,
            wts: DeviceBuffer::zeroed(d.top_k * 4)?,
            gate: DeviceBuffer::zeroed(inter * 4)?,
            up: DeviceBuffer::zeroed(inter * 4)?,
            act: DeviceBuffer::zeroed(inter * 4)?,
            ffn: DeviceBuffer::zeroed(hidden * 4)?,
            h1: DeviceBuffer::zeroed(hc * hidden * 4)?,
            h_out: DeviceBuffer::zeroed(hc * hidden * 4)?,
            ffn_norm: vector("ffn_norm.weight", hidden)?,
            bias: vector("ffn.gate.bias", d.experts)?,
            router,
            shared,
            cache: ExpertCache::new(8)?,
            stack,
            pre_mix: DeviceBuffer::zeroed(hc * 4)?,
            route_scale: d.route_scale,
            renorm: d.norm_topk_prob,
            limit: d.swiglu_limit,
            eps: d.eps,
            a_hc,
            f_hc,
            attn,
        })
    }

    /// Bytes the device holds: the attention, the shared expert, the router and the experts currently cached.
    pub fn bytes(&self) -> usize {
        fn lin(l: &Linear) -> usize {
            match &l.w {
                Weights::Bf16(b) => b.len(),
                Weights::Mls1 { q, sc }
                | Weights::Mls2 { q, sc }
                | Weights::Mls3 { q, sc }
                | Weights::Mls4 { q, sc }
                | Weights::Mls8 { q, sc } => q.len() + sc.len(),
            }
        }
        let experts: usize = match &self.stack {
            Some(v) => v.iter().map(|w| lin(&w.0) + lin(&w.1) + lin(&w.2)).sum(),
            None => self.cache.map.values().map(|w| lin(&w.0) + lin(&w.1) + lin(&w.2)).sum(),
        };
        let attn = match &self.attn {
            Attn::Window(a) => a.bytes(),
            Attn::Indexed(a) => a.bytes(),
        };
        attn + lin(&self.shared.0) + lin(&self.shared.1) + lin(&self.shared.2) + lin(&self.router) + experts
    }

    /// The collapse weights of the previous sub-layer (`identity` before the first one).
    pub fn set_pre_mix(&mut self, pre: &[f32]) -> Result<()> {
        ensure!(
            pre.len() == self.hc,
            "{} pre-mix weights for {} streams",
            pre.len(),
            self.hc
        );
        self.pre_mix.upload(pre)?;
        Ok(())
    }

    /// The collapse weights the previous sub-layer left (`am.pre` for the FFN, `fm.pre` for the next block).
    pub fn pre_mix_from(&mut self, m: &Model, src: &DeviceBuffer) -> Result<()> {
        self.pre_mix.copy_from(0, src, 0, self.hc * 4, &m.stream)?;
        Ok(())
    }

    /// What this block's FFN left for the next block's collapse.
    pub fn f_pre(&self) -> &DeviceBuffer {
        &self.f_hc.pre
    }

    /// Forgets the window: a new sequence starts with an empty ring.
    pub fn reset(&mut self) -> Result<()> {
        self.attn.reset()
    }

    /// The attention half of the block: `h` are the `hc_mult * hidden` streams of the input, `pos` the position.
    /// Leaves the streams after the attention sub-layer in `h1`.
    pub fn step_attention(
        &mut self,
        m: &Model,
        h: &DeviceBuffer,
        pos: usize,
        lat: &mut Latent,
        sel: &mut Selection,
        cand: Option<&mut Candidates>,
    ) -> Result<()> {
        let (s, k) = (&m.stream, &m.k);
        let (hc, hidden) = (self.hc, self.hidden);
        self.a_hc.mixes(m, h)?;
        k.get("dsv_hc_pre").launch(
            (hidden.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.x).into(),
                h.into(),
                (&self.pre_mix).into(),
                hc.into(),
                hidden.into(),
            ],
        )?;
        self.attn.run(m, &self.x, pos, lat, sel, cand)?;
        k.get("dsv_hc_post").launch(
            ((hc * hidden).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.h1).into(),
                (&self.attn.window().out).into(),
                h.into(),
                (&self.a_hc.post).into(),
                (&self.a_hc.comb).into(),
                hc.into(),
                hidden.into(),
            ],
        )?;
        Ok(())
    }

    /// One position of the whole block: the attention half, then the FFN half (the router, the six routed experts the
    /// position takes and the shared one), written back over the streams into `h_out`.
    pub fn step(
        &mut self,
        m: &Model,
        h: &DeviceBuffer,
        src: &dyn TensorSource,
        pos: usize,
        lat: &mut Latent,
        sel: &mut Selection,
        cand: Option<&mut Candidates>,
    ) -> Result<()> {
        self.step_attention(m, h, pos, lat, sel, cand)?;
        let (s, k) = (&m.stream, &m.k);
        let (hc, hidden, inter) = (self.hc, self.hidden, self.inter);
        let (xr, xh, xsc) = (&self.attn.window().xr, &self.attn.window().xh, &self.attn.window().xsc);
        // The FFN's own mixes, and the collapse with the weights the attention left.
        self.f_hc.mixes(m, &self.h1)?;
        k.get("dsv_hc_pre").launch(
            (hidden.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.xf).into(),
                (&self.h1).into(),
                (&self.a_hc.pre).into(),
                hc.into(),
                hidden.into(),
            ],
        )?;
        k.get("dsv_rmsnorm").launch(
            (1, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.xn).into(),
                (&self.xf).into(),
                (&self.ffn_norm).into(),
                hidden.into(),
                self.eps.into(),
            ],
        )?;
        m.gemm(s, xr, xh, xsc, &self.scores, Act::X(&self.xn), &self.router, 1, false)?;
        k.get("dsv_route").launch(
            (1, 1, 1),
            (32, 1, 1),
            (2 * self.experts * 4) as u32,
            s,
            &[
                (&self.ids).into(),
                (&self.wts).into(),
                (&self.scores).into(),
                (&self.bias).into(),
                self.experts.into(),
                self.top_k.into(),
                i32::from(self.renorm).into(),
                self.route_scale.into(),
                self.experts.into(),
            ],
        )?;
        // The experts' weights are read from the file, so the selection comes back to the host: the one round trip of
        // a step, and the only reason this path is not yet a served one.
        let ids = self.ids.download::<i32>(self.top_k)?;
        let wts = self.wts.download::<f32>(self.top_k)?;
        let limit = self.limit;
        for (slot, &id) in ids.iter().enumerate() {
            let resident = self.stack.as_ref().map(|v| &v[id as usize]);
            let w = match resident {
                Some(w) => w,
                None => self.cache.get(src, &m.cfg, self.layer, id as usize)?,
            };
            m.gemm(s, xr, xh, xsc, &self.gate, Act::X(&self.xn), &w.0, 1, false)?;
            m.gemm(s, xr, xh, xsc, &self.up, Act::X(&self.xn), &w.2, 1, false)?;
            k.get("dsv_swiglu").launch(
                (inter.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                s,
                &[
                    (&self.act).into(),
                    (&self.gate).into(),
                    (&self.up).into(),
                    inter.into(),
                    limit.into(),
                    wts[slot].into(),
                ],
            )?;
            m.gemm(s, xr, xh, xsc, &self.ffn, Act::X(&self.act), &w.1, 1, slot > 0)?;
        }
        // The shared expert, on top of the routed ones.
        m.gemm(s, xr, xh, xsc, &self.gate, Act::X(&self.xn), &self.shared.0, 1, false)?;
        m.gemm(s, xr, xh, xsc, &self.up, Act::X(&self.xn), &self.shared.2, 1, false)?;
        k.get("dsv_swiglu").launch(
            (inter.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.act).into(),
                (&self.gate).into(),
                (&self.up).into(),
                inter.into(),
                limit.into(),
                1f32.into(),
            ],
        )?;
        m.gemm(s, xr, xh, xsc, &self.ffn, Act::X(&self.act), &self.shared.1, 1, true)?;
        k.get("dsv_hc_post").launch(
            ((hc * hidden).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.h_out).into(),
                (&self.ffn).into(),
                (&self.h1).into(),
                (&self.f_hc.post).into(),
                (&self.f_hc.comb).into(),
                hc.into(),
                hidden.into(),
            ],
        )?;
        Ok(())
    }
}

/// The compressor of an indexed layer on the device: every `ratio` positions pool into one latent row — a
/// per-dimension softmax of the gate over the group weighting the `kv` rows — then an RMSNorm and the rotation at the
/// compressed base. `deepseek_text::compressor` is the reference, and `ckv{layer}` in its dump is `ckv` here.
pub struct Compressor {
    /// The layer it belongs to, for the diagnostics of a load that went wrong.
    pub layer: usize,
    pub ratio: usize,
    pub hd: usize,
    pub groups: usize,
    /// The two projections of the input (`[t, hd]`), the pooled rows, and the rows after the norm and the rotation.
    pub kv: DeviceBuffer,
    pub gate: DeviceBuffer,
    pub lat: DeviceBuffer,
    pub ckv: DeviceBuffer,
    wkv: Linear,
    wgate: Option<Linear>,
    norm: DeviceBuffer,
    /// The compressed base: the indexed layers rotate at the longer theta, with YaRN.
    inv: DeviceBuffer,
    rope: usize,
    xr: DeviceBuffer,
    xh: DeviceBuffer,
    xsc: DeviceBuffer,
    eps: f32,
}

impl Compressor {
    pub fn load(src: &dyn TensorSource, c: &Config, layer: usize) -> Result<Self> {
        let d = c.deepseek.as_ref().context("no deepseek config")?;
        let (hd, ratio) = (d.head_dim, d.compress_ratios[layer] as usize);
        ensure!(ratio > 0, "layer {layer} is a window layer: it has no compressor");
        let p = |s: &str| format!("layers.{layer}.{s}");
        let mut up = Uploader::new()?;
        up.use_prefill = false;
        let wkv = up.linear(src, &p("attn.compressor.wkv"), hd, c.hidden)?;
        let wgate = if ratio > 1 {
            Some(up.linear(src, &p("attn.compressor.wgate"), hd, c.hidden)?)
        } else {
            None
        };
        let r = &d.rope_params;
        let inv = crate::deepseek_text::rope_inv(
            d.rope,
            r.compress_theta,
            r.original_seq,
            r.factor,
            r.beta_fast,
            r.beta_slow,
        );
        Ok(Compressor {
            layer,
            ratio,
            hd,
            groups: 0,
            kv: DeviceBuffer::zeroed(4)?,
            gate: DeviceBuffer::zeroed(4)?,
            lat: DeviceBuffer::zeroed(4)?,
            ckv: DeviceBuffer::zeroed(4)?,
            wkv,
            wgate,
            norm: DeviceBuffer::from_slice(&crate::deepseek_text::load_vector(
                src,
                &p("attn.compressor.norm.weight"),
                hd,
            )?)?,
            inv: DeviceBuffer::from_slice(&inv)?,
            rope: d.rope,
            xr: DeviceBuffer::alloc(c.hidden * 4)?,
            xh: DeviceBuffer::alloc(c.hidden * 2)?,
            xsc: DeviceBuffer::alloc(c.hidden.div_ceil(128) * 4)?,
            eps: d.eps,
        })
    }

    /// Bytes the device holds for the compressor.
    pub fn bytes(&self) -> usize {
        fn lin(l: &Linear) -> usize {
            match &l.w {
                Weights::Bf16(b) => b.len(),
                Weights::Mls1 { q, sc }
                | Weights::Mls2 { q, sc }
                | Weights::Mls3 { q, sc }
                | Weights::Mls4 { q, sc }
                | Weights::Mls8 { q, sc } => q.len() + sc.len(),
            }
        }
        lin(&self.wkv) + self.wgate.as_ref().map_or(0, lin) + self.norm.len()
    }

    /// Pools `t` positions of the layer's normed input `xn` into `t / ratio` latent rows, the first of them at
    /// position `pos0` (which is what the rotation of the rows uses). Returns the row count; a prefix shorter than one
    /// group has nothing to compress, which is what the host graph does too.
    pub fn compress(&mut self, m: &Model, xn: &DeviceBuffer, t: usize, pos0: usize) -> Result<usize> {
        let groups = t / self.ratio;
        self.groups = groups;
        if groups == 0 {
            return Ok(0);
        }
        let (s, k) = (&m.stream, &m.k);
        let (hd, ratio) = (self.hd, self.ratio);
        // The two projections run the whole chunk at once, so the GEMM scratch grows with `t`.
        let k_max = self.wkv.k;
        if self.xr.len() < t * k_max * 4 {
            self.xr = DeviceBuffer::zeroed(t * k_max * 4)?;
            self.xh = DeviceBuffer::zeroed(t * k_max * 2)?;
            self.xsc = DeviceBuffer::zeroed(t * k_max.div_ceil(128) * 4)?;
        }
        if self.kv.len() < t * hd * 4 {
            self.kv = DeviceBuffer::zeroed(t * hd * 4)?;
            self.gate = DeviceBuffer::zeroed(t * hd * 4)?;
        }
        if self.lat.len() < groups * hd * 4 {
            self.lat = DeviceBuffer::zeroed(groups * hd * 4)?;
            self.ckv = DeviceBuffer::zeroed(groups * hd * 4)?;
        }
        m.gemm(
            s,
            &self.xr,
            &self.xh,
            &self.xsc,
            &self.kv,
            Act::X(xn),
            &self.wkv,
            t,
            false,
        )?;
        // A ratio of one compresses nothing: the row is the projection itself, normed and rotated at its position.
        // Above it, the group pools with the gate.
        if ratio == 1 {
            self.lat.copy_from(0, &self.kv, 0, groups * hd * 4, s)?;
        } else {
            let wgate = self
                .wgate
                .as_ref()
                .with_context(|| format!("layer {} pools with ratio {ratio} and has no gate", self.layer))?;
            m.gemm(
                s,
                &self.xr,
                &self.xh,
                &self.xsc,
                &self.gate,
                Act::X(xn),
                wgate,
                t,
                false,
            )?;
            k.get("dsv_compress").launch(
                (groups as u32, 1, 1),
                (256, 1, 1),
                0,
                s,
                &[
                    (&self.lat).into(),
                    (&self.kv).into(),
                    (&self.gate).into(),
                    hd.into(),
                    ratio.into(),
                ],
            )?;
        }
        k.get("dsv_rmsnorm").launch(
            (groups as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.lat).into(),
                (&self.lat).into(),
                (&self.norm).into(),
                hd.into(),
                self.eps.into(),
            ],
        )?;
        self.ckv.copy_from(0, &self.lat, 0, groups * hd * 4, s)?;
        let rotary = (groups * self.rope / 2).div_ceil(256) as u32;
        k.get("dsv_rope").launch(
            (rotary.max(1), 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.ckv).into(),
                (&self.ckv).into(),
                (&self.inv).into(),
                (groups as i32).into(),
                0i32.into(),
                hd.into(),
                self.rope.into(),
                1i32.into(),
                (pos0 as i32).into(),
                (ratio as i32).into(),
                1i32.into(),
            ],
        )?;
        Ok(groups)
    }
}

/// An indexed layer's attention on the device: the window of a `WindowAttn`, plus the compressed latent the layer
/// pools and the indexer that picks the compressed rows a position reads. 38 of the 40 layers are of this kind.
///
/// The caches are the release's: the window is a ring of `window` raw rows, the latent grows one row per `ratio`
/// positions, and the index keys one row per latent row. A decode step appends to them and reads back the union the
/// indexer selected; nothing is recomputed from the prefix.
/// The compressed latent a group of layers shares: `ckv` rows (one per `ratio` positions) and the index keys built
/// from them. The layer that owns the KV of the group appends to it, the five or eleven that follow read it.
pub struct Latent {
    pub ckv: DeviceBuffer,
    pub ik: DeviceBuffer,
    pub n_ix: usize,
    hd: usize,
    dim: usize,
}

impl Latent {
    pub fn new(hd: usize, dim: usize) -> Result<Self> {
        Ok(Latent {
            ckv: DeviceBuffer::zeroed(4)?,
            ik: DeviceBuffer::zeroed(4)?,
            n_ix: 0,
            hd,
            dim,
        })
    }

    fn grow(&mut self, n: usize) -> Result<()> {
        if self.n_ix.max(n) * self.hd * 4 > self.ckv.len() {
            let cap = (self.n_ix.max(n) * 2).max(64);
            self.ckv = DeviceBuffer::zeroed(cap * self.hd * 4)?;
            self.ik = DeviceBuffer::zeroed(cap * self.dim * 4)?;
        }
        Ok(())
    }
}

/// The selection an index source publishes for a position: the window slots and the latent rows the attention reads.
/// The layers of the group have no indexer of their own and read this list as it is, as the host graph's
/// `shared.topk` does.
pub struct Selection {
    pub sel: DeviceBuffer,
}

impl Selection {
    pub fn new(window: usize, topk: usize) -> Result<Self> {
        Ok(Selection {
            sel: DeviceBuffer::zeroed((window + topk) * 4)?,
        })
    }
}

/// The per-block candidate mask written by the candidate source layer and consumed by every later index source.
/// Sized from `Latent` capacity and reallocated when it grows.
pub struct Candidates {
    pub mask: DeviceBuffer,
    pub block_size: usize,
    pub topk_blocks: usize,
    pub blocks: usize,
}

impl Candidates {
    pub fn new(block_size: usize, topk_blocks: usize) -> Result<Self> {
        Ok(Candidates {
            mask: DeviceBuffer::zeroed(1)?,
            block_size,
            topk_blocks,
            blocks: 0,
        })
    }

    pub fn grow(&mut self, n_ix: usize) -> Result<()> {
        let need = n_ix.div_ceil(self.block_size);
        if need > self.blocks {
            let cap = (need * 2).max(64);
            self.mask = DeviceBuffer::zeroed(cap)?;
            self.blocks = cap;
        }
        Ok(())
    }
}

pub struct CompressedAttn {
    pub attn: WindowAttn,
    pub ratio: usize,
    pub dim: usize,
    pub ix_heads: usize,
    pub topk: usize,
    /// Whether this layer has an indexer of its own, or reads the one its source published.
    pub has_ix: bool,
    /// Whether this layer is the candidate source that writes the first-level mask.
    pub is_candidate: bool,
    /// This position's scores over the latent, and the list the attention reads (window slots, then `cap + row`).
    pub score: DeviceBuffer,
    /// The indexer's query and its per-head weight, for one position.
    pub iq: DeviceBuffer,
    pub iw: DeviceBuffer,
    /// The last `ratio` inputs of the layer, which the compressor pools into one latent row, and the key of the new
    /// latent row (a projection of it, normed and rotated). A layer that reads a latent its source owns has neither
    /// the compressor nor the key projection.
    xring: DeviceBuffer,
    ikey: DeviceBuffer,
    wq_b: Option<Linear>,
    wk: Option<Linear>,
    weights_proj: Option<Linear>,
    k_norm: Option<DeviceBuffer>,
    /// The rotation of the index keys, at the compressed base.
    inv: DeviceBuffer,
    comp: Option<Compressor>,
    eps: f32,
}

impl CompressedAttn {
    pub fn load(src: &dyn TensorSource, c: &Config, layer: usize) -> Result<Self> {
        let d = c.deepseek.as_ref().context("no deepseek config")?;
        ensure!(
            d.compress_ratios[layer] > 0,
            "layer {layer} is a window layer: it has no indexer"
        );
        let (hd, ql) = (d.head_dim, d.q_lora);
        let (dim, heads, topk) = (d.index.dim, d.index.heads, d.index.topk);
        let p = |s: &str| format!("layers.{layer}.{s}");
        let attn = WindowAttn::load(src, c, layer)?;
        // The layer that owns the KV of its group pools the latent and builds the index keys; the ones that follow it
        // in the group read the same rows and only have a query of their own.
        let owns_k = d.kv_source_layers.contains(&layer);
        let comp = if owns_k {
            Some(Compressor::load(src, c, layer)?)
        } else {
            None
        };
        let mut up = Uploader::new()?;
        up.use_prefill = false;
        // Only an index source has an indexer; the layers of its group read the selection it publishes (the host
        // graph's `shared.topk`).
        let has_ix = d.index_source_layers.contains(&layer);
        let is_candidate = d.candidate.as_ref().is_some_and(|cand| cand.source_layer == layer);
        let wq_b = if has_ix {
            Some(up.linear(src, &p("attn.indexer.wq_b"), heads * dim, ql)?)
        } else {
            None
        };
        let wk = if owns_k {
            Some(up.linear(src, &p("attn.indexer.wk"), dim, hd)?)
        } else {
            None
        };
        let weights_proj = if has_ix {
            Some(up.linear(src, &p("attn.indexer.weights_proj"), heads, c.hidden)?)
        } else {
            None
        };
        let r = &d.rope_params;
        let inv = crate::deepseek_text::rope_inv(
            d.rope,
            r.compress_theta,
            r.original_seq,
            r.factor,
            r.beta_fast,
            r.beta_slow,
        );
        Ok(CompressedAttn {
            ratio: d.compress_ratios[layer] as usize,
            dim,
            ix_heads: heads,
            topk,
            score: DeviceBuffer::zeroed(topk * 4)?,
            iq: DeviceBuffer::zeroed(heads * dim * 4)?,
            iw: DeviceBuffer::zeroed(heads * 4)?,
            has_ix,
            is_candidate,
            xring: DeviceBuffer::zeroed((d.compress_ratios[layer] as usize) * c.hidden * 4)?,
            ikey: DeviceBuffer::zeroed(dim * 4)?,
            wq_b,
            wk,
            weights_proj,
            k_norm: if owns_k {
                Some(DeviceBuffer::from_slice(&crate::deepseek_text::load_vector(
                    src,
                    &p("attn.indexer.k_norm.weight"),
                    dim,
                )?)?)
            } else {
                None
            },
            inv: DeviceBuffer::from_slice(&inv)?,
            comp,
            eps: d.eps,
            attn,
        })
    }

    /// Bytes the device holds for this layer: the window's, the compressor's and the indexer's own.
    pub fn bytes(&self) -> usize {
        fn lin(l: &Linear) -> usize {
            match &l.w {
                Weights::Bf16(b) => b.len(),
                Weights::Mls1 { q, sc }
                | Weights::Mls2 { q, sc }
                | Weights::Mls3 { q, sc }
                | Weights::Mls4 { q, sc }
                | Weights::Mls8 { q, sc } => q.len() + sc.len(),
            }
        }
        self.attn.bytes()
            + self.comp.as_ref().map_or(0, Compressor::bytes)
            + self.wq_b.as_ref().map_or(0, lin)
            + self.wk.as_ref().map_or(0, lin)
            + self.weights_proj.as_ref().map_or(0, lin)
    }

    /// Forgets the window. The latent belongs to the group's owner (`Latent::reset`).
    pub fn reset(&mut self) -> Result<()> {
        self.attn.reset()
    }

    /// One position: the projections, the ring, a new latent row every `ratio` positions with its index key (only the
    /// group's owner does that), the indexer's selection over the shared latent and the sparse attention over
    /// window ∪ latent, then the output projection.
    pub fn step(
        &mut self,
        m: &Model,
        x: &DeviceBuffer,
        pos: usize,
        lat: &mut Latent,
        sel: &mut Selection,
        cand: Option<&mut Candidates>,
    ) -> Result<()> {
        self.attn.project(m, x, pos)?;
        self.attn.ring_write(m, pos)?;
        let (s, k) = (&m.stream, &m.k);
        let (hd, hidden, ratio) = (self.attn.hd, self.attn.hidden, self.ratio);
        if let Some(comp) = self.comp.as_mut() {
            // The group the compressor pools: this position's input and the ones before it in the same group.
            self.xring
                .copy_from((pos % ratio) * hidden * 4, &self.attn.xn, 0, hidden * 4, s)?;
            if pos % ratio == ratio - 1 {
                let row = lat.n_ix;
                lat.grow(row + 1)?;
                let groups = comp.compress(m, &self.xring, ratio, row * ratio)?;
                ensure!(groups == 1, "a group of {ratio} rows pooled into {groups} latents");
                lat.ckv.copy_from(row * hd * 4, &comp.ckv, 0, hd * 4, s)?;
                // The index key of the new row: `wk` on the latent, its norm, and the rotation at the group's position.
                let (wk, k_norm) = (
                    self.wk.as_ref().context("a KV owner without its key projection")?,
                    self.k_norm.as_ref().context("a KV owner without its key norm")?,
                );
                let key = &self.ikey;
                m.gemm(
                    s,
                    &self.attn.xr,
                    &self.attn.xh,
                    &self.attn.xsc,
                    key,
                    Act::X(&comp.lat),
                    wk,
                    1,
                    false,
                )?;
                k.get("dsv_rmsnorm").launch(
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    s,
                    &[key.into(), key.into(), k_norm.into(), self.dim.into(), self.eps.into()],
                )?;
                let rotary = ((self.dim / 2).div_ceil(256)) as u32;
                k.get("dsv_rope").launch(
                    (rotary.max(1), 1, 1),
                    (256, 1, 1),
                    0,
                    s,
                    &[
                        key.into(),
                        key.into(),
                        (&self.inv).into(),
                        1i32.into(),
                        0i32.into(),
                        self.dim.into(),
                        self.attn.rope.into(),
                        1i32.into(),
                        ((row * ratio) as i32).into(),
                        (ratio as i32).into(),
                        1i32.into(),
                    ],
                )?;
                lat.ik.copy_from(row * self.dim * 4, key, 0, self.dim * 4, s)?;
                lat.n_ix += 1;
            }
        }
        // The indexer: its query on the low-rank query, its weights on the input, the scores over every latent row.
        // A layer without one of its own reads the list its source published for this position.
        let window_slots = self.attn.window.min(pos + 1);
        let m_slots = window_slots + self.topk;
        let n_ix = lat.n_ix;
        if self.has_ix {
            let (wq_b, weights_proj) = (
                self.wq_b.as_ref().context("an index source without its query")?,
                self.weights_proj
                    .as_ref()
                    .context("an index source without its weights")?,
            );
            m.gemm(
                s,
                &self.attn.xr,
                &self.attn.xh,
                &self.attn.xsc,
                &self.iq,
                Act::X(&self.attn.qr),
                wq_b,
                1,
                false,
            )?;
            m.gemm(
                s,
                &self.attn.xr,
                &self.attn.xh,
                &self.attn.xsc,
                &self.iw,
                Act::X(&self.attn.xn),
                weights_proj,
                1,
                false,
            )?;
            let rotary = (((self.ix_heads * self.attn.rope) / 2).div_ceil(256)) as u32;
            k.get("dsv_rope").launch(
                (rotary.max(1), 1, 1),
                (256, 1, 1),
                0,
                s,
                &[
                    (&self.iq).into(),
                    (&self.iq).into(),
                    (&self.inv).into(),
                    1i32.into(),
                    self.ix_heads.into(),
                    self.dim.into(),
                    self.attn.rope.into(),
                    0i32.into(),
                    pos.into(),
                    1i32.into(),
                    1i32.into(),
                ],
            )?;
            let scale = (self.dim as f32).powf(-0.5) * (self.ix_heads as f32).powf(-0.5);
            if n_ix > 0 {
                k.get("dsv_ix_score").launch(
                    ((n_ix as u32).div_ceil(128), 1, 1),
                    (128, 1, 1),
                    0,
                    s,
                    &[
                        (&self.score).into(),
                        (&self.iq).into(),
                        (&lat.ik).into(),
                        (&self.iw).into(),
                        1i32.into(),
                        self.ix_heads.into(),
                        self.dim.into(),
                        n_ix.into(),
                        scale.into(),
                    ],
                )?;
            }
            let (mask_arg, bs_arg): (Arg, Arg) = match cand {
                Some(c) => {
                    if self.is_candidate {
                        c.grow(n_ix)?;
                        let blocks = n_ix.div_ceil(c.block_size);
                        k.get("dsv_ix_cand").launch(
                            (1, 1, 1),
                            (1, 1, 1),
                            (blocks * 5) as u32,
                            s,
                            &[
                                (&c.mask).into(),
                                (&self.score).into(),
                                n_ix.into(),
                                c.topk_blocks.into(),
                                c.block_size.into(),
                                (((pos + 1) / self.ratio) as i32).into(),
                            ],
                        )?;
                    }
                    ((&c.mask).into(), c.block_size.into())
                }
                None => {
                    if self.is_candidate {
                        bail!("candidate source layer needs a Candidates buffer");
                    }
                    (0usize.into(), 0i32.into())
                }
            };
            k.get("dsv_ix_topk").launch(
                (1, 1, 1),
                (32, 1, 1),
                (n_ix.max(1) * 4) as u32,
                s,
                &[
                    (&sel.sel).into(),
                    (&self.score).into(),
                    pos.into(),
                    n_ix.into(),
                    self.topk.into(),
                    (self.ratio as i32).into(),
                    self.attn.window.into(),
                    window_slots.into(),
                    mask_arg,
                    bs_arg,
                ],
            )?;
        }
        // The attention over the union: the window's ring, then the selected latent rows.
        let scale = 1.0 / (hd as f32).sqrt();
        k.get("dsv_attn_cached").launch(
            (self.attn.heads as u32, 1, 1),
            (256, 1, 1),
            ((m_slots + 1) * 4) as u32,
            s,
            &[
                (&self.attn.att).into(),
                (&self.attn.q).into(),
                (&self.attn.ring).into(),
                (&lat.ckv).into(),
                (&self.attn.sink).into(),
                (&sel.sel).into(),
                self.attn.window.into(),
                self.attn.heads.into(),
                hd.into(),
                m_slots.into(),
                scale.into(),
            ],
        )?;
        self.attn.output(m, pos)
    }
}

/// One Engram layer on the device: the rows a position's n-grams hash to are read on the host (they are a lookup in a
/// 99 GB companion table), projected by `wkv` on the device, and the gate is a kernel. `deepseek_text::Engram` is the
/// reference.
pub struct EngramDev {
    pub layer: usize,
    /// Where this layer's table is: the table position among `engram.layers`, and the tensor's name.
    pub position: usize,
    pub table: String,
    /// `[hidden * (hc + 1), cols]`, a release's blocked fp8 carried as bf16.
    wkv: Linear,
    q_weight: DeviceBuffer,
    k_weight: DeviceBuffer,
    /// The looked-up rows of the current position (`[cols, head_dim]`) and the projection's output.
    rows: DeviceBuffer,
    kv: DeviceBuffer,
    /// GEMM scratch of the projection, which takes the looked-up rows as one input.
    xr: DeviceBuffer,
    xh: DeviceBuffer,
    xsc: DeviceBuffer,
    head_dim: usize,
}

impl EngramDev {
    fn load(src: &dyn TensorSource, c: &Config, layer: usize) -> Result<Self> {
        let d = c.deepseek.as_ref().context("no deepseek config")?;
        let e = d.engram.as_ref().context("the config carries no Engram")?;
        let position = e
            .layers
            .iter()
            .position(|&l| l == layer)
            .with_context(|| format!("layer {layer} carries no Engram table"))?;
        let cols = (e.max_ngram - 1) * e.n_heads * e.head_dim;
        let head_dim = e.head_dim;
        let p = |s: &str| format!("layers.{layer}.engram.{s}");
        let mut up = Uploader::new()?;
        up.use_prefill = false;
        Ok(EngramDev {
            layer,
            position,
            table: p("embed.weight"),
            wkv: up.linear(src, &p("wkv"), c.hidden * (d.hc_mult + 1), cols)?,
            q_weight: DeviceBuffer::from_slice(&crate::deepseek_text::load_matrix(
                src,
                &p("q_weight"),
                d.hc_mult,
                c.hidden,
            )?)?,
            k_weight: DeviceBuffer::from_slice(&crate::deepseek_text::load_matrix(
                src,
                &p("k_weight"),
                d.hc_mult,
                c.hidden,
            )?)?,
            rows: DeviceBuffer::zeroed(cols * head_dim * 4)?,
            kv: DeviceBuffer::zeroed(c.hidden * (d.hc_mult + 1) * 4)?,
            xr: DeviceBuffer::alloc(cols * 4)?,
            xh: DeviceBuffer::alloc(cols * 2)?,
            xsc: DeviceBuffer::alloc(cols.div_ceil(128) * 4)?,
            head_dim,
        })
    }

    /// The lookup and the gate for one position, written into the streams `h` (`[hc, hidden]`).
    fn step(
        &mut self,
        m: &Model,
        table: &dyn TensorSource,
        hash: &[u64],
        h: &DeviceBuffer,
        hidden: usize,
        hc: usize,
        eps: f32,
    ) -> Result<()> {
        let (s, k) = (&m.stream, &m.k);
        // The rows of the n-grams this position matched, read one by one from the companion file.
        let rows = crate::deepseek_engram::read_rows(table, &self.table, hash, self.head_dim)?;
        self.rows.upload(&rows)?;
        m.gemm(
            s,
            &self.xr,
            &self.xh,
            &self.xsc,
            &self.kv,
            Act::X(&self.rows),
            &self.wkv,
            1,
            false,
        )?;
        k.get("dsv_engram").launch(
            (hc as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                h.into(),
                (&self.kv).into(),
                (&self.q_weight).into(),
                (&self.k_weight).into(),
                hidden.into(),
                hc.into(),
                eps.into(),
                1e-6f32.into(),
            ],
        )?;
        Ok(())
    }
}

/// The whole model on the device: the token table, the forty blocks and the head. `step` runs one position through
/// the stack — every block's hyper-connections, its attention and its FFN — and leaves the logits of that position.
///
/// The weights are the file's own: at 1.25 bpw the routed experts of all forty layers are ~88 GB and are held here,
/// which is what makes a decode step read nothing from the disk.
pub struct DeepseekDevice {
    pub layers: Vec<BlockDev>,
    /// One latent per layer that owns a compressed KV; every indexed layer reads the one of its group.
    latents: Vec<Latent>,
    /// For each layer, the index into `latents` (or `usize::MAX` for a window layer), and into `sels` for the list
    /// the group's index source publishes.
    latent_of: Vec<usize>,
    sel_of: Vec<usize>,
    sels: Vec<Selection>,
    /// The candidate mask the candidate source writes and every later index source reads.
    candidates: Option<Candidates>,
    /// One entry per layer: the Engram of the two layers that carry one.
    engram: Vec<Option<EngramDev>>,
    /// The companion table and the hash state the n-gram lookups need, and the text mask of the positions.
    table: Option<crate::deepseek_text::Source>,
    state: Option<crate::deepseek_engram::EngramState>,
    text: Vec<bool>,
    pub hidden: usize,
    pub hc: usize,
    pub vocab: usize,
    /// The token table as bf16 (a lookup, not a matrix) and the head as the file stores it.
    embed: DeviceBuffer,
    head: Linear,
    norm: DeviceBuffer,
    /// The streams, the block's own output and the collapsed, normed state the head reads.
    h: DeviceBuffer,
    x: DeviceBuffer,
    logits: DeviceBuffer,
    /// The collapse weights the next sub-layer reads, one per stream.
    pre_mix: DeviceBuffer,
    eps: f32,
}

impl DeepseekDevice {
    /// Loads the stack from a converted file. Every block holds its own weights: the attention, both hyper-connections,
    /// the router, the shared expert and the 384 routed experts (read once — the point of being resident).
    pub fn load(src: &dyn TensorSource, c: &Config, progress: &dyn Fn(usize, usize)) -> Result<Self> {
        Self::load_with_engram(src, c, None, None, progress)
    }

    /// The same, with the Engram tables and the hash state the two Engram layers read.
    pub fn load_with_engram(
        src: &dyn TensorSource,
        c: &Config,
        table: Option<crate::deepseek_text::Source>,
        state: Option<crate::deepseek_engram::EngramState>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Self> {
        let d = c.deepseek.as_ref().context("no deepseek config")?;
        let mut up = Uploader::new()?;
        up.use_prefill = false;
        let embed = DeviceBuffer::from_slice(
            &crate::deepseek_text::load_matrix(src, "embed.weight", c.vocab, c.hidden)?
                .iter()
                .map(|v| half::bf16::from_f32(*v))
                .collect::<Vec<_>>(),
        )?;
        let head = up.linear(src, "head", c.vocab, c.hidden)?;
        let norm = DeviceBuffer::from_slice(&crate::deepseek_text::load_vector(src, "norm.weight", c.hidden)?)?;
        let mut layers = Vec::with_capacity(c.n_layers);
        let mut latents = Vec::new();
        for s in &d.kv_source_layers {
            latents.push(Latent::new(d.head_dim, d.index.dim)?);
            let _ = s;
        }
        // A layer reads the latent of the last source at or before it: the groups are contiguous and in order.
        let latent_of: Vec<usize> = (0..c.n_layers)
            .map(|i| d.kv_source_layers.iter().rposition(|s| *s <= i).unwrap_or(usize::MAX))
            .collect();
        let sel_of: Vec<usize> = (0..c.n_layers)
            .map(|i| {
                d.index_source_layers
                    .iter()
                    .rposition(|s| *s <= i)
                    .unwrap_or(usize::MAX)
            })
            .collect();
        let sels = (0..d.index_source_layers.len())
            .map(|_| Selection::new(d.window, d.index.topk))
            .collect::<Result<Vec<_>>>()?;
        let candidates = d
            .candidate
            .as_ref()
            .map(|cand| Candidates::new(cand.block_size, cand.topk_blocks))
            .transpose()?;
        let mut engram = Vec::with_capacity(c.n_layers);
        for i in 0..c.n_layers {
            let has = d.engram.as_ref().is_some_and(|e| e.layers.contains(&i));
            engram.push(if has { Some(EngramDev::load(src, c, i)?) } else { None });
            layers.push(BlockDev::load(src, c, i, true)?);
            progress(i + 1, c.n_layers);
        }
        Ok(DeepseekDevice {
            layers,
            latents,
            latent_of,
            sel_of,
            sels,
            candidates,
            engram,
            table,
            state,
            text: Vec::new(),
            hidden: c.hidden,
            hc: d.hc_mult,
            vocab: c.vocab,
            embed,
            head,
            norm,
            h: DeviceBuffer::zeroed(d.hc_mult * c.hidden * 4)?,
            x: DeviceBuffer::zeroed(c.hidden * 4)?,
            logits: DeviceBuffer::zeroed(c.vocab * 4)?,
            pre_mix: DeviceBuffer::from_slice(&crate::deepseek_text::identity_mix(1, d.hc_mult))?,
            eps: d.eps,
        })
    }

    /// Bytes the device holds for the whole model.
    pub fn bytes(&self) -> usize {
        let layers: usize = self.layers.iter().map(BlockDev::bytes).sum();
        let head = match &self.head.w {
            Weights::Bf16(b) => b.len(),
            Weights::Mls1 { q, sc }
            | Weights::Mls2 { q, sc }
            | Weights::Mls3 { q, sc }
            | Weights::Mls4 { q, sc }
            | Weights::Mls8 { q, sc } => q.len() + sc.len(),
        };
        layers + self.embed.len() + head + self.norm.len() + self.logits.len()
    }

    /// Forgets every cache: a new sequence starts from an empty window and an empty latent.
    pub fn reset(&mut self) -> Result<()> {
        for l in self.layers.iter_mut() {
            l.reset()?;
        }
        for lat in self.latents.iter_mut() {
            lat.n_ix = 0;
        }
        self.text.clear();
        self.pre_mix.upload(&crate::deepseek_text::identity_mix(1, self.hc))?;
        Ok(())
    }

    /// One position: the token's row becomes the streams, every block runs, and the head turns the last state into
    /// logits. `pos` is the position in the sequence (the caches and the rotations both need it).
    pub fn step(&mut self, m: &Model, src: &dyn TensorSource, id: u32, pos: usize) -> Result<()> {
        self.step_with(m, src, id, pos, |_, _| Ok(()))
    }

    /// The same, telling the caller where it is after every block: `block{layer}` in the host graph's dump is the same
    /// value, which is what turns a divergence into a layer number.
    pub fn step_with(
        &mut self,
        m: &Model,
        src: &dyn TensorSource,
        id: u32,
        pos: usize,
        mut on_layer: impl FnMut(usize, &DeviceBuffer) -> Result<()>,
    ) -> Result<()> {
        self.step_ids(m, src, id, pos, &[], &mut on_layer)
    }

    /// The same, with the sequence so far: the Engram's n-grams reach back into it.
    pub fn step_ids(
        &mut self,
        m: &Model,
        src: &dyn TensorSource,
        id: u32,
        pos: usize,
        prefix: &[u32],
        mut on_layer: impl FnMut(usize, &DeviceBuffer) -> Result<()>,
    ) -> Result<()> {
        let (s, k) = (&m.stream, &m.k);
        let (hc, hidden) = (self.hc, self.hidden);
        k.get("dsv_embed").launch(
            (1, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.x).into(),
                (&self.embed).into(),
                (id as i32).into(),
                hidden.into(),
            ],
        )?;
        k.get("dsv_bcast").launch(
            ((hc * hidden).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[(&self.h).into(), (&self.x).into(), hc.into(), hidden.into()],
        )?;
        // The Engram writes into the streams before the block's own sub-layers, exactly as the stack runs it.
        self.text.truncate(pos);
        self.text.push(true);
        let ids: Vec<u32> = {
            let mut v = prefix.to_vec();
            v.truncate(pos);
            v.push(id);
            v
        };
        for i in 0..self.layers.len() {
            if let Some(e) = self.engram[i].as_mut() {
                let (table, state) = match (&self.table, &self.state) {
                    (Some(t), Some(st)) => (t, st),
                    _ => bail!("layer {i} carries an Engram table: the device graph needs it (with_engram)"),
                };
                let cols = (state.max_ngram - 1) * state.heads;
                let all = state.hash_ids_masked(&ids, e.position, &self.text);
                let hash = &all[all.len() - cols..];
                let e = self.engram[i].as_mut().expect("checked");
                e.step(m, table.as_ref(), hash, &self.h, hidden, hc, self.eps)?;
            }
            self.layers[i].pre_mix_from(m, &self.pre_mix)?;
            // A window layer has neither a latent nor a selection; an indexed one borrows its group's, and the
            // group's owner is the one that appends to the latent and writes the list.
            let which = self.latent_of[i];
            let sel_which = self.sel_of[i];
            let mut lat = if which == usize::MAX {
                Latent::new(1, 1)?
            } else {
                std::mem::replace(&mut self.latents[which], Latent::new(1, 1)?)
            };
            let mut sel = if sel_which == usize::MAX {
                Selection::new(0, 0)?
            } else {
                std::mem::replace(&mut self.sels[sel_which], Selection::new(0, 0)?)
            };
            self.layers[i].step(m, &self.h, src, pos, &mut lat, &mut sel, self.candidates.as_mut())?;
            if which != usize::MAX {
                self.latents[which] = lat;
            }
            if sel_which != usize::MAX {
                self.sels[sel_which] = sel;
            }

            // The block's streams and the collapse weights its FFN left for the next one.
            self.h.copy_from(0, &self.layers[i].h_out, 0, hc * hidden * 4, s)?;
            self.pre_mix.copy_from(0, self.layers[i].f_pre(), 0, hc * 4, s)?;
            m.stream.synchronize()?;
            on_layer(i, &self.h)?;
        }
        // The streams collapse with the last sub-layer's weights, then the final norm and the head.
        k.get("dsv_hc_pre").launch(
            (hidden.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.x).into(),
                (&self.h).into(),
                (&self.pre_mix).into(),
                hc.into(),
                hidden.into(),
            ],
        )?;
        k.get("dsv_rmsnorm").launch(
            (1, 1, 1),
            (256, 1, 1),
            0,
            s,
            &[
                (&self.x).into(),
                (&self.x).into(),
                (&self.norm).into(),
                hidden.into(),
                self.eps.into(),
            ],
        )?;
        let widest = self.head.k;
        let (xr, xh, xsc) = (
            DeviceBuffer::alloc(widest * 4)?,
            DeviceBuffer::alloc(widest * 2)?,
            DeviceBuffer::alloc(widest.div_ceil(128) * 4)?,
        );
        m.gemm(s, &xr, &xh, &xsc, &self.logits, Act::X(&self.x), &self.head, 1, false)?;
        Ok(())
    }

    /// The logits of the last position.
    pub fn logits(&self) -> Result<Vec<f32>> {
        Ok(self.logits.download(self.vocab)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{Kernels, select_device};

    /// Cosine similarity of two vectors.
    fn cos(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            d += *x as f64 * *y as f64;
            na += *x as f64 * *x as f64;
            nb += *y as f64 * *y as f64;
        }
        d / (na.sqrt() * nb.sqrt()).max(f64::MIN_POSITIVE)
    }

    /// The RMS of a vector and the largest absolute difference between two: a cosine alone does not say whether the
    /// values are a real signal.
    fn rms_and_worst(a: &[f32], b: &[f32]) -> (f64, f64) {
        let rms = (a.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt();
        let worst = a
            .iter()
            .zip(b)
            .map(|(x, y)| (*x as f64 - *y as f64).abs())
            .fold(0f64, f64::max);
        (rms, worst)
    }

    /// The device's window attention against the host graph's, stage by stage, on the same quantized weights and the
    /// same input. Layer 0 (a window layer: no compressor, no indexer) is the first increment of issue #128.
    ///
    ///   DEEPSEEK_FILE=/models/deepseek-v41-flash-mls2.malleus \
    ///     cargo test -p malleus-model --release -- the_device_window_attention_matches_the_host_graph --ignored \
    ///     --nocapture
    ///
    /// `DEEPSEEK_X` names a raw f32 `[t, hidden]` file to feed both sides (the `x0.f32` of a layer dump); without it
    /// the input is synthetic, because the arithmetic is what this gate is about. The whole model's own logits, and
    /// the end-to-end gate the issue describes, come when the whole layer runs on the device.
    #[test]
    #[ignore = "reads a real layer from the converted file and needs the GPU"]
    fn the_device_window_attention_matches_the_host_graph() {
        let file = std::env::var("DEEPSEEK_FILE").expect("DEEPSEEK_FILE");
        let layer: usize = std::env::var("DEEPSEEK_LAYER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let g = malleus_gguf::gguf::Gguf::open(std::path::Path::new(&file)).unwrap();
        let c = Config::from_json(
            g.meta_str("openmalleus.hf_config").unwrap(),
            g.meta_str("openmalleus.generation_config").ok(),
        )
        .unwrap();
        let t: usize = std::env::var("DEEPSEEK_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let x: Vec<f32> = match std::env::var("DEEPSEEK_X") {
            Ok(path) => {
                let raw = std::fs::read(&path).unwrap();
                raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
            }
            Err(_) => {
                // A deterministic input of unit variance: enough to touch every weight of the layer.
                let mut state = 0x2545_f491_4f6c_dd1du64;
                (0..t * c.hidden)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        ((state >> 40) as f32 / 8388608.0) - 1.0
                    })
                    .collect()
            }
        };
        let t = x.len() / c.hidden;
        let eps = c.deepseek.as_ref().unwrap().eps;

        // The host side: one block's attention on the converted file's own weights.
        let t0 = std::time::Instant::now();
        let host = crate::deepseek_text::Weights::block_only(&g, &c, layer).unwrap();
        eprintln!("host: one block loaded in {:.0}s", t0.elapsed().as_secs_f64());
        let attn_norm =
            crate::deepseek_text::load_vector(&g, &format!("layers.{layer}.attn_norm.weight"), c.hidden).unwrap();
        let mut xn = x.clone();
        crate::hostmath::rmsnorm(&mut xn, c.hidden, &attn_norm, eps);
        let mut stages: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();
        // `block_only` loads one block, at index 0: its hooks are named after that index, not after the layer id.
        let host_out = host
            .attention_stage_with(0, &xn, t, |name, values| {
                stages.insert(name.to_string(), values.to_vec());
                Ok(())
            })
            .unwrap();

        // The device side: the same input, one position at a time.
        let kernels = Kernels::load(&select_device().unwrap()).unwrap();
        let m = Model::host_only(c.clone(), kernels, 0, malleus_gguf::quant::HADAMARD_SEED).unwrap();
        let mut dev = WindowAttn::load(&g, &c, layer).unwrap();
        eprintln!("device: {:.2} GB for the layer's attention", dev.bytes() as f64 / 1e9);
        let rows: Vec<DeviceBuffer> = (0..t)
            .map(|i| DeviceBuffer::from_slice(&x[i * c.hidden..(i + 1) * c.hidden]).unwrap())
            .collect();
        m.stream.synchronize().unwrap();
        // The steps alone, as a served decode runs them, then the same steps reading the layer's output back.
        let t0 = std::time::Instant::now();
        for (pos, row) in rows.iter().enumerate() {
            dev.step(&m, row, pos).unwrap();
        }
        m.stream.synchronize().unwrap();
        eprintln!(
            "device: {:.2} ms a position",
            t0.elapsed().as_secs_f64() / t as f64 * 1e3
        );
        dev.reset().unwrap();
        let mut dev_out = vec![0f32; t * c.hidden];
        let t0 = std::time::Instant::now();
        for (pos, row) in rows.iter().enumerate() {
            dev.step(&m, row, pos).unwrap();
            dev_out[pos * c.hidden..(pos + 1) * c.hidden].copy_from_slice(&dev.out.download::<f32>(c.hidden).unwrap());
        }
        m.stream.synchronize().unwrap();
        eprintln!(
            "device: {:.2} ms a position with the readback",
            t0.elapsed().as_secs_f64() / t as f64 * 1e3
        );

        // The last position is where the stages are compared: it reads a full window.
        let at = t - 1;
        for (stage, buf, width) in [
            ("q_a", &dev.qr, dev.q_lora),
            ("q_rope", &dev.q, dev.heads * dev.hd),
            ("kv_rope", &dev.kv, dev.hd),
            ("att_raw", &dev.att, dev.heads * dev.hd),
        ] {
            let name = format!("{stage}0");
            let got = buf.download::<f32>(width).unwrap();
            let want = stages
                .get(&name)
                .unwrap_or_else(|| panic!("the host graph has no {name}"));
            let want = &want[at * width..(at + 1) * width];
            let (rms, worst) = rms_and_worst(want, &got);
            let cos = cos(&got, want);
            eprintln!("{name}: cosine {cos:.8}, rms {rms:.4}, max |diff| {worst:.2e}");
            assert!(cos > 0.9999, "{name}: {cos}");
        }
        let mut worst = 1.0f64;
        for pos in 0..t {
            let cos = cos(
                &dev_out[pos * c.hidden..(pos + 1) * c.hidden],
                &host_out[pos * c.hidden..][..c.hidden],
            );
            worst = worst.min(cos);
        }
        let last = cos(&dev_out[at * c.hidden..], &host_out[at * c.hidden..]);
        let (rms, worst_abs) = rms_and_worst(&host_out, &dev_out);
        eprintln!("out: rms {rms:.4}, max |diff| {worst_abs:.2e}, worst position {worst:.8}, last {last:.8}");
        assert!(worst > 0.9999, "a position's attention diverges: {worst}");
    }

    /// The attention half of a block — the hyper-connections, the collapse, the attention and the write back over the
    /// streams — against the host graph, stage by stage. This is what a device block is built on; the FFN half comes
    /// next. The input is the block's streams (`hc_mult` copies of `hidden`, one position each), synthetic unless
    /// `DEEPSEEK_H` names a raw f32 file of them.
    ///
    ///   DEEPSEEK_FILE=/models/deepseek-v41-flash-mls2.malleus \
    ///     cargo test -p malleus-model --release -- --ignored --nocapture the_device_attention_half_block
    #[test]
    #[ignore = "reads a real layer from the converted file and needs the GPU"]
    fn the_device_attention_half_block_matches_the_host_graph() {
        let file = std::env::var("DEEPSEEK_FILE").expect("DEEPSEEK_FILE");
        let layer: usize = std::env::var("DEEPSEEK_LAYER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let g = malleus_gguf::gguf::Gguf::open(std::path::Path::new(&file)).unwrap();
        let c = Config::from_json(
            g.meta_str("openmalleus.hf_config").unwrap(),
            g.meta_str("openmalleus.generation_config").ok(),
        )
        .unwrap();
        let d = c.deepseek.as_ref().unwrap();
        let (hc, hidden) = (d.hc_mult, c.hidden);
        let t: usize = std::env::var("DEEPSEEK_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let h: Vec<f32> = match std::env::var("DEEPSEEK_H") {
            Ok(path) => {
                let raw = std::fs::read(&path).unwrap();
                raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
            }
            Err(_) => {
                // Distinct streams, not the copies of a first block: the write-back is what this gate is for.
                let mut state = 0x9e37_79b9_7f4a_7c15u64;
                (0..t * hc * hidden)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        ((state >> 40) as f32 / 4194304.0) - 2.0
                    })
                    .collect()
            }
        };
        let t = h.len() / (hc * hidden);
        // The collapse weights of the previous sub-layer. The first one is the identity (stream 0 only), which is
        // what a block starts from; here they are a sigmoid's worth each, so the collapse is not a copy.
        let pre_mix: Vec<f32> = if std::env::var("DEEPSEEK_H").is_ok() {
            crate::deepseek_text::identity_mix(t, hc)
        } else {
            let mut state = 0x0123_4567_89ab_cdefu64;
            (0..t * hc)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    0.2 + 0.8 * ((state >> 40) as f32 / 8388608.0)
                })
                .collect()
        };

        let host = crate::deepseek_text::Weights::block_only(&g, &c, layer).unwrap();
        let mut stages: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();
        let host_out = host
            .attention_block_stage_with(0, &h, &pre_mix, t, |name, values| {
                stages.insert(name.to_string(), values.to_vec());
                Ok(())
            })
            .unwrap();

        let kernels = Kernels::load(&select_device().unwrap()).unwrap();
        let m = Model::host_only(c.clone(), kernels, 0, malleus_gguf::quant::HADAMARD_SEED).unwrap();
        let mut dev = BlockDev::load(&g, &c, layer, false).unwrap();
        let rows: Vec<DeviceBuffer> = (0..t)
            .map(|i| DeviceBuffer::from_slice(&h[i * hc * hidden..(i + 1) * hc * hidden]).unwrap())
            .collect();
        m.stream.synchronize().unwrap();
        let mut lat = Latent::new(d.head_dim, d.index.dim).unwrap();
        let mut sel = Selection::new(0, 0).unwrap();
        let steps = |dev: &mut BlockDev, lat: &mut Latent, sel: &mut Selection, read_back: bool| -> Vec<f32> {
            let mut out = vec![0f32; t * hc * hidden];
            for (pos, row) in rows.iter().enumerate() {
                dev.set_pre_mix(&pre_mix[pos * hc..(pos + 1) * hc]).unwrap();
                dev.step_attention(&m, row, pos, lat, sel, None).unwrap();
                if read_back {
                    out[pos * hc * hidden..(pos + 1) * hc * hidden]
                        .copy_from_slice(&dev.h1.download::<f32>(hc * hidden).unwrap());
                }
            }
            out
        };
        // The steps alone, as a served decode runs them, then the same with the readback of the streams.
        let t0 = std::time::Instant::now();
        steps(&mut dev, &mut lat, &mut sel, false);
        m.stream.synchronize().unwrap();
        eprintln!(
            "device: {:.2} ms a position for the whole attention half",
            t0.elapsed().as_secs_f64() / t as f64 * 1e3
        );
        dev.attn.reset().unwrap();
        let dev_out = steps(&mut dev, &mut lat, &mut sel, true);
        m.stream.synchronize().unwrap();

        let at = t - 1;
        let mut worst = 1.0f64;
        for (stage, buf, width) in [
            ("hc_attn_pre", &dev.a_hc.pre, hc),
            ("hc_attn_post", &dev.a_hc.post, hc),
            ("hc_attn_comb", &dev.a_hc.comb, hc * hc),
            ("hc_attn_x", &dev.x, hidden),
            ("attn", &dev.attn.window().out, hidden),
        ] {
            let name = format!("{stage}0");
            let got = buf.download::<f32>(width).unwrap();
            let want = stages
                .get(&name)
                .unwrap_or_else(|| panic!("the host graph has no {name}"));
            let want = &want[at * width..(at + 1) * width];
            let (rms, worst_abs) = rms_and_worst(want, &got);
            let cos = cos(&got, want);
            eprintln!("{name}: cosine {cos:.8}, rms {rms:.4}, max |diff| {worst_abs:.2e}");
            worst = worst.min(cos);
            assert!(cos > 0.9999, "{name}: {cos}");
        }
        let mut stream_worst = 1.0f64;
        for pos in 0..t {
            let w = hc * hidden;
            stream_worst = stream_worst.min(cos(&dev_out[pos * w..(pos + 1) * w], &host_out[pos * w..][..w]));
        }
        let (rms, worst_abs) = rms_and_worst(&host_out, &dev_out);
        eprintln!(
            "streams: rms {rms:.4}, max |diff| {worst_abs:.2e}, worst position {stream_worst:.8}, stages {worst:.8}"
        );
        assert!(stream_worst > 0.9999, "a position's streams diverge: {stream_worst}");
    }

    /// The whole block on the device — the attention half and the FFN half (router, the six routed experts of each
    /// position and the shared one) — against the host graph. Layer 0 is the only block this can run alone: the
    /// indexed layers read a compressed KV their source layers publish, and layer 1 carries an Engram table.
    ///
    ///   DEEPSEEK_FILE=/models/deepseek-v41-flash-mls2.malleus \
    ///     cargo test -p malleus-model --release -- --ignored --nocapture the_device_block
    #[test]
    #[ignore = "reads a real block from the converted file and needs the GPU"]
    fn the_device_block_matches_the_host_graph() {
        let file = std::env::var("DEEPSEEK_FILE").expect("DEEPSEEK_FILE");
        let g = malleus_gguf::gguf::Gguf::open(std::path::Path::new(&file)).unwrap();
        let c = Config::from_json(
            g.meta_str("openmalleus.hf_config").unwrap(),
            g.meta_str("openmalleus.generation_config").ok(),
        )
        .unwrap();
        let d = c.deepseek.as_ref().unwrap();
        let (hc, hidden) = (d.hc_mult, c.hidden);
        let t: usize = std::env::var("DEEPSEEK_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let h: Vec<f32> = {
            let mut state = 0x2545_f491_4f6c_dd1du64;
            (0..t * hc * hidden)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state >> 40) as f32 / 4194304.0) - 2.0
                })
                .collect()
        };
        let t = h.len() / (hc * hidden);
        // The block starts from the identity collapse, as the first sub-layer of the stack does.
        let pre_mix = crate::deepseek_text::identity_mix(t, hc);

        let host = crate::deepseek_text::Weights::block_only(&g, &c, 0).unwrap();
        let mut bank = crate::deepseek_text::StreamedExperts::new(&g, &c, 0, 8);
        let mut stages: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();
        let t0 = std::time::Instant::now();
        let host_out = host
            .block_stage_with(0, &h, &pre_mix, t, &mut bank, |name, values| {
                stages.insert(name.to_string(), values.to_vec());
                Ok(())
            })
            .unwrap();
        eprintln!(
            "host: one block and {} experts read in {:.1}s",
            bank.read,
            t0.elapsed().as_secs_f64()
        );

        let kernels = Kernels::load(&select_device().unwrap()).unwrap();
        let m = Model::host_only(c.clone(), kernels, 0, malleus_gguf::quant::HADAMARD_SEED).unwrap();
        let mut dev = BlockDev::load(&g, &c, 0, false).unwrap();
        eprintln!("device: {:.2} GB loaded", dev.bytes() as f64 / 1e9);
        let rows: Vec<DeviceBuffer> = (0..t)
            .map(|i| DeviceBuffer::from_slice(&h[i * hc * hidden..(i + 1) * hc * hidden]).unwrap())
            .collect();
        let mut lat = Latent::new(d.head_dim, d.index.dim).unwrap();
        let mut sel = Selection::new(0, 0).unwrap();
        m.stream.synchronize().unwrap();
        let mut dev_out = vec![0f32; t * hc * hidden];
        let mut dev_ffn = vec![0f32; t * hidden];
        let mut dev_ids = Vec::with_capacity(t * d.top_k);
        let mut dev_wts = Vec::with_capacity(t * d.top_k);
        let t0 = std::time::Instant::now();
        for (pos, row) in rows.iter().enumerate() {
            dev.set_pre_mix(&pre_mix[pos * hc..(pos + 1) * hc]).unwrap();
            dev.step(&m, row, &g, pos, &mut lat, &mut sel, None).unwrap();
            dev_out[pos * hc * hidden..(pos + 1) * hc * hidden]
                .copy_from_slice(&dev.h_out.download::<f32>(hc * hidden).unwrap());
            dev_ffn[pos * hidden..(pos + 1) * hidden].copy_from_slice(&dev.ffn.download::<f32>(hidden).unwrap());
            dev_ids.extend(dev.ids.download::<i32>(d.top_k).unwrap());
            dev_wts.extend(dev.wts.download::<f32>(d.top_k).unwrap());
        }
        m.stream.synchronize().unwrap();
        eprintln!(
            "device: {:.0} ms a position for the whole block, {:.2} GB held",
            t0.elapsed().as_secs_f64() / t as f64 * 1e3,
            dev.bytes() as f64 / 1e9
        );

        // Every position's selection, then the FFN's output and the streams, over the whole chunk.
        let ids = stages.get("ffn_ids0").unwrap();
        let wts = stages.get("ffn_w0").unwrap();
        let top_k = d.top_k;
        for pos in 0..t {
            let got: Vec<usize> = dev_ids[pos * top_k..(pos + 1) * top_k]
                .iter()
                .map(|v| *v as usize)
                .collect();
            let want: Vec<usize> = ids[pos * top_k..(pos + 1) * top_k]
                .iter()
                .map(|v| *v as usize)
                .collect();
            let (mut a, mut b) = (want.clone(), got.clone());
            a.sort_unstable();
            b.sort_unstable();
            eprintln!("router position {pos}: host {want:?}, device {got:?}");
            assert_eq!(a, b, "position {pos}: a different set of experts");
            for (slot, id) in want.iter().enumerate() {
                let k = got.iter().position(|v| v == id).unwrap();
                let want_w = wts[pos * top_k + slot];
                let w = dev_wts[pos * top_k + k];
                assert!(
                    (w - want_w).abs() <= 1e-5 * want_w.abs().max(1.0),
                    "position {pos}, expert {id}: weight {w} against {want_w}"
                );
            }
        }
        let ffn_want = stages.get("ffn0").unwrap();
        assert_eq!(
            ffn_want.len(),
            t * hidden,
            "the host's FFN output has a row per position"
        );
        let mut ffn_worst = 1.0f64;
        for pos in 0..t {
            let (want, got) = (
                &ffn_want[pos * hidden..(pos + 1) * hidden],
                &dev_ffn[pos * hidden..(pos + 1) * hidden],
            );
            ffn_worst = ffn_worst.min(cos(got, want));
        }
        let (rms, worst) = rms_and_worst(ffn_want, &dev_ffn);
        eprintln!("ffn0: worst position {ffn_worst:.8}, rms {rms:.4}, max |diff| {worst:.2e}");
        assert!(ffn_worst > 0.999, "the FFN diverges: {ffn_worst}");
        let (rms, worst) = rms_and_worst(&host_out, &dev_out);
        let cos = cos(&dev_out, &host_out);
        eprintln!("block0: cosine {cos:.8}, rms {rms:.4}, max |diff| {worst:.2e}");
        assert!(cos > 0.999, "the block diverges: {cos}");
    }

    /// The compressor of an indexed layer against the host graph: the pooled latent, normed and rotated at the
    /// compressed base (`ckv` in the host's dump). Layer 2 is the first one with a compressor, and it is a source for
    /// both the compressed KV and its index keys.
    ///
    ///   DEEPSEEK_FILE=/models/deepseek-v41-flash-mls2.malleus \
    ///     cargo test -p malleus-model --release -- --ignored --nocapture the_device_compressor
    #[test]
    #[ignore = "reads a real layer from the converted file and needs the GPU"]
    fn the_device_compressor_matches_the_host_graph() {
        let file = std::env::var("DEEPSEEK_FILE").expect("DEEPSEEK_FILE");
        let layer: usize = std::env::var("DEEPSEEK_LAYER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        let g = malleus_gguf::gguf::Gguf::open(std::path::Path::new(&file)).unwrap();
        let c = Config::from_json(
            g.meta_str("openmalleus.hf_config").unwrap(),
            g.meta_str("openmalleus.generation_config").ok(),
        )
        .unwrap();
        let d = c.deepseek.as_ref().unwrap().clone();
        let t: usize = std::env::var("DEEPSEEK_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let x: Vec<f32> = {
            let mut state = 0x1234_5678_9abc_def0u64;
            (0..t * c.hidden)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state >> 40) as f32 / 8388608.0) - 1.0
                })
                .collect()
        };
        // The compressor reads the attention's normed input.
        let attn_norm =
            crate::deepseek_text::load_vector(&g, &format!("layers.{layer}.attn_norm.weight"), c.hidden).unwrap();
        let mut xn = x.clone();
        crate::hostmath::rmsnorm(&mut xn, c.hidden, &attn_norm, d.eps);

        let host = crate::deepseek_text::Weights::block_only(&g, &c, layer).unwrap();
        let mut stages: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();
        host.attention_stage_with(0, &xn, t, |name, values| {
            stages.insert(name.to_string(), values.to_vec());
            Ok(())
        })
        .unwrap();
        let want = stages.get("ckv0").expect("the host graph publishes ckv0");

        let kernels = Kernels::load(&select_device().unwrap()).unwrap();
        let m = Model::host_only(c.clone(), kernels, 0, malleus_gguf::quant::HADAMARD_SEED).unwrap();
        let mut dev = Compressor::load(&g, &c, layer).unwrap();
        let xn_dev = DeviceBuffer::from_slice(&xn).unwrap();
        let groups = dev.compress(&m, &xn_dev, t, 0).unwrap();
        m.stream.synchronize().unwrap();
        let got = dev.ckv.download::<f32>(groups * d.head_dim).unwrap();
        assert_eq!(got.len(), want.len(), "{groups} groups against {} values", want.len());
        let (rms, worst) = rms_and_worst(want, &got);
        let cos = cos(&got, want);
        eprintln!("ckv{layer}: {groups} groups, cosine {cos:.8}, rms {rms:.4}, max |diff| {worst:.2e}");
        assert!(cos > 0.9999, "the compressor diverges: {cos}");
    }

    /// A whole indexed layer's attention on the device: the window ring, the latent it pools itself, the index keys,
    /// the selection and the sparse attention over their union. Layer 2 is the first compressed layer and a source for
    /// both the latent and the index keys; the host graph runs the same positions as one chunk, the device one at a
    /// time through its own caches, which is the shape a served step has.
    ///
    ///   DEEPSEEK_FILE=/models/deepseek-v41-flash-mls2.malleus \
    ///     cargo test -p malleus-model --release -- --ignored --nocapture the_device_compressed_attention
    #[test]
    #[ignore = "reads a real compressed layer from the converted file and needs the GPU"]
    fn the_device_compressed_attention_matches_the_host_graph() {
        let file = std::env::var("DEEPSEEK_FILE").expect("DEEPSEEK_FILE");
        let layer: usize = std::env::var("DEEPSEEK_LAYER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        let g = malleus_gguf::gguf::Gguf::open(std::path::Path::new(&file)).unwrap();
        let c = Config::from_json(
            g.meta_str("openmalleus.hf_config").unwrap(),
            g.meta_str("openmalleus.generation_config").ok(),
        )
        .unwrap();
        let d = c.deepseek.as_ref().unwrap().clone();
        let t: usize = std::env::var("DEEPSEEK_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let x: Vec<f32> = {
            let mut state = 0x2545_f491_4f6c_dd1du64;
            (0..t * c.hidden)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state >> 40) as f32 / 8388608.0) - 1.0
                })
                .collect()
        };
        let attn_norm =
            crate::deepseek_text::load_vector(&g, &format!("layers.{layer}.attn_norm.weight"), c.hidden).unwrap();
        let mut xn = x.clone();
        crate::hostmath::rmsnorm(&mut xn, c.hidden, &attn_norm, d.eps);

        let host = crate::deepseek_text::Weights::block_only(&g, &c, layer).unwrap();
        let mut stages: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();
        let host_out = host
            .attention_stage_with(0, &xn, t, |name, values| {
                stages.insert(name.to_string(), values.to_vec());
                Ok(())
            })
            .unwrap();
        let raw = stages
            .get("att_raw0")
            .expect("the host graph publishes the raw attention output");
        let host_sel = stages.get("topk0").expect("the host graph publishes the selection");
        // The host publishes `min(topk, rows)` slots a position: a short chunk has fewer latent rows than `topk`.
        let host_stride = host_sel.len() / t;

        let kernels = Kernels::load(&select_device().unwrap()).unwrap();
        let m = Model::host_only(c.clone(), kernels, 0, malleus_gguf::quant::HADAMARD_SEED).unwrap();
        let mut dev = CompressedAttn::load(&g, &c, layer).unwrap();
        let mut lat = Latent::new(d.head_dim, d.index.dim).unwrap();
        let mut selbuf = Selection::new(d.window, d.index.topk).unwrap();
        // The candidate source writes the first-level mask; a layer that is not it takes a dummy buffer that the
        // step ignores (its `is_candidate` is false).
        let cand_geom = d.candidate.as_ref().filter(|cand| cand.source_layer == layer);
        let mut candbuf = Candidates::new(
            cand_geom.map_or(1, |c| c.block_size),
            cand_geom.map_or(1, |c| c.topk_blocks),
        )
        .unwrap();
        let mut cand = cand_geom.map(|_| &mut candbuf);
        let rows: Vec<DeviceBuffer> = (0..t)
            .map(|i| DeviceBuffer::from_slice(&x[i * c.hidden..(i + 1) * c.hidden]).unwrap())
            .collect();
        m.stream.synchronize().unwrap();
        let hd = d.head_dim;
        let topk = d.index.topk;
        let mut worst_att = 1.0f64;
        let mut worst_out = 1.0f64;
        let mut att_rms = 0.0f64;
        let mut att_worst = 0.0f64;
        for (pos, row) in rows.iter().enumerate() {
            dev.step(&m, row, pos, &mut lat, &mut selbuf, cand.as_deref_mut())
                .unwrap();
            m.stream.synchronize().unwrap();
            // The attention output, before the grouped projection, and the layer's own output after it.
            let got = dev.attn.att.download::<f32>(dev.attn.heads * hd).unwrap();
            let want = &raw[pos * dev.attn.heads * hd..(pos + 1) * dev.attn.heads * hd];
            worst_att = worst_att.min(cos(&got, want));
            let (rms, worst) = rms_and_worst(want, &got);
            (att_rms, att_worst) = (att_rms.max(rms), att_worst.max(worst));
            let got_out = dev.attn.out.download::<f32>(c.hidden).unwrap();
            worst_out = worst_out.min(cos(&got_out, &host_out[pos * c.hidden..(pos + 1) * c.hidden]));
            // The selection: the device lists the window slots and then `window + row`, the host the compressed rows
            // as `chunk + row`; what they have to agree on is which latent rows, and how many.
            // The kernel writes the window slots first (as many as the position has), then the `topk` compressed ones.
            let slots = dev.attn.window.min(pos + 1);
            let sel = selbuf.sel.download::<i32>(slots + topk).unwrap();
            let ours: Vec<i32> = sel[slots..]
                .iter()
                .filter(|v| **v >= dev.attn.window as i32)
                .map(|v| v - dev.attn.window as i32)
                .collect();
            let theirs: Vec<i32> = host_sel[pos * host_stride..(pos + 1) * host_stride]
                .iter()
                .filter(|v| **v >= t as f32)
                .map(|v| *v as i32 - t as i32)
                .collect();
            assert_eq!(ours, theirs, "position {pos}: a different latent selection");
        }
        // The latent the device pooled itself, row by row, against the host's chunk: the attention above is only as
        // good as this.
        let host_ckv = stages.get("ckv0").expect("the host graph publishes the compressed KV");
        let got_ckv = lat.ckv.download::<f32>(lat.n_ix * hd).unwrap();
        let (ckv_rms, ckv_worst) = rms_and_worst(&host_ckv[..got_ckv.len()], &got_ckv);
        eprintln!(
            "ckv{layer}: {} rows, cosine {:.8}, rms {ckv_rms:.4}, max |diff| {ckv_worst:.2e}",
            lat.n_ix,
            cos(&got_ckv, &host_ckv[..got_ckv.len()])
        );
        eprintln!(
            "att_raw{layer}: worst position {worst_att:.8}, rms {att_rms:.4}, max |diff| {att_worst:.2e}; \
             out: worst position {worst_out:.8}"
        );
        assert!(worst_att > 0.9999, "the compressed attention diverges: {worst_att}");
        assert!(worst_out > 0.9999, "the layer's output diverges: {worst_out}");
    }

    /// The 1-bit file on the device: one expert's `w1` read by `gemv_mls1` against the host's dequantisation of the
    /// same bytes. This is the gate to being resident at all — 103 GB instead of 162 — and to the 10-20 tok/s the
    /// whole effort is for.
    ///
    ///   DEEPSEEK_FILE=/golden/deepseek-1bit.malleus \
    ///     cargo test -p malleus-model --release -- --ignored --nocapture the_device_reads_the_one_bit_file
    #[test]
    #[ignore = "reads the 1-bit file and needs the GPU"]
    fn the_device_reads_the_one_bit_file() {
        let file = std::env::var("DEEPSEEK_FILE").expect("DEEPSEEK_FILE");
        let g = malleus_gguf::gguf::Gguf::open(std::path::Path::new(&file)).unwrap();
        let c = Config::from_json(
            g.meta_str("openmalleus.hf_config").unwrap(),
            g.meta_str("openmalleus.generation_config").ok(),
        )
        .unwrap();
        let name = "layers.0.ffn.experts.0.w1.weight";
        let info = g.info(name).unwrap();
        assert_eq!(info.dtype, malleus_gguf::DType::Mls1, "{name}: {:?}", info.dtype);
        let (n, k) = (info.shape[0], info.shape[1]);
        let x: Vec<f32> = {
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            (0..k)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state >> 40) as f32 / 8388608.0) - 1.0
                })
                .collect()
        };
        // The host's product with the same weights, dequantised from the same bytes.
        let w = crate::deepseek_text::load_matrix(&g, name, n, k).unwrap();
        let want = crate::hostmath::linear(&x, 1, k, &w, n, None);

        let kernels = Kernels::load(&select_device().unwrap()).unwrap();
        let m = Model::host_only(c.clone(), kernels, 0, malleus_gguf::quant::HADAMARD_SEED).unwrap();
        let mut up = Uploader::new().unwrap();
        up.use_prefill = false;
        let lin = up.linear(&g, "layers.0.ffn.experts.0.w1", n, k).unwrap();
        let xr = DeviceBuffer::alloc(8 * k * 4).unwrap();
        let xh = DeviceBuffer::alloc(8 * k * 2).unwrap();
        let xsc = DeviceBuffer::alloc(8 * k.div_ceil(128) * 4).unwrap();
        let x_dev = DeviceBuffer::from_slice(&x).unwrap();
        let out = DeviceBuffer::zeroed(n * 4).unwrap();
        m.gemm(&m.stream, &xr, &xh, &xsc, &out, Act::X(&x_dev), &lin, 1, false)
            .unwrap();
        m.stream.synchronize().unwrap();
        let got = out.download::<f32>(n).unwrap();
        let (rms, worst) = rms_and_worst(&want, &got);
        eprintln!(
            "{name} (MLS1): cosine {:.8}, rms {rms:.4}, max |diff| {worst:.2e}",
            cos(&got, &want)
        );
        assert!(cos(&got, &want) > 0.9999, "the 1-bit GEMV diverges");
    }

    /// The whole model on the device: the token table, forty blocks and the head, one position at a time, against the
    /// host graph on the same weights. This is the gate the issue asks for in place of a checkpoint that cannot run
    /// here — the device graph has to reproduce the host graph's logits.
    ///
    /// The host side runs first and is dropped before the device model is loaded: the two together are 33 + 90 GB on
    /// a machine that shares 122 with the host.
    ///
    ///   DEEPSEEK_FILE=/golden/deepseek-1bit.malleus \
    ///     cargo test -p malleus-model --release -- --ignored --nocapture the_device_stack_matches_the_host_graph
    #[test]
    #[ignore = "reads the whole 1-bit file, needs the GPU and the Engram tables"]
    fn the_device_stack_matches_the_host_graph() {
        let file = std::env::var("DEEPSEEK_FILE").expect("DEEPSEEK_FILE");
        let engram = std::env::var("DEEPSEEK_ENGRAM").expect("DEEPSEEK_ENGRAM (the tables file)");
        let state = std::env::var("DEEPSEEK_ENGRAM_STATE").expect("DEEPSEEK_ENGRAM_STATE");
        let g = malleus_gguf::gguf::Gguf::open(std::path::Path::new(&file)).unwrap();
        let c = Config::from_json(
            g.meta_str("openmalleus.hf_config").unwrap(),
            g.meta_str("openmalleus.generation_config").ok(),
        )
        .unwrap();
        let ids: Vec<u32> = std::env::var("DEEPSEEK_IDS")
            .unwrap_or_else(|_| "2,12095".into())
            .split(',')
            .map(|v| v.trim().parse().unwrap())
            .collect();
        let t = ids.len();

        // The host graph, streamed, on the same file: the reference. Dropped before the device model loads.
        thread_local! {
            static HOST_BLOCKS: std::cell::RefCell<std::collections::HashMap<String, Vec<f32>>> =
                std::cell::RefCell::new(std::collections::HashMap::new());
        }
        let want = {
            let tables: crate::deepseek_text::Source =
                Box::new(malleus_gguf::gguf::Gguf::open(std::path::Path::new(&engram)).unwrap());
            let st = crate::deepseek_engram::EngramState::from_json(
                &std::fs::read_to_string(format!("{state}-state.json")).unwrap(),
                &std::fs::read(format!("{state}-token-map.i32")).unwrap(),
            )
            .unwrap();
            let src: crate::deepseek_text::Source =
                Box::new(malleus_gguf::gguf::Gguf::open(std::path::Path::new(&file)).unwrap());
            let t0 = std::time::Instant::now();
            let mut s = crate::deepseek_text::Streamer::open(src, &c)
                .unwrap()
                .with_engram(tables, st)
                .with_experts_held(8)
                .with_blocks()
                .unwrap();
            let mut blocks: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();
            let out = s
                .run_with(&ids, |_, _| {}, &mut |name: &str, values: &[f32]| {
                    blocks.insert(name.to_string(), values.to_vec());
                    Ok(())
                })
                .unwrap();
            eprintln!("host: logits of {} positions in {:.0}s", t, t0.elapsed().as_secs_f64());
            HOST_BLOCKS.with(|c| *c.borrow_mut() = blocks);
            out
        };

        let kernels = Kernels::load(&select_device().unwrap()).unwrap();
        let m = Model::host_only(c.clone(), kernels, 0, malleus_gguf::quant::HADAMARD_SEED).unwrap();
        let t0 = std::time::Instant::now();
        let tables: crate::deepseek_text::Source =
            Box::new(malleus_gguf::gguf::Gguf::open(std::path::Path::new(&engram)).unwrap());
        let st = crate::deepseek_engram::EngramState::from_json(
            &std::fs::read_to_string(format!("{state}-state.json")).unwrap(),
            &std::fs::read(format!("{state}-token-map.i32")).unwrap(),
        )
        .unwrap();
        let mut dev = DeepseekDevice::load_with_engram(&g, &c, Some(tables), Some(st), &|i, n| {
            if i % 8 == 0 || i == n {
                eprintln!("  loaded {i}/{n} blocks, {:.0}s", t0.elapsed().as_secs_f64());
            }
        })
        .unwrap();
        eprintln!(
            "device: {:.1} GB in {:.0}s",
            dev.bytes() as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
        let mut row = vec![0f32; c.vocab];
        let hc = dev.hc;
        for (pos, id) in ids.iter().enumerate() {
            let t0 = std::time::Instant::now();
            let mut first = None;
            dev.step_ids(&m, &g, *id, pos, &ids[..pos], |layer, h| {
                let got = h.download::<f32>(hc * c.hidden)?;
                let name = format!("block{layer}");
                if let Some(want) = HOST_BLOCKS.with(|c| c.borrow().get(&name).cloned()) {
                    let at = pos * hc * c.hidden;
                    let want = &want[at..at + hc * c.hidden];
                    let cos = cos(&got, want);
                    if first.is_none() && cos < 0.999 {
                        first = Some((layer, cos));
                    }
                }
                Ok(())
            })
            .unwrap();
            eprintln!(
                "  position {pos}: {:.2} s, first divergent block {first:?}",
                t0.elapsed().as_secs_f64()
            );
            row = dev.logits().unwrap();
        }
        m.stream.synchronize().unwrap();
        let last = &want[(t - 1) * c.vocab..];
        let (rms, worst) = rms_and_worst(last, &row);
        let cos = cos(&row, last);
        // The token the two agree on is what matters most: a divergent argmax is a different model.
        let argmax = |v: &[f32]| -> usize {
            v.iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |b, (i, x)| if *x > b.1 { (i, *x) } else { b })
                .0
        };
        eprintln!(
            "logits: cosine {cos:.8}, rms {rms:.4}, max |diff| {worst:.2e}; argmax device {} host {}",
            argmax(&row),
            argmax(last)
        );
        assert_eq!(argmax(&row), argmax(last), "a different first token");
        assert!(cos > 0.999, "the stack diverges: {cos}");
        // The gate is green: what a position costs without the harness's synchronise-and-download per block.
        dev.reset().unwrap();
        m.stream.synchronize().unwrap();
        let n = 4;
        let seq: Vec<u32> = (0..n).map(|i| ids[i % t]).collect();
        let t0 = std::time::Instant::now();
        for i in 0..n {
            let quiet = |_: usize, _: &DeviceBuffer| Ok(());
            dev.step_ids(&m, &g, seq[i], i, &seq[..i], quiet).unwrap();
        }
        m.stream.synchronize().unwrap();
        let each = t0.elapsed().as_secs_f64() / n as f64;
        eprintln!(
            "step: {:.1} ms a position, {:.1} tok/s (unfused, {:.1} GB resident)",
            each * 1e3,
            1.0 / each,
            dev.bytes() as f64 / 1e9
        );
    }

    /// `dsv_ix_cand` and `dsv_ix_topk` on the device, directly.  The case that matters is fewer reachable
    /// candidates than `topk`: the mask is a ranking, not a cut, and the kernel must still fill the `topk` slots.
    #[test]
    #[ignore = "needs GPU"]
    fn ix_cand_and_topk_kernel() {
        let arch = select_device().unwrap();
        let kernels = Kernels::load(&arch).unwrap();
        let s = Stream::new().unwrap();
        let n_ix: usize = 8;
        let topk: usize = 3;
        let block_size: usize = 4;
        let topk_blocks: usize = 1;
        let reach: usize = 2;
        let pos = 3;
        let ratio = 2;
        let cap = 128;
        let window_slots = 0;
        // Scores: highest in the masked-out block, lowest in the kept one.  Reach=2 means rows 0 and 1 are
        // reachable.  The pinned partial block is block 0 (reach-1=1 -> block 0), so it is kept by dsv_ix_cand.
        // Block 1 is masked out, so rows 4..7 are at -INF.
        let scores: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0];
        let score_dev = DeviceBuffer::from_slice(&scores).unwrap();
        let sel_dev = DeviceBuffer::zeroed(topk * 4).unwrap();
        let cand_dev = DeviceBuffer::zeroed(n_ix.div_ceil(block_size)).unwrap();

        // First level: one block selected (the pinned one).
        kernels
            .get("dsv_ix_cand")
            .launch(
                (1, 1, 1),
                (1, 1, 1),
                (n_ix.div_ceil(block_size) * 5) as u32,
                &s,
                &[
                    (&cand_dev).into(),
                    (&score_dev).into(),
                    n_ix.into(),
                    topk_blocks.into(),
                    block_size.into(),
                    reach.into(),
                ],
            )
            .unwrap();
        let cand: Vec<u8> = cand_dev.download::<u8>(n_ix.div_ceil(block_size)).unwrap();
        assert_eq!(cand, vec![1, 0], "cand mask");

        // Second level: topk rows with the mask applied.  The reachable candidates are rows 0 and 1; row 2 is a
        // candidate but not reachable.  The kernel must pick three rows, sort them ascending, and then filter by
        // reach: [0, 1, 2] -> [cap+0, cap+1, -1].
        kernels
            .get("dsv_ix_topk")
            .launch(
                (1, 1, 1),
                (32, 1, 1),
                (n_ix.max(1) * 4) as u32,
                &s,
                &[
                    (&sel_dev).into(),
                    (&score_dev).into(),
                    pos.into(),
                    n_ix.into(),
                    topk.into(),
                    ratio.into(),
                    cap.into(),
                    window_slots.into(),
                    (&cand_dev).into(),
                    block_size.into(),
                ],
            )
            .unwrap();
        let sel: Vec<i32> = sel_dev.download::<i32>(topk).unwrap();
        assert_eq!(sel, vec![cap as i32 + 0, cap as i32 + 1, -1], "sel with cand");

        // Without a mask the same scores pick the three highest-scoring rows: 7 (2.0), 0 (1.0), 1 (0.0).
        // Sorted ascending and filtered: [cap+0, cap+1, cap+7].
        let sel2_dev = DeviceBuffer::zeroed(topk * 4).unwrap();
        kernels
            .get("dsv_ix_topk")
            .launch(
                (1, 1, 1),
                (32, 1, 1),
                (n_ix.max(1) * 4) as u32,
                &s,
                &[
                    (&sel2_dev).into(),
                    (&score_dev).into(),
                    pos.into(),
                    n_ix.into(),
                    topk.into(),
                    ratio.into(),
                    cap.into(),
                    window_slots.into(),
                    0usize.into(),
                    0i32.into(),
                ],
            )
            .unwrap();
        let sel2: Vec<i32> = sel2_dev.download::<i32>(topk).unwrap();
        // Without a mask the three best rows are 7 (2.0), 0 (1.0), 1 (ties at 0.0, ascending).  Sorted and
        // filtered by reach=2: rows 0 and 1 are reachable, row 7 is not, so it keeps its slot as -1.
        assert_eq!(sel2, vec![cap as i32 + 0, cap as i32 + 1, -1], "sel without cand");

        // The case that matters at long context: a block whose rows are all unreachable has a higher max than
        // the reachable ones, and must stay at -INF in level one.  n_ix=12, block_size=4: block 0 holds rows
        // 0..3 (reach=4, pinned), block 1 holds rows 4..7 (row 6 scores 5.0 but is unreachable), block 2 holds
        // rows 8..11 (row 8 scores 3.0, unreachable too).  Level one must keep only block 0.
        let n2: usize = 12;
        let reach2: usize = 4;
        let bs2: usize = 4;
        let tb2: usize = 2;
        let scores2: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, -5.0, -5.0, 5.0, -5.0, 3.0, -5.0, -5.0, -5.0];
        let sc2 = DeviceBuffer::from_slice(&scores2).unwrap();
        let cand2 = DeviceBuffer::zeroed(n2.div_ceil(bs2)).unwrap();
        kernels
            .get("dsv_ix_cand")
            .launch(
                (1, 1, 1),
                (1, 1, 1),
                (n2.div_ceil(bs2) * 5) as u32,
                &s,
                &[
                    (&cand2).into(),
                    (&sc2).into(),
                    n2.into(),
                    tb2.into(),
                    bs2.into(),
                    reach2.into(),
                ],
            )
            .unwrap();
        s.synchronize().unwrap();
        let cand2: Vec<u8> = cand2.download::<u8>(3).unwrap();
        assert_eq!(cand2, vec![1, 0, 0], "unreachable blocks must stay masked");
        s.synchronize().unwrap();
    }
}

//! The Qwen3 decoder as an embedding model: a dense stack, causal attention, the last token's hidden state.

use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use malleus_gguf::quant::{BLOCK, HADAMARD_SEED, dequant_int4, hadamard_signs, rotate_row, unrotate_row};
use malleus_gguf::{DType, TensorSource};
use rayon::prelude::*;
use serde_json::Value;

use crate::gemm::{Isa, Packed, Packed4};

/// Query rows of one attention task: the scores of a block are held at once, so this bounds the memory.
const ATTN_ROWS: usize = 48;

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub inter: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub theta: f64,
    pub max_positions: usize,
    /// The token whose hidden state is the embedding: it closes every input.
    pub eos: u32,
}

impl Config {
    pub fn from_json(s: &str) -> Result<Self> {
        let c: Value = serde_json::from_str(s)?;
        let u = |k: &str| {
            c[k].as_u64()
                .map(|v| v as usize)
                .with_context(|| format!("config: {k}"))
        };
        ensure!(c["model_type"] == "qwen3", "config: not a qwen3 embedding model");
        ensure!(
            c["attention_bias"] != true
                && c["use_sliding_window"] != true
                && c["rope_scaling"].is_null()
                && c["hidden_act"] == "silu",
            "config: attention bias, sliding window, RoPE scaling and other activations are not supported"
        );
        let c = Config {
            hidden: u("hidden_size")?,
            layers: u("num_hidden_layers")?,
            inter: u("intermediate_size")?,
            vocab: u("vocab_size")?,
            heads: u("num_attention_heads")?,
            kv_heads: u("num_key_value_heads")?,
            head_dim: u("head_dim")?,
            eps: c["rms_norm_eps"].as_f64().context("config: rms_norm_eps")? as f32,
            theta: c["rope_theta"].as_f64().context("config: rope_theta")?,
            max_positions: u("max_position_embeddings")?,
            eos: u("eos_token_id")? as u32,
        };
        ensure!(
            c.kv_heads > 0 && c.heads.is_multiple_of(c.kv_heads) && c.head_dim.is_multiple_of(2) && c.hidden > 0,
            "config: inconsistent geometry"
        );
        Ok(c)
    }
}

/// A weight matrix as its file holds it.
enum Linear {
    Bf16(Packed<bf16>),
    Mls4(Packed4),
}

impl Linear {
    fn load(src: &dyn TensorSource, isa: Isa, name: &str, m: usize, k: usize) -> Result<Self> {
        if src.info(name).is_some_and(|i| i.dtype == DType::Mls4) {
            let (codes, scales) = mls4(src, name, m, k)?;
            return Ok(Linear::Mls4(Packed4::new(isa, m, k, &codes, &scales)));
        }
        let w = tensor(src, name, &[m, k])?;
        Ok(Linear::Bf16(Packed::new(isa, m, k, |j, p| w[j * k + p])))
    }

    fn mul(&self, x: &[f32], n: usize) -> Vec<f32> {
        match self {
            Linear::Bf16(w) => w.mul(x, n),
            Linear::Mls4(w) => {
                let signs = hadamard_signs(HADAMARD_SEED);
                let mut x = x.to_vec();
                x.par_chunks_mut(w.k)
                    .with_min_len(8)
                    .for_each(|row| rotate_row(row, &signs));
                w.mul(&x, n)
            }
        }
    }
}

/// The token embeddings, one row read per token.
enum Table {
    Bf16(Vec<bf16>),
    Mls4 { codes: Vec<u8>, scales: Vec<f32> },
}

impl Table {
    fn row(&self, t: usize, out: &mut [f32]) {
        let d = out.len();
        match self {
            Table::Bf16(w) => {
                for (o, v) in out.iter_mut().zip(&w[t * d..][..d]) {
                    *o = v.to_f32();
                }
            }
            Table::Mls4 { codes, scales } => {
                let codes = codes[t * d / 2..][..d / 2].as_chunks::<{ BLOCK / 2 }>().0;
                let scales = &scales[t * d / BLOCK..][..d / BLOCK];
                for ((o, c), s) in out.as_chunks_mut::<BLOCK>().0.iter_mut().zip(codes).zip(scales) {
                    dequant_int4(c, *s, o);
                }
                unrotate_row(out, &hadamard_signs(HADAMARD_SEED));
            }
        }
    }
}

/// Codes and scales of an MLS4 tensor.
fn mls4(src: &dyn TensorSource, name: &str, m: usize, k: usize) -> Result<(Vec<u8>, Vec<f32>)> {
    let sc = format!("{name}.scales");
    let shape = |n: &str| src.info(n).map(|i| i.shape.clone()).unwrap_or_default();
    ensure!(
        k.is_multiple_of(BLOCK) && shape(name) == [m, k] && shape(&sc) == [m, k / BLOCK],
        "{name}: {:?} with scales {:?}, expected [{m}, {k}]",
        shape(name),
        shape(&sc)
    );
    let scales = src.read_all(&sc)?;
    let scales = scales
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f16::from_le_bytes(*b).to_f32());
    Ok((src.read_all(name)?, scales.collect()))
}

struct Layer {
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}

pub struct Model {
    pub cfg: Config,
    isa: Isa,
    embed: Table,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    inv_freq: Vec<f64>,
}

fn tensor(src: &dyn TensorSource, name: &str, shape: &[usize]) -> Result<Vec<bf16>> {
    let info = src.info(name).with_context(|| format!("missing tensor {name}"))?;
    ensure!(
        info.dtype == DType::BF16 && info.shape == shape,
        "{name}: {:?} {:?}, expected bf16 {shape:?}",
        info.dtype,
        info.shape
    );
    Ok(src
        .read_all(name)?
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b))
        .collect())
}

impl Model {
    pub fn load(src: &dyn TensorSource, cfg: Config) -> Result<Self> {
        Self::load_for(src, cfg, Isa::detect())
    }

    pub fn load_for(src: &dyn TensorSource, cfg: Config, isa: Isa) -> Result<Self> {
        let c = &cfg;
        let vec = |name: &str, n: usize| -> Result<Vec<f32>> {
            Ok(tensor(src, name, &[n])?.into_iter().map(bf16::to_f32).collect())
        };
        let lin = |name: &str, m: usize, k: usize| Linear::load(src, isa, name, m, k);
        let (qd, kd) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let layers = (0..c.layers)
            .map(|i| {
                let n = |s: &str| format!("layers.{i}.{s}.weight");
                Ok(Layer {
                    input_norm: vec(&n("input_layernorm"), c.hidden)?,
                    post_norm: vec(&n("post_attention_layernorm"), c.hidden)?,
                    q_norm: vec(&n("self_attn.q_norm"), c.head_dim)?,
                    k_norm: vec(&n("self_attn.k_norm"), c.head_dim)?,
                    q: lin(&n("self_attn.q_proj"), qd, c.hidden)?,
                    k: lin(&n("self_attn.k_proj"), kd, c.hidden)?,
                    v: lin(&n("self_attn.v_proj"), kd, c.hidden)?,
                    o: lin(&n("self_attn.o_proj"), c.hidden, qd)?,
                    gate: lin(&n("mlp.gate_proj"), c.inter, c.hidden)?,
                    up: lin(&n("mlp.up_proj"), c.inter, c.hidden)?,
                    down: lin(&n("mlp.down_proj"), c.hidden, c.inter)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let name = "embed_tokens.weight";
        let embed = if src.info(name).is_some_and(|i| i.dtype == DType::Mls4) {
            let (codes, scales) = mls4(src, name, c.vocab, c.hidden)?;
            Table::Mls4 { codes, scales }
        } else {
            Table::Bf16(tensor(src, name, &[c.vocab, c.hidden])?)
        };
        Ok(Model {
            isa,
            embed,
            norm: vec("norm.weight", c.hidden)?,
            inv_freq: (0..c.head_dim / 2)
                .map(|i| c.theta.powf(-((2 * i) as f64) / c.head_dim as f64))
                .collect(),
            layers,
            cfg,
        })
    }

    /// The L2-normalized embedding of one sequence, which must already end with the pooling token.
    pub fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let c = &self.cfg;
        ensure!(!tokens.is_empty(), "an empty input");
        ensure!(tokens.len() <= c.max_positions, "input past the model's context");
        let n = tokens.len();
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= c.vocab) {
            anyhow::bail!("token id {t} is outside the vocabulary");
        }
        let mut x = vec![0f32; n * c.hidden];
        x.par_chunks_mut(c.hidden)
            .with_min_len(16)
            .zip(tokens)
            .for_each(|(row, &t)| self.embed.row(t as usize, row));
        let rope: Vec<(f32, f32)> = (0..n)
            .flat_map(|p| {
                self.inv_freq.iter().map(move |f| {
                    let (s, c) = (p as f64 * f).sin_cos();
                    (s as f32, c as f32)
                })
            })
            .collect();
        for l in &self.layers {
            let mut h = x.clone();
            rmsnorm(&mut h, &l.input_norm, c.eps);
            add(&mut x, &self.attention(l, &h, n, &rope));
            let mut h = x.clone();
            rmsnorm(&mut h, &l.post_norm, c.eps);
            let mut g = l.gate.mul(&h, n);
            let u = l.up.mul(&h, n);
            g.par_chunks_mut(c.inter)
                .zip(u.par_chunks(c.inter))
                .for_each(|(g, u)| silu_mul(self.isa, g, u));
            add(&mut x, &l.down.mul(&g, n));
        }
        let mut last = x[(n - 1) * c.hidden..].to_vec();
        rmsnorm(&mut last, &self.norm, c.eps);
        ensure!(normalize(&mut last), "the model produced a vector with no direction");
        Ok(last)
    }

    fn attention(&self, l: &Layer, h: &[f32], n: usize, rope: &[(f32, f32)]) -> Vec<f32> {
        let c = &self.cfg;
        let d = c.head_dim;
        let (mut q, (mut k, v)) = rayon::join(|| l.q.mul(h, n), || rayon::join(|| l.k.mul(h, n), || l.v.mul(h, n)));
        for (m, norm) in [(&mut q, &l.q_norm), (&mut k, &l.k_norm)] {
            rmsnorm(m, norm, c.eps);
            let row = m.len() / n;
            m.par_chunks_mut(row).enumerate().for_each(|(p, row)| {
                for head in row.chunks_exact_mut(d) {
                    rotate(head, &rope[p * d / 2..][..d / 2]);
                }
            });
        }
        let kd = c.kv_heads * d;
        // Packed as weights: the keys give one score per position, the values mix the positions back.
        let kv: Vec<(Packed<f32>, Packed<f32>)> = (0..c.kv_heads)
            .into_par_iter()
            .map(|g| {
                (
                    Packed::new(self.isa, n, d, |j, p| k[j * kd + g * d + p]),
                    Packed::new(self.isa, d, n, |j, p| v[p * kd + g * d + j]),
                )
            })
            .collect();
        let qd = c.heads * d;
        let scale = 1.0 / (d as f32).sqrt();
        let mut out = vec![0f32; n * qd];
        out.par_chunks_mut(ATTN_ROWS * qd).enumerate().for_each(|(b, out)| {
            let (r0, rows) = (b * ATTN_ROWS, out.len() / qd);
            for head in 0..c.heads {
                let mut qh = Vec::with_capacity(rows * d);
                for r in 0..rows {
                    qh.extend_from_slice(&q[(r0 + r) * qd + head * d..][..d]);
                }
                let (keys, values) = &kv[head * c.kv_heads / c.heads];
                let mut s = keys.mul(&qh, rows);
                for (r, s) in s.chunks_exact_mut(n).enumerate() {
                    let (seen, future) = s.split_at_mut(r0 + r + 1);
                    softmax(self.isa, seen, scale);
                    future.fill(0.0);
                }
                let y = values.mul(&s, rows);
                for r in 0..rows {
                    out[r * qd + head * d..][..d].copy_from_slice(&y[r * d..][..d]);
                }
            }
        });
        l.o.mul(&out, n)
    }
}

/// Scales `v` to length one; false when it has none.
pub fn normalize(v: &mut [f32]) -> bool {
    let len = v.iter().map(|&a| a as f64 * a as f64).sum::<f64>().sqrt();
    if !(len.is_finite() && len > 0.0) {
        return false;
    }
    v.iter_mut().for_each(|a| *a = (*a as f64 / len) as f32);
    true
}

fn add(x: &mut [f32], y: &[f32]) {
    x.par_chunks_mut(1 << 14).zip(y.par_chunks(1 << 14)).for_each(|(x, y)| {
        for (a, b) in x.iter_mut().zip(y) {
            *a += b;
        }
    });
}

fn rmsnorm(x: &mut [f32], w: &[f32], eps: f32) {
    x.par_chunks_mut(w.len()).with_min_len(16).for_each(|row| {
        let sq: f32 = row.iter().map(|v| v * v).sum();
        let s = 1.0 / (sq / w.len() as f32 + eps).sqrt();
        for (v, w) in row.iter_mut().zip(w) {
            *v *= s * w;
        }
    });
}

/// RoPE over halves: element `i` turns with element `i + d/2`.
fn rotate(x: &mut [f32], rope: &[(f32, f32)]) {
    let (a, b) = x.split_at_mut(rope.len());
    for ((a, b), (s, c)) in a.iter_mut().zip(b).zip(rope) {
        (*a, *b) = (*a * c - *b * s, *b * c + *a * s);
    }
}

/// `exp` by range reduction and a degree-6 polynomial (relative error below 3e-7), written so it vectorizes.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    // Adding 1.5 * 2^23 rounds to an integer and leaves it in the low bits.
    let t = x * std::f32::consts::LOG2_E + 12_582_912.0;
    let n = t - 12_582_912.0;
    let r = x - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r / 720.0)))));
    p * f32::from_bits((t.to_bits() << 23).wrapping_add(0x3f80_0000))
}

macro_rules! per_isa {
    ($name:ident, $body:ident, ($($a:ident: $t:ty),*)) => {
        fn $name(isa: Isa, $($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx512f,avx512bw,fma")]
            fn avx512($($a: $t),*) {
                $body($($a),*)
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            fn avx2($($a: $t),*) {
                $body($($a),*)
            }
            match isa {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: the instruction set was detected on this CPU.
                Isa::Avx512 => unsafe { avx512($($a),*) },
                #[cfg(target_arch = "x86_64")]
                // SAFETY: as above.
                Isa::Avx2 => unsafe { avx2($($a),*) },
                _ => $body($($a),*),
            }
        }
    };
}

#[inline(always)]
fn silu_mul_body(g: &mut [f32], u: &[f32]) {
    for (g, u) in g.iter_mut().zip(u) {
        *g = *g / (1.0 + exp(-*g)) * u;
    }
}
per_isa!(silu_mul, silu_mul_body, (g: &mut [f32], u: &[f32]));

#[inline(always)]
fn softmax_body(s: &mut [f32], scale: f32) {
    let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in s.iter_mut() {
        *v = exp((*v - max) * scale);
    }
    let (chunks, tail) = s.as_chunks::<16>();
    let mut acc = [0f32; 16];
    for c in chunks {
        for i in 0..16 {
            acc[i] += c[i];
        }
    }
    let inv = 1.0 / (acc.iter().sum::<f32>() + tail.iter().sum::<f32>());
    for v in s.iter_mut() {
        *v *= inv;
    }
}
per_isa!(softmax, softmax_body, (s: &mut [f32], scale: f32));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_close_to_the_library() {
        for i in -8600..=8700 {
            let x = i as f32 / 100.0;
            let (a, b) = (exp(x) as f64, (x as f64).exp());
            assert!((a / b - 1.0).abs() < 1e-6, "exp({x}) = {a}, expected {b}");
        }
        assert!(exp(-1e9) < 1e-37);
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut s: Vec<f32> = (0..37).map(|i| (i % 7) as f32 * 3.0 - 4.0).collect();
        softmax(Isa::detect(), &mut s, 0.5);
        assert!((s.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(s[6] > s[5]);
    }

    #[test]
    fn a_null_vector_has_no_direction() {
        assert!(!normalize(&mut [0.0; 4]));
        let mut v = [3.0, 4.0];
        assert!(normalize(&mut v));
        assert_eq!(v, [0.6, 0.8]);
    }
}

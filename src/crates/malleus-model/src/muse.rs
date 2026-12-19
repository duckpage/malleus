//! Muse Glimmer's dense text graph: separate Q/K/V and attention gate, alternating
//! RoPE/NoPE and sliding/full attention, centered pre/post norms and capped logits.

use anyhow::{Context, Result, ensure};
use malleus_device::{DeviceBuffer, Stream};
use serde_json::Value;

use crate::config::{Config, Family, MixerKind, MuseConfig};
use crate::engine::{Act, Model};
use crate::layer::{Ffn, Layer, Mixer};
use crate::session::Scratch;

pub fn config(cfg: &Value, generation_config: Option<&str>) -> Result<Config> {
    let t = &cfg["text_config"];
    let t = if t.is_object() { t } else { cfg };
    let u = |k: &str| {
        t[k].as_u64()
            .map(|v| v as usize)
            .with_context(|| format!("config: {k}"))
    };
    let f = |k: &str| t[k].as_f64().map(|v| v as f32).with_context(|| format!("config: {k}"));
    ensure!(
        !t["attention_bias"].as_bool().unwrap_or(false),
        "Muse attention bias is unsupported"
    );
    ensure!(
        t["quantization_config"].is_null(),
        "a packed checkpoint must be dequantized first"
    );
    ensure!(
        t["tie_word_embeddings"].as_bool() == Some(false),
        "Muse needs a separate lm_head"
    );
    let layers = t["layer_types"].as_array().context("config: layer_types")?;
    let full_attn: Vec<bool> = layers.iter().map(|l| l.as_str() == Some("full_attention")).collect();
    let n_layers = u("num_hidden_layers")?;
    ensure!(layers.len() == n_layers, "layer count does not match layer_types");
    let thetas = t["layer_rope_theta"].as_array().context("config: layer_rope_theta")?;
    ensure!(thetas.len() == n_layers, "layer_rope_theta length mismatch");
    let rope_layers: Vec<bool> = thetas.iter().map(|v| v.as_f64().unwrap_or(0.0) != 0.0).collect();
    ensure!(
        rope_layers.iter().any(|r| *r) && rope_layers.iter().any(|r| !*r),
        "expected RoPE and NoPE layers"
    );
    ensure!(
        rope_layers.iter().zip(&full_attn).all(|(rope, full)| *rope != *full),
        "Muse's NoPE/full and RoPE/sliding pairing changed"
    );
    let sliding_window = u("sliding_window")?;
    let mut eos = vec![];
    if let Some(g) = generation_config {
        let g: Value = serde_json::from_str(g)?;
        match &g["eos_token_id"] {
            Value::Array(a) => eos.extend(a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32)),
            Value::Number(n) => eos.extend(n.as_u64().map(|v| v as u32)),
            _ => {}
        }
    }
    let head_dim = u("head_dim")?;
    let c = Config {
        hidden: u("hidden_size")?,
        n_layers,
        inter: u("intermediate_size")?,
        vocab: u("vocab_size")?,
        n_heads: u("num_attention_heads")?,
        n_kv: u("num_key_value_heads")?,
        head_dim,
        lin_nk: 0,
        lin_nv: 0,
        lin_dk: 0,
        lin_dv: 0,
        conv_k: 0,
        eps: f("rms_norm_eps")?,
        rope_theta: t["rope_parameters"]["rope_theta"].as_f64().context("rope_theta")? as f32,
        rot_dim: head_dim,
        max_positions: u("max_position_embeddings")?,
        mrope_section: [0; 3],
        full_attn,
        eos,
        moe: None,
        hc: None,
        ple: None,
        indexer: None,
        gate_sigmoid: true,
        family: Family::Muse,
        kind: vec![MixerKind::Attn; n_layers],
        mla: None,
        kda_lower_bound: 0.0,
        norm_one_plus_w: true,
        mrope: false,
        dense_ffn: n_layers,
        swiglu: None,
        hy4: None,
        inkling2: None,
        deepseek: None,
        muse: Some(MuseConfig {
            sliding_window,
            rope_layers,
            qk_scale: f("qk_scale_factor")?,
            output_multiplier: f("output_multiplier")?,
            final_logit_softcapping: f("final_logit_softcapping")?,
            post_norm_eps: f("post_norm_eps")?,
        }),
    };
    c.validate()?;
    Ok(c)
}

impl Model {
    pub fn muse_config(&self) -> Result<&MuseConfig> {
        self.cfg.muse.as_ref().context("not a Muse model")
    }

    pub(crate) fn muse_embedding_norm(&self, sc: &Scratch, t: usize) -> Result<()> {
        self.k.get("muse_embed_norm").launch(
            (t as u32, 1, 1),
            (128, 1, 1),
            0,
            &self.stream,
            &[(&sc.x).into(), self.cfg.hidden.into(), self.cfg.eps.into()],
        )?;
        Ok(())
    }

    pub(crate) fn muse_logits(&self, _sc: &Scratch, logits: &DeviceBuffer, n_logits: usize) -> Result<()> {
        let m = self.muse_config()?;
        self.ew(
            &self.stream,
            "muse_logit_softcap",
            n_logits * self.cfg.vocab,
            &[
                logits.into(),
                (n_logits * self.cfg.vocab).into(),
                m.output_multiplier.into(),
                m.final_logit_softcapping.into(),
            ],
        )
    }

    pub(crate) fn muse_norm(
        &self,
        st: &Stream,
        out: &DeviceBuffer,
        x: &DeviceBuffer,
        w: &DeviceBuffer,
        t: usize,
        post: bool,
        accumulate: bool,
    ) -> Result<()> {
        let m = self.muse_config()?;
        self.k.get("muse_rmsnorm").launch(
            (t as u32, 1, 1),
            (256, 1, 1),
            0,
            st,
            &[
                out.into(),
                x.into(),
                w.into(),
                self.cfg.hidden.into(),
                (if post { m.post_norm_eps } else { self.cfg.eps }).into(),
                (accumulate as i32).into(),
            ],
        )?;
        Ok(())
    }

    pub(crate) fn muse_layer(
        &self,
        layer: &Layer,
        sc: &Scratch,
        t: usize,
        st: &Stream,
        kv: &[(DeviceBuffer, DeviceBuffer)],
        li: usize,
        ctx: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let m = self.muse_config()?;
        let mw = layer.muse.as_ref().context("Muse layer weights")?;
        let Mixer::Attn { q, k, v, o, .. } = &layer.mixer else {
            unreachable!()
        };
        let norm = layer.in_norm.as_ref().context("Muse input norm")?;
        self.muse_norm(st, &sc.hn, &sc.x, norm, t, false, false)?;
        self.gemm(st, &sc.xr, &sc.xh, &sc.xsc, &sc.big0, Act::X(&sc.hn), q, t, false)?;
        self.gemm(st, &sc.xr, &sc.xh, &sc.xsc, &sc.small0, Act::Same(&sc.hn), k, t, false)?;
        self.gemm(st, &sc.xr, &sc.xh, &sc.xsc, &sc.small1, Act::Same(&sc.hn), v, t, false)?;
        self.gemm(
            st,
            &sc.xr,
            &sc.xh,
            &sc.xsc,
            &sc.small3,
            Act::Same(&sc.hn),
            &mw.gate,
            t,
            false,
        )?;
        let (kc, vc) = &kv[li];
        self.k.get("muse_attn_prep").launch(
            ((t * (c.n_heads + c.n_kv)) as u32, 1, 1),
            (c.head_dim as u32, 1, 1),
            0,
            st,
            &[
                (&sc.small2).into(),
                kc.into(),
                vc.into(),
                (&sc.big0).into(),
                (&sc.small0).into(),
                (&sc.small1).into(),
                (&sc.pos).into(),
                (&sc.len_dev).into(),
                c.n_heads.into(),
                c.n_kv.into(),
                c.head_dim.into(),
                ctx.into(),
                (m.rope_layers[li] as i32).into(),
                c.eps.into(),
                c.rope_theta.into(),
                m.qk_scale.into(),
            ],
        )?;
        // RoPE layers are the sliding-window layers; NoPE layers attend fully.
        let window = if m.rope_layers[li] { m.sliding_window } else { 0 };
        self.k.get("muse_attn").launch(
            ((t * c.n_heads) as u32, 1, 1),
            (c.head_dim as u32, 1, 1),
            0,
            st,
            &[
                (&sc.big1).into(),
                (&sc.small2).into(),
                kc.into(),
                vc.into(),
                (&sc.len_dev).into(),
                t.into(),
                c.n_heads.into(),
                c.n_kv.into(),
                c.head_dim.into(),
                ctx.into(),
                window.into(),
                (1.0f32 / (c.head_dim as f32).sqrt()).into(),
            ],
        )?;
        self.ew(
            st,
            "muse_attn_gate",
            t * c.n_heads * c.head_dim,
            &[
                (&sc.big1).into(),
                (&sc.small3).into(),
                (t * c.n_heads * c.head_dim).into(),
            ],
        )?;
        self.gemm(st, &sc.xr, &sc.xh, &sc.xsc, &sc.big0, Act::X(&sc.big1), o, t, false)?;
        self.muse_norm(st, &sc.x, &sc.big0, &mw.post_attn, t, true, true)?;
        self.muse_norm(
            st,
            &sc.hn,
            &sc.x,
            layer.post_norm.as_ref().context("Muse FFN pre-norm")?,
            t,
            false,
            false,
        )?;
        let Ffn::Dense { gate, up, down, .. } = &layer.ffn else {
            anyhow::bail!("Muse needs dense FFN")
        };
        self.gemm(st, &sc.xr, &sc.xh, &sc.xsc, &sc.big0, Act::X(&sc.hn), gate, t, false)?;
        self.gemm(st, &sc.xr, &sc.xh, &sc.xsc, &sc.big1, Act::Same(&sc.hn), up, t, false)?;
        // `silu_mul` rewrites big0 in place as the [t, inter] activation, so the down projection needs its own
        // output: hn is free once the gate/up GEMMs have read it.
        self.gemm(
            st,
            &sc.xr,
            &sc.xh,
            &sc.xsc,
            &sc.hn,
            Act::SiluMul(&sc.big0, &sc.big1),
            down,
            t,
            false,
        )?;
        self.muse_norm(st, &sc.x, &sc.hn, &mw.post_ffn, t, true, true)?;
        Ok(())
    }
}

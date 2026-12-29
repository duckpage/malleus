//! Rewrites a model file with the routed experts of some layers in bands of 4, 3 and 2 bits (#344, #382).
//!
//! A plan gives, per layer, the experts in their new order (most used first) and the bands: how many experts each
//! holds and at how many bits its two projections are stored. The router rows and the selection bias are permuted
//! with the experts, so the model computes the same function; only the widths change. 4-bit bands copy the experts
//! of the source file (MLS4 for hy4, the release's MXFP4 for NemoChonk); 3- and 2-bit bands take them from the
//! calibration (`scripts/calibrate.py --expert-low-widths`, `scripts/nemochonk_expert_calibrate.py`).

use anyhow::{Context, Result, bail, ensure};
use malleus_gguf::gguf::{Gguf, GgufWriter};
use malleus_gguf::safetensors::SafeTensors;
use malleus_gguf::{DType, TensorSource};
use std::collections::BTreeMap;
use std::path::Path;

/// One layer of the plan.
pub struct LayerPlan {
    /// `order[i]` is the source expert stored at position `i`.
    pub order: Vec<usize>,
    /// `(experts, gate_up bits, down bits)` per band, in order.
    pub bands: Vec<(usize, usize, usize)>,
}

/// Reads `{"layers": {"<layer>": {"order": [...], "bands": [[n, gu_bits, down_bits], ...]}}}`.
pub fn read_plan(path: &Path) -> Result<BTreeMap<usize, LayerPlan>> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let layers = v["layers"].as_object().context("plan: no `layers` object")?;
    let mut out = BTreeMap::new();
    for (k, l) in layers {
        let li: usize = k.parse().with_context(|| format!("plan: layer `{k}`"))?;
        let order: Vec<usize> = l["order"]
            .as_array()
            .context("plan: no `order`")?
            .iter()
            .map(|x| x.as_u64().map(|x| x as usize).context("plan: order entry"))
            .collect::<Result<_>>()?;
        let bands = l["bands"]
            .as_array()
            .context("plan: no `bands`")?
            .iter()
            .map(|b| {
                let n = |i: usize| b[i].as_u64().map(|x| x as usize).context("plan: band entry");
                Ok((n(0)?, n(1)?, n(2)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut seen = vec![false; order.len()];
        for &e in &order {
            ensure!(
                e < order.len() && !seen[e],
                "plan: layer {li}: `order` is not a permutation"
            );
            seen[e] = true;
        }
        ensure!(
            bands.iter().map(|b| b.0).sum::<usize>() == order.len(),
            "plan: layer {li}: the bands hold {} experts, `order` {}",
            bands.iter().map(|b| b.0).sum::<usize>(),
            order.len()
        );
        for b in &bands {
            ensure!(
                [2, 3, 4].contains(&b.1) && [2, 3, 4].contains(&b.2),
                "plan: layer {li}: widths must be 2, 3 or 4 bits"
            );
        }
        out.insert(li, LayerPlan { order, bands });
    }
    Ok(out)
}

fn dtype_of(bits: usize) -> DType {
    match bits {
        4 => DType::Mls4,
        3 => DType::Mls3,
        _ => DType::Mls2,
    }
}

/// What one output tensor is made of.
enum Piece {
    /// Copied as it is.
    Copy(String),
    /// Rows (the first axis) of a source tensor, in the given order.
    Rows {
        src: String,
        calib: bool,
        rows: Vec<usize>,
        row_bytes: usize,
    },
}

/// Where one family keeps its routed experts.
struct Family {
    /// The prefix of a layer's tensor names, followed by the layer index.
    layers: &'static str,
    /// The MoE block of layer `li`.
    base: fn(usize) -> String,
    /// The tensors with one row per expert, after the base: the router's rows and its bias.
    router: [&'static str; 2],
    /// The two expert stacks, after `{base}.experts.`.
    stacks: [&'static str; 2],
    /// The native 4-bit format: MLS4 (`[E, N, K]` and fp16 scales per 128) or MXFP4 (`[E, N, K/2]` bytes and e8m0
    /// scales per 32).
    mxfp4: bool,
}

const HY4: Family = Family {
    layers: "model.layers.",
    base: |li| format!("model.layers.{li}.mlp"),
    router: ["gate.weight", "gate.e_score_correction_bias"],
    stacks: ["gate_up_proj", "down_proj"],
    mxfp4: false,
};

const NEMOCHONK: Family = Family {
    layers: "layers.",
    base: |li| format!("layers.{li}"),
    router: ["gate.weight", "router_biases"],
    stacks: ["w1", "w2"],
    mxfp4: true,
};

/// The `mlsb<n>` of a banded file's name: `n` is the average bits an expert weight takes, scales included, rounded.
fn band_tag(bytes: usize, weights: usize) -> Option<String> {
    (weights > 0).then(|| format!("mlsb{}", (bytes * 8 + weights / 2) / weights))
}

/// Writes `out`: `model` with the experts of the planned layers in bands. Returns the bytes saved.
pub fn band(
    model: &Path,
    out: &Path,
    plan: &BTreeMap<usize, LayerPlan>,
    experts: Option<&Path>,
    log: &dyn Fn(&str),
) -> Result<i64> {
    let g = Gguf::open(model)?;
    let fam = match g.malleus_arch()? {
        "hy4" => &HY4,
        "nemochonk" => &NEMOCHONK,
        a => bail!("`band` rewrites hy4 and nemochonk files, not {a}"),
    };
    let calib = experts.map(SafeTensors::open_dir).transpose()?;
    let layer_of = |name: &str| -> Option<usize> {
        let rest = name.strip_prefix(fam.layers)?;
        rest.split('.').next()?.parse().ok()
    };
    let mut w = GgufWriter::new();
    for (k, v) in &g.metadata {
        w.meta(k, v.clone());
    }
    let mut pieces: Vec<Piece> = Vec::new();
    let (mut before, mut after) = (0i64, 0i64);
    let mut weights = 0usize;
    for t in g.tensors() {
        let name = t.name.as_str();
        let Some(lp) = layer_of(name).and_then(|li| plan.get(&li)) else {
            w.add_tensor(name, t.dtype, &t.shape);
            pieces.push(Piece::Copy(name.to_string()));
            continue;
        };
        let li = layer_of(name).unwrap();
        let ne = lp.order.len();
        let base = (fam.base)(li);
        if fam.router.iter().any(|r| name == format!("{base}.{r}")) {
            ensure!(
                t.shape[0] == ne,
                "{name}: {} rows, the plan orders {ne} experts",
                t.shape[0]
            );
            w.add_tensor(name, t.dtype, &t.shape);
            pieces.push(Piece::Rows {
                src: name.to_string(),
                calib: false,
                rows: lp.order.clone(),
                row_bytes: t.size / ne,
            });
            continue;
        }
        let stack = fam
            .stacks
            .into_iter()
            .position(|s| name == format!("{base}.experts.{s}"));
        if name.starts_with(&format!("{base}.experts.")) && name.ends_with(".scales") {
            // Written with their stack below.
            before += t.size as i64;
            continue;
        }
        let Some(stack) = stack else {
            w.add_tensor(name, t.dtype, &t.shape);
            pieces.push(Piece::Copy(name.to_string()));
            continue;
        };
        let native = if fam.mxfp4 { DType::F4E2M1 } else { DType::Mls4 };
        ensure!(
            t.dtype == native && t.shape[0] == ne,
            "{name}: expected {native:?} [{ne}, ..]"
        );
        before += t.size as i64;
        // MXFP4 stacks count bytes on their last axis, two weights each.
        let (n, k) = (t.shape[1], if fam.mxfp4 { 2 * t.shape[2] } else { t.shape[2] });
        weights += ne * n * k;
        let groups = k / malleus_gguf::quant::BLOCK;
        let mut lo = 0;
        for (bi, &(count, gu_bits, dn_bits)) in lp.bands.iter().enumerate() {
            let bits = if stack == 0 { gu_bits } else { dn_bits };
            let rows = lp.order[lo..lo + count].to_vec();
            let out_name = format!("{name}.band{bi}");
            let (src, src_scales, calib_src) = if bits == 4 {
                (name.to_string(), format!("{name}.scales"), false)
            } else {
                let c = calib.as_ref().context("a 3- or 2-bit band needs --experts-from")?;
                let s = format!("{name}.mls{bits}");
                let info = c
                    .info(&s)
                    .with_context(|| format!("{s}: not in the calibration directory"))?;
                ensure!(
                    info.shape[0] == ne && info.size == ne * n * k * bits / 8,
                    "{s}: shape {:?} is not [{ne}, {n}, {}] bytes",
                    info.shape,
                    k * bits / 8
                );
                (s.clone(), format!("{s}.scales"), true)
            };
            // (dtype, shape, row bytes) of the weights and of their scales
            let (wq, ws) = if bits == 4 && fam.mxfp4 {
                (
                    (DType::F4E2M1, [count, n, k / 2], n * k / 2),
                    (DType::F8E8M0, [count, n, k / 32], n * k / 32),
                )
            } else {
                (
                    (dtype_of(bits), [count, n, k], n * k * bits / 8),
                    (DType::F16, [count, n, groups], n * groups * 2),
                )
            };
            for ((dt, shape, row_bytes), (tname, src)) in [wq, ws]
                .into_iter()
                .zip([(out_name.clone(), src), (format!("{out_name}.scales"), src_scales)])
            {
                w.add_tensor(&tname, dt, &shape);
                pieces.push(Piece::Rows {
                    src,
                    calib: calib_src,
                    rows: rows.clone(),
                    row_bytes,
                });
                after += (count * row_bytes) as i64;
            }
            lo += count;
        }
        log(&format!("{name}: {} bands", lp.bands.len()));
    }
    for li in plan.keys() {
        if !g.tensors().iter().any(|t| layer_of(&t.name) == Some(*li)) {
            bail!("plan: layer {li} is not in {}", model.display());
        }
    }
    // As in the converter: the name is all a listing shows, so it says the experts are banded and at what size.
    let name = out.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if let Some(tag) = band_tag(after as usize, weights).filter(|t| !name.contains(t.as_str())) {
        log(&format!(
            "warning: {name} carries banded experts: name it `<model>-{tag}.malleus` (`-{tag}-mls8` with the MLS8 \
             prefill copy)"
        ));
    }
    let mut sink = w.begin(out)?;
    let mut buf = vec![0u8; 64 << 20];
    for p in &pieces {
        match p {
            Piece::Copy(n) => {
                let size = g.info(n).context("info")?.size;
                let mut off = 0;
                while off < size {
                    let len = buf.len().min(size - off);
                    g.read(n, off, &mut buf[..len])?;
                    sink.write(&buf[..len])?;
                    off += len;
                }
            }
            Piece::Rows {
                src,
                calib: from_calib,
                rows,
                row_bytes,
            } => {
                let s: &dyn TensorSource = if *from_calib {
                    calib.as_ref().context("calibration")?
                } else {
                    &g
                };
                let mut row = vec![0u8; *row_bytes];
                for &r in rows {
                    s.read(src, r * row_bytes, &mut row)?;
                    sink.write(&row)?;
                }
            }
        }
    }
    sink.finish()?;
    Ok(before - after)
}

#[cfg(test)]
mod tests {
    use super::band_tag;

    #[test]
    fn the_band_tag_rounds_the_average_bits() {
        // 128 MXFP4 experts (4.25 bits with the scales) and 384 MLS3 (3.125) of 512: 3.41 bits
        assert_eq!(band_tag(128 * 4352 + 384 * 3200, 512 * 8192).as_deref(), Some("mlsb3"));
        assert_eq!(band_tag(0, 0), None);
    }
}

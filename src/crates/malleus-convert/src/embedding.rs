//! An embedding checkpoint (sentence-transformers layout): MLS4 matrices, token table included, and bf16 norms. With
//! `bf16` nothing is quantized and the vectors are the reference's (#390).

use anyhow::{Context, Result, ensure};
use malleus_gguf::gguf::{ARCH_PREFIX, GgufWriter, Value};
use malleus_gguf::quant::{BLOCK, HADAMARD_SEED, LAYOUT_VERSION};
use malleus_gguf::safetensors::SafeTensors;
use malleus_gguf::{DType, TensorSource};
use std::path::Path;

const ARCH: &str = "qwen3_embedding";
fn matrix(shape: &[usize]) -> Option<(usize, usize)> {
    match shape {
        &[m, k] => Some((m, k)),
        _ => None,
    }
}

const POOLING: &str = "1_Pooling/config.json";

pub fn is_release(dir: &Path) -> bool {
    dir.join(POOLING).is_file()
}

pub fn convert(dir: &Path, out: &Path, keep_bf16: bool, log: &dyn Fn(&str)) -> Result<()> {
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).with_context(|| f.to_string());
    let config = read("config.json")?;
    let cfg: serde_json::Value = serde_json::from_str(&config)?;
    ensure!(
        cfg["model_type"] == "qwen3",
        "unsupported embedding model_type {}",
        cfg["model_type"]
    );
    let pooling = read(POOLING)?;
    let p: serde_json::Value = serde_json::from_str(&pooling)?;
    ensure!(
        p["pooling_mode_lasttoken"] == true,
        "only last-token pooling is supported"
    );
    let st = SafeTensors::open_dir(dir)?;
    let mut names = st.names();
    names.sort_unstable();
    let mut w = GgufWriter::new();
    w.meta("general.architecture", Value::Str(format!("{ARCH_PREFIX}{ARCH}")));
    w.meta(
        "general.name",
        Value::Str(dir.file_name().and_then(|s| s.to_str()).unwrap_or("model").into()),
    );
    w.meta("malleus.layout_version", Value::U32(LAYOUT_VERSION));
    w.meta("malleus.hadamard_seed", Value::U64(HADAMARD_SEED));
    w.meta("malleus.hf_config", Value::Str(config));
    w.meta("malleus.pooling_config", Value::Str(pooling));
    w.meta("tokenizer.huggingface.json", Value::Str(read("tokenizer.json")?));
    let mut bytes = 0;
    for name in &names {
        let info = st.info(name).context("listed tensor")?;
        ensure!(info.dtype == DType::BF16, "{name}: only bf16 input is supported");
        if let Some((m, k)) = matrix(&info.shape).filter(|_| !keep_bf16) {
            ensure!(k.is_multiple_of(BLOCK), "{name}: K={k} not a multiple of {BLOCK}");
            w.add_tensor(name, DType::Mls4, &info.shape);
            w.add_tensor(&format!("{name}.scales"), DType::F16, &[m, k / BLOCK]);
            bytes += m * (k / 2 + k / BLOCK * 2);
        } else {
            w.add_tensor(name, info.dtype, &info.shape);
            bytes += info.size;
        }
    }
    let mut sink = w.begin(out)?;
    for name in &names {
        let raw = st.read_all(name)?;
        match st.info(name).and_then(|i| matrix(&i.shape)).filter(|_| !keep_bf16) {
            Some((m, k)) => {
                let (codes, scales) = crate::quantize_mls4(&crate::bf16_rows(&raw), m, k);
                sink.write(&codes)?;
                sink.write(&scales)?;
            }
            None => sink.write(&raw)?,
        }
    }
    sink.finish()?;
    log(&format!(
        "{} tensors, {:.2} GB ({})",
        names.len(),
        bytes as f64 / 1e9,
        if keep_bf16 { "bf16, not quantized" } else { "MLS4" }
    ));
    Ok(())
}

use anyhow::{Context, Result, bail, ensure};
use malleus_device::{Kernel, Kind, Module};
use std::collections::HashMap;

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

pub const SUPPORTED_ARCHS: &[&str] = &["gfx90c", "gfx1150", "gfx1151"];

/// Whether `arch` has the gfx11 matrix cores every WMMA kernel needs. A target without them (gfx90c) is built
/// without those kernels (build.rs, `__has_builtin` guards) and its profile takes the SIMD paths.
pub fn matrix_cores(arch: &str) -> bool {
    // The CPU has no WMMA either: its GEMMs are the GEMV arithmetic over T rows, never the int8 tiles.
    // `MALLEUS_MATRIX=0` takes the paths of a target without them on one that has them, to check those paths (#382).
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    arch != "gfx90c" && arch != "cpu" && !*OFF.get_or_init(|| std::env::var("MALLEUS_MATRIX").is_ok_and(|v| v == "0"))
}

const KERNEL_NAMES: &[(&str, &[&str])] = &[
    ("bench", &["bw_read", "bw_copy"]),
    (
        "attn",
        &[
            "attention_wmma",
            "attention_wmma_t",
            "attention_split",
            "attention_combine",
            "attention_gather",
            "attention_gather_q1",
            "attention_gather_q1s",
            "attention_gather_q1v",
            "attention_gather_q1sv",
            "attention_gather_ks",
            "attention_gather_u",
            "kv_pattern",
            "kv_grouped",
            "kv_k_only",
            "kv_v_only",
            "kv_v_local",
        ],
    ),
    ("deltanet", &["deltanet_chunk_prep", "deltanet_chunk_scan"]),
    (
        "wmma",
        &[
            "hadamard128_h",
            "hadamard128_hp",
            "gemm_wmma",
            "gemm_wmma_m64",
            "gemm_wmma_m32",
            "quant_rows_i8",
            "rot_quant_i8",
            "rot_quant_i8_w",
            "rot_quant_i4",
            "rot_quant_i4_w",
            "gemm_w4a4",
            "gemm_w4a4_m64",
            "gemm_w4a4_m32",
            "gemm_w4a8",
            "gemm_w4a8_m64",
            "gemm_w4a8_m32",
            "gemm_w8a8",
            "gemm_w8a8_t",
            "gemm_w8a8_m64",
            "gemm_w8a8_m32",
            "gemm_i8",
            "gemm_i8_m128",
            "gemm_i8_glu",
            "gemm_i8_glu_m128",
            "gemm_i8_sk",
            "gemm_i8_hcmix",
            "gemm_i8_hcmix_s",
            "rot_quant_row",
            "rot_quant_i4_row",
            "rot_quant_i8_row",
            "moe_i8_glu",
            "moe_i8",
            "moe_w4a8_glu",
            "moe_w4a8_glu_m32",
            "moe_w4a8_m32",
            "moe_w4a8",
            "moe_w4a8_glu_m128",
            "moe_w4a8_m128",
            "moe_mx4a8",
            "moe_mx4a8_m32",
            "moe_mx4h",
            "moe_mx4h_m32",
            "moe_w4a4_glu",
            "moe_w4a4_glu_m32",
            "moe_w4a4_m32",
            "moe_w4a4",
            "moe_w4a4_glu_m128",
            "moe_w4a4_m128",
            "moe_gather_g",
            "moe_gather_g4",
            // Same down GEMMs with `y` in fp16 (MALLEUS_MOE_Y_HALF).
            "moe_w4a8_yh",
            "moe_w4a8_m32_yh",
            "moe_w4a8_m128_yh",
            "moe_w4a4_yh",
            "moe_w4a4_m32_yh",
            "moe_w4a4_m128_yh",
            // Same grouped GEMMs on MLS2 experts (2-bit weights widened to int8 in LDS, W2A8).
            "moe_w2a8_glu",
            "moe_w2a8",
            "moe_w2a8_glu_m128",
            "moe_w2a8_m128",
            "moe_w2a8_glu_m32",
            "moe_w2a8_m32",
            "moe_w2a8_yh",
            "moe_w2a8_m128_yh",
            "moe_w2a8_m32_yh",
            "moe_w4a8_band",
            "moe_w4a8_m128_band",
            "moe_w4a8_m32_band",
            "moe_w3a8_band",
            "moe_w3a8_m128_band",
            "moe_w3a8_m32_band",
            "moe_w2a8_band",
            "moe_w2a8_m128_band",
            "moe_w2a8_m32_band",
        ],
    ),
    (
        "nemochonk",
        &[
            "nc_quant_i8_g",
            "nc_relu2_half",
            "nc_cat2",
            "nc_add",
            "nc_route",
            "nc_mx4_slots_h",
            "nc_moe_mx4_simd",
            "nc_moe_mls3_simd",
            "nc_moe_mls2_simd",
            "nc_mls3_slots_h",
            "nc_mls2_slots_h",
            "nc_rot_rows",
            "nc_rot_rows_h",
            "nc_gather_h",
            "nc_slot_sum",
            "nc_ix_prep",
            "nc_ix_key",
            "nc_ix_score",
            "nc_ix_score_t",
            "nc_ix_score_wmma",
            "nc_vis_rope",
            "nc_vis_attn",
            "nc_vis_attn_wmma",
            "nc_vis_merge",
            "nc_gelu_tanh",
            "nc_vis_layout",
            "nc_ix_topk",
            "nc_ix_topk_hist",
            "nc_ix_topk_count",
            "nc_ix_topk_write",
            "nc_wide_read",
            "nc_wide_write",
            "nc_streams_init",
            "nc_relu2",
            "nc_rmsnorm",
            "nc_mxfp4_gemv",
            "nc_conv_silu",
            "nc_gdp",
            "nc_gdp4",
            "nc_gated_norm",
            "nc_kv_store",
            "nc_gather_cnt",
        ],
    ),
    (
        "vision",
        &[
            "layernorm",
            "bias_act",
            "vision_rope",
            "vision_attention",
            "vision_attention_wmma",
            "inkling2_vision_split",
            "inkling2_vision_rope",
            "inkling2_vision_attn",
            "inkling2_vision_scale_add",
        ],
    ),
    (
        "qwen4",
        &[
            "hc_norm",
            "hc_inject_norm",
            "hc_gate",
            "hc_gate_w",
            "hc_mix",
            "hc_inject",
            "hc_expand",
            "hc_expand_bf",
            "hc_to_f32",
            "ple_gate",
            "ple_gate_norm",
            "ple_conv",
            "ple_state_save",
            "idx_prep",
            "idx_pool",
            "idx_tail",
            "idx_score",
            "idx_score_tile",
            "idx_select",
            "idx_select12",
            "idx_select12_1024",
            "idx_sel_hist",
            "idx_sel_merge",
            "idx_sel_ties",
            "idx_sel_off",
            "idx_sel_apply",
            "logits_argmax",
            "logits_argmax_rows",
            "idx_union",
            "hc_bcast_add",
            "copy_f32",
            "hc_pre_dec",
            "hc_down_dec",
            "hc_gate_dec",
            "hc_up_mix_dec",
            "hc_down_fused",
            "hc_up_fused",
            "hc_down4_2",
            "hc_down4_3",
            "hc_down4_4",
            "hc_up4",
            "hc_quant_row",
            "hc_mix_inv",
            "gemm_bf16_wmma",
            "gemm_bf16_wmma_h",
            "gemm_bf16_wmma_h2",
            "idx_compact",
            "attention_sel",
        ],
    ),
    (
        "quant",
        &[
            "hadamard128",
            "gemv_mls4",
            "gemm_mls4",
            "gemv_mls4_l1",
            "gemv_mls4_l2",
            "gemv_mls4_l3",
            "gemv_mls4_l4",
            "gemv_mls4_l5",
            "gemv_mls4_l6",
            "gemv_mls4_r1",
            "gemv_mls4_r2",
            "gemv_mls4_r3",
            "gemv_mls4_r4",
            "gemv_mls4_r5",
            "gemv_mls4_r6",
            "gemv_mls4_m1",
            "gemv_mls4_m2",
            "gemv_mls4_m3",
            "gemv_mls4_m4",
            "gemv_mls4_m5",
            "gemv_mls4_m6",
            "gemm_mls4_d16",
            "gemm_mls4_d16s",
            "gemm_mls4_d16_reduce",
            "repack_mls4_d16",
            "gemv_mls8",
            "gemv_mls8_t2",
            "gemv_mls8_t3",
            "gemv_mls8_t4",
            "gemv_mls8_t5",
            "gemv_mls8_t6",
            "gemm_mls8",
            "moe_route",
            "moe_route_w",
            "moe_route_g",
            "moe_gate_up",
            "moe_gate_up_grp",
            "moe_down_grp",
            "moe_gate_up_grp1",
            "moe_down_grp1",
            "moe_gu_grp1_w4",
            "moe_dn_grp1_w4",
            "moe_gu_grp_w4",
            "moe_dn_grp_w4",
            "moe_act",
            "moe_down",
            "moe_sort",
            "moe_gather",
            "moe_combine",
            "moe_combine_yh",
        ],
    ),
    (
        "ref",
        &[
            "embed_bf16",
            "rmsnorm",
            "mtp_cat",
            "logits_top1",
            "gemm_bf16",
            "add_inplace",
            "silu_mul",
            "attn_prep",
            "attn_gate",
            "conv_qk_norm",
            "conv_state_save",
            "deltanet_gates",
            "deltanet_scan",
            "kda_gates",
            "rmsnorm_gated",
            "swiglu_clamp",
        ],
    ),
    (
        "muse",
        &[
            "muse_embed_norm",
            "muse_attn_prep",
            "muse_attn",
            "muse_attn_gate",
            "muse_rmsnorm",
            "muse_logit_softcap",
        ],
    ),
    ("mls1", &["gemv_mls1", "gemm_mls1"]),
    (
        "mls2",
        &[
            "gemv_mls2",
            "gemm_mls2",
            "moe_gate_up2",
            "moe_down2",
            "moe_gu_grp1_w2",
            "moe_dn_grp1_w2",
            "moe_gu_grp_w2",
            "moe_dn_grp_w2",
        ],
    ),
    (
        "simd",
        &[
            "hadamard128_simd",
            "gemm_simd_mls4",
            "gemm_simd_mls8",
            "moe_gather_f32",
            "moe_gemm_expert",
        ],
    ),
    (
        "mls3",
        &[
            "gemv_mls3",
            "gemm_mls3",
            "moe_gate_up3",
            "moe_down3",
            "moe_gu_grp1_w3",
            "moe_dn_grp1_w3",
            "moe_gu_grp_w3",
            "moe_dn_grp_w3",
        ],
    ),
    ("kda", &["kda_scan", "kda_conv_norm"]),
    (
        "inkling2",
        &[
            "inkling2_sconv",
            "inkling2_l2_clip",
            "inkling2_rms_unnorm",
            "inkling2_attn",
            "inkling2_attn_wmma",
            "inkling2_attn_wmma_cached",
            "inkling2_attn_res",
            "inkling2_moe_route",
            "inkling2_moe_act",
            "inkling2_control",
            "inkling2_control3",
            "inkling2_softcap",
            "inkling2_moe_acc",
            "inkling2_sconv_dec",
            "inkling2_rel_bias_dec",
            "inkling2_attn_dec",
            "inkling2_quant_i8",
            "inkling2_copy_nq",
            "inkling2_kv_store",
            "inkling2_draft_mix",
            "inkling2_rope_neox",
            "inkling2_bf16_rows",
            "inkling2_bf16_row_pick",
            "inkling2_hist_snap",
            "inkling2_markov_step",
            "inkling2_markov_bias",
            "inkling2_bf16_transpose",
            "inkling2_to_bf16",
        ],
    ),
    (
        "hy4",
        &[
            "ihc_pre",
            "ihc_pre_part",
            "ihc_res",
            "ihc_head",
            "hy4_rope",
            "hy4_attn",
            "hy4_cast_f32",
            "hy4_glu",
            "hy4_moe_acc",
            "hy4_expert_gemv",
            "hy4_ln",
            "hy4_gelu",
            "hy4_bias",
            "hy4_add",
            "hy4_vit_attn",
            "hy4_merge_pack",
            "hy4_absorb",
            "hy4_absorb_wmma",
            "hy4_mla_attn_wmma",
            "hy4_cache_write",
            "hy4_ix_score_wmma",
            "hy4_fma_vec",
            "hy4_vhalf_gemv",
            "hy4_engram_gate",
            "hy4_mla_split",
            "hy4_mla_merge",
            "hy4_ix_keys",
            "hy4_ix_pool",
            "hy4_ix_qrope",
            "hy4_ix_krope",
            "hy4_ix_score",
            "hy4_ix_select",
            "hy4_mla_split_ix",
            "hy4_glu_rows",
            "hy4_gate_mul",
        ],
    ),
    (
        "dsv",
        &[
            "dsv_rmsnorm",
            "dsv_rope",
            "dsv_win_attn",
            "dsv_hc_mixes",
            "dsv_hc_coef",
            "dsv_hc_pre",
            "dsv_hc_post",
            "dsv_swiglu",
            "dsv_route",
            "dsv_compress",
            "dsv_ix_score",
            "dsv_ix_cand",
            "dsv_ix_topk",
            "dsv_attn_cached",
            "dsv_embed",
            "dsv_bcast",
            "dsv_engram",
        ],
    ),
    (
        "mla",
        &[
            "mla_cache_write",
            "mla_decode",
            "mla_absorb",
            "mla_split",
            "mla_combine",
            "mla_absorb_t",
            "mla_prefill",
            "mla_project",
            "mla_gate",
            "rope_ilv",
        ],
    ),
];

pub struct Kernels {
    pub arch: String,
    map: HashMap<&'static str, Kernel>,
}

impl Kernels {
    pub fn load(arch: &str) -> Result<Self> {
        let mut map = HashMap::new();
        // On the CPU there is no code object per arch: the functions are the dispatcher's, and a kernel that has
        // no implementation yet is not registered (launching it then fails naming it, instead of at load time).
        if malleus_device::active() == Kind::Cpu {
            let m = Module::load(&[])?;
            for (_, names) in KERNEL_NAMES {
                for n in *names {
                    if malleus_device::has_kernel(n) || malleus_device::trace_kernels() {
                        map.insert(*n, m.function(n)?);
                    }
                }
            }
            return Ok(Kernels {
                arch: "cpu".to_string(),
                map,
            });
        }
        for (module, names) in KERNEL_NAMES {
            let Some(obj) = KERNEL_OBJECTS.iter().find(|(a, m, _)| *a == arch && m == module) else {
                // A target without matrix cores is built without some modules; any other missing one is a build bug.
                anyhow::ensure!(!matrix_cores(arch), "no code object '{module}' built for {arch}");
                continue;
            };
            let m = Module::load(obj.2)?;
            for n in *names {
                match m.function(n) {
                    Ok(f) => {
                        map.insert(*n, f);
                    }
                    // The WMMA kernels of a mixed module are not emitted there; the selectors ask `has`.
                    Err(_) if !matrix_cores(arch) => {}
                    Err(e) => return Err(e.into()),
                }
            }
        }
        Ok(Kernels {
            arch: arch.to_string(),
            map,
        })
    }

    /// Whether this target was built with `name`: the selectors ask it where a path exists only with matrix cores.
    pub fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    pub fn get(&self, name: &str) -> &Kernel {
        self.map.get(name).unwrap_or_else(|| panic!("kernel {name} not loaded"))
    }
}

/// Picks the active backend's device and returns its arch: `cpu`, or the one supported GPU visible to the process
/// (`hip:N` when one was named). The CPU has no arch and must not go through `SUPPORTED_ARCHS`.
pub fn select_device() -> Result<String> {
    if malleus_device::active() == Kind::Cpu {
        return Ok("cpu".to_string());
    }
    let devs = malleus_device::devices().context("HIP init failed: check /dev/kfd and the render node")?;
    if let Some(i) = malleus_device::requested_index() {
        let d = devs
            .iter()
            .find(|d| d.index == i)
            .with_context(|| format!("device hip:{i} does not exist among {}", devs.len()))?;
        ensure!(
            SUPPORTED_ARCHS.contains(&d.arch.as_str()),
            "device hip:{i} is {}, not one of {SUPPORTED_ARCHS:?}",
            d.arch
        );
        malleus_device::set_device(i)?;
        return Ok(d.arch.clone());
    }
    let ok: Vec<_> = devs
        .iter()
        .filter(|d| SUPPORTED_ARCHS.contains(&d.arch.as_str()))
        .collect();
    match ok.as_slice() {
        [d] => {
            malleus_device::set_device(d.index)?;
            Ok(d.arch.clone())
        }
        [] => bail!(
            "no supported GPU ({}) found among {:?}; check /dev/kfd and the render node passed to the container",
            SUPPORTED_ARCHS.join("/"),
            devs.iter().map(|d| d.arch.as_str()).collect::<Vec<_>>()
        ),
        _ => bail!("more than one supported GPU visible; restrict with HIP_VISIBLE_DEVICES"),
    }
}

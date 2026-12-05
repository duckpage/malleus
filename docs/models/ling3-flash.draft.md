# Ling-3.0-flash (draft)

**Hardware:** gfx1150 and gfx1151 (not measured).
**Quantization:** MLS4, with the routed expert gate/up at MLS3 from layer 2 to 34 (configuration B); no MLS8 prefill copy.

The `bailing_hybrid` / `BailingMoeV3` graph: **KDA (Kimi Delta Attention) + MLA** mixers, 42 layers, hidden 2560,
32 heads, 8 of 512 experts per token (8 groups, top-4, sigmoid routing), a 4-wide short convolution on the KDA path,
one MTP layer, vocabulary 157 184. MLA runs every `layer_group_size` (6) plus the final partial group, KDA
everywhere else; the rope rotates 64 of the 128 dimensions, partial rotary 0.5, interleaved, theta 6e6. The last
layers apply a per-layer SwiGLU clamp (4 / 5 / 7), like the reference.

The graph is in `src/crates/malleus-model/src/ling3.rs` and the converter in `malleus-convert`
(`model_type: bailing_hybrid` → family `ling3`). **The file is not published** on Hugging Face and it has no
measured numbers here yet: this page is where they go when it does.

## Conversion

One MLS4 copy and no MLS8 prefill copy: this family keeps none (the extra copy would be 124 GB) and prefills
on W4A8. The routed expert `gate`/`up` default to **MLS3** from layer 2 to
`num_hidden_layers + num_nextn - 1 - 8`, i.e. the last 8 MoE layers stay at 4 bits — configuration B of the model's
conversion notes, chosen because the last layers dominate output quality. Routers, the MLA gate and the tensors the
reference forbids to quantize stay raw; MLS3 needs the grouped W3A8 GEMM of
[#155](https://github.com/duckpage/malleus/issues/155).

```sh
malleus convert --model /models/Ling-3.0-flash --out /models/ling3-flash-mls4.malleus
```

Ling-3.2-air (128B / 5.5B active) is the same path, not ported yet: [#154](https://github.com/duckpage/malleus/issues/154).

# Muse Glimmer 1.5 30B (text)

**Hardware:** gfx1150 (measured); gfx1151 not yet measured.
**Quantization:** MLS4 RTN, text decoder only (the vision tower is excluded by the conversion).

A dense 30B model — 52 layers, 32 attention heads with 2 KV heads, `head_dim` 128, 6656 hidden,
19968 intermediate. The architecture is not Qwen-shaped:

- Weightless RMS norm of Q and K before RoPE, with a Q scale of 3.87 (`qk_scale_factor`) and K unscaled.
- Every fourth layer is NoPE (no position embeddings, `layer_rope_theta == 0`) with **full** attention;
  the other three are RoPE layers (theta 500000) with a **sliding window** of 2048.
- A separate attention gate: `o_proj(attn · sigmoid(gate_proj(x)))`.
- Centered RMS norms (`MuseGlimmerTextCenteredRMSNorm`) on every residual branch — `x·rsqrt(mean(x²)+eps)·(1+w)`,
  stored as `w`, eps 1e-5 on the input/pre-FFN norms and 1e-8 (`post_norm_eps`) on the two post norms —
  so both the attention and the FFN output are normalized before they join the residual stream.
- Logits pass through the soft cap `20·tanh(logits · 0.19612 / 20)` (`output_multiplier`,
  `final_logit_softcapping`).

The template writes Harmony-style channels: an assistant turn is segments of
`<|start|>assistant to=RECIPIENT<|message|>…` closed by `<|eom|>` (turn continues) or `<|eot|>` (turn
ends). `to=self` is private reasoning, `to=user`/`to=commentary` are text, and any other recipient is a
tool call written as atem XML. The API splits the stream on those markers (the `channel` turn format).

## Speed (2026-12-18, gfx1150, Malleus debug + release builds)

Prompt of 148-150 tokens, `--think`, single request:

| build | prefill | decode |
|---|---|---|
| release `serve` | 45-49 tok/s TTFT | **2.9-4.1 tok/s** |

Dense 30B at 4-bit is bandwidth bound: 17.8 GB of weights per token against ~80 GB/s of measured
memory bandwidth is a roofline of ~4.5 tok/s, so the decode number is the machine, not the kernels.
`malleus bench` numbers were not captured for this page yet.

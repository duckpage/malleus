# Hy4-flash

**Hardware:** gfx1151.
**Quantization:** MLS4 (GPTQ on 542/611 tensors) plus an MLS8 copy of the dense linears for prefill.

A 220B / 12B-active sparse model: 42 gated-MLA layers (12 indexed, 30 sliding with 64 heads), a latent MoE (512
experts, 16 active, latent 512), four hashed Engram memories whose 32 GB table is read by row from the file, and a
DFly2 draft. Text and images, native window **1 048 576**.

The file carries GPTQ on **542/611** tensors; the Engram projections and the DFly2 draft stay round-to-nearest,
because a GPTQ pass on either measured worse (#76).

## The dense MLS8 prefill copy

`convert --prefill-int8 --no-prefill-int8-experts` adds an **MLS8 copy of the dense linears** (attention projections
and dense FFN): prefill reads 8-bit weights (W8A8), decode stays on the 4-bit GEMVs. The routed experts get no copy
(75 GB more than the machine holds).

| gfx1151, `--ctx 8192` | single MLS4 | dense MLS8 prefill copy |
|---|---|---|
| file / live on the device | 115.5 GB / 84.6 GB | 121.9 GB / **90.5 GB** |
| last-token top-1 (21 prompts) | 17/21 | **18/21** |
| all-position argmax | 87.40 % | **89.95 %** |
| worst KL | 1.787 | **1.247** |
| `pp512` / `pp2048` / `tg64` | 423 / 384 / 20.1 tok/s | 384-422 / 383 / 20.1 tok/s |

The weight read of a chunk is what the copy doubles, and at 512 tokens it is already amortised: `pp2048` is the same
number, the 512 point moves inside the run-to-run spread. `spec-exact` is green.

At 1M the copies cost 5.9 GiB: the pre-flight asks 114.2 GiB of 122.8 and the session is **104.6 GiB live** after the
warm-up. With `MALLEUS_PREFILL_WEIGHTS=none` the copies stay on the host and the same file runs the old 99.2 GiB /
W4A8 configuration. The 1M needle on the single-copy file is 1 037 046 tokens (#76); this file's state and working
set are the same.

```sh
malleus convert --model /models/hy4-flash --out /golden/hy4-flash-mls4-mls8-dense.malleus \
  --mls4-from /golden/calib/hy4-flash --prefill-int8 --no-prefill-int8-experts
```

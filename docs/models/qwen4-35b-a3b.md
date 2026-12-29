# Qwen4-35B-A3B

**Hardware:** gfx1150 and gfx1151 (the gates need `MALLEUS_MOE_W4A4=0` on gfx1151; 1M measured on gfx1151); the
CPU decodes it (aarch64, see Platforms). **Quantization:** MLS4 with GPTQ on 490/520 tensors, the hyper-connection mixers MLS4 in decode (calibrated) with
an MLS8 copy for the prefill.

The newest GPU model and the first `qwen4_moe` checkpoint Malleus carries. It is the Qwen3.8-Flash-Next graph at a
different size: 40 layers `[lin, lin, lin, full] × 10`, hidden 2048, 256 routed experts top-8 (inter 512) plus a
shared expert, hyper-connections of 4 streams at rank 256, one PLE layer, the QSA indexer and one MTP layer. Text and
images: the vision tower (27 layers, the Qwen3.5 one) is in the file at bf16 and runs through the shared Qwen vision
path; checked by hand on gfx1150, no image gate yet. The window is native (`max_position_embeddings` 1 048 576, rope theta 1e7,
no YaRN).

## Files

| File | Contents | On disk |
|---|---|---|
| `qwen4-35b-a3b-mls4.malleus` (published 2026-12-05) | one MLS4 copy, GPTQ on 490/520 tensors (128 × 2048 tokens, `scripts/calibrate.py --hc`), mixers MLS4 + their MLS8 prefill copy (`convert --hc-mls4`); sha256 `9840ec0c…` | 42.2 GB |

Of the 42.2 GB, ~22 GB are weights (~21 GB live on the device) and ~20 GB are the PLE n-gram table, read by row
from the file. It replaced, under the same name, the round-to-nearest file of 2026-12-04 (mixers MLS8, 41.9 GB).
v0.1.9 loads it and gives the same gates as `main`.

## Platforms

| Platform | Runs | Best file | Notes |
|---|---|---|---|
| gfx1150 (Radeon 890M) | yes: 650 tok/s prefill at 128K, 29.5 tok/s serial decode, 38 with one MTP draft | `qwen4-35b-a3b-mls4.malleus` | 1 draft (`MALLEUS_SPEC_DRAFTS=1`, in the run profile). Needs ~21 GB + 33 KB a token of GTT: 256K fits a 48 GB GTT, `MALLEUS_CTX=auto` picks 875 520 tokens on a 96 GB GTT. |
| gfx1151 (Radeon 8060S) | yes: 1823 tok/s prefill at 128K, 958 at 1M; 58-63 tok/s serial decode, 92-95 with MTP | `qwen4-35b-a3b-mls4.malleus` | `MALLEUS_MOE_W4A4=0` and 2 drafts (both in the run profile). 1M fits a 128 GB machine. An MLS8 variant would fit too and is open (#227). |
| gfx90c (Radeon Vega, Ryzen 5000U) | yes, on the SIMD kernels (no WMMA): 114 tok/s prefill at 2K, 14.2 tok/s decode | `qwen4-35b-a3b-mls4.malleus` | Measured on a Ryzen 7 5825U with 61 GB, chunk 2048 (speeds: engine #382; the rest: #305, a152a3c): ~30 GiB asked, so 61 GB hosts fit it. MTP is exact but does not pay there (76 ms a committed token against ~70 for a serial step): leave `MALLEUS_MTP` off. `golden` top-1 15/20, argmax 761/903 with the #305 kernels; not measured with the #382 ones. |
| CPU (aarch64) | yes: 3.0 tok/s decode (2.8 after a 512-token prompt), prompt at ~17 tok/s (512 tokens) | `qwen4-35b-a3b-mls4.malleus` | `--device cpu` on a build with `--no-default-features --features cpu`. Measured on a Snapdragon 8cx Gen 3 (4x Cortex-X1C + 4x A78C, 32 GB, no GPU), 8 threads, engine #310, `bench --prompt 36,512 --decode 64 --chunk 512` with `MALLEUS_MTP=0`, interleaved against v0.3.0 (1.6-1.7 tok/s decode, ~2.5 prompt). The MLS4 products run in W4A8 on `sdot` (`MALLEUS_CPU_A8`). The weights are mapped from the file (`MALLEUS_CPU_MAP`, default on), so the 21 GB load leaves the RAM free; on a 32 GB host with other services they do not all stay in the page cache, and the routed experts are partly read back from the disk. The prompt takes the GEMMs in 512-token chunks (#310): 16.7-17.8 tok/s at 512 tokens against 5.3-5.6 in pieces of 6, interleaved over three pairs. `golden` 741/903, top-1 16/20, worst KL 0.85; `golden --decode` 740/903 (81.95 %), top-1 16/20, worst KL 2.67, both the same as on x86: within the gfx1150 band (750/903, 15/20, 3.01). No image path, no sparse selection past the indexer budget yet. |
| CPU (x86-64) | yes: 4.3 tok/s decode (3.7-4.2 after a 512-token prompt), prompt at ~21 tok/s at 512 | `qwen4-35b-a3b-mls4.malleus` | Same build. Measured on a Core i7-8700 (6 cores / 12 threads, AVX2, 16 GB, NVMe), engine #310, `bench --prompt 36,512 --decode 64 --chunk 512` with `MALLEUS_MTP=0`, built with `RUSTFLAGS="-C target-cpu=x86-64-v3"`, interleaved against the prompt in pieces of 6 tokens (7.1-7.4 tok/s at 512, decode after it 3.2-3.4). The default x86-64 target gives 3.6 tok/s decode (#320), the scalar loop (`MALLEUS_CPU_AVX2=0`) 1.55. With 7 GB free the 21 GB of weights stream from the disk, and the routed experts of a 512-token chunk are read back from it about once a chunk. `golden` 741/903 (82.06 %), top-1 16/20, worst KL 0.85; `golden` 741/903, top-1 16/20, worst KL 0.85; `golden --decode` 740/903 (81.95 %), top-1 16/20, worst KL 2.67, both the same as on x86: within the gfx1150 band. |

## Quality (gfx1150)

`golden` over 20 prompts at `--ctx 4096` against a layer-by-layer bf16 reference from `scripts/ref_layerwise.py`
(transformers 5.26.0). The published file is the last column; the others are the steps that led to it.

| Gate | RTN (2026-12-04) | GPTQ, mixers MLS8 | GPTQ, mixers MLS4 RTN | **published** |
|---|---|---|---|---|
| `golden` last-token top-1 | 14/20 | 15/20 | — | **15/20** |
| `golden` all-position argmax | 79.96 % | 81.73 % | — | **753/903 (83.39 %)** |
| `golden` worst KL | 9.36 | 7.05 | — | **1.06** |
| `golden --decode` | 78.96 %, KL 8.22 | 82.83 %, KL 5.29 | 79.96 %, KL 3.04 | **744/903 (82.39 %), KL 2.63** |
| `spec-exact` | identical | identical | identical | **identical** |

On tasks (#316, 2026-12-12, v0.3.0, gfx1150, the published file against the bf16 checkpoint served elsewhere and
pinned to bf16): `bench/code-set.jsonl`, 12 tasks × 3 answers, thinking on, 16K tokens, temperature 0.6, top-p 0.95,
top-k 20.

| | published file | bf16 |
|---|---|---|
| Passed | **30/36** | 31/36 |
| Cut at the token limit, still reasoning | 4 | 2 |
| Wrong code | 2 | 3 |

`session_replay` on a recorded agent loop: at the first repetition the file picks the right next call 9/10 (10/10
greedy) against 6/10 (7/10) for bf16; with the loop already in context both arms repeat it 10/10. The loop is the
model's, not the quantization's.

The decode column is `main` after #273 (2026-12-06): the three-kernel MLS4 mixers sum in a new order, so the worst
single-position KL moved from 2.12 to 2.63 with the same argmax.

On gfx1151 the gates need **`MALLEUS_MOE_W4A4=0`** (in the run profile): on the RTN file the int4-activation expert
prefill, that machine's default, gave 15/20 and 74.86 % for +6 % of prefill. With the profile the published file gives
the same gates on gfx1151 as on gfx1150: 753/903, `--decode` 744/903, `spec-exact` identical.

The 4 bits cost more here than on the other 35B-A3B: streaming the engine's state into each bf16 layer gives a local
block error of 7-28 %, with no outlier layer. Keeping every attention projection at 8 bits leaves the argmax at
78.85 %, so the routed experts at 4 bits are what pays. GPTQ with the mixers calibrated too (#226) took the worst KL
from 9.36 to 1.06; the 8-bit variants (#227) are the open lever.

## Speed

`malleus bench --prompt 512 --decode 16 --chunk 8192 --depth N` (pp8192 / tg16 at that depth, fill time) on the
published file, `main` 2f3a2f2 (2026-12-06, after #269, #271, #273), each machine with its run profile.

**As the context grows**: on gfx1151 the decode keeps **95 %** of its 8K speed at 1M (55.0 against 58.1 tok/s) and
the prefill **48 %** (958 against 1975); on gfx1150 the decode keeps 98 % at 128K (28.0 against 28.5) and the prefill
grows (583 → 650 tok/s: the sparse indexer selection makes the deep prefill cheaper than the short one). Recall: 6/6
at 253K on gfx1150, 4/4 at 1M on gfx1151.

| depth | gfx1150 pp / tg, fill | gfx1151 pp / tg, fill |
|---|---|---|
| 8K | 583 / 28.5 tok/s | 1975 / 58.1 tok/s |
| 128K | 650 / 28.0 tok/s, 222 s | 1823 / 59.5 tok/s, 74 s |
| 256K | not measured | 1633 / 58.4 tok/s, 151 s |
| 512K | — | 1320 / 57.2 tok/s, 331 s |
| 1M | not measured (needs a 96 GB GTT) | **958 / 55.0 tok/s, 811 s** |

gfx90c (Ryzen 7 5825U, 61 GB, engine #305 at a152a3c, `--chunk 2048 --decode 16`): pp2048 / tg16 **67.5 / 14.3 tok/s at
8K and 46.2 / 13.6 at 32K** (prefill 68 %, decode 95 % of 8K); fill 133 s and 602 s. Deeper depths and recall are not
measured there. The #382 kernels raise the prefill at 2K from 93 to **114 tok/s** and a 27-token prompt from 3.0 to
31.5 tok/s (A/B/A/B, 2026-12-29); the decode does not change (14.2). 32K is not measured with them.

`malleus run --spec N` on a code prompt (160 tokens), same build: gfx1151 62.7 / 83.7 / 91.7 / **95.4** tok/s for
N = 0/1/2/3, gfx1150 29.5 / **38.2** / 37.3 for N = 0/1/2. The run profile serves 2 drafts on gfx1151 and 1 on
gfx1150 (`MALLEUS_SPEC_DRAFTS`); prose accepts fewer drafts than code.

## Context and memory

Native 1 048 576: on gfx1151 a session is 22.7 GiB of state, and `serve` at `MALLEUS_CTX=1048576` holds
**48.6 GiB** on the device after the warm-up (2026-12-07). gfx1150 keeps a row-major copy of V for its gather kernel:
33.7 GiB of state at 1M there. `bench/needle.py` recalls the fact **6/6** on gfx1150 at 124K and 253K tokens (English filler) and **4/4**
on gfx1151 at 543K and 1 028 200 tokens (Italian; the three 1M requests take 793 s each, decode 36-54 tok/s).

## Where the time goes

- Prefill (gfx1150, pp8192): hyper-connections 26 %, routed MoE 25 %, dense 4-bit GEMMs 20 %, attention 11 %,
  DeltaNet 7.5 %, indexer 2.3 %, 12.7 % idle. The 4-stream residual is f32 `[T, 8192]`, read and written several
  times per layer; the stream-major mix tile (#243) took `gemm_i8_hcmix` from 16.0 to 7.6 ms a launch (+3.2 % on
  gfx1151, +5-13 % on gfx1150).
- Decode (gfx1151, `MALLEUS_KTIME`, after #273), as a share of the kernels' time: dense GEMVs ~43 %, routed MoE
  ~28 %, the hyper-connection mixers ~16 % (three kernels each, #272; they were five and ~30 %); launch gaps add ~11 %
  on top. The 4-bit step reads ~1.6 GB: at 62 tok/s that is ~100 GB/s, under half of the 231 GB/s the machine
  measures.

Open: [decode and prefill efficiency on gfx115x #259](https://github.com/duckpage/malleus/issues/259), [MLS8 variant
#227](https://github.com/duckpage/malleus/issues/227), [`--int8-attn` names #231](https://github.com/duckpage/malleus/issues/231).
Done: prefill on gfx1150 (#232), GPTQ and the mixers at MLS4 (#226), decode GEMVs and mixers on gfx115x (#268, #270,
#272).

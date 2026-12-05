# Inkling-2-Mini

**Hardware:** gfx1150 and gfx1151.
**Quantization:** MLS4 with the attention projections at MLS8 (`--int8-attn out`).

A **looped** transformer: 24 physical layers of which the middle 12 (`6..18`) run three passes, so a token costs 48
layer visits. 128 experts / 8 active, a sliding window of 1024, relative-position bias over the last 1024 positions,
an 8-bit head over a 201 024-token vocabulary. Text and images, native window 256K, 15.43 GB of MLS4 file with the
attention projections at 8 bits (`convert --int8-attn out`).

**In production since 2026-11-24**, at `MALLEUS_CTX=131072` since 2026-11-27 (18.7 GiB live; image
`localhost/malleus:inkling2-256k` from `main` db4766e). The 8-bit attention is what the eval asks for: **+6.50 % of
perplexity and 91.10 % top-1**, against +12.32 % and 89.86 % with every linear at 4 bits.

## Quality

`golden` on the 20 prompts of `golden/inkling2`, against the bf16 checkpoint; both columns are gates.

| metric | prefill (one forward) | decode (one token at a time, through the cache) |
|---|---|---|
| last-token top-1 against bf16 | **20/20** | **20/20** |
| all-position argmax | 70.70 % (514/727) | 67.54 % (491/727) |
| worst KL | 0.305 (`raw-continue`), 1e-5…1e-4 on the other 19 | 0.353 |

`raw-continue` is the one prompt not rendered through the chat template, and the only one whose KL is not in the
1e-5 range: it is where the file's 4 bits show. The decode column is the one that covers the step's kernels.

`eval` on the 8 documents of the eval set (four Gutenberg books, two source files, two chat continuations):

| file | ppl (ref) | top-1 | KL |
|---|---|---|---|
| all linear at 4 bits | 9.197 (8.188, **+12.32 %**) | 89.86 % | 0.0897 |
| attention projections at 8 bits (production) | **+6.50 %** | **91.10 %** | — |

The two chat documents are the outliers (+82 % and +16 % perplexity against +1.3…+5.0 % for the six plain ones):
their tokens are not plain prose, they open with the chat template's system messages and the reasoning-effort line.
It is the 4-bit file on that distribution, not a kernel; the lever is a better file, tracked in issues #70 and #74.

## Speed and memory

`bench --depth 32768,65536,131072 --chunk 512` on the production file, measured 2026-11-27 after the prefill rework
of #139/#150 and the int8 cache of #131:

| depth | `pp512` | `tg4` | fill |
|---|---|---|---|
| 32 768 | **277.7** | **14.11** | **315.1 tok/s** |
| 65 536 | **224.7** | **10.97** | **276.7** |
| 131 072 | **139.9** | **8.60** | **213.1** |
| 262 144 | 81.3 | 5.39 | 138.2 (the whole fill: 1904 s) |

Decode at a fresh context is 16.1 tok/s, 14.1 at 32K, 11.0 at 64K, 8.6 at 128K, 5.4 at 256K. A session costs 2.2 /
4.3 / 8.3 GiB of state at 65 536 / 131 072 / 262 144 (live after the warm-up: 16.7 / 18.7 / 22.7 GiB), because the
sliding streams keep a ring and the keys and values are int8 with one fp32 scale a (position, KV head) since #131.

Against the 2026-11-24 measurement the same command is `pp512` **+2.4x**, the fill **+2.5x**, `tg4` **+1.3x**. A
profile on a 32K step puts attention at 40 %, the grouped experts 26 %, the dense GEMVs 14 %, the head 9 %, and 19 %
of the step in host/launch gap over ~2 400 launches (#104).

## Vision

The tower runs (issue #74): 23 pre-norm blocks at 1024 wide, 16 heads of 64, axial RoPE in tile-major order, a per
channel layer scale, then the 2×2 merger 4096 → 2304. `golden` over the 10 image fixtures: **10/10** last-token
top-1, `vit_out` relative error 1.3e-6…3.0e-5, encode 0.07-9.4 s by image size.

## Verify cost

`malleus spec-exact` keeps the verify bit-identical to the serial step while the experts are grouped by expert:
4 rows 147.2 → **106.8 ms** (36.8 → 26.7 ms a token), 6 rows 255.4 → **183.5 ms**, at the price of 1.6 % of the
serial decode (16.50 → 16.23 tok/s). The MTP head runs but is opt-in: ~40-50 % of first drafts accepted, and it
stays off (#159).

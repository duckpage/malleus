# NemoChonk-Nano-95B-A7B

`mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano), under the Mistral 5 Ecosystem Open-Weight License (a
modified MIT: attribution in every copy, and a separate commercial license from Mistral for a model-as-a-service
business or above 1 billion USD of yearly revenue). A 95B / 7B-active hybrid, **text + images**, 1 048 576 positions
native: 40 blocks of one mixer and at most one feed-forward — 32 Gated DeltaProduct mixers (24 heads, three
Householder steps) and 8 sparse MQA mixers (16 query heads, one K/V head of 256, no positions, a ReLU indexer that
keeps 2048 keys per query past 2048 tokens) — a latent MoE (512 experts, 10 active, latent 768) on 28 blocks and a
dense feed-forward on 4, joined by a wide residual of three streams. One MTP layer and a 30-layer vision tower
(patch 14, 2D rotary positions, 2×2 merge) ship with it.

## Files

On Hugging Face: [`duckpage/nemochonk-nano-95b-a7b-preview-malleus`](https://huggingface.co/duckpage/nemochonk-nano-95b-a7b-preview-malleus).

| file | dense linears | experts | on disk | on the device |
|---|---|---|---|---|
| `nemochonk-nano-95b-a7b-mls4-mls8.malleus` | MLS4 GPTQ (decode) + MLS8 copy (prefill), head MLS8 | MXFP4 as released | 59.9 GB | 55.5 GB |

The routed experts stay in the release's MXFP4: requantizing them to MLS4 adds 10.5 % weight error, as much as
round-to-nearest on a Gaussian, for no gain in bytes. Their prefill GEMMs widen the e2m1 codes to int8 exactly. The
MLS8 prefill copy is worth 660 against 606 of 741 positions on the golden below, for ~3.5 GB on the device. The vision
tower runs from the MLS8 copy of its linears; the MTP head is in the file, opt-in (below).

```sh
malleus convert --model /models/nemochonk-src --out /models/nemochonk-nano-95b-a7b-mls4-mls8.malleus \
  --prefill-int8 --mls4-from /calib/nemochonk-nano
```

## Quality

Against the f32 reference of `scripts/nemochonk_ref.py` (`--no-act-quant`, the release's FP8 weights rounded as
deployed), 20 prompts, 2026-12-19:

| path | last-token top-1 | all-position argmax, gfx1150 | all-position argmax, gfx1151 (v0.3.3) |
|---|---|---|---|
| prompt (MLS8 copy) | 20/20 | 660/741 (89.07 %) | 658/741 (88.80 %) |
| decode (MLS4 GPTQ) | 20/20 on gfx1151, gfx1150 not recorded | 81.24 % | 602/741 (81.24 %) |

On branch `perf/nemochonk-gfx1151` (gfx1151): 653/741 on the prompt path and 601/741 on decode, worst KL 0.005 and
0.024, 20/20 top-1 on both.

Agent task (`docs/benchmarks.md#agent-tasks`, `famulus-reminders`, pi 1.10.0 at `high`): **98.6** on this file, the
same score and the same single failed case as `mistralai/mistral-5-nano` on OpenRouter (Mistral provider, the
release's own precision: MXFP4 experts, FP8 linears).

Vision tower against a torch f32 reference from the release weights (`scripts/nemochonk_vision_ref.py`, a 900×600
image, 1944 patches): relative error 6.0 %, mean cosine 0.998 over the image rows — closer than the same reference
computed in bf16 (11.2 %, 0.995). Through the API it reads printed text and names shapes, colours and their order.

## Speed

`malleus bench --prompt 8192 --chunk 8192 --decode 32`, v0.3.5 (the indexer scored on WMMA in prefill, #387).
gfx1151: 2026-12-25, two interleaved runs at 8K and 128K, one at 384K. gfx1150: the released image, 2026-12-26, two
interleaved runs at 8K and one at 128K, on `nemochonk-nano-95b-a7b-uncensored-mls4-mls8.malleus` (the same layout and
size as the published file):

| machine | prefill 8K | prefill 128K | prefill 384K | decode 8K | decode 128K | decode 384K |
|---|---|---|---|---|---|---|
| gfx1151 (Radeon 8060S, 128 GB) | 1368 tok/s | 1124 tok/s (82 %) | 787 tok/s (57 %) | 38.6 tok/s | 36.9 tok/s (96 %) | 33.8 tok/s (88 %) |
| gfx1150 (Radeon 890M, 96 GB) | 422 tok/s | 314 tok/s (74 %) | not measured | 17.5 tok/s | 16.6 tok/s (95 %) | not measured |

The WMMA indexer lifts the prefill at 128K by 43 % on gfx1151 (788 tok/s on v0.3.4) and by 41 % on gfx1150 (223 tok/s
on v0.3.4, same run conditions); the decode does not change.

`MALLEUS_PREFILL_CHUNK=8192` is the faster setting on both machines (gfx1151 at chunk 2048: 1035 tok/s at 8K) and
fits: 67.3 GiB live on the device at 409 600 tokens of context.

Recall at depth (`bench/needle.py --neutral`, a fact at 10/50/90 % of the text, served at `MALLEUS_CTX=409600`): 6/6
at 9K and 135K tokens on gfx1150; 9/9 at 9K, 135K and 297K on gfx1151 (the 297K case at 90 % answers with
`max_tokens 4096`: it reasons past 1024); 9/9 again with the WMMA indexer (chunk 8192, served prefill 1112 tok/s at
297K).

The prefill indexer scores in fp16 on the matrix cores (the release scores in fp8): its selections agree with the f32
scores on 99.98 % of the keys at every depth up to 128K (the worst row 99.8 %), and the golden is unchanged.
`NC_IXW=0` goes back to the f32 kernel.

An image costs 1.6 s in the tower at 1944 patches (900×600, 486 prompt rows plus one break per row); the tower is
quadratic in the patches, capped at 2048 by `MALLEUS_VISION_MAX_PATCHES`.

**MTP** (`MALLEUS_NC_MTP=1`, off by default; two drafts a round, `MALLEUS_NC_MTP_DEPTH`): every verified token is
bit-identical to the serial step (`malleus spec-exact`). The drafts take their argmax on a 4-bit copy of the head
(~0.4 GB more on the device, `NC_DRAFT_W4=0` turns it off); the verify decides with the MLS8 head. Served greedy decode
on the ten prompts of `bench/spec-prompts.txt` plus two code prompts, with prompt lookup:

| machine | without MTP | depth 1 | depth 2 | depth 3 |
|---|---|---|---|---|
| gfx1151 | 40.6 tok/s | 42.9 | **46.4** | 46.4 |
| gfx1150 | 18.2 tok/s | 18.7 | **18.9** | 18.2 |

A verify reads more experts per row: four rows cost 1.7 steps on gfx1151 and 2 on gfx1150, so the head pays more on
gfx1151.

## Platforms

| platform | status |
|---|---|
| gfx1150 | runs: text, images, the numbers above; MTP +4 % |
| gfx1151 | runs: text, the numbers above, MTP at depth 2; images not measured |
| gfx90c | does not fit: ~57 GB of weights against 61 GB of memory, and the MXFP4 experts and the sparse attention have no SIMD kernels |
| CPU | not supported: no CPU kernel for the MXFP4 experts or the Gated DeltaProduct |

## Use

The model always reasons: `reasoning_effort` is `low`, `high` (default) or `max`, and `enable_thinking: false` does
not turn it off. Mistral recommends `temperature 1.0`, `top_p 1.0`, `min_p 0.005`.

## Open

- Speed (#371): served decode toward 60 tok/s on gfx1151 — the grouped MoE GEMMs, the serial DeltaProduct in
  prefill and the launch gaps of the serial step.
- gfx1150 at 384K: not measured.
- Images on gfx1151: not measured.

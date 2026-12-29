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
| `nemochonk-nano-95b-a7b-mlsb3-mls8.malleus` | the same | in bands: the 128 most used of a layer in MXFP4, the other 384 in MLS3 (GPTQ) | 50.4 GB | 49.5 GB |

The banded file is the one for gfx90c, where the other does not fit; on gfx1150 and gfx1151 use `mls4-mls8` (the banded
experts run on the SIMD kernels there too: 265 against 409 tok/s of prefill at 8K on gfx1150).

The routed experts stay in the release's MXFP4: requantizing them to MLS4 adds 10.5 % weight error, as much as
round-to-nearest on a Gaussian, for no gain in bytes. Their prefill GEMMs widen the e2m1 codes to int8 exactly. The
MLS8 prefill copy is worth 660 against 606 of 741 positions on the golden below, for ~3.5 GB on the device. The vision
tower runs from the MLS8 copy of its linears; the MTP head is in the file, opt-in (below).

```sh
malleus convert --model /models/nemochonk-src --out /models/nemochonk-nano-95b-a7b-mls4-mls8.malleus \
  --prefill-int8 --mls4-from /calib/nemochonk-nano
# the banded file, from the first one and the experts of scripts/nemochonk_expert_calibrate.py
scripts/band_plan.py --family nemochonk --report /calib/nemochonk-experts/report.json --bands 4/4:128,3/3:rest --out plan.json
malleus band --model /models/nemochonk-nano-95b-a7b-mls4-mls8.malleus --plan plan.json --experts-from /calib/nemochonk-experts \
  --out /models/nemochonk-nano-95b-a7b-mlsb3-mls8.malleus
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
release's own precision: MXFP4 experts, FP8 linears). The banded file scores the same **98.6**, with the same failed
case (gfx1150, 2026-12-23).

The banded file on the same golden:

| machine | path | last-token top-1 | all-position argmax | worst KL |
|---|---|---|---|---|
| gfx1150 | prompt | 20/20 | 612/741 | 0.017 |
| gfx1150 | decode | 20/20 | 613/741 | 0.023 |
| gfx90c | prompt | 20/20 | 605/741 | 0.017 |
| gfx90c | decode (4 of the prompts) | 4/4 | 170/260 | 0.023 |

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

**gfx90c** (Ryzen 7 5825U, 61 GB), the banded file, engine #382, 2026-12-29, `malleus bench --prompt 2048 --chunk 2048
--decode 32 --depth 2048,32768`, single runs:

| depth | prefill | decode |
|---|---|---|
| 2K | 94.6 tok/s | 8.1 tok/s |
| 32K | 82.6 tok/s (87 %) | 7.8 tok/s (96 %) |

Served at `MALLEUS_CTX=262144` (chunk 2048), one request at a time: 92 tok/s prefill and 8.0 decode at 8K, 76.4 and 7.6
at 124K (a 124K prompt takes 27 minutes). Recall 4/4: 3/3 at 8K (10/50/90 % of the text) and 1/1 at 124K (50 %).

MTP does not pay on gfx90c: served greedy decode on six prompts, 128 tokens each, is 8.1 tok/s without it, 6.2 at depth 1
and 4.8 at depth 2 (`spec-exact` is bit-identical). Leave `MALLEUS_NC_MTP` off there.

Recall at depth (`bench/needle.py --neutral`, a fact at 10/50/90 % of the text, served at `MALLEUS_CTX=409600`): 6/6
at 9K and 135K tokens on gfx1150; 9/9 at 9K, 135K and 297K on gfx1151 (the 297K case at 90 % answers with
`max_tokens 4096`: it reasons past 1024); 9/9 again with the WMMA indexer (chunk 8192, served prefill 1112 tok/s at
297K).

The prefill indexer scores in fp16 on the matrix cores (the release scores in fp8): its selections agree with the f32
scores on 99.98 % of the keys at every depth up to 128K (the worst row 99.8 %), and the golden is unchanged.
`NC_IXW=0` goes back to the f32 kernel.

An image costs 1.6 s in the tower at 1944 patches (900×600, 486 prompt rows plus one break per row); the tower is
quadratic in the patches, capped by `MALLEUS_VISION_MAX_PATCHES`: 4096 by default on this model. At 2048 the small
print of a page is misread. Twelve fields copied from each of seven images of two bills (#395, gfx1150, temperature 0,
one run each):

| cap | fields right | bank account right | tower, a page | prompt read | peak GTT |
|---|---|---|---|---|---|
| 2048 | 70/84 | 0/7 | ~2 s | 2.4 s | not measured |
| 4096 | 67/72, one answer cut by the thinking budget | 6/6 | ~4 s (3920 patches) | 3.5 s | 75.7 GB |
| 8192 | 80/84 | 7/7 | ~10 s (8000 patches) | 5.7 s | 76.4 GB |

An encoded image is kept (`MALLEUS_IMAGE_CACHE_MIB`), so the tower is paid once in a conversation.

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
| gfx90c | runs the banded file on the SIMD kernels: text, the numbers above, 256K of context loads with 6.6 GB of the host's memory left (`MALLEUS_CTX=262144`), 5.2 GB after a 124K prompt; `mls4-mls8` does not fit (55.5 GB of weights against 61 GB of memory); images not measured |
| CPU | not supported: no CPU kernel for the MXFP4 experts or the Gated DeltaProduct |

## Use

The model always reasons: `reasoning_effort` is `low`, `high` (default) or `max`, and `enable_thinking: false` does
not turn it off. Mistral recommends `temperature 1.0`, `top_p 1.0`, `min_p 0.005`.

## Open

- Speed (#371): served decode toward 60 tok/s on gfx1151 — the grouped MoE GEMMs, the serial DeltaProduct in
  prefill and the launch gaps of the serial step.
- gfx1150 at 384K: not measured.
- Images on gfx1151: not measured.

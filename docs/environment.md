# Environment

Every setting is also a flag (`malleus serve --help`); the environment is what a container uses. "Off" means the
engine behaves as if the variable were unset. Defaults that depend on the model or the GPU say so.

## Server

| Variable | Values (default) | What it does |
|---|---|---|
| `MALLEUS_MODELS_DIR` | directory (required) | Every `*.malleus` file directly under it is exposed by `/v1/models`; the id is the file stem. |
| `MALLEUS_DEFAULT_MODEL` | id (off; the only model when there is one) | Catalog id to preload and use when a request omits `model`. |
| `MALLEUS_HOST` | `0.0.0.0` | Address the API listens on. |
| `MALLEUS_PORT` | `8090` | Port for the API (Chat Completions, Messages, `/health`). |
| `MALLEUS_API_KEY` | string (off) | When set, every request needs `Authorization: Bearer <key>`. |
| `MALLEUS_CPU_THREADS` | N, default every core | CPU backend: workers for the row loops (`gemv_mls4` and its fused-rotation forms, `gemm_bf16`). The decode GEMV (`gemv_mls4_l1`) went from 1.7 GB/s single-thread to 9.9 GB/s on 8 cores of the aarch64 box. |
| `MALLEUS_CPU_A8` | `0` / `1` (default `1`) | CPU backend: the MLS4 products run in W4A8, the activations quantized to int8 per 128-group and summed with the `sdot` instruction on aarch64 and with AVX2 on x86-64 (#310, #320). `0` keeps f32 activations, for an A/B. Qwen4-35B-A3B on a Snapdragon 8cx Gen 3: decode 3.3 against 1.7 tok/s, `golden --decode` 740/903 against 766/903, both within the gfx1150 band. |
| `MALLEUS_CPU_AVX2` | `0` / `1` (default `1` where the CPU has AVX2) | CPU backend, x86-64: the W4A8 dot on AVX2, bit-identical to the scalar one (#320). `0` keeps the scalar loop, for an A/B. Qwen4-35B-A3B on a Core i7-8700: decode 3.6 against 1.55 tok/s, prompt 7.0 against 2.2. |
| `MALLEUS_CPU_MAP` | `0` / `1` (default `1`) | CPU backend: weights are mapped from the model file instead of copied, so they live in the page cache and are read back from the disk under memory pressure instead of going to swap. Right for a MoE that touches a fraction of its weights per token (Qwen4-35B-A3B loads with 21 GB of weights and leaves the RAM free); `0` keeps a private copy, faster for a dense model larger than the page cache can hold (qwen38-27b on a 32 GB box: 75 s mapped 262 s for the same 24 tokens). Linux only: on Windows the weights are always copied. |
| `MALLEUS_EMBED_MODEL` | id (off) | Embedding model of the models directory served on `/v1/embeddings`, on the CPU, resident beside the chat model ([serving](serving.md#embeddings)). The memory plan sees what it takes, except when `MALLEUS_HOST_RAM_GIB` is set: leave the size of this model out of that number. |
| `MALLEUS_EMBED_CTX` | tokens, default `8192` | Longest embedding input; a longer one is refused. |
| `MALLEUS_EMBED_THREADS` | N, default half the cores | CPU threads of the embedding model. |
| `MALLEUS_CTX` | tokens or `auto`, default `32768` | Maximum context. Sizes the KV state, so it is the main memory dial. `auto` takes the largest context the memory pre-flight accepts with a 5 % margin, up to the default model's native window, and prints it at start-up. |
| `MALLEUS_MAX_TOKENS` | tokens, default `8192` | Default reply budget when the request does not set `max_tokens`. |
| `MALLEUS_DEFAULT_THINKING` | `true` / `false` (default `true`) | Reasoning on/off when the request does not say. |
| `MALLEUS_TEMPERATURE`, `MALLEUS_TOP_P`, `MALLEUS_TOP_K`, `MALLEUS_MIN_P` | numbers (off) | Sampling when the request does not set it, for every model served. Without them a model gets what its own `generation_config` declares (a truncation it does not name is off), and a file that declares none gets temperature 0.6 / top-p 0.95 / top-k 20 (0.7 / 0.8 / 20 without reasoning). The startup log prints each model's values. |
| `MALLEUS_REPEAT_PENALTY`, `MALLEUS_PRESENCE_PENALTY`, `MALLEUS_FREQUENCY_PENALTY` | numbers (off) | Repetition control when the request does not set it, same precedence as above. |
| `MALLEUS_REASONING_REPEAT` | bytes, default `2048`, `0` off | A verbatim repeat at least this long inside a past reasoning is cut to its first copy before the render: a loop sent back makes the next turn loop too. The cut depends only on the text, so the cache breaks once, where it happened (#340). |
| `MALLEUS_DRY_MULTIPLIER`, `MALLEUS_DRY_BASE`, `MALLEUS_DRY_ALLOWED` | numbers (off; base `1.75`, allowed `32` tokens) | Sequence-repeat penalty inside the reasoning, when the request does not set `dry_multiplier` / `dry_base` / `dry_allowed_length`: a token that would extend a repeat of `allowed` tokens or more of the reasoning being written loses `multiplier · base^(n − allowed)` of logit. Breaks loops whose period is far beyond `repeat_last_n`; the answer and the tool calls are never penalized. Off unless a multiplier above 0 is set (#341). |
| `MALLEUS_VISION` | `0` turns it off | Load the vision tower when the checkpoint has one. |
| `MALLEUS_REQUEST_TIMEOUT` | seconds, default `600`, `0` disables | A request running longer than this ends the process and the unit restarts it: HIP cannot cancel a kernel already running. Give a slow model a budget larger than its worst legitimate request. |

## Loading and memory

| Variable | Values (default) | What it does |
|---|---|---|
| `MALLEUS_PREFILL_WEIGHTS` | `none` (default: load them) | `none` skips the MLS8 prefill copies: prompt processing runs on MLS4, less memory, lower quality. |
| `MALLEUS_PREFILL_INT8_FAMILIES` | comma list of name substrings, or `none` (default: all) | Which tensors keep their MLS8 prefill copy. `none` drops all of them. |
| `MALLEUS_MEM_RESERVE_GIB` | GiB, default: estimated from the prefill chunk | Working set the memory plan counts for one forward call; set it to override the estimate. |
| `MALLEUS_HOST_RESERVE_GIB` | GiB, default `8` | RAM the memory plan leaves to the host for the page cache of a table read from disk (the n-gram table); `0` for a model without one, and by default on the CPU, whose mapped weights share that page cache (#322). |
| `MALLEUS_BUF_POOL` | `0` to disable, default on | Keeps freed device buffers of up to 16 MiB (512 MiB in all) for the next allocation of the same size, so a decode step makes no `hipMalloc`/`hipFree`. |
| `MALLEUS_MEM_IGNORE` | any value except `0`/`false` | Skip the memory pre-flight and let the allocator fail instead. |
| `MALLEUS_SLOTS` | sessions, default `1` | Sessions kept resident: each in-flight request holds one and the context is split between them (`MALLEUS_CTX / slots` each). With more than one slot the decoding sessions **share one pass over the weights** one token each, which is where the aggregate rate multiplies (Qwen3.8-27B on gfx1150: 5.0 tok/s with one client, 12.8 with four), and a long prefill no longer freezes the conversations already running. Batched decode needs a flat model (no MoE, hyper-connections, PLE, indexer, KDA or MLA) and **no MTP head** — the speculative chain is per session; on any other model, or with `MALLEUS_MTP` on, the sessions take turns again and the aggregate stays at the single-request rate. `1` is the old behaviour, unchanged. The prompt snapshots (`MALLEUS_PROMPT_SNAPSHOTS`) are per session and therefore split too. |
| `MALLEUS_DECODE_INT8` | `1` (default off) | Decode on the MLS8 prefill copies of the non-expert linears: quality over speed. |
| `MALLEUS_ARGMAX_GPU` | `1` (default on) | Greedy decode computes the argmax on the device and reads back 4 bytes instead of the 1 MB logits row. Output identical; the host copy is gone, speed within noise (34.8-35.0 tok/s at 256K). `0` keeps the host argmax. |
| `MALLEUS_LMHEAD_W4` | `0` (default on) | Convert `lm_head` to MLS4 at load: half its bytes per token, and one of the two places where the reference engine is 4 bits. Against the 8-bit head it costs 0.7 points of all-position argmax on the short golden (4939 -> 4902 of 5193) and 0.35 on the 11K gate (9675 -> 9637), which is at or above the reference-equivalent recipe on every gate (4886 / 9630); on the served path the head is 0.64 GB of a decode step, and the flag measures +4.5 % of decode. `0` keeps the 8-bit head. |
| `MALLEUS_HC_W4` | `0` (default on) | Drop the hyper-connection MLS4 weights and decode them from the MLS8 copy. |
| `MALLEUS_MTP` | `0` turns it off | Load and use the MTP head (speculative decoding). |
| `MALLEUS_MTP_INT8` | `0` (default on) | The MTP head decodes on the int8 copy: more accepted drafts, more bytes. `0` keeps it at 4 bits. |
| `MALLEUS_MTP_HIDDEN` | `post` (default: last layer output) | Feed the MTP head the post-norm hidden state. |
| `MALLEUS_MTP_CHAIN` | `pre` (default `post`) | Chained drafts start from the MTP output before its final norm. |
| `MALLEUS_NC_MTP` | `1` (default off) | NemoChonk-Nano only: draft with its MTP head. Opt-in: it wins on code, not yet on prose ([model page](models/nemochonk-nano.md#speed)). |
| `MALLEUS_NC_MTP_DEPTH` | drafts, default `3` | NemoChonk-Nano only: chained MTP drafts a round, the depth the head was trained to. |
| `MALLEUS_NC_LAYERS` | blocks, default all | NemoChonk-Nano only, for tests: load the first n blocks. The answers are wrong; it checks one target's kernels where the whole file does not fit. |
| `MALLEUS_MATRIX` | `0` (default on) | For tests: take the SIMD paths of gfx90c on a GPU that has matrix cores. |
| `MALLEUS_DRAFT_HEAD` | `int8` (default: build it) | `int8` does not build the reduced int8 draft head from the `lm_head` rows. |
| `MALLEUS_DRAFT_VOCAB` | N (default: full vocabulary, min 1024) | Score drafts on the first N token ids only. |
| `MALLEUS_DRAFT_VOCAB_FILE` | path (off) | Token ids, one per line, that drafts are restricted to (`malleus draft-vocab` writes one). |

## Prefill and kernels

| Variable | Values (default) | What it does |
|---|---|---|
| `MALLEUS_PREFILL_CHUNK` | tokens, default `16384` with hyper-connections else `2048`; on the CPU `512` with hyper-connections, the other families in pieces of 6 | Tokens per prompt-processing chunk; the expert weights are streamed once per chunk. The working set grows with it (about 1 MiB per token on Flash-Next), and the memory plan counts it. |
| `MALLEUS_PREFILL_QUANTUM` | tokens, default: the chunk with one slot, `min(chunk, 256)` with more | Prompt tokens processed per step when several sessions take turns: it is what a decoding session waits for, so a neighbour gets one token every `quantum / prefill_rate` seconds (measured on Qwen3.8-27B: 11 s at 2048, 1.5 s at 256, 0.9 s at 128, and 256 loses nothing on the prefill alone while 128 loses 13 %). |
| `MALLEUS_VISION_MAX_PATCHES` | patches, default 2048, 4096 on NemoChonk | An image is scaled down to this many patches before the vision tower, whose cost is quadratic in them (16 px a patch, 14 on NemoChonk). Raise it for small print, lower it for speed ([NemoChonk figures](models/nemochonk-nano.md)). |
| `MALLEUS_IMAGE_CACHE_MIB` | MiB, default 128, 0 turns it off | Device memory for the images encoded last, so an image already in the conversation is not encoded again on every turn (#300): ~4 MB an image on Qwen4 at 1976 patches. Not part of the memory plan. |
| `MALLEUS_VISION_WMMA` | `1` (default) or `0` | The Qwen vision tower's GEMMs and attention on WMMA, f16 operands (#301): 7.8 s → 0.96 s for a 1976-patch image on gfx1150. `0` keeps the scalar kernels, for an A/B. |
| `MALLEUS_PREFILL_GEMM` | `f16` (default int8/W4A8) | Prompt GEMMs on fp16 activations instead of int8. |
| `MALLEUS_DENSE_W4A4` | `1`, `w4a8`, `acts`, `2`, `3` (default off) | `1`: int4 activations on the plain dense GEMMs. `w4a8`: also 4-bit weights for the projections whose input needs a transform (`o_proj`, `out_proj`). `acts`: int4 activations there too — about −1.6 points of argmax. |
| `MALLEUS_DENSE_W4A8_ACTS` | `0` (default on) | `0` keeps those projections on int8, for an A/B of the line above. |
| `MALLEUS_D16` | `4` (default), `3`, `2`, `1`, `0` | Which dense projections a speculative verify and a decode step run on the 16-row fp16 WMMA GEMM instead of the GEMV: `4` the two hyper-connection mixers, the merged attention tensor, `o_proj`/`out_proj` and DeltaNet's merged tensor, `3` without the last, `2` the table of issue #186, `1` the mixers only, `0` none. +3.8 % of decode on Flash-Next for `4` against `0` (8 prompts, greedy, spec on, issues #186/#193/#209). |
| `MALLEUS_MOE_W4A4` | `1` on gfx1151, `0` on gfx1150; also `glu` | Activation format of the routed experts in prefill: `1` int4, `glu` int4 on gate/up only, `0` int8. |
| `MALLEUS_EXPERT_CACHE` | GiB (default off) | Keep the routed experts on disk and cache the hot ones in per-layer slot pools; decode reads slot indices, prefill streams the whole layer (bit-identical, much slower prefill). Issue #14. |
| `MALLEUS_MOE_Y_HALF` | `1` (default off, f32) | Write the MoE intermediate `y` in fp16: half its bytes, measured +3,5 % of prefill. Ignored for checkpoints with int8 expert copies. |
| `MALLEUS_MOE_BM128` | rows per expert, default `48` | From this average rows-per-expert the grouped MoE switches to 128-row tiles. |
| `MALLEUS_MOE_SPLIT` | `0` (default on) | `0` drops the second, half-height tile list the MoE uses for the remainders of each expert. |
| `MALLEUS_W4_MAX_T` | tokens, default `0` | Inputs up to this many tokens use the 4-bit weights (W4A8). `0` never. |
| `MALLEUS_HC_FUSED` | `0` (default on) | Disable the fused hyper-connection kernels used by single-token decode. |
| `MALLEUS_MLA_PREFILL` | `1` (default off) | Opt-in tiled MLA prefill. |
| `MALLEUS_DN_SCAN` | any value (default off) | Debug: DeltaNet falls back to the token-by-token scan instead of the chunked one. |

## Attention and indexer

| Variable | Values (default) | What it does |
|---|---|---|
| `MALLEUS_ATTN_SEL` | `0` (default on) | Disable the sparse block selection in decode and verify. |
| `MALLEUS_ATTN_GATHER` | `0` (default on) | Disable the sparse gather in prefill: attention runs dense. `1` forces the per-query gather instead of the architecture default. |
| `MALLEUS_GATHER_Q1` | `1` on gfx1151, `0` on gfx1150 | Sparse gather shape: `1` is one query per block (128 threads, four waves), `0` the four-query union. On gfx1151 `1` measured +8…+11 % of prefill at 64–98K tokens; gfx1150 keeps the union, which measured 6–9 % faster there at 12/24K. |
| `MALLEUS_GATHER_KS` | `0` (default on where the one-query shape runs) | With one query per block, split the keys across the four waves and read V from the transposed cache instead of splitting the head dims (needs an indexer block of a multiple of 4 tokens). `0` keeps the head-dim split. On gfx1151 the kernel went 42.0 → 33.5 ms per call at 128K on Qwen4-35B-A3B: +3.0 % prefill at 128K, +8.5 % on Qwen3.8-Flash-Next at 11K. |
| `MALLEUS_ATTN_T` | `1` on gfx1151, `0` elsewhere | Dense prefill attention computed transposed (`attention_wmma_t`): the scores of one query per lane, so the softmax takes one exchange per key tile instead of eight shuffles per row, and P goes to the next WMMA without a trip through LDS. On gfx1151 the kernel went 31.5 → 21.4 ms per call on Qwen4-35B-A3B at pp8192 (+4.7 % prefill). Not bit-identical (the row sums add in another order): `0` keeps the row-major kernel. |
| `MALLEUS_GATHER_MIN` | multiple of the attention budget, default `5` | Context length from which prefill switches to the gather. Lower is faster and less exact; `3` measured +2.2 % of prefill at 24k tokens. |
| `MALLEUS_IDX_SCORE_TILE` | `1` on gfx1151 with a 4-head indexer, `0` otherwise | Score a 16-query tile while walking 64-key tiles; `0` uses the 4-query kernel. Scores are bit-identical; measured 7.95 → 5.27 s at 98K tokens. |
| `MALLEUS_IDX_SELECT` | `12` on gfx1151 from 12 288 blocks, `0` otherwise | `12` = three radix passes of 12/12/8 bits (4096 bins), `0` = four passes of 8 bits. Same bitset; the 4096-bin histogram wins only on long rows. |
| `MALLEUS_IDX_KT` | key tiles per score block, default `8` in prefill and `1` in decode | Tuning of the tiled score kernel; 8 reuses the q tile, 1 keeps the key parallelism of decode. |
| `MALLEUS_IDX_GROUP` | `4` on gfx1151 when the 12/12/8 select is active, `1` otherwise | Score and select one representative query per group of N, copy its selection to the group and mask the few future keys in the gather. 4 makes the 32K-256K curve flat (`1 453` to `1 422` tok/s at 256K); `1` restores per-query selection. Prefill only: decode/verify (`nq = 1..6`) always fall back to `1`. |
| `MALLEUS_IDX_DECODE_REUSE` | `1` (default on) | Decode: reuse the previous token's block selection until a new 4-token block completes, then recompute. At 256K serial decode 31,0 → 34,2 tok/s; at 11K teacher-forced the argmax/KL are unchanged. `0` recomputes every token. |
| `MALLEUS_IDX_STATS` | any value (default off) | Debug: print the density of the selections and of their unions; `all` prints every layer. |
| `MALLEUS_IDX_DUMP_SEL` | path (default off) | Debug: write the selection bitsets of the last sub-batch, one file per indexer layer, for `bench/idx-recall.sh`. |

## Speculative decoding and the prompt cache

| Variable | Values (default) | What it does |
|---|---|---|
| `MALLEUS_SPEC_DRAFTS` | drafts per round, default `5` (capped at `GEMV_MAX_T - 1`) | Drafts verified per round; `0` turns speculation off. |
| `MALLEUS_DRAFT_PMIN` | f32, default `0.8` | A chain of drafts goes on while the product of their probabilities stays above this. |
| `MALLEUS_LOOKUP` | `0` (default on) | Disable the prompt-lookup drafter (copies from the request's own text). |
| `MALLEUS_LOOKUP_NGRAM` | tokens, default `3` | Length of the n-gram the prompt lookup matches. |
| `MALLEUS_LOOKUP_NORM` | `1` (default off) | Also draft from the original text of the recent messages, with line numbers and JSON escapes removed. Measured no gain at 5 drafts; it is the substrate for deeper rounds. |
| `MALLEUS_PROMPT_SNAPSHOTS` | N, default `8` | Prompt states kept for prefix reuse; `0` disables the snapshot cache. |
| `MALLEUS_WARMUP` | `0` (default on) | Skip the warm-up request at startup (it costs a chunk of prefill, it saves the first request a lot). |

## N-gram table, rope, build, debug

| Variable | Values (default) | What it does |
|---|---|---|
| `MALLEUS_NGRAM_THREADS` | threads, default `256` | Threads that read the n-gram table for a prompt; a decode step (up to 16 tokens) reads its rows on the calling thread. |
| `MALLEUS_NGRAM_WARM` | `1` (default off) | Read the whole n-gram table at startup to warm the page cache. |
| `MALLEUS_ROPE_YARN` | factor > 1, default `1` (off) | YaRN scaling to go past the native 262144 positions (the container uses `2` at 512k). |
| `MALLEUS_ROPE_ORIG` | positions, default `262144` | Native rope length the YaRN ramp is built on. |
| `MALLEUS_GPU_TARGETS` | build time, default `gfx90c;gfx1150;gfx1151` | Architectures the kernels are compiled for. gfx90c has no matrix cores: it is built without the WMMA modules and runs every prefill on the SIMD kernels. |
| `MALLEUS_RPATH` | build time, any value | Link the binary with `rpath=$ORIGIN/../lib`, which the container image needs. |
| `MALLEUS_DUMP_DIR` | directory (off) | Debug: write layer buffers as `{tag}.f32` for a layer-by-layer comparison. |
| `MALLEUS_EXPERT_CACHE_VERIFY` | any value (default off) | Debug: after every expert fetch, read the slot back and compare it with the file. |
| `MALLEUS_TRACE_ROUTE` | file path (off) | Debug: append the experts the router picked (`layer t row id:weight ...`), the input of `scripts/expert_cache.py`. Synchronizes once per layer, so a trace run is slower. |
| `MALLEUS_DEBUG_SNAPS` | any value (default off) | Debug: log the prompt-snapshot bookkeeping. |
| `MALLEUS_TIMING` | any value (default off) | Debug: print timings of the n-gram embedding step. |

A build without ROCm (`cargo build --release --bin malleus --no-default-features --features cpu`) has only the CPU
backend, and is the one that builds on Windows (x86_64, MSVC); the HIP backend there is still being evaluated (#247).
On Windows the models directory defaults to `%LOCALAPPDATA%\malleus\models`, and `malleus service` is not available.

The model directory, `pull`, the run profile and the API surfaces are in [serving](serving.md); the model files and
their formats are in [models](models/README.md).

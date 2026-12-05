# Ornith-1.5-35B-A3B

**Hardware:** gfx1150 and gfx1151.
**Quantization:** MLS4 RTN; the MTP head is in the file, the DFlash draft is separate.

The model the project exists for: **the prefill of a long prompt on one APU**. A 35B-A3B hybrid MoE (40 layers, full
attention every 4th, 256 experts / 8 active, native window 262 144), 20.3 GB of MLS4 weights against the 20.21 GiB
`Q4_K_M` GGUF of the same checkpoint, text and images. The MTP head lives in the file; a separate 0.2 GB DFlash
draft is also carried ([draft page](ornith-15-35b-a3b-dflash.draft.md)).

Production until 2026-11-24, still served from the same `/models` as the fallback: **21.0 GB live**, 5.6 GiB of
session state and 5.3 GiB of working set at 262 144 tokens (28.7 GiB on the 93.4 GiB GTT).

## Prefill and decode against the depth of the session

`malleus bench --depth` against `llama-bench -d`: same synthetic tokens, prefill of 8192 tokens in one forward, 64
tokens of decode, one session grown to each depth (`-fa on -ngl 99` for llama.cpp, chunk 8192 here, MTP off on both
sides, so this is kernel against kernel).

| depth | pp Malleus | pp llama.cpp | ratio | tg Malleus | tg llama.cpp | ratio |
|---|---|---|---|---|---|---|
| 0 | **968.5** | 467.6 | 2.07x | 29.08 | 28.30 | 1.03x |
| 8192 | **854.6** | 341.7 | 2.50x | 27.02 | 26.67 | 1.01x |
| 16384 | **704.8** | 270.0 | 2.61x | 24.84 | 25.09 | 0.99x |
| 32768 | **522.4** | 193.7 | 2.70x | 22.25 | 22.47 | 0.99x |
| 65536 | **341.6** | 121.2 | 2.82x | 17.78 | 18.86 | 0.94x |
| 98304 | **248.4** | 88.0 | 2.82x | 15.01 | 15.90 | 0.94x |
| 131072 | **196.1** | 69.4 | **2.83x** | 13.08 | 13.98 | 0.94x |

The gap is not a long-context trick: it is ~2.1x already in a fresh session and grows to 2.8x, so the prefill path
of this family is systematically faster here. Decode is at parity up to ~16K and ~6 % behind below that. The context
cost is the same for both — ~20 KB of KV a token (10 full-attention layers, 2 KV heads, head_dim 256, fp16), i.e.
~2.6 GB at 131 072 — and how much of that traffic becomes tokens is the whole difference above.

## In service: HTTP, real text, same prompts

`bench/api_bench.py` on both servers, prefill with a fresh nonce (no prompt cache), decode over
`bench/spec-prompts.txt` with thinking off.

| prefill (tokens) | Malleus | llama.cpp | ratio |
|---|---|---|---|
| 411 | **748.1 tok/s** | 409.0 tok/s | 1.83x |
| 5 940 | **1025.5 tok/s** | 465.2 tok/s | 2.20x |
| 23 634 | **862.2 tok/s** | 349.6 tok/s | 2.47x |
| 94 413 | **445.7 tok/s** | — | — |

| decode (128 tokens) | Malleus | llama.cpp | ratio |
|---|---|---|---|
| ctx 0, greedy | **35.25 tok/s** | 28.95 tok/s | 1.22x |
| ctx 0, sampling | **34.14 tok/s** | 28.79 tok/s | 1.19x |
| ctx ~24k, greedy | **29.02 tok/s** | 24.42 tok/s | 1.19x |
| ctx ~24k, sampling | **28.23 tok/s** | 24.43 tok/s | 1.16x |
| ctx ~94k, greedy | 19.66 tok/s | — | — |

The decode win is **MTP** (the head in the file, exactness checked by `malleus spec-exact`): without it the two
engines are the same (29.08 against 28.30). llama.cpp has no MTP for this architecture.

## Long-context recall and the cost of a long prompt

`bench/needle.py`: a unique fact in the middle of an English corpus (~4.2 characters per token), the question in
English, greedy, a nonce in front so no engine serves it from the prompt cache.

| context | Malleus | llama.cpp |
|---|---|---|
| 6 815 tokens | recalled, 975.5 tok/s prefill, 7.4 s | recalled, 426.1 tok/s, 16.3 s |
| 27 003 tokens | recalled, 821.2 tok/s prefill, 33.2 s | recalled, 313.4 tok/s, 86.6 s |
| 109 366 tokens | recalled, 404.1 tok/s prefill, **271 s** | recalled, 143.3 tok/s, **764 s** |

Both find the fact at the hardest position up to 110K; what changes is the wait: **4.5 minutes against 12.7**. At
131 072 tokens the same prompt takes 437 s to prefill here and ~1 600 s there.

## Quality: how far the 4-bit file is from the bf16 checkpoint

Reference: the bf16 checkpoint, transformers on the GPU. 20 prompts from `scripts/golden.py`; the score is the first
generated token against the bf16 distribution.

| | Malleus (MLS4) | llama.cpp (Q4_K_M) |
|---|---|---|
| top-1 of the last prompt token (19 prompts both engines could run) | 13/19 | 14/19 |
| KL, mean / median / max | 0.407 / 0.162 / 1.500 | 0.228 / 0.064 / 2.144 |
| argmax over **every** position of the prompt | 50.65 % (351/693) | not measurable over HTTP |
| greedy 52 tokens against bf16 (`en-explain`) | **11/52** | 6/52 |

The two engines miss the top-1 on mostly different prompts (3 in common of 8 misses, half of them where bf16 itself
is unsure), so the two quants are equally far from the checkpoint: no quality is traded for the prefill speed. The KL
column is not the same number — Malleus over the whole vocabulary, `bench/quality_api.py` only over the reference
top-10 — so compare the top-1 and the greedy tokens, not the KL.

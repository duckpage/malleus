# Qwen3.8-27B

**Hardware:** gfx1150 and gfx1151.
**Quantization:** MLS4 RTN.

A dense 27B model, text and images, 17.6 GB of MLS4 file. It is the reference model for the quality gates
(`golden/qwen38-27b`): its blobs are the ones every change is compared against.

## Speed against llama.cpp

Same machine and conditions. Malleus 4-bit decode + 8-bit prefill against llama.cpp `Q4_K_M` with flash attention.

| Engine | pp512 | pp1024 | pp2048 | pp8192 | tg128 |
|---|---|---|---|---|---|
| llama.cpp Q4_K_M | 191.7 | 215.2 | 213.9 | 200.0 | 4.74 |
| **Malleus** | **209.3** | **220.3** | **214.6** | **203.1** | **5.02** |

Measured memory bandwidth is ~80 GB/s (`malleus bench-bw`), so a 4-bit decode of a dense 27B is bandwidth bound at
~5.8 tok/s; MTP speculative decoding is what goes past that limit.

## Concurrent requests (2026-11-18)

`malleus serve` with `MALLEUS_SLOTS=4`, `MALLEUS_CTX=16384` (4096 a session), MTP off; N clients sending the same
kind of request together (256-token prompt, 192 generated, greedy). The sessions share one pass over the weights,
one token each.

| clients | aggregate | per-request wall (p50) |
|---|---|---|
| 1 | 4.92 tok/s | 39.0 s |
| 2 | 8.88 tok/s | 43.2 s |
| 4 | **12.82 tok/s** | 59.7 s |

llama.cpp (server-rocm 12464, `-fa on`, four slots) on the same burst: 4.32 tok/s at one client and 13.16 at four.
Two sessions of 48 tokens beside a 20 043-token prefill finish in 76 s at `MALLEUS_PREFILL_QUANTUM=256` (they waited
120 s before the sessions were resident).

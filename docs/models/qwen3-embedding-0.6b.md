# Qwen3-Embedding-0.6B

**Hardware:** the CPU only, on every platform (AVX-512, AVX2 or NEON, found at start-up). It uses no GPU, so gfx1150,
gfx1151 and gfx90c hosts run it beside their chat model. NEON is not measured.
**Quantization:** MLS4 RTN, token table included; bf16 with `convert --embedding-bf16`.
**Published:** the MLS4 file, on [`duckpage/qwen3-embedding-0.6b-malleus`](https://huggingface.co/duckpage/qwen3-embedding-0.6b-malleus).
The bf16 file is not.

Text embeddings for `/v1/embeddings` ([serving](../serving.md#embeddings)): 28 dense layers, 1024 dimensions, last-token
pooling, 32K native context (8192 served by default), Apache-2.0. Source: `Qwen/Qwen3-Embedding-0.6B` at `97b0c614`.

| | bf16 | MLS4 |
|---|---|---|
| file | 1.20 GB | 0.32 GB |
| container memory after loading | 1.34 GB | 0.48 GB |
| cosine with the reference, 12 texts of 2 to 2052 tokens | 0.9999999 or more | 0.864 to 0.958 |
| recall@1 / @3 / @5 | 20 / 21 / 23 of 24 | 19 / 21 / 22 of 24 |
| passages, Core i7-8700 (AVX2), 4 threads | 169 tok/s | 247 tok/s |
| passages, Ryzen AI 9 HX PRO 370 (AVX-512), 6 threads | not measured | 226 tok/s |

Measured on 2026-12-29 with branch `feat/embeddings`, single runs. The reference is transformers on the bf16 checkpoint in
f32 (`scripts/embed_ref.py`). Recall is `bench/embed_recall.py`: 24 Italian and English questions over 40 short passages, a
small set that shows a large loss and not a small one.

Beside a chat model in the same process, NemoChonk-Nano-95B-A7B on gfx1150 (Ryzen AI 9 HX PRO 370, 8 embedding threads, MLS4,
`bench/embed_beside_chat.py`, medians of 3 interleaved runs). The chat pays only while texts are being indexed, and its
greedy text does not change:

| | embedder idle | under a continuous indexing load |
|---|---|---|
| chat decode, 25-token prompt | 18.0 tok/s | 16.4 tok/s |
| chat decode, 8K prompt | 17.0 tok/s | 16.7 tok/s |
| chat prefill, 8K prompt | 451 tok/s | 394 tok/s |

With the embedder resident and idle, speed, text and prompt cache reuse are those of a server without it.

One short query takes 0.6 s alone, 1.2 s while the chat model decodes and 1.1 s during its prefill.

Vectors of the two files are not interchangeable: index and search with the same one.

## Open items (#390)

- A calibrated MLS4 or an MLS8 file, to close the distance from bf16.
- The cost to a chat model past 8K, and on gfx1151 and gfx90c, is not measured.

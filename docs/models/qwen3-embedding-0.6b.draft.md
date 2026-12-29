# Qwen3-Embedding-0.6B

**Hardware:** the CPU only, on every platform (AVX-512, AVX2 or NEON, found at start-up). It uses no GPU, so gfx1150,
gfx1151 and gfx90c hosts run it beside their chat model. NEON is not measured.
**Quantization:** MLS4 RTN, token table included; bf16 with `convert --embedding-bf16`.
**Published:** no. The file is not on Hugging Face yet.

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

Vectors of the two files are not interchangeable: index and search with the same one.

## Open items (#390)

- A calibrated MLS4 or an MLS8 file, to close the distance from bf16.
- Speed at depth, and the cost to a chat model decoding on the same machine, are not measured.

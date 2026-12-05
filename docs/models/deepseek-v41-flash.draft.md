# DeepSeek-V4.1-flash

**Hardware:** a host CPU with 128 GB; no GPU kernels yet.
**Quantization:** MLS2 backbone (2 bits) and Engram tables at 4 bits a row (`RowI4`).

A 510 GB checkpoint (the 2.00 bpw build) carried in two files: **162.5 GB** of backbone at 2 bits (MLS2) and
**99.8 GB** of Engram tables at 4 bits a row (`RowI4`). Text. It **serves** (`malleus serve`, #121) but it is not a
production model: nothing of it runs on the GPU yet (#83, point 4). The graph is written once, in f32, on the host,
block by block, so every stage can be compared with the release's own implementation before any of it moves onto
kernels.

| gfx1151, 2026-11-25 | value |
|---|---|
| resident on the host | 32.8 GB: embedding, head and the 40 blocks' non-expert weights |
| routed experts held | 8 a block, 141.6 MB each: 45.3 GB |
| ready | 17-18 s (reads ~26 GB of blocks and dequantises them) |
| prefill | 12.7-13.6 s a position |
| decode | 6.5-10.4 s a token |
| a served request | 42 prompt + 4 generated: 572 s of prefill, 10.4 s a token |
| what a step reads | a 1-token prompt plus 3 tokens: 561 experts, 14.4 GB |

A layer's 384 experts are 54 GB in f32, which is why the gates run **one layer at a time**. The numbers above are the
price of having the graph right, not a speed to compare with the other models.

## The DSpark draft

The file also carries the draft: three stages of 128 experts under `mtp.*`, 7.93 GB. Held in f32 their experts would
be 163 GB, so a pass reads the nine it selects; the rest of a stage stays resident, about 2.5 GB. On a chat prompt
the draft's first proposal was the token the target then chose in **4 of 8 steps (50 %)**.

The verify and the rollback are wired (`--spec`): a block is appended one row at a time (the same arithmetic as a
serial step, which is what makes the gate bit-exact), the accepted prefix stays and the rejected rows go back to the
cache. It does **not** pay yet, by construction: a serial verify costs five steps to accept one, so on `Hello` (0 %
acceptance) four tokens took 203 s against 63 s for three. A verify that reads the weights once for the whole block
is the kernel work of #83.

## What it would take to serve it

A token reads **7 GB** of active weights (5.1 GB of attention at 8 bits, 1.4 GB of shared experts at 4, 0.4 of
embedding and head) plus its 240 routed experts (2.4 GB at the file's 2.3 bpw). Everything resident would be
**~30 GB/s of read a token** — the machine moves 231 GB/s, so ~30 tok/s, *faster than Hy4*. The wall is the other
way round: 162.5 GB of backbone against 128 GB of GTT, and on an APU that memory is the host's.

| | bytes |
|---|---|
| non-expert weights | 6.5 GB (5.1 of it attention at fp8; 2.6 at 4 bits) |
| routed experts | 156 GB: 15 360 experts of 10.2 MB |
| Engram tables | 99.8 GB — a row lookup, ~3 KB a token: they stay on NVMe by design |
| KV at 256k, the release's design | ~0.65 GB (a 128-row ring a layer, plus 1280 values a position from the four source layers) |
| KV at 256k, this host graph | 10.7 GB (it keeps every layer's raw KV, which the real cache does not) |

So ~110 GB are available for 156 GB of experts: **70 % resident**, the rest streamed at ~2 GB/s. That is 2-3 tok/s of
decode — the regime Ornith-1.5-122B already runs in — and a prefill that streams the whole expert set per chunk
(~26 tok/s). Two ways out, both real work: a leaner expert format (~1.5 bpw to fit) or the kernels that make the
resident part fast enough to matter (#83, point 5).

## Gates on the checkpoint's own weights

One window layer, one compressed layer with its compressor and two-level indexer, and the Engram tables, against the
release's own modules on the bf16/fp8/fp4 checkpoint.

| Gate | What it pins | Result |
|---|---|---|
| layer 0 on the real weights | embedding, attention, MoE, block, all logits | cosine 0.99999999 |
| an isolated layer's attention | compressor, indexer, sparse attention over window + compressed KV | 0.99999994 |
| the Engram table | 4-bit rows against the checkpoint's fp8 | 0.9395 (layer 1), 0.9591 (layer 14) — the quantizer, not the graph |
| the Engram forward | rows, `wkv`, signed sqrt, sigmoid | rows exact, `kv` and `gate` 1.0000000 |
| the whole text graph | the tiny checkpoint, stage by stage | every stage ≥ 0.99696, `logits_all` 0.99937 |
| the hash and the image span | Engram addressing, the span the LLM sees, the splice into the embeddings | exact, bit-identical |
| the draft and the rollback | tokens, logits, confidence against `forward_spec`; append twice gives the same logits; the speculative loop emits the serial text | tokens exact, everything else > 0.999; bit-identical |

An image is a **span** of the prompt: the placeholder expands to `[START] ([IMAGE] * w + [NEW_LINE]) * h [END]`, the
tower's aligner fills the slots, and those positions take no part in an n-gram, get no Engram contribution and route
with the VL bias. The corn photo (450×308) is an 11×16-token span, 189 positions; the tower is 1.94 GB of f32 on the
host and runs in a second. A 39-token prompt with that image is 227 positions of prefill: 2628 s, 28 760 experts
read, 279.5 GB off the disk, one token generated.

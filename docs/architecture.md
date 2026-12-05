# Architecture

Malleus is a Rust host and hand-written HIP kernels, built for the long prompt. It targets two chips: **gfx1150**
(Strix Point, Radeon 890M, 16 CU) and **gfx1151** (Strix Halo, Radeon 8060S, 40 CU), which share memory between CPU
and GPU. Nothing here is generic: the kernels, the file formats and the memory plan are shaped by those two APUs.

## Weights and files

A `.malleus` file is a **GGUF v3 container** with architecture `malleus.<family>`. The formats:

- **MLS4**: 4-bit weights, randomized Hadamard rotation, group size 128, GPTQ-calibrated when built with
  `--mls4-from`. It is the default copy: decode and prefill both read it.
- **MLS8**: int8 per channel, an optional second copy for prompt processing (`--prefill-int8`), or a per-tensor
  choice (`--int8-attn`, `--hc-mls4`). Twice the file; decode unchanged.
- **MLS2**: 2-bit routed experts, opt-in (`--expert-mls2`, `--mls2-down`). It measured slower and less accurate, so
  it stays off; [Flash-Next](models/qwen38-flash-next.md#mls2-opt-in) has the numbers.
- **RowI4**: 4 bits a row, used by the DeepSeek Engram tables.

The file name says which copies it carries: `-mls4` is one, `-mls4-mls8` both. `malleus slim` rewrites a file
without its MLS8 copies. What each model carries is in [models](models/README.md).

## Kernels

Hand-written HIP, compiled **offline** by `build.rs` with `hipcc` (no GPU needed to build), for the targets in
`MALLEUS_GPU_TARGETS` (default `gfx1150;gfx1151`):

- GEMV for decode and grouped W8A8/W4A8 WMMA GEMMs for prefill, with the routed experts grouped by expert;
- chunked Gated DeltaNet and flash-decoding attention; the QSA indexer (score, select, gather);
- the hyper-connection mixers, the vision tower, the Engram lookup and the expert cache.

The per-architecture defaults switch with the machine: int4 expert prefill and the one-query-per-block gather are
gfx1151 defaults, gfx1150 keeps int8 experts and the per-query gather. The tiled indexer, the 12/12/8 select and
the 4-query selection groups are on for both (#225).

## Host

A single Rust binary (`malleus`); `unsafe` is confined to the HIP bindings; no Python at runtime (Python only in the
offline tools under `scripts/`). The scheduler keeps the sessions and the prompt cache, the memory plan sizes the
context and the working set before a load, and every setting is a flag and an environment variable
([environment](environment.md)).

## Security

`serve` and `run` never open a network connection. `list`, `pull` and `verify --remote` talk to huggingface.co over
HTTPS. The container is rootless and read-only.

## Model families

| Family | Graph | Models |
|---|---|---|
| `qwen4exp` / `qwen4_moe` | hyper-connections, PLE n-gram table, QSA indexer, hybrid DeltaNet/attention, MTP | Qwen4-35B-A3B, Qwen3.8-Flash-Next |
| `qwen3_5` | hybrid DeltaNet/full attention, 256 experts top-8 | Ornith-1.5-35B-A3B, Ornith-1.5-122B |
| `inkling2` | looped transformer, sliding window, relative bias | Inkling-2-Mini |
| `hy4` | gated MLA, latent MoE, Engram memories, DFly2 draft | Hy4-flash |
| `deepseek` | host graph, window + compressed layers, Engram tables | DeepSeek-V4.1-flash |

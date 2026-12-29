# Models

What Malleus carries, what each file costs, and where the numbers live. One page per model in this folder.
Numbers are single runs on the machine the page names, with the run-to-run noise of the [benchmarks
page](../benchmarks.md#machines) (~±8 %).

`on disk` is the `.malleus` file; `prefill copies` says whether it also carries the MLS8 weights for prompt
processing (twice the file, better prompts). **The name says which one it is**: `-mls4` is one copy,
`-mls4-mls8` both; never hide a second copy behind a name that does not say so. `-mlsb<n>` is a file whose routed
experts are stored in bands of 4, 3 and 2 bits, `<n>` bits a weight on average.

## Published

The files are on Hugging Face under `duckpage/`; the golden blobs are in `duckpage/malleus-golden`, and a model with a
run profile carries `malleus.json` next to its weights.

| Model | File | On disk | Hardware | Quantization | At depth (speed kept, recall) |
|---|---|---|---|---|---|
| [NemoChonk-Nano-95B-A7B](nemochonk-nano.md) — text + images, 1M native | `nemochonk-nano-95b-a7b-mls4-mls8.malleus` | 59.9 GB | gfx1150, gfx1151 | MXFP4 experts as released, MLS4 GPTQ + MLS8 prefill copy | 128K: prefill 74 %, decode 95 % of 8K, recall 6/6 at 135K (gfx1150); prefill 82 %, decode 96 %, at 384K prefill 57 %, decode 88 %, recall 9/9 to 297K (gfx1151) |
| | `nemochonk-nano-95b-a7b-mlsb3-mls8.malleus` | 50.4 GB | gfx90c (SIMD) | experts in bands of MXFP4 and MLS3, the rest as above | 32K: prefill 87 %, decode 96 % of 2K; recall 4/4 to 124K (gfx90c) |
| [Qwen4-35B-A3B](qwen4-35b-a3b.md) — text + images, 1M native | `qwen4-35b-a3b-mls4.malleus` | 42.2 GB | gfx1150, gfx1151 (1M on gfx1151), gfx90c (SIMD) | MLS4 GPTQ, mixers MLS4 + MLS8 prefill copy | 1M: prefill 48 %, decode 95 % of 8K; recall 4/4 at 1M (gfx1151) |
| [Qwen3.8-Flash-Next](qwen38-flash-next.md) — text, 512K | `qwen38-flash-next-mls4.malleus` | 124.6 GB | gfx1151 | MLS4 + MLS8 dense (prefill); MLS2 opt-in | 512K: prefill 81 % of 6K, decode 46-63 against 62 tok/s fresh; recall 10/10 at 512K (gfx1151) |
| [Inkling-2-Mini](inkling-2-mini.md) — text + images, 256K | `inkling-2-mini-mls4.malleus` | 15.43 GB | gfx1150, gfx1151 | MLS4 + MLS8 attention | 256K: decode 34 % of fresh (53 % at 128K); prefill 50 % from 32K to 128K; recall not measured (gfx1150) |
| [Hy4-flash](hy4-flash.md) — text + images, 1M | `hy4-flash-mls4-mls8-dense.malleus` | 121.9 GB | gfx1151 | MLS4 + MLS8 dense (prefill) | speed at depth not measured; recall at 1 037 046 tokens (gfx1151) |
| [Ornith-1.5-35B-A3B](ornith-15-35b-a3b.md) — text + images, 256K | `ornith-15-35b-a3b-mls4.malleus` | 20.3 GB | gfx1150, gfx1151 | MLS4 | 128K: prefill 20 %, decode 45 % of fresh; recall at 109K (gfx1150) |
| [Ornith-1.5-122B](ornith-15-122b.md) — text + images, 256K | `ornith-15-122b-mls4.malleus` | 66.8 GB | gfx1150, gfx1151 (expert cache) | MLS4 | not measured |
| [Qwen3.8-27B](qwen38-27b.md) — dense, text + images | `qwen38-27b-mls4.malleus` | 17.6 GB | gfx1150, gfx1151 | MLS4 | not measured |
| [Qwen3-Embedding-0.6B](qwen3-embedding-0.6b.md) — text embeddings, 32K native | `qwen3-embedding-0.6b-mls4.malleus` | 0.32 GB | the CPU, beside any GPU model | MLS4 RTN | not measured |

In production today: Inkling-2-Mini at `MALLEUS_CTX=131072` and Qwen3.8-Flash-Next at `MALLEUS_CTX=524288`, with
Ornith-1.5-35B-A3B served as the fallback.

## In development (`*.draft.md`)

A model whose file is **not published** on Hugging Face gets a `*.draft.md` page. Its numbers and its file names are
work in progress, not a download.

| Model | File | On disk | Hardware | Quantization |
|---|---|---|---|---|
| [Qwen3.6-35B-A3B](qwen36-35b-a3b.draft.md) | `qwen36-35b-a3b-mls4.malleus` | 54.8 GB | gfx1150, gfx1151 | MLS4 + MLS8 (both copies inside) |
| [Ornith-1.5-35B-A3B-DFlash](ornith-15-35b-a3b-dflash.draft.md) | `ornith-15-35b-a3b-dflash-mls4.malleus` | 0.2 GB | gfx1150, gfx1151 | MLS4 |
| [DeepSeek-V4.1-flash](deepseek-v41-flash.draft.md) | `deepseek-v41-flash-mls2.malleus` + `deepseek-v41-flash-engram.malleus` | 162.5 + 99.8 GB | host CPU, 128 GB | MLS2 + RowI4 |
| [Ling-3.0-flash](ling3-flash.draft.md) | — | — | unmeasured | MLS4 + MLS3 experts |
| [Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b.draft.md) | `muse-glimmer-1.5-30b-text-mls4.malleus` | 19.3 GB | gfx1150 (measured); gfx1151, gfx90c, CPU not measured | MLS4, text decoder only |

A variant documented inside a published page says whether it is published: Flash-Next's MLS2 file is not, and the page
says so. The Qwen3.6 file holds both copies under a `-mls4` name (`malleus slim` rewrites
it); the DFlash file is a speculative head; DeepSeek has no kernels yet and runs on the host CPU.

## Files and formats

- **MLS4**: 4-bit weights, randomized Hadamard rotation, group size 128, GPTQ-calibrated when the file was built
  with `--mls4-from`; the default copy, used by decode and prefill.
- **MLS8**: int8 per channel, an optional second copy for prompt processing (`--prefill-int8`) or a per-tensor
  choice (`--int8-attn`, `--hc-mls4`).
- **MLS2**: 2-bit routed experts, opt-in (`--expert-mls2`, `--mls2-down`); it measured slower and less accurate,
  so it stays off. [Flash-Next](qwen38-flash-next.md#mls2-opt-in) has the numbers.
- **MLS3**: 3-bit routed experts, the default only for [Ling-3.0-flash](ling3-flash.draft.md).
- **Banded experts (`mlsb<n>`)**: the most used experts of a layer at 4 bits, the others at 3 or 2, written by
  `malleus band`; [NemoChonk-Nano](nemochonk-nano.md#files) has one, for gfx90c.
- `malleus slim` rewrites a file without its MLS8 prefill copies; `malleus show`/`verify` say what a file is.

The engine side — kernels, host, security — is in [architecture](../architecture.md); the environment variables
that pick the copies at load time are in [environment](../environment.md#loading-and-memory).

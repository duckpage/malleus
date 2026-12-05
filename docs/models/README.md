# Models

What Malleus carries, what each file costs, and where the numbers live. One page per model in this folder.
Numbers are single runs on the machine the page names, with the run-to-run noise of the [benchmarks
page](../benchmarks.md#machines) (~±8 %).

`on disk` is the `.malleus` file; `prefill copies` says whether it also carries the MLS8 weights for prompt
processing (twice the file, better prompts). **The name says which one it is**: `-mls4` is one copy,
`-mls4-mls8` both; never hide a second copy behind a name that does not say so.

## Published

The files are on Hugging Face under `duckpage/`; the golden blobs are in `duckpage/malleus-golden`, and a model with a
run profile carries `malleus.json` next to its weights.

| Model | File | On disk | Prefill copies | Runs on |
|---|---|---|---|---|
| [Qwen4-35B-A3B](qwen4-35b-a3b.md) — text, 1M native | `qwen4-35b-a3b-mls4.malleus` | 41.9 GB | no | gfx1150, gfx1151 (1M on gfx1151) |
| [Qwen3.8-Flash-Next](qwen38-flash-next.md) — text, 512K | `qwen38-flash-next-mls4.malleus` | 124.6 GB | MLS8 dense | gfx1151 (MLS4, MLS2 opt-in) |
| [Inkling-2-Mini](inkling-2-mini.md) — text + images, 256K | `inkling-2-mini-mls4.malleus` | 15.43 GB | no | gfx1150, gfx1151 |
| [Hy4-flash](hy4-flash.md) — text + images, 1M | `hy4-flash-mls4-mls8-dense.malleus` | 121.9 GB | dense only | gfx1151 |
| [Ornith-1.5-35B-A3B](ornith-15-35b-a3b.md) — text + images, 256K | `ornith-15-35b-a3b-mls4.malleus` | 20.3 GB | no | gfx1150, gfx1151 |
| [Ornith-1.5-122B](ornith-15-122b.md) — text + images, 256K | `ornith-15-122b-mls4.malleus` | 66.8 GB | no | gfx1150, gfx1151 (expert cache) |
| [Qwen3.8-27B](qwen38-27b.md) — dense, text + images | `qwen38-27b-mls4.malleus` | 17.6 GB | no | gfx1150, gfx1151 |

In production today: Inkling-2-Mini at `MALLEUS_CTX=131072` and Qwen3.8-Flash-Next at `MALLEUS_CTX=524288`, with
Ornith-1.5-35B-A3B served as the fallback.

## In development (`*.draft.md`)

A model whose file is **not published** on Hugging Face gets a `*.draft.md` page. Its numbers and its file names are
work in progress, not a download.

| Model | File | On disk | Runs on | Notes |
|---|---|---|---|---|
| [Qwen3.6-35B-A3B](qwen36-35b-a3b.draft.md) | `qwen36-35b-a3b-mls4.malleus` | 54.8 GB | gfx1150, gfx1151 | holds both copies under a `-mls4` name; `slim` rewrites it |
| [Ornith-1.5-35B-A3B-DFlash](ornith-15-35b-a3b-dflash.draft.md) | `ornith-15-35b-a3b-dflash-mls4.malleus` | 0.2 GB | gfx1150, gfx1151 | a separate speculative head |
| [DeepSeek-V4.1-flash](deepseek-v41-flash.draft.md) | `deepseek-v41-flash-mls2.malleus` + `deepseek-v41-flash-engram.malleus` | 162.5 + 99.8 GB | host CPU, 128 GB | no kernels yet |
| [Ling-3.0-flash](ling3-flash.draft.md) | — | — | unmeasured | KDA + MLA, converted but not measured or published |

A variant documented inside a published page says whether it is published: Flash-Next's MLS2 file and Qwen4's GPTQ
build are not, and the pages say so.

`Runs on` names the APU, not the box: `gfx1150` is the 93.4 GiB development machine, while the production one has
48.7 GB of GTT. The files over ~50 GB need `gfx1151` or the development machine, unless the experts stay on NVMe.

## Files and formats

- **MLS4**: 4-bit weights, randomized Hadamard rotation, group size 128, GPTQ-calibrated when the file was built
  with `--mls4-from`; the default copy, used by decode and prefill.
- **MLS8**: int8 per channel, an optional second copy for prompt processing (`--prefill-int8`) or a per-tensor
  choice (`--int8-attn`, `--hc-mls4`).
- **MLS2**: 2-bit routed experts, opt-in (`--expert-mls2`, `--mls2-down`); it measured slower and less accurate,
  so it stays off. [Flash-Next](qwen38-flash-next.md#mls2-opt-in) has the numbers.
- **MLS3**: 3-bit routed experts, the default only for [Ling-3.0-flash](ling3-flash.draft.md).
- `malleus slim` rewrites a file without its MLS8 prefill copies; `malleus show`/`verify` say what a file is.

The engine side — kernels, host, security — is in [architecture](../architecture.md); the environment variables
that pick the copies at load time are in [environment](../environment.md#loading-and-memory).

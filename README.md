# Malleus

![Malleus, forged for local AI](https://raw.githubusercontent.com/duckpage/duckpage-brand/refs/heads/main/brands/malleus/logo/svg/cover/cover-dark.svg)

<div align="center">

[🤗 Hugging Face](https://huggingface.co/duckpage) / [🌐 duckpage.dev](https://www.duckpage.dev)

</div>

**Malleus** is DuckPage's open-source LLM inference engine for AMD RDNA 3.5 APUs (**gfx1150** Strix Point, **gfx1151**
Strix Halo): a Rust host and hand-written HIP kernels, built for one objective — **context windows of 256K and up**,
where the prefill dominates and a general engine pays the most, **with as little slowdown as the context grows** as
the kernels can give: every model page says how much prefill and decode speed, and how much recall, a model keeps at
depth. It runs on hardware people already own, with no data
leaving the machine; it is the engine we run in production and public as proof of the work, and its host, kernels and
weight formats come from public sources.

**Models:** Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling-2-Mini, Hy4-flash and Ornith-1.5; files, sizes and numbers
are in [docs/models](docs/models/README.md).

**At 256K, the prefill is the difference.** On an APU the weights and the context share 96–128 GB with the CPU, so
a 1M-token model fits on one machine. On Ornith-1.5-35B-A3B Malleus is **2.1x faster than llama.cpp fresh and 2.8x
at 131K** (196 against 69 tok/s) — 4.5 minutes for 110K tokens instead of 12.7. Decode is at parity, MTP goes past
it, and quality sits at `Q4_K_M`.

## Status

| | |
|---|---|
| Models | Eleven carried, seven published: [one page each](docs/models/README.md) |
| Best measured | Qwen4-35B-A3B **942 tok/s** at 1M, Qwen3.8-Flash-Next **1258 tok/s** at 512K, Ornith-1.5-35B-A3B **2.83x** llama.cpp at 131K |
| Hardware | AMD RDNA 3.5 APUs (gfx1150, gfx1151); Vega APUs (gfx90c, Ryzen 5000U) on SIMD kernels, Qwen4 measured; a CPU backend is in development |
| API | OpenAI Chat Completions + Anthropic Messages, streaming, tool calls, `logprobs`, image input, one port |
| Speculative decoding | MTP head + chained drafts, verified in one pass |

The numbers, with the machine and the method, are on each [model page](docs/models/README.md).

## Quick start

Requirements: Linux x86_64 with the `amdgpu` driver (`/dev/kfd` and a render node the user can open), glibc 2.34
or later (Ubuntu 22.04, Fedora 35 and later), and a GTT limit large enough for the model. No container runtime: the
release carries the ROCm runtime it was built against.

```sh
# install for this user: ~/.local/lib/malleus/<version>, `malleus` in ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/duckpage/malleus/main/deploy/install.sh | sh

# fetch a model from the duckpage channel: pinned revision, sha256 checked, resumable
malleus pull inkling-2-mini-mls4

# run a prompt
malleus run --model inkling-2-mini-mls4 --prompt "Hello!"

# serve the models directory as a systemd user service on 127.0.0.1:8090
malleus service install
malleus health
```

Converting an upstream bf16 model:

```sh
# one 4-bit copy, the faster file
malleus convert --model /models/Qwen3.8-27B --out /models/qwen38-27b-mls4.malleus

# with an 8-bit copy of the weights for prompt processing: twice the file, better prompts
malleus convert --model /models/Qwen3.8-27B --out /models/qwen38-27b-mls4-mls8.malleus --prefill-int8
```

The model directory, `pull`/`show`/`verify`/`remove`, the service, the run profile and the API surfaces are in
[serving](docs/serving.md). The container image is `ghcr.io/duckpage/malleus`; a Podman quadlet and a Compose file
are in [deploy/](deploy/), and building from source goes through `scripts/dev.sh` ([AGENTS.md](AGENTS.md#build)).

## Documentation

| | |
|---|---|
| [Architecture](docs/architecture.md) | formats, kernels, host, security, model families |
| [Serving](docs/serving.md) | model directory, pull, run profile, API surfaces |
| [Environment](docs/environment.md) | every setting, as a flag and as a variable |
| [Benchmarks](docs/benchmarks.md) | the machines, the noise, the commands that produce the numbers |
| [Quality gates](docs/quality.md) | the gates that keep the numbers and the output honest |
| [Models](docs/models/README.md) | one page per model, with its files, numbers and open items |

Contributions follow [CONTRIBUTING.md](CONTRIBUTING.md): an issue, a branch, a pull request.

## License

**Apache License 2.0** ([LICENSE](LICENSE)): use it, modify it, ship it in your product, closed or open, as long as
you keep the [NOTICE](NOTICE) and the attribution notices — no CLA, no copyleft, and a patent grant on top. The code
is not the moat: the tuning and the operations are.

| | |
|---|---|
| Code | Apache License 2.0 — [LICENSE](LICENSE) |
| Attribution and third parties | [NOTICE](NOTICE), [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) |
| Names and logo | not licensed with the code — [TRADEMARKS.md](TRADEMARKS.md) |
| Contributions | Apache-2.0, signed off (`git commit -s`, [DCO](DCO)) — [CONTRIBUTING.md](CONTRIBUTING.md) |
| Model weights | keep the license of their original model |

The software is provided **"as is"**, without warranty of any kind, express or implied, and without liability for any
damages arising from its use — see the [Apache-2.0](LICENSE) *Disclaimer of Warranty* and *Limitation of Liability*
(sections 7 and 8). The converted model weights keep the license of their original models and are not ours to
warrant.

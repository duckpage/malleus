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
leaving the machine; it is the engine we run in production, the default model server of
[Famulus](#famulus), our framework for local AI agents, and public as proof of the work, and its host, kernels and
weight formats come from public sources.

**Models:** NemoChonk-Nano-95B-A7B, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling-2-Mini and Hy4-flash; files, sizes and numbers
are in [docs/models](docs/models/README.md).

**At 256K, the prefill is the difference.** On an APU the weights and the context share 96–128 GB with the CPU, so
a 1M-token model fits on one machine. On Ornith-1.5-35B-A3B Malleus is **2.1x faster than llama.cpp fresh and 2.8x
at 131K** (196 against 69 tok/s) — 4.5 minutes for 110K tokens instead of 12.7. Decode is at parity, MTP goes past
it, and quality sits at `Q4_K_M`.

<a id="famulus"></a>

> [!TIP]
> <img src="https://raw.githubusercontent.com/duckpage/duckpage-brand/refs/heads/main/brands/famulus/logo/svg/icon/icon.svg" alt="Famulus" width="56" height="56" align="left">
>
> **Famulus: local AI agents, built for Malleus.** DuckPage's open-source framework for agents that work on your own
> machines: it takes the incoming work (an email, a webhook, a chat message), hands it to an agent with a real
> workspace, and lets a person watch every run. Modules add email, chat and Odoo; Malleus is its default model server.
>
> **[github.com/duckpage/famulus →](https://github.com/duckpage/famulus)**

## Status

| | |
|---|---|
| Models | Eleven carried, seven published: [one page each](docs/models/README.md) |
| Best measured | NemoChonk-Nano-95B-A7B **1124 tok/s** prefill at 128K (82 % of 8K) and **787 tok/s** at 384K on gfx1151, Qwen3.8-Flash-Next **1258 tok/s** at 512K, Ornith-1.5-35B-A3B **2.83x** llama.cpp at 131K |
| Hardware | AMD RDNA 3.5 APUs (gfx1150, gfx1151); Vega APUs (gfx90c, Ryzen 5000U) on SIMD kernels; the CPU (`--device cpu`, aarch64 and x86-64 measured). Qwen4 runs on all of them |
| API | OpenAI Chat Completions + Anthropic Messages, streaming, tool calls, `logprobs`, image input, one port |
| Speculative decoding | MTP head + chained drafts, verified in one pass |

The numbers, with the machine and the method, are on each [model page](docs/models/README.md).

## How we test quality

A 4-bit file is worth running only if it still does the work, so every published file is measured against **the
bf16 checkpoint of the same weights**, at two levels:

- **Token by token** (`golden`, `eval`): the same prompts through our file and through a bf16 reference, compared by
  KL divergence, argmax and top-1 at every position. It says how far the file drifted.
- **On real work** (`task_compare`, `session_replay`): the same coding tasks with unit tests, and the same agent
  turns, several answers each, on our file and on the bf16 checkpoint served elsewhere (pinned to bf16, no
  fallback), scored by a checker and not by eye. It says whether the drift costs anything, and when both fail, the
  limit is the model's and not the quantization's.

The second level is the one that decides: a model goes public only after its file has been compared with bf16 on
real tasks, and its Hugging Face card carries the result. The rule, the gates and the commands are in
[quality](docs/quality.md#against-bf16).

## Quick start

Requirements: Linux x86_64 with the `amdgpu` driver (`/dev/kfd` and a render node the user can open), glibc 2.34
or later (Ubuntu 22.04, Fedora 35 and later), and a GTT limit large enough for the model. No container runtime: the
release carries the ROCm runtime it was built against.

```sh
# install for this user: ~/.local/lib/malleus/<version>, `malleus` in ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/duckpage/malleus/main/deploy/install.sh | sh

# the models the duckpage channel publishes (name, size, date) and the ones already here
malleus list

# fetch one of them: pinned revision, sha256 checked, resumable
malleus pull inkling-2-mini-mls4

# run a prompt
malleus run --model inkling-2-mini-mls4 --prompt "Hello!"

# serve the models directory as a systemd user service on 127.0.0.1:8090
malleus service install
malleus health
```

Everything else, from the service's settings to the API, is in [serving](docs/serving.md). The container image
(`ghcr.io/duckpage/malleus`) is an optional alternative to the installer:
[with a container](docs/serving.md#with-a-container). Converting an upstream model is in
[serving](docs/serving.md#converting-a-model).

## Documentation

| | |
|---|---|
| [Architecture](docs/architecture.md) | formats, kernels, host, security, model families |
| [Serving](docs/serving.md) | install, service, container, model directory, pull, convert, run profile, API surfaces |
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

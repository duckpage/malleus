# Malleus

![Malleus, forged for local AI](https://raw.githubusercontent.com/duckpage/duckpage-brand/refs/heads/main/brands/malleus/logo/svg/cover/cover-dark.svg)

<div align="center">

[🤗 Hugging Face](https://huggingface.co/duckpage) / [🌐 duckpage.dev](https://www.duckpage.dev)

</div>

**Malleus** is DuckPage's open-source LLM inference engine. Today it targets AMD RDNA 3.5 APUs — **gfx1150**
(Strix Point) and **gfx1151** (Strix Halo) — with a Rust host and hand-written HIP kernels, built for one thing: the
long prompt. Other GPUs are in progress.

We put AI on the machines people already own — your computer, your server, your data, nothing sent outside: no
third-party cloud, no sharing, the control stays with you. It is the engine we run in production, and it is public
because it is the concrete proof of the work.

**Models:** Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling-2-Mini, Hy4-flash and Ornith-1.5; the files, their sizes and
their numbers are in [docs/models](docs/models/README.md).

**The advantage today is prompt processing.** Strix APUs share 96–128 GB of memory with the GPU — cheap capacity for
large models at the bandwidth of a laptop — so a long prompt is the case general engines serve worst. On
Ornith-1.5-35B-A3B, Malleus prefills **2.1x faster than llama.cpp in a fresh session and 2.8x at 131 072 tokens**
(196 against 69 tok/s), so a 110 000-token prompt costs 4.5 minutes instead of 12.7. Decode is at parity — at 4 bits
a step reads every weight it touches — and quality sits where llama.cpp's `Q4_K_M` sits; the MTP head is how we go
past parity. If the prompts are short, any good engine will do; this one is for the long ones.

Nothing here is generic: every kernel targets those two chips, the model files are quantized for their memory
hierarchy, and the prefill chunking, the KV and indexer budgets, the MTP head and the expert cache keep a long
context alive on one APU. The engine is readable and auditable: Rust host, HIP kernels, written only from public
sources, with no code, kernels or weight formats from any closed engine.

## Status

| | |
|---|---|
| Models | Eleven models carried, one page each: [docs/models](docs/models/README.md) |
| Hardware | gfx1150 (development and production), gfx1151 (supported); other GPUs in progress |
| API | OpenAI Chat Completions + Anthropic Messages, streaming, tool calls, `logprobs`, image input, one port |
| Speculative decoding | MTP head + chained drafts, verified in one pass |

### Where it stands

The numbers, with the machine and the method, are on each model page:

- **Qwen4-35B-A3B** — native 1M: prefill 942 tok/s at 1M, decode 43.1 serial and 80.1 with three MTP drafts on a code prompt,
  needle 4/4 at 543K and 1 028 200 tokens. [page](docs/models/qwen4-35b-a3b.md)
- **Qwen3.8-Flash-Next** — the 512K production window: 1258 tok/s prefill at 512K, 46-63 tok/s decode, needle 10/10
  at both windows, `golden` 20/21 and 93.41 % argmax. [page](docs/models/qwen38-flash-next.md)
- **Ornith-1.5-35B-A3B** — 2.83x llama.cpp at 131K and a 110K prompt in 4.5 minutes against 12.7.
  [page](docs/models/ornith-15-35b-a3b.md)

## Quick start

Requirements: a Linux host with the `amdgpu` driver, `/dev/kfd` and the GPU render node, and a GTT limit large
enough for the model.

```sh
# build the dev container (Podman or Docker)
podman build -f deploy/Containerfile --target runtime \
  --build-arg MALLEUS_GPU_TARGETS="gfx1150;gfx1151" -t malleus:dev .

# convert an upstream bf16 model to a .malleus file: one 4-bit copy, the faster file
malleus convert --model /models/Qwen3.8-27B --out /models/qwen38-27b-mls4.malleus

# the same with an 8-bit copy of the weights for prompt processing: twice the file, better prompts
malleus convert --model /models/Qwen3.8-27B --out /models/qwen38-27b-mls4-mls8.malleus --prefill-int8

# run a prompt
malleus run --model qwen38-27b-mls4.malleus --prompt "Hello!"

# serve every .malleus file in a directory: /v1/models lists them and each request chooses with "model"
malleus serve --models-dir /models

# fetch a model from the duckpage channel: pinned revision, sha256 checked, resumable
malleus pull inkling-2-mini-mls4
```

The model directory, `pull`/`show`/`verify`/`remove`, the run profile and the API surfaces are in
[serving](docs/serving.md). A Podman quadlet and a Compose file are in [deploy/](deploy/).

## Documentation

| | |
|---|---|
| [Architecture](docs/architecture.md) | formats, kernels, host, security, model families |
| [Serving](docs/serving.md) | model directory, pull, run profile, API surfaces |
| [Environment](docs/environment.md) | every setting, as a flag and as a variable |
| [Benchmarks](docs/benchmarks.md) | the machines, the noise, the commands that produce the numbers |
| [Quality gates](docs/quality.md) | the gates that keep the numbers and the output honest |
| [Models](docs/models/README.md) | one page per model, with its files, numbers and open items |

**Everything in the repository is in English** — code, comments, commit messages, issues, these docs. Engineering
notes and plans are not kept here: what must not be lost goes into the issue that motivated it. How to contribute —
build, workflow, the rules for changes — is in [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md): every
change goes through an issue, a dedicated branch and a pull request.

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

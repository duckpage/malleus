# Serving

## The model directory

Every command uses **one directory**: `--dir`, else `MALLEUS_MODELS_DIR`, else `$XDG_DATA_HOME/malleus/models`
(`~/.local/share/malleus/models`; `%LOCALAPPDATA%\malleus\models` on Windows). `serve` reads it, `pull` writes into it, and a `.malleus` copied in by hand is a
model like the others. With `--models-dir`, **one model stays resident at a time**: a request for another model
unloads the current one and loads the new one on the GPU thread, so its first request pays the load and starts with
an empty prompt cache. The tokenizer and EOS ids follow the selected model; context length and tuning stay
server-wide. Without `MALLEUS_DEFAULT_MODEL`, a request that omits `model` uses the only model, and is refused when
there are several.

```sh
malleus list                            # what the duckpage channel publishes and what is on disk
malleus pull inkling-2-mini-mls4        # pinned revision, <file>.part, sha256 check, then moved into place
malleus pull qwen4-35b-a3b              # the model name finds its repo, duckpage/qwen4-35b-a3b-malleus
malleus pull hy4-flash/hy4-flash-mls423 # one file of a model whose repo holds several
malleus show inkling-2-mini-mls4        # what is this file
malleus verify --remote                 # is it the one the channel published
malleus remove inkling-2-mini-mls4      # delete it again
malleus prune                           # drop the .part files an interrupted pull left behind
```

A model's repo on the channel holds every file of that model (MLS4, MLS2, banded); a file keeps its own name in the
models directory. `pull <model>` takes the repo's only file and lists them when there are several; a file's name
alone also works, and a renamed repo is followed. A pulled file carries a sidecar `<file>.json` with the repo, revision, sha256 and date; `list` calls it `managed`,
and a file without one is `local`. `remove` only deletes inside the models directory, asks before deleting a file it
did not pull, and refuses a model a running `serve` or `run` has open (the lock is a `flock`, so it does not work
across a network mount).

Per [AGENTS.md](../AGENTS.md), pull onto the big disk and let a release move the one model production needs onto the
fast one: `pull` inside the production container is not the workflow.

## Install

`deploy/install.sh` installs a release for the current user: the tarball attached to each GitHub release
(`malleus-<version>-linux-x86_64.tar.xz`, checked against its `.sha256`) holds the same binary and ROCm libraries as
the image. It unpacks to `~/.local/lib/malleus/<version>`, points `~/.local/lib/malleus/current` and
`~/.local/bin/malleus` at it and keeps the previous release; `MALLEUS_VERSION` and `MALLEUS_PREFIX` choose another
release or place. Running it again upgrades.

`malleus service install` writes a systemd user unit that runs `malleus serve`, enables and starts it:

| file | content |
|---|---|
| `~/.config/systemd/user/malleus.service` | the unit, rewritten by every install so it follows `~/.local/bin/malleus` |
| `~/.config/malleus/malleus.env` | the settings (mode 600): models directory, host, port, key; kept across installs unless `--force` |

It listens on `127.0.0.1` without a key; `--host 0.0.0.0` makes it reachable from the network and then writes a
random `MALLEUS_API_KEY` unless `--api-key` gives one. Any variable of [environment](environment.md) goes in the env
file, applied by `systemctl --user restart malleus`. The unit runs while the user is logged in, at boot after
`sudo loginctl enable-linger $USER`; the maintenance marker of `scripts/maintenance.sh` holds it like the quadlet.
`malleus service uninstall` stops and removes the unit (`--purge` the env file too); the models stay. `--name`
installs another instance (`<name>.service`, `<name>.env`, its own `--port`). Neither command touches a unit of
that name it did not write: on a host where the quadlet already provides `malleus.service`, install refuses.

## With a container

Optional: the image `ghcr.io/duckpage/malleus:<version>` (also `:<major>.<minor>` and `:latest`) carries the same
binary and libraries as the tarball, built from the same tag. It needs the GPU devices and the models directory:

```sh
podman run -d --name malleus --device /dev/kfd --device /dev/dri/renderD128 --group-add keep-groups \
  -v ~/.local/share/malleus/models:/models:ro -e MALLEUS_MODELS_DIR=/models -p 8090:8090 \
  ghcr.io/duckpage/malleus:latest
```

Use the render node of your AMD GPU (`ls -l /dev/dri/by-path/`). A Podman quadlet (hardened, read-only, no egress)
and a Compose file are in [deploy/](../deploy/); the settings are in [environment](environment.md). Building the
image or the binary from source goes through `scripts/dev.sh` ([AGENTS.md](../AGENTS.md#build)).

### Stopping

SIGTERM (`podman stop`, `systemctl stop`) and Ctrl-C work from the start of the process, model load included. The
requests in flight are not finished: they end with an error, or with a closed connection when the GPU is in a long
prompt step. Then the model is freed and the process exits with 0, after 8 seconds at most: podman kills at 10.

## Converting a model

`convert` turns an upstream bf16 safetensors directory into a `.malleus` file:

```sh
# one 4-bit copy, the faster file
malleus convert --model /models/Qwen3.8-27B --out /models/qwen38-27b-mls4.malleus

# with an 8-bit copy of the weights for prompt processing: twice the file, better prompts
malleus convert --model /models/Qwen3.8-27B --out /models/qwen38-27b-mls4-mls8.malleus --prefill-int8
```

## Embeddings

`MALLEUS_EMBED_MODEL=<id>` serves one embedding model of the models directory on `POST /v1/embeddings`
([Qwen3-Embedding-0.6B](models/qwen3-embedding-0.6b.md) is the one carried). It runs on the CPU with its own
threads and stays resident beside the chat model: a search neither unloads the chat model nor waits behind it. A
directory with only an embedding model gives a server that answers embeddings alone.

- `input` is a string, an array of strings, an array of token ids or an array of those, up to 2048 in a request.
- `encoding_format` is `float` or `base64`. `dimensions` keeps the first N values and normalizes again.
- Vectors are L2-normalized. An input past `MALLEUS_EMBED_CTX` is a `400` that names the limit, never cut.
- Qwen3-Embedding wants an instruction before a **query**, and nothing before a passage. The server adds nothing: send
  `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:<text>`.
- `/v1/models` and `/models` list it with `"type": "embedding"` and its `dimensions`.

`malleus convert` writes it in MLS4; `--embedding-bf16` keeps the original weights, in about four times the memory.

## Run profile

A model's repo can publish `malleus.json` next to the weights: the settings measured for that model, one section per
GPU target (for example `{"gfx1150": {"MALLEUS_SPEC_DRAFTS": "1"}, "gfx1151": {"MALLEUS_SPEC_DRAFTS": "2",
"MALLEUS_MOE_W4A4": "0"}}`). `pull` stores it in the sidecar at the weights' revision, and `serve`, `run` and `bench`
apply the section of the GPU they run on as defaults; any variable already set takes precedence and the start-up log
prints each one. A profile may only set tuning knobs, and nothing is fetched at run time. `MALLEUS_CTX=auto` sizes
the context to the memory: the largest the pre-flight accepts with a 5 % margin, up to the default model's native
window.

## API

The same port serves two surfaces. Under `/v1` it is OpenAI- and Anthropic-compatible (`/v1/models`,
`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages`, `/v1/messages/count_tokens`). At the root it serves the
router shape that model-management clients speak:

| Endpoint | What it answers |
|---|---|
| `GET /models` | The catalog with `status.value` (`loaded` / `loading` / `unloaded` / `failed`), `source`, `meta.n_ctx` and the input modalities, so a client knows what it can use and what it may load. |
| `GET /props?model=<id>` | The model's chat template (a template with `enable_thinking` is how a client learns the model takes a reasoning flag) and `models_autoload: false`: an unloaded model is never routed to implicitly. |
| `POST /models/load` | `{"model": id}`. Answers at once and the entry goes `loading` → `loaded`: a model this size takes ~30 s to a minute, far longer than a client keeps a request open. |
| `POST /models/unload` | `{"model": id}`. Queued behind the request in flight, so a generation is never cut; the entry then reads `unloaded` and the device memory is back. |
| `GET /models/sse` | The load and unload transitions as server-sent `model_status` frames, from the subscription on. |
| `POST /models` | A download request: `501`, because the engine serves files converted on disk and makes no outbound connections. |

The reasoning of earlier turns is sent back as the client sends it, with one rule (#340): a verbatim repeat of 2 KB
or more inside it is cut to its first copy. Which turns keep their reasoning is the template's call: a request's
`chat_template_kwargs.preserve_thinking` reaches it as it is. The engine does not drop past reasoning on its own,
because on Qwen4 the dropped turns render as empty think blocks and the model learns from them to stop reasoning.

A reasoning written in a `<think>` block can carry a sequence-repeat penalty (#341): `dry_multiplier` (0 off),
`dry_base` (1.75) and `dry_allowed_length` (32 tokens) in the request, or `MALLEUS_DRY_*` for every request. It applies
only while the reasoning is open and matches only against that reasoning, so a loop of any period is broken while an
answer or an edit that repeats what it read is not touched.

A reasoning budget caps the reasoning, not the answer: `reasoning.max_tokens` (OpenAI style),
`thinking.budget_tokens` (Anthropic style), or the top-level field a coding agent sends to an OpenAI-compatible
server, `thinking_token_budget`, `thinking_budget` or `thinking_budget_tokens` (#349; a negative value is no budget). When the reasoning is still open at the budget, the engine closes it and
the model answers with the tokens left of `max_tokens`, instead of ending with no answer (#317).

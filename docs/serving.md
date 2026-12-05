# Serving

## The model directory

Every command uses **one directory**: `--dir`, else `MALLEUS_MODELS_DIR`, else `$XDG_DATA_HOME/malleus/models`
(`~/.local/share/malleus/models`). `serve` reads it, `pull` writes into it, and a `.malleus` copied in by hand is a
model like the others. With `--models-dir`, **one model stays resident at a time**: a request for another model
unloads the current one and loads the new one on the GPU thread, so its first request pays the load and starts with
an empty prompt cache. The tokenizer and EOS ids follow the selected model; context length and tuning stay
server-wide. Without `MALLEUS_DEFAULT_MODEL`, a request that omits `model` uses the only model, and is refused when
there are several.

```sh
malleus list                            # what the duckpage channel publishes and what is on disk
malleus pull inkling-2-mini-mls4        # pinned revision, <file>.part, sha256 check, then moved into place
malleus show inkling-2-mini-mls4        # what is this file
malleus verify --remote                 # is it the one the channel published
malleus remove inkling-2-mini-mls4      # delete it again
malleus prune                           # drop the .part files an interrupted pull left behind
```

A pulled file carries a sidecar `<file>.json` with the repo, revision, sha256 and date; `list` calls it `managed`,
and a file without one is `local`. `remove` only deletes inside the models directory, asks before deleting a file it
did not pull, and refuses a model a running `serve` or `run` has open (the lock is a `flock`, so it does not work
across a network mount).

Per [AGENTS.md](../AGENTS.md), pull onto the big disk and let a release move the one model production needs onto the
fast one: `pull` inside the production container is not the workflow.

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
`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`). At the root it serves the
router shape that model-management clients speak:

| Endpoint | What it answers |
|---|---|
| `GET /models` | The catalog with `status.value` (`loaded` / `loading` / `unloaded` / `failed`), `source`, `meta.n_ctx` and the input modalities, so a client knows what it can use and what it may load. |
| `GET /props?model=<id>` | The model's chat template (a template with `enable_thinking` is how a client learns the model takes a reasoning flag) and `models_autoload: false`: an unloaded model is never routed to implicitly. |
| `POST /models/load` | `{"model": id}`. Answers at once and the entry goes `loading` → `loaded`: a model this size takes ~30 s to a minute, far longer than a client keeps a request open. |
| `POST /models/unload` | `{"model": id}`. Queued behind the request in flight, so a generation is never cut; the entry then reads `unloaded` and the device memory is back. |
| `GET /models/sse` | The load and unload transitions as server-sent `model_status` frames, from the subscription on. |
| `POST /models` | A download request: `501`, because the engine serves files converted on disk and makes no outbound connections. |

Use the render node of your AMD GPU (`ls -l /dev/dri/by-path/`). A Podman quadlet and a Compose file are in
[deploy/](../deploy/). The settings are in [environment](environment.md).

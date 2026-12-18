# Quality gates

Every claim in the docs that touches output quality or the speculative draft has a gate that fails when it regresses.
They run on both architectures; the golden blobs are published next to the model files (see
[benchmarks](benchmarks.md#how-these-numbers-are-produced)).

| Gate | What it checks | Command |
|---|---|---|
| `golden` | Last-token distribution against the bf16 reference: KL, argmax and top-1 over every golden prompt. Short prompts only (the longest entry is 4 500 tokens, below the sparse-attention threshold). | `malleus golden --model <file> --golden <golden.json> --blobs <dir>` |
| `golden-long` | An 11 000-token QSA prompt against a layer-by-layer bf16 reference: the sparse path the short golden never reaches. | `bench/golden-long.sh` (blob generated once with `scripts/ref_layerwise.py --long 11000 --attn eager`) |
| `idx-recall` | Retrieval: a fact planted in a 16K/32K/256K token stream must survive the indexer selection in the question rows, checking the `idx_select` bitsets per layer. | `bench/idx-recall.sh` |
| `spec-exact` | The speculative verify is bit-identical to the serial step: every verified row and every committed token at temperature 0. Drafts may propose; they may not change the text. | `malleus spec-exact` |
| `eval` | KL, top-1 and accuracy over **every** position of the prompt against the bf16 top-k blobs, chunked prefill. | `malleus eval --model <file> --set <set.json> --blobs <dir>` |
| `kernel-test` | On-GPU numerical tests of the pipeline kernels with a seeded random input (Hadamard/MLS paths), independent of any model. | `malleus kernel-test` |
| `attn_equiv` | End-to-end smoke: default vs alternate gather shape on a prompt long enough to engage the gather; catches crashes, wrong-kernel picks and gross drift (read the text diff as a smoke test only). | `bench/attn_equiv.sh [repetitions]` |
| `quality_api` | Scores any OpenAI-compatible HTTP engine on the same golden prompts and reference, via `max_tokens: 1` + `top_logprobs`. | `bench/quality_api.py <url> --golden <golden.json> --tokenizer <tokenizer.json>` |
| `session_replay` | Before a release: an agent turn that went wrong, replayed N times on our file and on the bf16 checkpoint served elsewhere, scoring the next tool call with a regex. Tells the quantization from the model. 40-hex tokens and auth headers are scrubbed; a `--secret-file` value left in the request blocks the send. | `bench/session_replay.py <session.jsonl> --cut <entry> --expect <regex> --arm <json> --arm <json>` |
| `task_compare` | Before a release: the same tasks on our file and on the bf16 checkpoint, N answers each, scored by a checker per task. `code-set.jsonl` holds 12 coding tasks with unit tests (edge cases, time limits). | `bench/task_compare.py run --arm <json> --set bench/code-set.jsonl --n 3 --think --out <file>`, then `score` |
| `needle` | Long-context recall over HTTP, on any engine: a unique fact at 1/3 or 2/3 of a long filler, question in English, fresh nonce. | `bench/needle.py <url> --api-key K --filler <text> --chars 32000,131000,520000 --pos 0.5` |

## Against bf16

Every published file (a new model, a new conversion, a new calibration) is compared with the cloud model of the
**same** weights at fp8 or above, bf16 where a provider serves it. The task level is required, the token level
recommended:

| Level | Gates | Reference | What it answers |
|---|---|---|---|
| Tokens | `golden`, and `eval` where its blobs exist | bf16 logits from `scripts/golden.py`, or `scripts/ref_layerwise.py` when the model does not fit | how far the file drifted |
| Tasks | `task_compare` on `bench/code-set.jsonl` (`--n 3 --think`), or an agent task from `bench/agent/`; `session_replay` when a failed session is on record | the bf16 checkpoint served by a provider pinned to bf16 with no fallback (`"provider": {"quantizations": ["bf16"], "allow_fallbacks": false}`); when no provider serves bf16, fp8 (never below), pinned the same way | whether the drift costs work, and whose limit a failure is |

- **The task level decides the publication** (#357). A file goes public on Hugging Face after at least one test on
  real tasks, on one platform: `task_compare` on `bench/code-set.jsonl`, or an agent task from `bench/agent/`
  (#345). The reference is the cloud model at fp8 or above, bf16 when a provider serves it, named on the card. The
  token level is the diagnosis and the regression gate for engine changes, not the verdict on a file; the other
  platforms are measured after the publication when they need the download.
- The **Hugging Face model card** carries the task comparison: the task set, the answers per task, the settings
  (sampling, token limit, thinking), the scores of both arms with the kind of failure, the date, the engine
  version and the machine.
- Both arms run with the same sampling, the same token limit and the same thinking setting.
- Read the failures, not only the total: a reply cut at the token limit is not wrong code, and a failure both arms
  share is the model's.
- The model page carries both levels with the date, the engine version, the file, the flags and the machine; the
  answers and the discussion go into the issue.
- Weights that differ from the base model (a merged adapter, a fine-tune) get their own reference: the golden blobs
  are regenerated from that bf16, never borrowed from the base model.
- With no bf16 endpoint for the weights, the page says the task level is "not measured", and why.

## Notes

`golden` and `eval` compare against the bf16 checkpoint, so their blobs must be re-generated when a model
changes. `quality_api` needs an engine that already supports `top_logprobs` (not ours yet). A gate that is red on a
claim that was never tested is not a regression: `golden-long` at 11K covers the gather threshold, and recall beyond
32K is covered by `idx-recall` up to 256K.

`golden/<model>/` holds the prompts, the ids and the vision fixtures; the logits come from the Hub:

```sh
hf download duckpage/malleus-golden --local-dir /srv/models/malleus-golden
malleus golden --model <model>.malleus \
  --golden golden/<model>/golden.json --blobs /srv/models/malleus-golden/golden/<model>
```

For changes to the decode kernels, the verify or the rollback, `malleus spec-exact` is the gate that matters: every
row of a speculative verify, and every token committed through the speculative loop, must stay bit-identical to the
serial step.

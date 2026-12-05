# Qwen3.8-Flash-Next

**Hardware:** gfx1151.
**Quantization:** MLS4 with MLS8 dense prefill copies; an MLS2 file (routed gate/up at 2 bits) is opt-in and not published.

The production model since 2026-11-28, served at **`MALLEUS_CTX=524288`**. Text only. 124.6 GB of file: 73.5 GB of
weights on the device and a 49 GiB n-gram table read by row from the file, never warmed (it would evict itself out
of the 8 GiB reserved for it).

Run profile: chunk 8192, MTP drafts and prompt lookup on (the defaults), 8 prompt snapshots. The rotation is the
session's (PR #164): a request whose bound (`prompt + max_tokens`) fits the checkpoint's 262 144 positions runs on
its native frequencies, bit-identical to the 262 144 configuration, and only a request that declares more gets YaRN
x2. Most traffic is short, and that is what makes the window affordable.

## Memory

103.6 GiB planned of 117.1 available: 67.1 weights + 20.0 state (39 KiB a position) + 8.4 working set (8192-token
chunk) + 8.0 left to the table's page cache; **95.9 GiB live** after the warm-up. During a 524 129-token fill
`MemAvailable` never fell below 124.8 GiB and the process was not killed. A 16 384 chunk would ask 110 GiB, and the
live figure has run above the estimate on this host before (#8), so 8192 is the ceiling.

## Speed

| | prefill | decode |
|---|---|---|
| 1.5K / 6K tokens | 1455 / 1555 tok/s | — |
| 262K | 1390 tok/s | 41-65 tok/s |
| **512K** | **1258 tok/s** | 46-63 tok/s |
| fresh context / 32K | — | 62.1 / 58.7 tok/s |

## Retrieval and gates

Criterion written before the run (#146): natural Italian prose, five depths 0.1-0.9 × two random keys, temperature
0, the reply must contain the full key.

| window | requests | recalled | prefill | decode |
|---|---|---|---|---|
| 262 144 | 10 (262 584 tok) | **10 / 10** | 1388-1392 tok/s | 41-65 tok/s |
| 524 288 | 10 (523 978 tok) | **10 / 10** | 1257 tok/s | 49-63 tok/s |

`bench/idx-recall.sh` at 512K with YaRN x2: 12/12 indexer layers select the needle block in both fixtures (166/167
and 153/167 of the query rows, the last row a hit).

Gates on the shipped image (`main` + the one-line `moe_sort` fix, #169): `golden --ctx 8192` last-token top-1 20/21
and 4851/5193 (**93.41 %**), worst KL 0.30965; `golden-long` 11K 9610/11000 (87.36 %), KL 0.00044; `spec-exact`
every verify row and the 96-token replay identical to the serial step.

Open: long-document perplexity beyond vs within 262 144 (needs a reference set the short golden does not have), and
the MTP acceptance at x2 measured on a served request. Speed questions, not correctness.

## MLS2 (opt-in)

Measured 2026-11-19 on gfx1151 with the bf16 checkpoint, the 21-prompt golden set, greedy, and `malleus bench
--prompt 512 --decode 32`. The MLS4 file is the one in production; **this MLS2 file is not published** on Hugging
Face.

| Format | On device | All-position argmax | Last-token top-1 | Worst KL | tg32 | pp512 |
|---|---|---|---|---|---|---|
| MLS4 (production) | 73.5 GB | **95.11 %** | 19/21 | **0.225** | **37.8** | 1085 |
| MLS2 routed gate/up + MLS4 down | 50.1 GB | 89.45 % | 19/21 | 1.410 | 35.7 | 1075 |
| MLS2 every routed projection + shared | 40.0 GB | 88.47 % | 20/21 | 1.229 | 35.5 | 1085 |

Reconstruction error in the rotated space, average relative L2 per 128-group on four sampled layers: MLS2 uniform
0.381, MLS2 e2m1 subset 0.342, MLS3 0.194, MLS4 0.104.

**2 bits does not pay here**: it reads fewer bytes but not faster (the decode GEMV is instruction-bound before it is
bandwidth-bound), and both 2-bit variants lose 5.7-6.6 points of all-position argmax against MLS4. The format and
kernels stay in the tree, opt-in and off by default.

# Ornith-1.5-122B

**Hardware:** gfx1150 and gfx1151, with the routed experts on NVMe (`MALLEUS_EXPERT_CACHE`).
**Quantization:** MLS4 RTN.

A 122B MoE, text and images, native window 262 144, 66.8 GB of MLS4 file. It does **not** fit resident next to
the rest of the host (issue #14), so it is served with the routed experts on NVMe:

```sh
MALLEUS_EXPERT_CACHE=24 malleus serve --model ornith-15-122b-mls4.malleus
```

With the cache: 44.6 GiB live, prefill streams all 59.8 GB of experts per chunk. Decode reads the hot experts from
the cache and the rest from the file; it is the regime DeepSeek-V4.1-flash would run in, at 1.5-3 tok/s. The
measurement that keeps it out of production is in issue #14.

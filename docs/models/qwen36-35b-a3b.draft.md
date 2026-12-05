# Qwen3.6-35B-A3B

A 35B-A3B MoE with text and images. Its file was converted before `--prefill-int8` became opt-in: the name says
`-mls4` but the 54.8 GB file holds **both copies** (680 tensors). `malleus slim` rewrites it as 4-bit only.

What the second copy buys, measured: `eval` top-1 **93.87 %** on the single copy against **97.02 %** with it;
prefill **+11…29 %** without it, decode unchanged. Like every other file, the name must say which one it is.

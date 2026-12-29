#!/usr/bin/env python3
"""What /v1/embeddings costs to the chat model of the same process, and the reverse (#390).

embed_beside_chat.py URL [--key KEY] [--depth 0,8192,131072] [--rounds 3] [--max-tokens 128] [--decode-only]

Per depth: one prefill, then the same greedy request with the embedder idle and under a continuous indexing load,
interleaved. The text must be the same in both. Then a short query's latency: alone, during a decode, during a prefill.
"""
import argparse
import json
import random
import statistics
import threading
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("--key", default="")
ap.add_argument("--depth", default="0,8192,131072")
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=128)
ap.add_argument("--decode-only", action="store_true", help="stop after the depths")
a = ap.parse_args()

WORDS = "alder basin copper delta ember fallow gravel harbor inlet juniper kelp lantern meadow nickel orchard".split()


def call(path, body=None):
    r = urllib.request.Request(a.url.rstrip("/") + path, json.dumps(body).encode() if body else None)
    r.add_header("Content-Type", "application/json")
    if a.key:
        r.add_header("Authorization", "Bearer " + a.key)
    with urllib.request.urlopen(r, timeout=5400) as f:
        return json.load(f)


models = call("/v1/models")["data"]
embed_id = next(m["id"] for m in models if m.get("type") == "embedding")
chat_id = next(m["id"] for m in models if m.get("type") != "embedding")


def embed(texts):
    t = time.time()
    r = call("/v1/embeddings", {"model": embed_id, "input": texts})
    return time.time() - t, r["usage"]["prompt_tokens"], [d["embedding"] for d in r["data"]]


def filler(n, seed):
    rnd = random.Random(seed)
    return " ".join(rnd.choice(WORDS) for _ in range(int(n / 1.4)))


def chat(depth, seed=1, max_tokens=None):
    text = (filler(depth, seed) + "\n\n" if depth else "") + "Explain how a lighthouse works, in detail."
    r = call("/v1/chat/completions", {
        "model": chat_id, "messages": [{"role": "user", "content": text}], "temperature": 0,
        "max_tokens": max_tokens or a.max_tokens, "chat_template_kwargs": {"enable_thinking": False}})
    m = r["choices"][0]["message"]
    text = (m.get("reasoning_content") or "") + (m.get("content") or "")
    assert text or max_tokens == 1, "the chat model answered nothing: there is no text to compare"
    return text, r["timings"]


class Load:
    """Batches of passages, one after the other, until the block ends."""

    def __enter__(self):
        self.stop, self.tokens, self.t0 = False, 0, time.time()
        self.error = None
        self.thread = threading.Thread(target=self.run)
        self.thread.start()
        time.sleep(1)
        return self

    def run(self):
        texts = [filler(200, i) for i in range(16)]
        try:
            while not self.stop:
                self.tokens += embed(texts)[1]
        except Exception as e:  # reported by the caller: a dead load would make the comparison meaningless
            self.error = e

    def __exit__(self, *_):
        self.stop = True
        self.thread.join()
        self.rate = self.tokens / (time.time() - self.t0)
        if self.error:
            raise self.error


ok = True
probe = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:opening hours"
_, _, before = embed([probe])
for depth in map(int, a.depth.split(",")):
    _, t = chat(depth, max_tokens=1)
    print(f"depth {depth}: prompt {t['prompt_n']} tokens, prefill {t['prompt_per_second']:.0f} tok/s", flush=True)
    idle, busy, rates, texts, again = [], [], [], set(), []
    for _ in range(a.rounds):
        text, t = chat(depth)
        texts.add(text)
        idle.append(t["predicted_per_second"])
        again.append(t["prompt_n"])
        with Load() as load:
            text, t = chat(depth)
        texts.add(text)
        busy.append(t["predicted_per_second"])
        rates.append(load.rate)
    i, b = statistics.median(idle), statistics.median(busy)
    same = len(texts) == 1
    ok &= same
    print(f"  decode idle {[round(x, 1) for x in idle]} loaded {[round(x, 1) for x in busy]} tok/s: {100 * (b / i - 1):+.1f} %"
          f"; indexing {statistics.median(rates):.0f} tok/s; same text: {same}; prompt tokens not in the cache {again}", flush=True)

if a.decode_only:
    print("OK" if ok else "FAILED")
    raise SystemExit(not ok)

pre = {"idle": [], "loaded": []}
for r in range(a.rounds):
    pre["idle"].append(chat(8192, seed=100 + r, max_tokens=1)[1]["prompt_per_second"])
    with Load():
        pre["loaded"].append(chat(8192, seed=200 + r, max_tokens=1)[1]["prompt_per_second"])
i, b = (statistics.median(pre[k]) for k in ("idle", "loaded"))
print(f"prefill 8192 idle {[round(x) for x in pre['idle']]} loaded {[round(x) for x in pre['loaded']]} tok/s: {100 * (b / i - 1):+.1f} %")


def latency(work):
    out = []
    t = threading.Thread(target=work) if work else None
    if t:
        t.start()
        time.sleep(1)
    while len(out) < 5 or (t and t.is_alive() and len(out) < 20):
        out.append(embed([probe])[0])
    overlapped = t.is_alive() if t else True
    if t:
        t.join()
    return f"{1000 * statistics.median(out):.0f} ms (n={len(out)}{'' if overlapped else ', chat ended first'})"


print("query alone         ", latency(None))
print("query during decode ", latency(lambda: chat(0, max_tokens=512)))
print("query during prefill", latency(lambda: chat(32768, seed=300, max_tokens=1)))
same = embed([probe])[2] == before
ok &= same
print("same vector at the end:", same)
print("OK" if ok else "FAILED")
raise SystemExit(not ok)

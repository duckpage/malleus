#!/usr/bin/env python3
"""Reference vectors for an embedding model (#390): transformers on the checkpoint, f32 on the CPU.

embed_ref.py ref MODEL_DIR OUT.json       the reference vectors of a fixed set of texts
embed_ref.py check OUT.json URL [KEY]     the same token ids through a server's /v1/embeddings, compared by cosine
"""
import json
import math
import sys
import urllib.request

IT = "Il magazzino riceve la merce ogni martedì mattina e la registra prima di mezzogiorno. "
EN = "The invoice is due thirty days after delivery, unless the contract says otherwise. "
TEXTS = [
    "a",
    "Ciao",
    "Qual è la capitale d'Italia?",
    "Roma è la capitale d'Italia.",
    "The capital of France is Paris.",
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:orari del magazzino",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "Prezzo: € 1.234,56 — sconto 10% 🚚 città perché più",
    "仓库每周二上午收货。",
    IT * 5,
    EN * 20,
    (IT + EN) * 50,
]


def ref(model_dir, out):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir, dtype=torch.float32).eval()
    rows = []
    with torch.no_grad():
        for text in TEXTS:
            ids = tok(text)["input_ids"]
            h = model(torch.tensor([ids])).last_hidden_state[0, -1]
            rows.append({"text": text, "ids": ids, "vector": torch.nn.functional.normalize(h, dim=0).tolist()})
    json.dump(rows, open(out, "w"))
    print(f"{len(rows)} texts, {[len(r['ids']) for r in rows]} tokens")


def post(url, key, inputs):
    head = {"content-type": "application/json", **({"authorization": f"Bearer {key}"} if key else {})}
    req = urllib.request.Request(url + "/v1/embeddings", json.dumps({"input": inputs}).encode(), head)
    return json.load(urllib.request.urlopen(req))


def check(path, url, key=None):
    rows = json.load(open(path))
    worst = 1.0
    by_text = post(url, key, [r["text"] for r in rows])
    by_ids = post(url, key, [r["ids"] for r in rows])
    same_tokens = by_text["usage"]["prompt_tokens"] == sum(len(r["ids"]) for r in rows)
    for r, a, b in zip(rows, by_text["data"], by_ids["data"]):
        cos = sum(x * y for x, y in zip(r["vector"], a["embedding"]))
        off = max(abs(x - y) for x, y in zip(r["vector"], a["embedding"]))
        length = math.sqrt(sum(x * x for x in a["embedding"]))
        worst = min(worst, cos)
        print(f"{len(r['ids']):5} tokens  cosine {cos:.7f}  max diff {off:.1e}  length {length:.6f}"
              f"  ids {'same' if a['embedding'] == b['embedding'] else 'DIFFER'}")
        same_tokens &= a["embedding"] == b["embedding"]
    print(f"worst cosine {worst:.7f}, tokenization {'matches' if same_tokens else 'DIFFERS'}")
    sys.exit(0 if worst > 0.99999 and same_tokens else 1)


if __name__ == "__main__":
    {"ref": ref, "check": check}[sys.argv[1]](*sys.argv[2:])

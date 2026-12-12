#!/usr/bin/env python3
"""Two models, the same tasks, a score each — the measurement issue #134 asks for.

Top-1 agreement with a quantized model's own reference says how far a file drifted; it does not say whether the
model is still good enough to use. This harness asks the models themselves: the same prompts, then a checker per
task (JSON equality, a Python function against unit tests, an exact string, the shape of the answer).

The inference is slow (a 763B model on one APU answers a task in minutes), so running and scoring are two steps:
answers are saved, and the score is computed later, against as many files as were collected.

    bench/task_compare.py run  http://localhost:8090 --out answers-qwen.json [--max-tokens 512] [--greedy]
    bench/task_compare.py score answers-qwen.json answers-deepseek-2bit.json answers-deepseek-1bit.json

Against a remote endpoint, e.g. our file against the bf16 checkpoint served elsewhere, on the coding set (#316):

    bench/task_compare.py run --arm '{"url":"https://host/v1","model":"m","key_file":"~/.key",
        "extra":{"provider":{"quantizations":["bf16"],"allow_fallbacks":false}}}' \\
        --set bench/code-set.jsonl --n 3 --think --max-tokens 16384 --out answers-bf16.json
    bench/task_compare.py score --set bench/code-set.jsonl answers-mls4.json answers-bf16.json

`run` uses the chat endpoint with thinking off unless `--think`, and stores every reply and the seconds it took.
`score` prints one column per file: passes per task over the answers collected, the total, and the mean seconds.
Generated code runs in a subprocess (`python -I`, empty working directory, 60 s timeout), not in a sandbox.
"""
import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

TASKS = pathlib.Path(__file__).parent / "task-set.jsonl"


def tasks(path=None):
    return [json.loads(l) for l in pathlib.Path(path or TASKS).read_text().splitlines() if l.strip()]


def chat(arm, messages, max_tokens, sampling, think, effort):
    body = {"messages": messages, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": think}}
    body.update(sampling)
    if think and effort:
        body["reasoning"] = {"effort": effort}
    if arm.get("model"):
        body["model"] = arm["model"]
    body.update(arm.get("extra", {}))
    headers = {"Content-Type": "application/json"}
    if arm.get("key_file"):
        headers["Authorization"] = "Bearer " + open(os.path.expanduser(arm["key_file"])).read().strip()
    url = arm["url"].rstrip("/")
    url += "/chat/completions" if url.endswith("/v1") else "/v1/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    m = d["choices"][0]
    return m["message"].get("content") or "", m.get("finish_reason"), (d.get("usage") or {}).get("completion_tokens")


def code_blocks(text):
    """The fenced blocks of a reply, or the whole reply when it is not fenced."""
    m = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    return m if m else [text]


def norm(s):
    return re.sub(r"[\s`'\".,;:!?()]+", "", s).lower()


def check(kind, c, reply):
    blocks = code_blocks(reply)
    if kind == "json_equal":
        for b in [reply] + blocks:
            for m in re.findall(r"(\[.*?\]|\{.*?\})", b, re.S):
                try:
                    got = json.loads(m)
                except json.JSONDecodeError:
                    continue
                if got == c["want"]:
                    return True
        return False
    if kind == "python":
        # every fenced block: a reply may split a class and its helpers; run isolated, in an empty directory
        code = "\n".join(b for b in blocks if not b.lstrip().startswith(">>>"))
        try:
            with tempfile.TemporaryDirectory() as d:
                out = subprocess.run(
                    [sys.executable, "-I", "-c", code + "\n" + c["test"]],
                    capture_output=True, text=True, timeout=60, cwd=d,
                )
        except subprocess.TimeoutExpired:
            return False
        return out.returncode == 0
    if kind == "exact":
        return norm(c["want"]) in norm(reply)
    if kind == "exact_lines":
        got = [norm(l) for l in reply.splitlines() if l.strip()]
        return [norm(w) for w in c["want"]] == got[: len(c["want"])]
    if kind == "contains_all":
        return all(norm(w) in norm(reply) for w in c["want"])
    if kind == "boxed":
        m = re.search(r"\\boxed\{([^}]*)\}", reply)
        if not m:
            return False
        return re.sub(r"[^0-9.\-]", "", m.group(1)) == c["want"]
    if kind == "bullets":
        lines = [l.strip() for l in reply.splitlines() if l.strip().startswith("- ")]
        if len(lines) != c["count"]:
            return False
        return all(len(l.split()) <= c["max_words"] for l in lines)
    raise SystemExit(f"unknown check {kind}")


def run(a):
    arm = json.loads(a.arm) if a.arm else {"url": a.url}
    sampling = {"temperature": 0} if a.greedy else {}
    for k, v in (("temperature", a.temperature), ("top_p", a.top_p), ("top_k", a.top_k)):
        if v is not None:
            sampling[k] = v
    ts = tasks(a.set)
    jobs = [(t, rep) for t in ts for rep in range(a.n)]

    def one(job):
        t, rep = job
        limit = min(a.max_tokens, t.get("max_tokens", a.max_tokens)) if not a.think else a.max_tokens
        t0 = time.time()
        try:
            reply, finish, ntok = chat(arm, [{"role": "user", "content": t["prompt"]}], limit, sampling, a.think,
                                       a.effort)
        except Exception as e:  # a timeout or a dead server is a failed answer, not a crash
            reply, finish, ntok = f"<error: {e}>", "error", None
        dt = time.time() - t0
        ok = check(t["check"]["kind"], t["check"], reply)
        print(f"{t['id']:18} #{rep} {'pass' if ok else 'FAIL'} {dt:7.1f}s {ntok or '-':>6} tok {finish}", flush=True)
        return {"id": t["id"], "rep": rep, "reply": reply, "seconds": dt, "tokens": ntok, "finish": finish}

    with cf.ThreadPoolExecutor(a.parallel) as ex:
        got = list(ex.map(one, jobs))
    meta = {"url": arm["url"], "model": arm.get("model"), "set": str(a.set or TASKS), "think": a.think,
            "sampling": sampling, "n": a.n}
    pathlib.Path(a.out).write_text(json.dumps(dict(meta, answers=got), indent=1))
    print(f"wrote {a.out}: {len(got)} answers")


def score(paths, set_path):
    ts = {t["id"]: t for t in tasks(set_path)}
    cols = []
    for p in paths:
        d = json.load(open(p))
        ans = {}
        for x in d["answers"]:
            ans.setdefault(x["id"], []).append(x)
        cols.append((pathlib.Path(p).stem, ans))
    print(f"{'task':18} " + " ".join(f"{c[0][:22]:>22}" for c in cols))
    total = [[0, 0] for _ in cols]
    secs = [[] for _ in cols]
    for tid, t in ts.items():
        row = []
        for i, (_, ans) in enumerate(cols):
            got = ans.get(tid, [])
            ok = sum(check(t["check"]["kind"], t["check"], x["reply"]) for x in got)
            total[i][0] += ok
            total[i][1] += len(got)
            secs[i] += [x["seconds"] for x in got]
            row.append(f"{ok}/{len(got)}" if got else "--")
        print(f"{tid:18} " + " ".join(f"{r:>22}" for r in row))
    print(f"{'total':18} " + " ".join(f"{p}/{n}".rjust(22) for p, n in total))
    print(f"{'mean seconds':18} " + " ".join(f"{sum(s) / len(s):.0f}".rjust(22) if s else "--".rjust(22) for s in secs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("url", nargs="?", help="a local engine; or give --arm")
    r.add_argument("--arm", help='JSON: url, model, key_file, extra (fields merged into the request body)')
    r.add_argument("--out", default="answers.json")
    r.add_argument("--set", help="task file (default: task-set.jsonl)")
    r.add_argument("--n", type=int, default=1, help="answers per task")
    r.add_argument("--max-tokens", type=int, default=512)
    r.add_argument("--greedy", action="store_true")
    r.add_argument("--temperature", type=float)
    r.add_argument("--top-p", type=float)
    r.add_argument("--top-k", type=int)
    r.add_argument("--think", action="store_true")
    r.add_argument("--effort", help="reasoning effort, with --think")
    r.add_argument("--parallel", type=int, default=1, help="requests in flight")
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    s.add_argument("--set")
    a = ap.parse_args()
    if a.cmd == "run":
        if not (a.url or a.arm):
            ap.error("run needs a url or --arm")
        run(a)
    else:
        score(a.files, a.set)


if __name__ == "__main__":
    main()

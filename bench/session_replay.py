#!/usr/bin/env python3
"""Replay a recorded agent session on several endpoints and check the next tool call (issue #316).

Cuts the session before entry `--cut`, sends the same messages, tools and sampling to every arm `--n` times, and
scores each reply with `--expect`, a regex over the first tool call (`name` + JSON arguments). It tells a quantized
file from the model itself: our MLS4 endpoint against the bf16 checkpoint served elsewhere, on the turn that failed.

    bench/session_replay.py SESSION.jsonl --cut 272 --n 10 --expect 'cd [^;&]*fogbound-wiki|-C [^ ]*fogbound-wiki' \
        --arm '{"name":"mls4","url":"https://host/v1","model":"qwen4-35b-a3b-mls4","key_file":"~/.key-a"}' \
        --arm '{"name":"bf16","url":"https://other/v1","model":"vendor/model","key_file":"~/.key-b",
                "extra":{"provider":{"quantizations":["bf16"],"allow_fallbacks":false}}}' \
        --secret-file ~/.repo-token --out replay.json

SESSION is an agent log, one JSON entry per line (`{"type":"message","message":{"role":...,"content":[...]}}`,
roles user / assistant / toolResult, blocks text / thinking / toolCall), or a JSON list of OpenAI chat messages.
Past reasoning is dropped, as chat templates do for earlier turns. The tools are four generic coding-agent tools
(bash, read, write, edit), the same for every arm.

Before anything leaves the machine, 40-hex strings, auth header values and credentials in URLs are scrubbed, and the
run stops if the content of any `--secret-file` is still in the request. Replies are checked for them too.
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

TOOLS = [
    {"type": "function", "function": {
        "name": "bash", "description": "Run a shell command and return its output.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "The command to run."},
            "timeout": {"type": "number", "description": "Timeout in seconds."}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read", "description": "Read a text file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "offset": {"type": "number"}, "limit": {"type": "number"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write", "description": "Write a file, replacing its content.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "edit", "description": "Replace exact text in a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "edits": {"type": "array", "items": {"type": "object", "properties": {
                "oldText": {"type": "string"}, "newText": {"type": "string"}},
                "required": ["oldText", "newText"]}}}, "required": ["path", "edits"]}}},
]

SYSTEM = ("You are a coding agent working on the user's machine through tools. Use the tools to inspect and change "
          "files and to run commands; answer in the user's language. Current working directory: {cwd}")


def text_of(content):
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def load(path, cut):
    """The session as OpenAI messages, every entry before `cut` (entry = line of the file, counted from 0)."""
    raw = open(path).read()
    if raw.lstrip().startswith("["):
        return json.loads(raw)[:cut], None
    rows = [json.loads(l) for l in raw.splitlines() if l.strip()][:cut]
    cwd = next((r.get("cwd") for r in rows if r.get("type") == "session"), None)
    out = []
    for r in rows:
        if r.get("type") != "message":
            continue
        m = r["message"]
        role = m["role"]
        if role == "user":
            out.append({"role": "user", "content": text_of(m["content"])})
        elif role == "assistant":
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b.get("arguments", {}))}}
                     for b in m["content"] if b.get("type") == "toolCall"]
            msg = {"role": "assistant", "content": text_of(m["content"]) or None}
            if not calls and not msg["content"]:
                continue  # a reasoning-only turn: nothing left once past reasoning is dropped, and some servers refuse it
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        elif role == "toolResult":
            out.append({"role": "tool", "tool_call_id": m["toolCallId"], "content": text_of(m["content"])})
    return out, cwd


def scrub(s):
    s = re.sub(r"\b[0-9a-f]{40}\b", "<hash>", s)
    s = re.sub(r"(?i)(authorization:\s*(?:token|bearer)\s+)([A-Za-z0-9._~+/=-]{12,})", r"\1<redacted>", s)
    return re.sub(r"(https?://)[^/\s:@]+:[^/\s@]+@", r"\1<redacted>@", s)


def secrets(files):
    vals = []
    for f in files:
        v = open(os.path.expanduser(f)).read().strip()
        if len(v) >= 8:
            vals.append(v)
    return vals


def call(arm, body):
    key = open(os.path.expanduser(arm["key_file"])).read().strip() if arm.get("key_file") else None
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    b = dict(body, model=arm["model"], **arm.get("extra", {}))
    req = urllib.request.Request(arm["url"].rstrip("/") + "/chat/completions", data=json.dumps(b).encode(),
                                 headers=headers)
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}", "seconds": time.time() - t}
    except Exception as e:  # network errors are a result of the run, not a crash
        return {"error": repr(e), "seconds": time.time() - t}
    msg = d["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    first = calls[0]["function"] if calls else None
    return {"seconds": time.time() - t, "provider": d.get("provider"), "content": msg.get("content"),
            "reasoning": msg.get("reasoning") or msg.get("reasoning_content"),
            "tool_call": first, "usage": d.get("usage")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--cut", type=int, required=True, help="keep the entries before this one")
    ap.add_argument("--arm", action="append", required=True, help="JSON: name, url, model, key_file, extra")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--expect", required=True, help="regex over the first tool call: name + JSON arguments")
    ap.add_argument("--temperature", type=float, help="omit to use each endpoint's default")
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--parallel", type=int, default=1, help="requests in flight per arm")
    ap.add_argument("--secret-file", action="append", default=[])
    ap.add_argument("--cwd", help="working directory named in the system prompt (default: the session's)")
    ap.add_argument("--out")
    a = ap.parse_args()

    msgs, cwd = load(a.session, a.cut)
    if not msgs or msgs[-1]["role"] not in ("user", "tool"):
        sys.exit("the cut must leave a user message or a tool result last")
    msgs = [{"role": "system", "content": SYSTEM.format(cwd=a.cwd or cwd or "unknown")}] + msgs
    body = {"messages": json.loads(scrub(json.dumps(msgs))), "tools": TOOLS, "max_tokens": a.max_tokens}
    for k, v in (("temperature", a.temperature), ("top_p", a.top_p), ("top_k", a.top_k)):
        if v is not None:
            body[k] = v
    body["chat_template_kwargs"] = {"enable_thinking": not a.no_think}
    if not a.no_think:
        body["reasoning"] = {"effort": a.effort}
    sec = secrets(a.secret_file)
    payload = json.dumps(body)
    if any(v in payload for v in sec):
        sys.exit("a --secret-file value is still in the request after scrubbing: nothing sent")
    print(f"{len(msgs)} messages, ~{len(payload) // 4} tokens, last: {msgs[-1]['role']}", file=sys.stderr)

    rx = re.compile(a.expect)
    arms = [json.loads(s) for s in a.arm]
    results = {}
    for arm in arms:
        with cf.ThreadPoolExecutor(a.parallel) as ex:
            runs = list(ex.map(lambda _: call(arm, body), range(a.n)))
        for r in runs:
            tc = r.get("tool_call")
            r["pass"] = bool(tc and rx.search(tc["name"] + " " + tc["arguments"]))
            r["leak"] = any(v in json.dumps(r) for v in sec)
        results[arm["name"]] = runs
        ok = sum(r["pass"] for r in runs)
        err = sum("error" in r for r in runs)
        calls = sum(bool(r.get("tool_call")) for r in runs)
        secs = sum(r["seconds"] for r in runs) / len(runs)
        leaks = sum(r["leak"] for r in runs)
        print(f"{arm['name']:>10}: {ok}/{a.n} pass, {calls} tool calls, {err} errors, {secs:.1f} s/request"
              + (f", {leaks} replies with a secret" if leaks else ""))
    if a.out:
        json.dump({"cut": a.cut, "expect": a.expect, "sampling": {k: body.get(k) for k in
                   ("temperature", "top_p", "top_k")}, "arms": [x["name"] for x in arms], "results": results},
                  open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

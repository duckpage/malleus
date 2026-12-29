#!/usr/bin/env python3
"""GPTQ of NemoChonk-Nano's routed experts at MLS3 and MLS2, for a banded file (offline tool, never shipped, #382).

Runs scripts/nemochonk_ref.py block by block over the calibration corpus of scripts/nemochonk_calibrate.py. In every
MoE block it counts the tokens routed to each expert and accumulates, per expert, H = sum x~ x~^T of the rotated input
of its two projections (the latent rows into w1, the squared-ReLU rows into w2), then solves GPTQ on the MLS3 and the
MLS2 grids from the release's MXFP4 weights. The block is propagated with the released weights.

Writes, per MoE block, `experts_LL.safetensors` with `layers.LL.experts.{w1,w2}.mls{3,2}` (the codes, [512, N, K*b/8]
bytes, the packing of src/kernels/mls3.hip and mls2.hip) and their `.scales` (fp16, [512, N, K/128]), and
`report.json` with `tokens_per_expert` per layer in the form scripts/band_plan.py reads.

  HSA_OVERRIDE_GFX_VERSION=11.0.0 ~/.pytorch-venv/bin/python -I scripts/nemochonk_expert_calibrate.py \\
      --model ~/models/nemochonk-src --corpus ~/calib/texts --repo ~/malleus-nc --out ~/calib/nemochonk-nano-experts
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import BLOCK, MLS2_GRIDS, MIN_EXPERT_TOKENS, inverse_factor, load_sources, rotate, rotation_matrix  # noqa: E402
from nemochonk_calibrate import samples  # noqa: E402
from nemochonk_ref import Checkpoint, Model, relu2, rms  # noqa: E402

LEVELS3 = torch.arange(-4, 4, dtype=torch.float32)


def best_scale_grid(w, levels, lo, steps, step):
    """Per-row error-minimizing fp16 scale for groups w [..., N, 128] on a grid of `levels`, searched from amax / lo."""
    amax = w.abs().amax(-1).clamp_min(1e-12)
    best_err = torch.full_like(amax, float("inf"))
    best_s = amax / lo
    for i in range(steps):
        s = amax / (lo + i * step)
        q = nearest(w / s[..., None], levels)
        err = ((w - q * s[..., None]) ** 2).sum(-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
    return best_s.half().clamp_min(torch.finfo(torch.float16).tiny).float()


def release(ck):
    """Drop the shard handles and the allocator's cache between blocks: on an APU both are host memory (#382)."""
    ck.files.clear()
    gc.collect()
    torch.cuda.empty_cache()


def nearest(v, levels):
    """The level of `levels` (ascending) nearest to each value of v."""
    idx = torch.bucketize(v, (levels[1:] + levels[:-1]) / 2)
    return levels[idx]


class Grid:
    """One MLS width: its levels, the scale search, and the code of a level."""

    def __init__(self, bits, device):
        if bits == 3:
            self.levels = LEVELS3.to(device)
            self.lo, self.steps, self.step = 3.5, 41, 0.025
        else:
            self.levels = torch.tensor(MLS2_GRIDS["e2m1"], device=device)
            self.lo, self.steps, self.step = 1.0, 81, 0.025
        self.bits = bits

    def scale(self, w):
        return best_scale_grid(w, self.levels, self.lo, self.steps, self.step)

    def code(self, q):
        # MLS3 stores the level + 4; MLS2 the index of the level in -1.5, -0.5, 0.5, 1.5
        return torch.bucketize(q, self.levels, right=False).to(torch.uint8)


def gptq_grid(w, hinv, dead, grid):
    """GPTQ over `grid`, batched over experts: w [B, N, K], hinv [B, K, K] (upper Cholesky of H^-1), dead [B, K]."""
    w = w.clone()
    b, n, k = w.shape
    w.masked_fill_(dead[:, None, :], 0.0)
    q = torch.zeros_like(w)
    s = torch.zeros(b, n, k // BLOCK, device=w.device)
    for g in range(k // BLOCK):
        i1, i2 = g * BLOCK, (g + 1) * BLOCK
        w1 = w[:, :, i1:i2].clone()
        e1 = torch.zeros_like(w1)
        hi = hinv[:, i1:i2, i1:i2]
        sc = grid.scale(w1)
        s[:, :, g] = sc
        for i in range(BLOCK):
            col = w1[:, :, i]
            qc = nearest(col / sc, grid.levels)
            q[:, :, i1 + i] = qc
            err = (col - qc * sc) / hi[:, i, i][:, None]
            w1[:, :, i:] -= err[:, :, None] * hi[:, i, i:][:, None, :]
            e1[:, :, i] = err
        w[:, :, i2:] -= e1 @ hinv[:, i1:i2, i2:]
    return q, s


def rtn_grid(w, grid):
    q = torch.empty_like(w)
    s = torch.empty(*w.shape[:-1], w.shape[-1] // BLOCK, device=w.device)
    for g in range(w.shape[-1] // BLOCK):
        sl = slice(g * BLOCK, (g + 1) * BLOCK)
        s[..., g] = grid.scale(w[..., sl])
        q[..., sl] = nearest(w[..., sl] / s[..., g:g + 1], grid.levels)
    return q, s


def pack(codes, bits):
    """Codes [..., K] LSB-first: 8 three-bit codes in 3 bytes, or 4 two-bit codes in a byte."""
    c = codes.to(torch.int64)
    if bits == 3:
        c = c.reshape(*c.shape[:-1], -1, 8)
        word = (c << (3 * torch.arange(8, device=c.device))).sum(-1)
        out = torch.stack([(word >> (8 * j)) & 0xFF for j in range(3)], -1)
    else:
        c = c.reshape(*c.shape[:-1], -1, 4)
        out = (c << (2 * torch.arange(4, device=c.device))).sum(-1)
    return out.reshape(*codes.shape[:-1], -1).to(torch.uint8).cpu().contiguous()


class Collecting(Model):
    """The reference with its MoE recording, for the block being calibrated, the routed counts and the H of each
    expert's two inputs."""

    def __init__(self, ck, params, rot):
        super().__init__(ck, params, act_quant=False)
        self.rot, self.pre, self.stats = rot, None, None

    def moe(self, f, shortcut, pre):
        if pre != self.pre:
            return super().moe(f, shortcut, pre)
        m, c = self.p["moe"], self.p["squared_relu_tanh_clamp_scale"]
        shared = self.lin(relu2(self.lin(f, f"{pre}.shared_experts.w1.weight"), c), f"{pre}.shared_experts.w2.weight")
        logits = shortcut @ self.ck.v(f"{pre}.gate.weight").T
        scores = torch.sigmoid(logits)
        top = (scores + self.ck.v(f"{pre}.router_biases")).topk(m["num_experts_per_tok"], dim=-1).indices
        wts = scores.gather(1, top)
        wts = wts / wts.sum(-1, keepdim=True) * m["routed_scale"]
        lat = self.lin(shortcut, f"{pre}.routed_expert_down_proj.weight")
        routed = torch.zeros_like(lat)
        st = self.stats
        for e in top.unique().tolist():
            rows, slot = (top == e).nonzero(as_tuple=True)
            w1 = self.ck.mxfp4(f"{pre}.experts.{e}.w1.weight")
            w2 = self.ck.mxfp4(f"{pre}.experts.{e}.w2.weight")
            x1 = lat[rows].float()
            hid = relu2(x1 @ w1.T, c)
            r1, r2 = rotate(x1, self.rot), rotate(hid.float(), self.rot)
            st["count"][e] += len(rows)
            st["h1"][e].addmm_(r1.T, r1)
            st["h2"][e].addmm_(r2.T, r2)
            routed.index_add_(0, rows, (hid @ w2.T) * wts[rows, slot, None])
        routed = rms(routed, self.ck.v(f"{pre}.routed_expert_norm.weight"), self.eps)
        return shared + self.lin(routed, f"{pre}.routed_expert_up_proj.weight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--length", type=int, default=1024)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch", type=int, default=8, help="experts per batched GPTQ")
    ap.add_argument("--widths", default="3,2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", type=int, default=0, help="first block to calibrate: the earlier ones only propagate")
    ap.add_argument("--stop", type=int, help="stop after this many MoE blocks (a trial run)")
    args = ap.parse_args()

    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from safetensors.torch import save_file

    torch.set_grad_enabled(False)
    dev = args.device
    tok = MistralTokenizer.from_file(str(args.model / "tekken.json"))
    params = json.loads((args.model / "params.json").read_text())
    ck = Checkpoint(args.model, dev)
    rot = rotation_matrix(dev)
    model = Collecting(ck, params, rot)
    data = samples(tok, load_sources(args.corpus, args.repo), args.samples, args.length, args.seed)
    print(f"{len(data)} samples, {sum(map(len, data))} tokens", flush=True)
    emb = ck.raw("tok_embeddings.weight")
    states = [emb[torch.tensor(ids)].to(dev, torch.float32)[:, None, :].repeat(1, model.streams, 1) for ids in data]
    widths = [int(x) for x in args.widths.split(",")]
    grids = {b: Grid(b, dev) for b in widths}
    ne, lat, eh = params["moe"]["num_experts"], None, params["moe"]["expert_hidden_dim"]
    args.out.mkdir(parents=True, exist_ok=True)
    rp = args.out / "report.json"
    report = json.loads(rp.read_text()) if args.resume and rp.exists() else []
    t0 = time.time()
    done = 0
    for b in range(len(model.mixers)):
        if args.stop is not None and done >= args.stop:
            break
        ffn = model.ffns[b]
        if b < args.resume or not ffn or ffn[1] != "moe":
            states = model.block(b, states, None)
            release(ck)
            print(f"block {b:2} propagated: {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB live",
                  flush=True)
            continue
        li = model.mixers[b][0]
        pre = f"layers.{li}"
        lat = ck.raw(f"{pre}.routed_expert_down_proj.weight").shape[0]
        model.pre = pre
        model.stats = {
            "count": [0] * ne,
            "h1": [torch.zeros(lat, lat, device=dev) for _ in range(ne)],
            "h2": [torch.zeros(eh, eh, device=dev) for _ in range(ne)],
        }
        states = model.block(b, states, None)
        st, model.pre = model.stats, None
        tensors = {}
        losses = {(k, bits): [0.0, 0.0] for k in ("w1", "w2") for bits in widths}
        for k, hk in (("w1", "h1"), ("w2", "h2")):
            out = {bits: ([], []) for bits in widths}
            for e0 in range(0, ne, args.batch):
                es = list(range(e0, min(ne, e0 + args.batch)))
                w = torch.stack([rotate(ck.mxfp4(f"{pre}.experts.{e}.{k}.weight").float(), rot) for e in es])
                hs = [st[hk][e] for e in es]
                good = [st["count"][e] >= MIN_EXPERT_TOKENS for e in es]
                factors = [inverse_factor(h.clone(), args.damp) if ok else None for h, ok in zip(hs, good)]
                for bits, grid in grids.items():
                    qs, ss = [], []
                    gi = [i for i, ok in enumerate(good) if ok]
                    if gi:
                        hinv = torch.stack([factors[i][0] for i in gi])
                        dead = torch.stack([factors[i][1] for i in gi])
                        qg, sg = gptq_grid(w[gi], hinv, dead, grid)
                    qr, sr = rtn_grid(w, grid)
                    for i in range(len(es)):
                        if good[i]:
                            j = gi.index(i)
                            q, s = qg[j], sg[j]
                        else:
                            q, s = qr[i], sr[i]
                        dq = q * s.repeat_interleave(BLOCK, -1)
                        base = float(((w[i] @ hs[i]) * w[i]).sum()) or 1e-30
                        losses[(k, bits)][0] += float((((w[i] - dq) @ hs[i]) * (w[i] - dq)).sum()) / base
                        losses[(k, bits)][1] += 1
                        qs.append(pack(grid.code(q), bits))
                        ss.append(s.half().cpu())
                    out[bits][0].extend(qs)
                    out[bits][1].extend(ss)
                for e in es:
                    st[hk][e] = None
                del w, hs, factors
            for bits in widths:
                name = f"{pre}.experts.{k}.mls{bits}"
                tensors[name] = torch.stack(out[bits][0]).contiguous()
                tensors[name + ".scales"] = torch.stack(out[bits][1]).contiguous()
        save_file(tensors, str(args.out / f"experts_{li:02d}.safetensors"), metadata={"format": "mls-experts-gptq"})
        entry = {"tensor": f"model.layers.{li}.mlp.experts", "tokens_per_expert": st["count"]}
        for (k, bits), (s, n) in losses.items():
            entry[f"{k}.mls{bits}"] = s / max(n, 1)
        report = [r for r in report if r.get("tensor") != entry["tensor"]] + [entry]
        rp.write_text(json.dumps(report, indent=1))
        model.stats = None
        done += 1
        ngptq = sum(1 for c in st["count"] if c >= MIN_EXPERT_TOKENS)
        del tensors, st, out
        release(ck)
        print(f"block {b:2} (layer {li}, {ngptq} experts with GPTQ): "
              + " ".join(f"{k}.mls{bits} {v[0] / max(v[1], 1):.3e}" for (k, bits), v in losses.items())
              + f" — {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

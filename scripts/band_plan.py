#!/usr/bin/env python3
"""Writes the plan `malleus band` reads: per layer, the routed experts ordered by use and the bands (#344).

The use is the routed token count calibrate.py records (`tokens_per_expert` in report.json). A band spec lists
`gate_up/down bits:experts`, the last one `rest`, e.g. `4/4:80,3/3:176,2/3:rest`: the 80 most used experts of every
layer stay at 4 bits, the next 176 at 3, the rest at 2 with their down projection at 3.

  band_plan.py --report calib/report.json --bands 4/4:80,3/3:176,2/3:rest --out plan.json
  band_plan.py --layers 1-41 --experts 512 --shuffle-test --out plan.json   # all 4-bit, shuffled: same model
"""
import argparse
import json
import random

# Parameters of one expert's two projections, and the bits of a weight's share of its scale at 4 bits (MLS4: fp16
# per 128; MXFP4: e8m0 per 32) and below (fp16 per 128).
FAMILIES = {
    "hy4": (3072 * 1536, 1536 * 1536, 16 / 128),
    "nemochonk": (4096 * 768, 768 * 4096, 8 / 32),
}
SCALE_BITS = 16 / 128


def parse_bands(spec, experts):
    bands, left = [], experts
    for part in spec.split(","):
        widths, n = part.split(":")
        gu, dn = (int(x) for x in widths.split("/"))
        n = left if n == "rest" else int(n)
        if n > left or gu not in (2, 3, 4) or dn not in (2, 3, 4):
            raise SystemExit(f"bad band `{part}`")
        bands.append([n, gu, dn])
        left -= n
    if left:
        raise SystemExit(f"the bands leave {left} experts out: end with `rest`")
    return [b for b in bands if b[0]]


def layer_range(s):
    a, b = s.split("-")
    return range(int(a), int(b) + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="append", default=[], help="calibrate.py report.json (repeatable)")
    ap.add_argument("--bands", default="4/4:80,3/3:176,2/3:rest")
    ap.add_argument("--layers", help="with --shuffle-test: the sparse layers, inclusive `A-B`")
    ap.add_argument("--experts", type=int, default=512)
    ap.add_argument("--family", choices=sorted(FAMILIES), default="hy4")
    ap.add_argument("--shuffle-test", action="store_true",
                    help="every layer in three 4-bit bands with the experts shuffled: the file must compute the same")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    counts = {}
    for path in args.report:
        report = json.load(open(path))
        # calibrate.py writes {"tensors": [...]}, nemochonk_expert_calibrate.py the list itself
        for entry in report["tensors"] if isinstance(report, dict) else report:
            t = entry.get("tensor", "")
            if "tokens_per_expert" in entry and t.endswith(".mlp.experts"):
                counts[int(t.split(".")[2])] = entry["tokens_per_expert"]
    layers = {}
    if args.shuffle_test:
        rng = random.Random(args.seed)
        third = args.experts // 3
        for li in layer_range(args.layers):
            order = list(range(args.experts))
            rng.shuffle(order)
            layers[str(li)] = {"order": order,
                               "bands": [[third, 4, 4], [third, 4, 4], [args.experts - 2 * third, 4, 4]]}
    else:
        if not counts:
            raise SystemExit("no tokens_per_expert in the reports")
        bands = parse_bands(args.bands, args.experts)
        for li, c in sorted(counts.items()):
            # Most used first; ties (the experts no calibration token reached) keep their index order.
            order = sorted(range(len(c)), key=lambda e: (-c[e], e))
            layers[str(li)] = {"order": order, "bands": bands}
    json.dump({"layers": layers}, open(args.out, "w"))

    GU, DN, S4 = FAMILIES[args.family]
    def cost(b):
        return b + (S4 if b == 4 else SCALE_BITS)
    bits = 0.0
    for l in layers.values():
        for n, gu, dn in l["bands"]:
            bits += n * (GU * cost(gu) + DN * cost(dn))
    params = len(layers) * args.experts * (GU + DN)
    print(f"{len(layers)} layers, {bits / params:.2f} bits per expert weight, "
          f"{bits / 8 / 1e9:.1f} GB of routed experts (4-bit: {params * cost(4) / 8 / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()

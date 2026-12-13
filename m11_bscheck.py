"""M11 gate-1 diagnostic: is the probe-vs-json deviation batch-composition float noise?

The training script scores the held-out set with DataLoader(bs=4, shuffle=False)
over build_index order; m10_probe.py scores the same pairs grouped per tile
(variable batch size). If the only difference is float accumulation under a
different batch composition, then (a) bs=4 in index order must reproduce the
run's own json bit-exactly, and (b) other compositions must scatter around it
at the ~1e-5 level with no systematic sign. If bs=4 does NOT reproduce the
json, something other than batching differs and the gate must not be relaxed.

No training. Eval only, ~3 GB VRAM.
"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (CITIES, AttrSet, build_index, evaluate, fit_thresholds,
                          iou_from_counts, scan_city)
from m10_probe import load_model

HERE = os.path.dirname(os.path.abspath(__file__))


def run(model, items, text_vecs, dev, bs, order):
    it = [items[i] for i in order]
    ld = torch.utils.data.DataLoader(AttrSet(it, text_vecs), batch_size=bs, shuffle=False,
                                     num_workers=0)
    pc = {}
    allv = evaluate(model, ld, dev, lambda x: x, per_cond=pc)
    out = {c: iou_from_counts(*v) for c, v in pc.items()}
    out["__all__"] = allv
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--json", required=True, help="the run's own M11_*.json")
    ap.add_argument("--held", default="kitsap", choices=CITIES)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--min_per_cond", type=int, default=30)
    ap.add_argument("--backbone", default="mobilenetv2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda"
    own = json.load(open(a.json))
    ref = dict(own["results_per_condition"]["out_" + a.held]["real"])
    ref["__all__"] = own["results"]["out_" + a.held]["real"]

    scans_tgt = scan_city(a.root, a.held, a.limit)
    thr_loc = fit_thresholds(scans_tgt)
    items = build_index(scans_tgt, thr_loc, a.held, a.min_per_cond)
    print("test pairs = %d (json says %d)" % (len(items), own["counts"]["test"]), flush=True)
    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
    model = load_model(a.ckpt, dev, a.backbone)

    n = len(items)
    idx = list(range(n))
    rng = np.random.RandomState(0)
    # group by tile, like the probe does
    by_lab = {}
    for i, it in enumerate(items):
        by_lab.setdefault(it["label"], []).append(i)
    tile_order = [i for f in sorted(by_lab) for i in by_lab[f]]

    variants = [
        ("bs4_index_order   [= training-script batching]", 4, idx),
        ("bs1_index_order", 1, idx),
        ("bs7_reversed", 7, idx[::-1]),
        ("bs4_permuted", 4, list(rng.permutation(n))),
        ("bs6_grouped_by_tile [~ probe batching]", 6, tile_order),
    ]
    res = {}
    conds = sorted(c for c in ref if c != "__all__") + ["__all__"]
    print("\n%-48s" % "variant" + "".join("%12s" % c for c in conds) + "   max|d| vs json")
    print("%-48s" % "json (run's own)" + "".join("%12.6f" % ref[c] for c in conds))
    for name, bs, order in variants:
        r = run(model, items, text_vecs, dev, bs, order)
        d = {c: r[c] - ref[c] for c in conds}
        res[name] = dict(iou=r, delta=d)
        print("%-48s" % name + "".join("%+12.2e" % d[c] for c in conds)
              + "   %.2e" % max(abs(v) for v in d.values()), flush=True)
    exact = all(res[variants[0][0]]["delta"][c] == 0.0 for c in conds)
    print("\nbs4 index-order reproduces json bit-exactly: %s" % exact)
    spread = max(abs(v) for k in res for v in res[k]["delta"].values())
    print("max |delta| over all variants and conditions: %.2e" % spread)
    json.dump(dict(held=a.held, backbone=a.backbone, ckpt=a.ckpt, n=n, ref=ref,
                   bs4_bit_exact=exact, max_abs_delta=spread, variants=res),
              open(a.out, "w", encoding="utf-8"), indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

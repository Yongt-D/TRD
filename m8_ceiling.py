"""
Text-blind ceiling for the M8 dual-definition setup.

For every held-out city, and for BOTH ground-truth definitions used in M8
(`out_`  = target-local percentiles, `outsrc_` = source percentiles), report
the IoU obtained by answering every condition with the WHOLE foreground mask.

That number is how much work the text is even allowed to do: a condition with
ceiling ~1.0 can be answered without reading the text at all, so a high
retained fraction there is not evidence of grounding (cf. Vienna, HANDOFF 3.5).

No model, no GPU, no training -- it reads the label rasters only. Aggregation
matches `evaluate()` in m7_grounding.py: global tp/fp/fn over the split, not a
mean of per-tile IoUs.
"""
import argparse, json, os, sys
from collections import Counter
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import CITIES, PHRASES, scan_city, fit_thresholds, build_index


def ceiling(items, scans):
    """IoU of predicting the full foreground for each condition.
    tp = |sub|, fp = |mask| - |sub|, fn = 0  ->  global tp/(tp+fp+fn)."""
    by_lab = {f: (lab, props) for f, lab, props, _ in scans}
    acc, tot = {}, [0.0, 0.0]
    for it in items:
        lab, props = by_lab[it["label"]]
        ids_all = [p["id"] for p in props]
        n_sub = float(np.isin(lab, it["ids"]).sum())
        n_all = float(np.isin(lab, ids_all).sum())
        a = acc.setdefault(it["cond"], [0.0, 0.0])
        a[0] += n_sub; a[1] += n_all
        tot[0] += n_sub; tot[1] += n_all
    out = {c: (s / m if m else float("nan")) for c, (s, m) in acc.items()}
    out["__all__"] = tot[0] / tot[1] if tot[1] else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/inria/train")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--min_per_cond", type=int, default=30)
    ap.add_argument("--out", default="E:/Remote/RSVLM_out/m8_ceiling.json")
    a = ap.parse_args()

    scans = {c: scan_city(a.root, c, a.limit) for c in CITIES}
    res = {}
    for held in CITIES:
        src = [c for c in CITIES if c != held]
        thr_src = fit_thresholds([s for c in src for s in scans[c]])
        thr_loc = fit_thresholds(scans[held])
        it_loc = build_index(scans[held], thr_loc, held, a.min_per_cond)
        it_src = build_index(scans[held], thr_src, held, a.min_per_cond)
        # in-domain reference: the source pool under source thresholds
        it_in = [it for c in src for it in build_index(scans[c], thr_src, c, a.min_per_cond)]
        res[held] = dict(
            out=ceiling(it_loc, scans[held]),
            outsrc=ceiling(it_src, scans[held]),
            in_domain=ceiling(it_in, [s for c in src for s in scans[c]]),
            n_out=dict(Counter(i["cond"] for i in it_loc)),
            n_outsrc=dict(Counter(i["cond"] for i in it_src)),
            thr_source={k: round(v, 2) for k, v in thr_src.items()},
            thr_local={k: round(v, 2) for k, v in thr_loc.items()},
        )
        print(f"\n=== held-out {held} ===", flush=True)
        conds = sorted(set(res[held]["out"]) | set(res[held]["outsrc"]))
        print(f"  {'condition':<12}{'ceil_out':>10}{'ceil_outsrc':>13}{'n_out':>8}")
        for c in conds:
            print(f"  {c:<12}{res[held]['out'].get(c, float('nan')):>10.3f}"
                  f"{res[held]['outsrc'].get(c, float('nan')):>13.3f}"
                  f"{res[held]['n_out'].get(c, 0):>8}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

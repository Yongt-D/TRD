"""
Confounder check for the M8 dual-definition decomposition.

M8 scores one model on the held-out city under two ground-truth definitions:
`out_` (target-local percentiles) and `outsrc_` (source percentiles). The
intended reading is "same model, same images, only the meaning of the word
changed". But the partition filter in build_index() -- keep a (tile, phrase)
pair only if the phrase is neither empty nor the whole mask -- is applied AFTER
thresholding, so the two definitions do not retain the same pairs
(e.g. kitsap: 1199 vs 991). Any difference in retained fraction could then be
partly a difference in TEST SET COMPOSITION rather than in semantic scale.

This script quantifies that, without a model:
  * size of each item set, and their intersection on (tile, phrase)
  * on the SHARED pairs, how much the target mask actually changes (IoU of the
    two sub-masks) -- this is the pure re-labelling effect
  * the text-blind ceiling restricted to the shared pairs, under both
    definitions -- so the aggregate ceiling shift can be split into
    "composition" and "re-labelling"

If the shared subset is large and the conclusions hold on it, the decomposition
is safe. If not, the honest statement is that out_/outsrc_ differ in two ways
at once and the scale component is confounded.
"""
import argparse, json, os, sys
from collections import Counter
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import CITIES, scan_city, fit_thresholds, build_index


def key(it):
    return (it["label"], it["cond"])


def masks(items, scans):
    by_lab = {f: (lab, props) for f, lab, props, _ in scans}
    out = {}
    for it in items:
        lab, _ = by_lab[it["label"]]
        out[key(it)] = np.isin(lab, it["ids"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/inria/train")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--min_per_cond", type=int, default=30)
    ap.add_argument("--out", default="E:/Remote/RSVLM_out/m8_setcheck.json")
    a = ap.parse_args()

    scans = {c: scan_city(a.root, c, a.limit) for c in CITIES}
    res = {}
    for held in CITIES:
        src = [c for c in CITIES if c != held]
        thr_src = fit_thresholds([s for c in src for s in scans[c]])
        thr_loc = fit_thresholds(scans[held])
        it_loc = build_index(scans[held], thr_loc, held, a.min_per_cond)
        it_src = build_index(scans[held], thr_src, held, a.min_per_cond)
        m_loc, m_src = masks(it_loc, scans[held]), masks(it_src, scans[held])
        shared = sorted(set(m_loc) & set(m_src))

        # pure re-labelling: on shared pairs, how different are the two answers?
        ious, chg = [], []
        by_lab = {f: (lab, props) for f, lab, props, _ in scans[held]}
        tp_l = tp_s = fg = 0.0
        for k in shared:
            A, B = m_loc[k], m_src[k]
            inter = float((A & B).sum()); uni = float((A | B).sum())
            ious.append(inter / uni if uni else 1.0)
            lab, props = by_lab[k[0]]
            full = np.isin(lab, [p["id"] for p in props])
            tp_l += float(A.sum()); tp_s += float(B.sum()); fg += float(full.sum())
        ious = np.array(ious) if ious else np.array([np.nan])

        res[held] = dict(
            n_out=len(it_loc), n_outsrc=len(it_src), n_shared=len(shared),
            frac_of_out=len(shared) / max(len(it_loc), 1),
            frac_of_outsrc=len(shared) / max(len(it_src), 1),
            relabel_iou_mean=float(np.nanmean(ious)),
            relabel_iou_median=float(np.nanmedian(ious)),
            frac_pairs_identical=float(np.mean(ious > 0.999)),
            ceil_shared_out=tp_l / fg if fg else float("nan"),
            ceil_shared_outsrc=tp_s / fg if fg else float("nan"),
            conds_out=dict(Counter(i["cond"] for i in it_loc)),
            conds_outsrc=dict(Counter(i["cond"] for i in it_src)),
            conds_shared=dict(Counter(c for _, c in shared)),
        )
        r = res[held]
        print(f"\n=== held-out {held} ===")
        print(f"  items: out={r['n_out']}  outsrc={r['n_outsrc']}  "
              f"shared={r['n_shared']} "
              f"({r['frac_of_out']:.1%} of out, {r['frac_of_outsrc']:.1%} of outsrc)")
        print(f"  on shared pairs, IoU(out-mask, outsrc-mask): "
              f"mean={r['relabel_iou_mean']:.3f} median={r['relabel_iou_median']:.3f}  "
              f"identical={r['frac_pairs_identical']:.1%}")
        print(f"  text-blind ceiling on shared pairs: "
              f"out={r['ceil_shared_out']:.3f}  outsrc={r['ceil_shared_outsrc']:.3f}")
        print(f"  {'cond':<11}{'n_out':>7}{'n_osrc':>8}{'n_shared':>10}")
        for c in sorted(set(r["conds_out"]) | set(r["conds_outsrc"])):
            print(f"  {c:<11}{r['conds_out'].get(c,0):>7}"
                  f"{r['conds_outsrc'].get(c,0):>8}{r['conds_shared'].get(c,0):>10}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

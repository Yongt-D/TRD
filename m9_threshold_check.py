"""
Is the baseline's out-of-domain collapse just a decision-threshold artefact?

`evaluate()` in m7_grounding.py binarises at a fixed 0.5. If the baseline's
logits are simply mis-calibrated on the target city, its low IoU (and low
real-minus-shuffled gap) would be an artefact of that threshold, and any method
that happens to recentre the logits would look like it had restored grounding
when it had only fixed calibration.

This re-evaluates a SAVED checkpoint over a sweep of thresholds in one forward
pass, reporting IoU(real), IoU(shuffled) and the gap at each. The number that
matters is the gap at each checkpoint's OWN best threshold ("oracle"): if the
baseline's oracle gap is still far below the method's, the effect is not
calibration.

Needs no retraining -- this is what --save_ckpt exists for.
"""
import argparse, json, os, random, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (CITIES, PHRASES, AttrSet, scan_city, fit_thresholds,
                          build_index, iou_from_counts)


@torch.no_grad()
def sweep(model, loader, dev, transform, ths):
    """one forward pass, tp/fp/fn accumulated separately for every threshold"""
    acc = {t: [0.0, 0.0, 0.0] for t in ths}
    model.eval()
    for x, y, t, _c, _cl in loader:
        x, y = x.to(dev), y.to(dev)
        t = transform(t.to(dev))
        logit = model.forward(x, t, return_intermediate=False)
        if logit.shape[-2:] != y.shape[-2:]:
            logit = torch.nn.functional.interpolate(logit, size=y.shape[-2:],
                                                    mode="bilinear", align_corners=False)
        prob = torch.sigmoid(logit)
        for th in ths:
            p = (prob > th).float()
            a = acc[th]
            a[0] += float((p * y).sum())
            a[1] += float((p * (1 - y)).sum())
            a[2] += float(((1 - p) * y).sum())
    return {t: iou_from_counts(*v) for t, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--held", default="kitsap", choices=CITIES)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--root", default="data/inria/train")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--min_per_cond", type=int, default=30)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--inv_cond", action="store_true",
                    help="set if the checkpoint was trained with --inv_cond, so the "
                         "architecture matches")
    ap.add_argument("--inv_cond_ratio", type=float, default=1.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    src = [c for c in CITIES if c != a.held]
    scans_src = {c: scan_city(a.root, c, a.limit) for c in src}
    scans_tgt = scan_city(a.root, a.held, a.limit)
    thr = fit_thresholds([s for c in src for s in scans_src[c]])
    thr_tgt = fit_thresholds(scans_tgt)                     # target-local, as in M8
    te_items = build_index(scans_tgt, thr_tgt, a.held, a.min_per_cond)

    # reconstruct the identical in-domain validation split
    tr_items = [it for c in src for it in build_index(scans_src[c], thr, c, a.min_per_cond)]
    random.shuffle(tr_items)
    n_val = max(1, int(0.1 * len(tr_items)))
    va_items = tr_items[:n_val]

    z = np.load("phrase_vecs.npz", allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}

    def mk(items):
        return torch.utils.data.DataLoader(
            AttrSet(items, text_vecs), batch_size=a.bs, shuffle=False,
            num_workers=a.workers, pin_memory=a.workers > 0)

    import yaml
    from train import create_cleaned_model
    cfg = yaml.safe_load(open("configs/seqlen_whu.yaml", encoding="utf-8"))
    model = create_cleaned_model(cfg, "cmce", "bge1").to(dev)
    if a.inv_cond:
        from alignment.cmce import DeformableVisualRefinerV5
        for m in model.modules():
            if isinstance(m, DeformableVisualRefinerV5):
                m.appearance_invariant = True
                m.appearance_invariant_ratio = a.inv_cond_ratio
    sd = torch.load(a.ckpt, map_location=dev)
    model.load_state_dict(sd)
    print(f"loaded {a.ckpt}", flush=True)

    Tstack = torch.tensor(np.stack([text_vecs[c] for c in PHRASES]))
    ths = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]

    out = {}
    for split, items in [("in_domain", va_items), (f"out_{a.held}", te_items)]:
        loader = mk(items)
        g = torch.Generator(device="cpu").manual_seed(a.seed)

        def shuffled(x):
            n = x.shape[0]
            if n == 1:
                return x
            p = torch.randperm(n, generator=g).to(x.device)
            fx = p == torch.arange(n, device=x.device)
            if fx.any():
                p[fx] = p[fx.roll(1)]
            return x[p]

        real = sweep(model, loader, dev, lambda x: x, ths)
        g = torch.Generator(device="cpu").manual_seed(a.seed)
        shuf = sweep(model, loader, dev, shuffled, ths)
        gaps = {t: real[t] - shuf[t] for t in ths}
        best = max(ths, key=lambda t: gaps[t])
        out[split] = dict(real=real, shuffled=shuf, gap=gaps,
                          gap_at_0p5=gaps[0.5], best_th=best, gap_at_best=gaps[best])
        print(f"\n  [{split}]  gap@0.50 = {gaps[0.5]:.4f}   "
              f"oracle gap = {gaps[best]:.4f} @ th={best}")
        print(f"    {'th':>6}{'real':>9}{'shuffled':>10}{'gap':>9}")
        for t in ths:
            mark = "  <- best" if t == best else ("  <- 0.5" if t == 0.5 else "")
            print(f"    {t:>6.2f}{real[t]:>9.4f}{shuf[t]:>10.4f}{gaps[t]:>9.4f}{mark}")

    gi, go = out["in_domain"], out[f"out_{a.held}"]
    summ = dict(ckpt=a.ckpt, tag=a.tag, held=a.held, seed=a.seed,
                retained_at_0p5=go["gap_at_0p5"] / gi["gap_at_0p5"] if gi["gap_at_0p5"] else None,
                retained_oracle=go["gap_at_best"] / gi["gap_at_best"] if gi["gap_at_best"] else None,
                in_best_th=gi["best_th"], out_best_th=go["best_th"])
    print("\n" + json.dumps(summ, indent=2))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(dict(summary=summ, splits=out), fh, indent=2)
        print("wrote", a.out)


if __name__ == "__main__":
    main()

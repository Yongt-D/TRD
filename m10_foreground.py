"""M10 Run B: how well does the *foreground* (all built structures) transfer?

Every method direction on the table (nested hedging, population-relative
predicates, population resampling) is bounded by one unmeasured quantity: the
quality of the predicted building foreground in an unseen city. The text-blind
ceiling in m8_ceiling.py is computed on the GROUND-TRUTH mask, so it is an
upper bound nobody can actually reach at test time.

This trains the *same* architecture on the *same* source cities with the same
budget, but with the full foreground as the target and a constant (in
distribution) text vector, so the only change is what is being predicted.
It then saves the weights; m10_probe.py does the analysis.

Nothing here is new dataset code: items are built with m7_grounding's own
build_index machinery and fed through its AttrSet with ids = every component,
so `sub` is exactly the foreground. That keeps the label-path resolution, and
therefore the LABEL LEAK guard, on the shared code path.
"""
import argparse, json, os, random, sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (CITIES, DOMAINS, PHRASES, AttrSet, evaluate, fit_thresholds,
                          iou_from_counts, scan_city, target_split)


def foreground_items(scans, city):
    """one item per tile, target = every component (area >= 20). The phrase is
    held constant, so the text carries no information and the model must learn
    the class, not the selection."""
    out = []
    for f, lab, props, _ in scans:
        ids_all = [p["id"] for p in props]
        if not ids_all:
            continue
        out.append(dict(label=f, cond="large", ids=ids_all, city=city, ceil=1.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--held", default="kitsap", choices=CITIES + list(DOMAINS),
                    help="an Inria city, or a cross-dataset target (DOMAINS: source = all five cities)")
    ap.add_argument("--limit", type=int, default=400,
                    help="first label tiles per city; a DOMAINS target takes min(limit, its preset)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--backbone", default="unet",
                    help="M11: visual backbone; 'unet' is the M10 path and is "
                         "bit-identical to before. See m11_backbones.")
    ap.add_argument("--backbone_scratch", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = "cuda"

    src = [c for c in CITIES if c != a.held]
    print(f"source = {src}\nheld-out = {a.held}", flush=True)
    limit_tgt = target_split(a.held, a.limit)[0]          # == a.limit for an Inria city
    if a.held in DOMAINS:
        print(f"  cross-dataset target: test = first {limit_tgt} {a.held} tiles, "
              f"source = first {a.limit} tiles per city", flush=True)
    scans_src = {c: scan_city(a.root, c, a.limit) for c in src}
    scans_tgt = scan_city(a.root, a.held, limit_tgt)

    tr_items = [it for c in src for it in foreground_items(scans_src[c], c)]
    te_items = foreground_items(scans_tgt, a.held)
    random.shuffle(tr_items)
    n_val = max(1, int(0.1 * len(tr_items)))
    va_items, tr_items = tr_items[:n_val], tr_items[n_val:]
    print(f"train={len(tr_items)} val(in-domain)={len(va_items)} test({a.held})={len(te_items)}",
          flush=True)

    z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "phrase_vecs.npz"), allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
    assert set(text_vecs) == set(PHRASES)
    print("  text vectors loaded from phrase_vecs.npz", flush=True)

    def mk(items, sh):
        return torch.utils.data.DataLoader(
            AttrSet(items, text_vecs), batch_size=a.bs, shuffle=sh,
            num_workers=a.workers, pin_memory=a.workers > 0,
            persistent_workers=a.workers > 0,
            prefetch_factor=4 if a.workers > 0 else None)
    tr, va, te = mk(tr_items, True), mk(va_items, False), mk(te_items, False)

    import yaml
    from train import create_cleaned_model
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           "configs/seqlen_whu.yaml"), encoding="utf-8"))
    model = create_cleaned_model(cfg, "cmce", "bge1")
    if a.backbone != "unet":
        from m11_backbones import build_backbone
        model.backbone = build_backbone(a.backbone, in_channels=3, out_channels=1,
                                        pretrained=not a.backbone_scratch)
        print(f"  backbone replaced: {a.backbone} "
              f"(pretrained={not a.backbone_scratch})", flush=True)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=2.5e-4)
    lossf = nn.BCEWithLogitsLoss()

    for ep in range(a.epochs):
        model.train(); tot = 0.0
        for x, y, t, _, _ in tr:
            x, y, t = x.to(dev), y.to(dev), t.to(dev)
            logit = model.forward(x, t, return_intermediate=False)
            if logit.shape[-2:] != y.shape[-2:]:
                logit = torch.nn.functional.interpolate(
                    logit, size=y.shape[-2:], mode="bilinear", align_corners=False)
            l = lossf(logit, y)
            opt.zero_grad(); l.backward(); opt.step()
            tot += float(l) * x.size(0)
        print(f"  ep{ep+1}/{a.epochs} loss={tot/max(1,len(tr_items)):.4f}", flush=True)

    ident = lambda x: x
    res = dict(in_domain=evaluate(model, va, dev, ident),
               out=evaluate(model, te, dev, ident))
    res["retained"] = res["out"] / res["in_domain"] if res["in_domain"] > 1e-9 else float("nan")
    print(f"\nFOREGROUND IoU  in-domain={res['in_domain']:.4f}  "
          f"{a.held}={res['out']:.4f}  ratio={res['retained']:.3f}", flush=True)

    cp = os.path.join(a.out, f"M10fg_{a.held}_s{a.seed}.pt")
    torch.save(model.state_dict(), cp)
    p = os.path.join(a.out, f"M10fg_{a.held}_s{a.seed}.json")
    rec = dict(held_out=a.held, seed=a.seed, epochs=a.epochs, limit=a.limit,
               backbone=a.backbone,
               counts=dict(train=len(tr_items), val=len(va_items), test=len(te_items)),
               foreground_iou=res)
    if a.held in DOMAINS:                                  # appended: Inria jsons are unchanged
        rec["target_split"] = dict(source_limit=a.limit, test_tiles=limit_tgt)
    json.dump(rec, open(p, "w", encoding="utf-8"), indent=2)
    print("wrote", cp, flush=True)
    print("wrote", p, flush=True)


if __name__ == "__main__":
    main()

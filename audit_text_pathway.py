"""
Text-pathway load-bearing audit -- the verdict instrument for the seq-len experiment.

Replicates the protocol already used in this project's rebuttal
(results/rebuttal/r1q7_text_negative_control_inria.json): evaluate ONE trained
checkpoint on the same test set under four text conditions and see whether the
prediction moves at all.

  real       each image's own text feature
  shuffled   fixed derangement -- every image gets a different image's text
  mean       the dataset-mean text feature for every image
  zero       zeros

If real / shuffled / mean / zero land within noise of each other, the text
pathway carries nothing and the model is textless, whatever its IoU.
The published CRBS numbers sit inside +-0.003 IoU of one another.

Two thresholds are reported per condition, mirroring the existing protocol:
  honest  threshold chosen on validation (stored in the checkpoint)
  oracle  best threshold on the test set itself (upper bound, not deployable)

Usage:
  python audit_text_pathway.py --ckpt <path/best_model.pth> --text-type bge3
"""
import argparse, json, sys
import numpy as np
import torch

sys.path.insert(0, ".")
from train import create_cleaned_model, create_data_loaders          # noqa: E402


def stats_over_grid(model, loader, device, transform, grid):
    """Accumulate global tp/fp/fn over a threshold grid (global, not per-image,
    matching the existing protocol_note: 'global tp/fp/fn accumulated over the
    full target test set')."""
    tp = np.zeros(len(grid)); fp = np.zeros(len(grid)); fn = np.zeros(len(grid))
    model.eval()
    with torch.no_grad():
        for batch in loader:
            img = batch["image"].to(device)
            msk = batch["mask"].to(device).float()
            txt = batch.get("text_features")
            txt = None if txt is None else transform(txt.to(device))
            logits = model.forward(img, txt, return_intermediate=False)
            if logits.shape[-2:] != msk.shape[-2:]:
                logits = torch.nn.functional.interpolate(
                    logits, size=msk.shape[-2:], mode="bilinear", align_corners=False)
            prob = torch.sigmoid(logits)
            if msk.dim() == 3:
                msk = msk.unsqueeze(1)
            for i, th in enumerate(grid):
                pred = (prob > th).float()
                tp[i] += float((pred * msk).sum())
                fp[i] += float((pred * (1 - msk)).sum())
                fn[i] += float(((1 - pred) * msk).sum())
    return tp, fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="configs/seqlen_whu.yaml")
    ap.add_argument("--text-type", required=True)
    ap.add_argument("--alignment", default="cmce")
    ap.add_argument("--seed", type=int, default=20260908)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import yaml
    config = yaml.safe_load(open(a.config, encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = create_cleaned_model(config, a.alignment, a.text_type).to(device)
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    honest_th = float(ck.get("best_threshold", 0.5))
    print(f"loaded {a.ckpt}\n  honest threshold from val = {honest_th:.2f}", flush=True)

    _, _, test_loader = create_data_loaders(config, a.alignment, a.text_type)

    # dataset mean text feature, and a fixed derangement, computed once
    feats = []
    for batch in test_loader:
        t = batch.get("text_features")
        if t is not None:
            feats.append(t)
    T = torch.cat(feats, 0)
    mean_feat = T.mean(0, keepdim=True).to(device)
    print(f"  text features {tuple(T.shape)}  ->  mean {tuple(mean_feat.shape)}", flush=True)

    g = torch.Generator().manual_seed(a.seed)

    def shuffled(x):
        n = x.shape[0]
        if n == 1:
            return x
        perm = torch.randperm(n, generator=g).to(x.device)
        fixed = perm == torch.arange(n, device=x.device)
        if fixed.any():                       # make it a derangement
            perm[fixed] = perm[fixed.roll(1)]
        return x[perm]

    # ADDED CONTROL (not part of the pre-registered gate): vectors matched to the
    # per-dimension mean/std of real text features. They are statistically
    # "text-like" but carry no semantics, which separates "the pathway needs a
    # plausible in-distribution vector" from "the pathway needs real text".
    t_mean = T.mean(0, keepdim=True).to(device)
    t_std = T.std(0, keepdim=True).to(device)

    def noise(x):
        return t_mean + t_std * torch.randn(x.shape, generator=None, device=x.device)

    conds = {
        "real": lambda x: x,
        "noise": noise,
        "shuffled": shuffled,
        "mean": lambda x: mean_feat.expand_as(x).clone(),
        "zero": lambda x: torch.zeros_like(x),
    }

    grid = [round(0.05 + 0.01 * i, 2) for i in range(91)]
    hi = grid.index(min(grid, key=lambda t: abs(t - honest_th)))
    out = {"ckpt": a.ckpt, "text_type": a.text_type, "honest_threshold": honest_th,
           "protocol": "global tp/fp/fn over the full test set", "conditions": {}}

    for name, fn_ in conds.items():
        tp, fp, fnn = stats_over_grid(model, test_loader, device, fn_, grid)
        iou = tp / np.maximum(tp + fp + fnn, 1e-9)
        oi = int(np.argmax(iou))
        out["conditions"][name] = {
            "honest": {"threshold": grid[hi], "iou": float(iou[hi])},
            "oracle": {"threshold": grid[oi], "iou": float(iou[oi])},
        }
        print(f"  {name:9} honest IoU={iou[hi]:.4f} @{grid[hi]:.2f}   "
              f"oracle IoU={iou[oi]:.4f} @{grid[oi]:.2f}", flush=True)

    r = out["conditions"]
    # gate as pre-registered (zero included, and its OOD nature is reported
    # separately in the write-up); "noise" is an added control, excluded here.
    spread = max(abs(r["real"]["honest"]["iou"] - r[k]["honest"]["iou"])
                 for k in ("shuffled", "mean", "zero"))
    out["in_distribution_gaps"] = {
        k: float(r["real"]["honest"]["iou"] - r[k]["honest"]["iou"])
        for k in ("shuffled", "mean", "noise") if k in r}
    out["max_abs_gap_vs_real_honest"] = float(spread)
    out["load_bearing"] = bool(spread >= 0.01)
    out["reference_published_spread"] = 0.003
    print(f"\n  max |real - (shuffled|mean|zero)| = {spread:.4f}"
          f"   -> text pathway {'LOAD-BEARING' if spread >= 0.01 else 'DECORATIVE'}", flush=True)

    p = a.out or f"audit_{a.text_type}.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print("wrote", p, flush=True)


if __name__ == "__main__":
    main()

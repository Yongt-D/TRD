"""Zero-retraining extended metrics & radiometric perturbation evaluator for Major Revision.

Addresses:
  - Reviewer 2 C3: Pr@X (Pr@0.5, Pr@0.6, Pr@0.7) expression accuracy metrics
  - Reviewer 3 C2: Complementary segmentation metrics beyond IoU (mIoU, F1, Precision, Recall)
  - Reviewer 2 C6/C9: Boundary F1 (BF1, 2-px tolerance) for detail/boundary preservation
  - Reviewer 2 C5: Controlled radiometric perturbations (brightness, contrast, gamma, haze)

Reuses exact data-loading and model-loading functions from m7_grounding.py and m10_probe.py
(preserving the LABEL LEAK guard and exact target-local ground truth definition).

Usage (self-test on CPU, no external data needed):
    python CRBS_MT/eval_extended_metrics.py --self_test

Usage (real checkpoint evaluation):
    python CRBS_MT/eval_extended_metrics.py \
        --root data/inria/train \
        --held austin --backbone mobilenetv2 \
        --ckpt E:/Remote/RSVLM_out/m18l2_final/m18l2/M18rk_mobilenetv2_austin_s42.pt \
        --out E:/Remote/RSVLM_out/rev_metrics/rk_austin_s42.json \
        --expected_oiou 0.3581 --perturb
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (
    CITIES, AttrSet, build_index, fit_thresholds, iou_from_counts, scan_city,
)
try:
    from m7_grounding import DOMAINS, target_split
except ImportError:
    DOMAINS = {}
    def target_split(held, limit, adapt_offset=None, adapt_n=None):
        return limit, (400 if adapt_offset is None else adapt_offset), (400 if adapt_n is None else adapt_n)
from m10_probe import HERE, load_model

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

PERTURBATIONS = ("clean", "bright_lo", "bright_hi", "contrast_lo", "gamma_dark", "haze")


def apply_radiometric_perturbation(x_norm: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply physical radiometric/atmospheric perturbation in [0, 1] RGB space, then re-normalize."""
    if mode == "clean":
        return x_norm
    mean = IMAGENET_MEAN.to(x_norm.device, x_norm.dtype)
    std = IMAGENET_STD.to(x_norm.device, x_norm.dtype)
    img = (x_norm * std + mean).clamp(0.0, 1.0)
    if mode == "bright_lo":
        img = (img * 0.75).clamp(0.0, 1.0)
    elif mode == "bright_hi":
        img = (img * 1.25).clamp(0.0, 1.0)
    elif mode == "contrast_lo":
        img = (0.65 * (img - 0.5) + 0.5).clamp(0.0, 1.0)
    elif mode == "gamma_dark":
        img = img.clamp(min=1e-6).pow(1.5).clamp(0.0, 1.0)
    elif mode == "haze":
        # Koschmieder atmospheric scattering: I' = (1 - beta)*I + beta*A
        img = (0.75 * img + 0.25 * 0.90).clamp(0.0, 1.0)
    else:
        raise ValueError(f"Unknown perturbation mode: {mode}")
    return (img - mean) / std


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    """Extract 1-pixel binary contour of a boolean mask."""
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    eroded = ndimage.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return mask & (~eroded)


def boundary_f1_pair(pred: np.ndarray, gt: np.ndarray, tol: int = 2) -> float:
    """Boundary F1 (BF1) with pixel tolerance `tol` (Csurka et al. / Perazzi et al. convention)."""
    pb = mask_boundary(pred)
    gb = mask_boundary(gt)
    n_pb = int(pb.sum())
    n_gb = int(gb.sum())
    if n_pb == 0 and n_gb == 0:
        return 1.0
    if n_pb == 0 or n_gb == 0:
        return 0.0
    struct = ndimage.generate_binary_structure(2, 2)
    gb_dil = ndimage.binary_dilation(gb, structure=struct, iterations=tol)
    pb_dil = ndimage.binary_dilation(pb, structure=struct, iterations=tol)
    prec = float((pb & gb_dil).sum()) / n_pb
    rec = float((gb & pb_dil).sum()) / n_gb
    if prec + rec == 0.0:
        return 0.0
    return float(2.0 * prec * rec / (prec + rec))


class ExtendedMetricAccumulator:
    """Computes oIoU, mIoU, F1, Precision, Recall, Pr@0.5/0.6/0.7, and Boundary F1 (overall & per condition)."""

    def __init__(self, bf1_tol: int = 2, compute_bf1: bool = True):
        self.bf1_tol = bf1_tol
        self.compute_bf1 = compute_bf1
        self.counts = defaultdict(lambda: [0.0, 0.0, 0.0])  # tp, fp, fn
        self.pair_ious = defaultdict(list)
        self.pair_bf1s = defaultdict(list)

    def add(self, cond: str, pred_bool: np.ndarray, gt_bool: np.ndarray):
        tp = float(np.logical_and(pred_bool, gt_bool).sum())
        fp = float(np.logical_and(pred_bool, ~gt_bool).sum())
        fn = float(np.logical_and(~pred_bool, gt_bool).sum())
        denom = tp + fp + fn
        piou = float(tp / denom) if denom > 0 else 1.0
        bf1 = boundary_f1_pair(pred_bool, gt_bool, self.bf1_tol) if self.compute_bf1 else None
        for k in (cond, "__all__"):
            c = self.counts[k]
            c[0] += tp
            c[1] += fp
            c[2] += fn
            self.pair_ious[k].append(piou)
            if bf1 is not None:
                self.pair_bf1s[k].append(bf1)

    def summarize(self) -> dict:
        out = {}
        for k, (tp, fp, fn) in self.counts.items():
            ious = np.asarray(self.pair_ious[k], dtype=np.float64)
            prec = float(tp / max(tp + fp, 1e-9))
            rec = float(tp / max(tp + fn, 1e-9))
            f1 = float(2.0 * tp / max(2.0 * tp + fp + fn, 1e-9))
            rec_dict = dict(
                n_pairs=int(len(ious)),
                oIoU=iou_from_counts(tp, fp, fn),
                mIoU=float(ious.mean()) if len(ious) else 0.0,
                F1=f1,
                Precision=prec,
                Recall=rec,
                Pr50=float((ious >= 0.5).mean()) if len(ious) else 0.0,
                Pr60=float((ious >= 0.6).mean()) if len(ious) else 0.0,
                Pr70=float((ious >= 0.7).mean()) if len(ious) else 0.0,
            )
            if self.compute_bf1 and self.pair_bf1s[k]:
                rec_dict["BF1"] = float(np.mean(self.pair_bf1s[k]))
            out[k] = rec_dict
        return out


@torch.no_grad()
def evaluate_extended(model, loader, dev, th: float = 0.5, mode: str = "clean", compute_bf1: bool = True):
    acc = ExtendedMetricAccumulator(bf1_tol=2, compute_bf1=compute_bf1)
    model.eval()
    for x, y, t, conds, _ in loader:
        x = apply_radiometric_perturbation(x.to(dev), mode)
        t = t.to(dev)
        logit = model.forward(x, t, return_intermediate=False)
        if logit.shape[-2:] != y.shape[-2:]:
            logit = torch.nn.functional.interpolate(
                logit, size=y.shape[-2:], mode="bilinear", align_corners=False
            )
        preds = (torch.sigmoid(logit) > th).cpu().numpy()[:, 0]
        gts = (y.numpy()[:, 0] > 0.5)
        for i, cond in enumerate(conds):
            acc.add(cond, preds[i], gts[i])
    return acc.summarize()


def self_test():
    """Verify metric formulas and radiometric transforms on synthetic data (CPU-only)."""
    acc = ExtendedMetricAccumulator(bf1_tol=2, compute_bf1=True)
    # Pair 1: exact match (IoU=1.0, F1=1.0, BF1=1.0, Pr50/60/70=1)
    gt1 = np.zeros((64, 64), dtype=bool)
    gt1[10:30, 10:30] = True
    acc.add("large", gt1.copy(), gt1)
    # Pair 2: shifted by 1 px (within 2-px BF1 tol, high IoU > 0.8)
    gt2 = np.zeros((64, 64), dtype=bool)
    gt2[20:40, 20:40] = True
    pr2 = np.zeros((64, 64), dtype=bool)
    pr2[21:41, 20:40] = True
    acc.add("small", pr2, gt2)
    # Pair 3: empty prediction (IoU=0.0, BF1=0.0)
    pr3 = np.zeros((64, 64), dtype=bool)
    acc.add("small", pr3, gt2)

    s = acc.summarize()
    all_m = s["__all__"]
    assert all_m["n_pairs"] == 3
    assert abs(all_m["Pr50"] - 2.0 / 3.0) < 1e-6, all_m
    assert abs(all_m["Pr70"] - 2.0 / 3.0) < 1e-6, all_m
    assert abs(s["large"]["oIoU"] - 1.0) < 1e-6
    assert abs(s["large"]["BF1"] - 1.0) < 1e-6
    assert s["small"]["BF1"] > 0.49, s["small"]  # mean of ~1.0 and 0.0

    # Test all radiometric perturbations preserve shape and finite values
    x = torch.randn(2, 3, 64, 64)
    for mode in PERTURBATIONS:
        xp = apply_radiometric_perturbation(x, mode)
        assert xp.shape == x.shape and torch.isfinite(xp).all(), mode
    print("eval_extended_metrics.py SELF-TEST PASSED:", json.dumps(all_m, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--root", default="data/inria/train")
    ap.add_argument("--held", default="austin", choices=CITIES + list(DOMAINS))
    ap.add_argument("--backbone", default="mobilenetv2")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--min_per_cond", type=int, default=30)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--expected_oiou", type=float, default=None,
                    help="optional integrity check against published JSON oIoU (tol 1e-4)")
    ap.add_argument("--perturb", action="store_true",
                    help="also evaluate controlled radiometric/atmospheric perturbations")
    ap.add_argument("--no_bf1", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        self_test()
        return

    assert a.ckpt and a.out, "--ckpt and --out are required unless --self_test is set"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    limit_tgt = target_split(a.held, a.limit)[0]
    scans_tgt = scan_city(a.root, a.held, limit_tgt)
    thr_tgt = fit_thresholds(scans_tgt)
    te_items = build_index(scans_tgt, thr_tgt, a.held, a.min_per_cond)

    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
    loader = torch.utils.data.DataLoader(
        AttrSet(te_items, text_vecs), batch_size=a.bs, shuffle=False,
        num_workers=a.workers, pin_memory=(dev == "cuda" and a.workers > 0),
    )

    model = load_model(a.ckpt, dev, a.backbone)
    clean_res = evaluate_extended(model, loader, dev, mode="clean", compute_bf1=not a.no_bf1)
    oiou = clean_res["__all__"]["oIoU"]
    print(f"[{a.held}] clean oIoU={oiou:.4f} mIoU={clean_res['__all__']['mIoU']:.4f} "
          f"F1={clean_res['__all__']['F1']:.4f} P={clean_res['__all__']['Precision']:.4f} "
          f"R={clean_res['__all__']['Recall']:.4f} Pr@0.5={clean_res['__all__']['Pr50']:.4f} "
          f"Pr@0.7={clean_res['__all__']['Pr70']:.4f} BF1={clean_res['__all__'].get('BF1', -1):.4f}", flush=True)

    init_check = None
    if a.expected_oiou is not None:
        diff = abs(oiou - a.expected_oiou)
        init_check = dict(expected=a.expected_oiou, measured=oiou, abs_diff=diff, ok=(diff < 1e-4))
        assert init_check["ok"], f"oIoU mismatch: {init_check}"

    perturb_res = {}
    if a.perturb:
        for mode in PERTURBATIONS:
            if mode == "clean":
                perturb_res[mode] = clean_res["__all__"]
            else:
                pr = evaluate_extended(model, loader, dev, mode=mode, compute_bf1=False)
                perturb_res[mode] = pr["__all__"]
                print(f"  [{mode:<11}] oIoU={pr['__all__']['oIoU']:.4f} F1={pr['__all__']['F1']:.4f} "
                      f"Pr@0.5={pr['__all__']['Pr50']:.4f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rec = dict(
        held_out=a.held,
        backbone=a.backbone,
        ckpt=os.path.basename(a.ckpt),
        n_test_pairs=len(te_items),
        device=dev,
        init_check=init_check,
        clean=clean_res,
        perturbations=perturb_res if a.perturb else None,
    )
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()

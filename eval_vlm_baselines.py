"""Zero-shot VLM & Open-Vocabulary Baselines Evaluator (RemoteCLIP, GeoRSCLIP, Grounding DINO).

Addresses Reviewer 2 C4:
  "Typically, RemoteCLIP, GeoRSCLIP, and Grounding DINO are used for satellite imagery
   to achieve deep semantic understanding and formulate text-based rules. Compare their
   performance with the proposed approach."

Protocols (pure inference, zero training, evaluated on exact 5-city Inria test splits):
  1. RemoteCLIP / GeoRSCLIP (open_clip ViT-B-32 / ViT-L-14):
     Uses the frozen MobileNetV2 foreground model F_j to propose building components,
     crops each component with 1.5x context padding, scores cosine similarity margin
     against positive vs. antonym attribute prompts, and evaluates both:
       - `margin_pos`: select components with positive similarity margin (> 0)
       - `top30_city`: select top 30% of components per city by similarity margin
         (matching the 30/70 population-relative task definition without labels)
  2. Grounding DINO (transformers `IDEA-Research/grounding-dino-tiny` Swin-T):
     Zero-shot open-vocabulary detection prompted with the 6 building attribute phrases.
     Evaluated in two modes:
       - `box`: union of detected bounding boxes (box threshold 0.25)
       - `box_fg`: union of detected boxes intersected with predicted foreground mask F_j
         (avoids unfairly penalizing rectangular boxes on fine building footprints)

Reports oIoU, mIoU, F1, Precision, Recall, Pr@0.5, Pr@0.7, BF1, parameter count,
and mean inference latency per tile.

Usage (CPU self-test of scoring & metric pipeline without downloading weights):
    python CRBS_MT/eval_vlm_baselines.py --self_test
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (
    CITIES, PHRASES, build_index, components, fit_thresholds, scan_city,
)
try:
    from m7_grounding import target_split
except ImportError:
    def target_split(held, limit, adapt_offset=None, adapt_n=None):
        return limit, (400 if adapt_offset is None else adapt_offset), (400 if adapt_n is None else adapt_n)
from m10_probe import HERE, load_model
from m15_containment import MEAN, STD, fwd
from eval_extended_metrics import ExtendedMetricAccumulator

CONDS = list(PHRASES)

CLIP_PROMPT_PAIRS = {
    "large":     ("an aerial remote sensing photo of a large building",
                  "an aerial remote sensing photo of a small building"),
    "small":     ("an aerial remote sensing photo of a small building",
                  "an aerial remote sensing photo of a large building"),
    "elongated": ("an aerial remote sensing photo of a long elongated rectangular building",
                  "an aerial remote sensing photo of a square compact building"),
    "compact":   ("an aerial remote sensing photo of a square compact building",
                  "an aerial remote sensing photo of a long elongated rectangular building"),
    "clustered": ("an aerial remote sensing photo of densely clustered buildings close together",
                  "an aerial remote sensing photo of an isolated standalone building"),
    "isolated":  ("an aerial remote sensing photo of an isolated standalone building",
                  "an aerial remote sensing photo of densely clustered buildings close together"),
}

GDINO_PROMPTS = {
    "large":     "large building .",
    "small":     "small building .",
    "elongated": "elongated building .",
    "compact":   "compact building .",
    "clustered": "clustered buildings .",
    "isolated":  "isolated building .",
}


def resolve_image_path(label_path: str) -> str:
    """Resolve RGB image path from label path with LABEL LEAK guard."""
    lab_dir, fname = os.path.split(label_path)
    img_dir = os.path.join(os.path.dirname(lab_dir), "images")
    img_p = os.path.join(img_dir, fname)
    if not os.path.exists(img_p):
        import glob
        cand = sorted(glob.glob(os.path.join(img_dir, os.path.splitext(fname)[0] + ".*")))
        if not cand:
            raise FileNotFoundError(label_path)
        img_p = cand[0]
    if os.path.normcase(os.path.abspath(img_p)) == os.path.normcase(os.path.abspath(label_path)):
        raise RuntimeError(f"LABEL LEAK: {img_p}")
    return img_p


def crop_component(pil_img: Image.Image, lab: np.ndarray, comp_id: int, pad_scale: float = 1.5) -> Image.Image:
    ys, xs = np.where(lab == comp_id)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = y1 - y0, x1 - x0
    side = max(16, int(round(max(h, w) * pad_scale)))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    H, W = lab.shape
    ny0 = max(0, cy - side // 2)
    nx0 = max(0, cx - side // 2)
    ny1 = min(H, ny0 + side)
    nx1 = min(W, nx0 + side)
    return pil_img.crop((nx0, ny0, nx1, ny1))


def select_by_clip_scores(all_scores: dict, te_items: list, plabs_by_label: dict,
                          gt_labs_by_label: dict, mode: str = "top30_city") -> dict:
    """Aggregate CLIP component margins into masks and compute extended metrics.

    all_scores: dict[(label_path, comp_id, cond)] -> float margin
    """
    # Compute 70th-percentile cutoff per condition across all predicted components in the city
    cutoffs = {}
    for c in CONDS:
        vals = [v for (_, _, cc), v in all_scores.items() if cc == c]
        cutoffs[c] = float(np.percentile(vals, 70)) if (vals and mode == "top30_city") else 0.0

    acc = ExtendedMetricAccumulator(bf1_tol=2, compute_bf1=True)
    for it in te_items:
        lp, cond = it["label"], it["cond"]
        plab = plabs_by_label[lp]
        gt_sub = np.isin(gt_labs_by_label[lp], it["ids"])
        thr = cutoffs[cond]
        sel_ids = [cid for cid in np.unique(plab) if cid > 0 and all_scores.get((lp, int(cid), cond), -1e9) >= thr]
        pred_sub = np.isin(plab, sel_ids) if sel_ids else np.zeros_like(gt_sub, dtype=bool)
        acc.add(cond, pred_sub, gt_sub)
    return acc.summarize()


def self_test():
    """Verify crop extraction, CLIP percentile selection, box-fg intersection, and metrics on CPU."""
    H, W = 64, 64
    pil = Image.fromarray(np.random.randint(0, 255, (H, W, 3), dtype=np.uint8))
    plab = np.zeros((H, W), dtype=np.int32)
    plab[5:25, 5:25] = 1
    plab[40:50, 40:50] = 2
    crop = crop_component(pil, plab, 1)
    assert crop.size[0] >= 16 and crop.size[1] >= 16

    scores = {("t1", 1, "large"): 0.25, ("t1", 2, "large"): -0.10}
    te_items = [dict(label="t1", cond="large", ids=[1])]
    res_pos = select_by_clip_scores(scores, te_items, {"t1": plab}, {"t1": plab}, mode="margin_pos")
    res_top = select_by_clip_scores(scores, te_items, {"t1": plab}, {"t1": plab}, mode="top30_city")
    assert abs(res_pos["__all__"]["oIoU"] - 1.0) < 1e-6, res_pos
    assert abs(res_top["__all__"]["oIoU"] - 1.0) < 1e-6, res_top

    # Box-fg intersection check
    box_mask = np.zeros((H, W), dtype=bool)
    box_mask[3:28, 3:28] = True
    fg_mask = plab > 0
    inter_mask = box_mask & fg_mask
    assert np.array_equal(inter_mask, plab == 1)
    print("eval_vlm_baselines.py SELF-TEST PASSED.")


@torch.no_grad()
def run_clip_family(model_kind: str, model_arch: str, ckpt_vlm: str, root: str, held: str,
                    ckpt_fg: str, backbone: str, limit: int, min_per_cond: int, dev: str, out: str):
    """Evaluate RemoteCLIP or GeoRSCLIP via open_clip on predicted foreground component crops."""
    import open_clip

    limit_tgt = target_split(held, limit)[0]
    scans_tgt = scan_city(root, held, limit_tgt)
    thr_tgt = fit_thresholds(scans_tgt)
    te_items = build_index(scans_tgt, thr_tgt, held, min_per_cond)
    gt_labs = {f: lab for f, lab, _, _ in scans_tgt}

    # 1. Extract predicted components with frozen foreground model
    fg = load_model(ckpt_fg, dev, backbone)
    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    t_fg = torch.from_numpy({str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}["large"]).to(dev)[None]

    unique_labels = sorted({it["label"] for it in te_items})
    plabs, pprops = {}, {}
    for lp in unique_labels:
        img_p = resolve_image_path(lp)
        arr = np.array(Image.open(img_p).convert("RGB"), np.float32) / 255.0
        x = (torch.from_numpy(arr).permute(2, 0, 1)[None] - MEAN) / STD
        pm = torch.sigmoid(fwd(fg, x.to(dev), t_fg, arr.shape[:2])).cpu().numpy()[0, 0] > 0.5
        plab, props = components(pm)
        plabs[lp] = plab.astype(np.int32)
        pprops[lp] = props
    del fg
    if dev == "cuda":
        torch.cuda.empty_cache()

    # 2. Load RemoteCLIP / GeoRSCLIP via open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(model_arch)
    tokenizer = open_clip.get_tokenizer(model_arch)
    state = torch.load(ckpt_vlm, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    msg = model.load_state_dict(state, strict=False)
    print(f"[{model_kind}] loaded {ckpt_vlm}: missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}", flush=True)
    assert len(msg.missing_keys) == 0, f"Missing keys loading {ckpt_vlm}: {msg.missing_keys[:10]}"
    model = model.to(dev).eval()
    n_params = sum(p.numel() for p in model.parameters())

    # Encode positive & negative prompts
    text_pos, text_neg = {}, {}
    for c, (p_pos, p_neg) in CLIP_PROMPT_PAIRS.items():
        toks = tokenizer([p_pos, p_neg]).to(dev)
        tf = model.encode_text(toks)
        tf = tf / tf.norm(dim=-1, keepdim=True)
        text_pos[c] = tf[0]
        text_neg[c] = tf[1]

    # 3. Score every predicted component crop
    all_scores = {}
    t0 = time.perf_counter()
    for lp in unique_labels:
        props = pprops[lp]
        if not props:
            continue
        pil = Image.open(resolve_image_path(lp)).convert("RGB")
        crops = [preprocess(crop_component(pil, plabs[lp], p["id"])) for p in props]
        batch = torch.stack(crops).to(dev)
        # chunk to bound VRAM
        feats = []
        for s_i in range(0, len(crops), 64):
            f_i = model.encode_image(batch[s_i:s_i + 64])
            f_i = f_i / f_i.norm(dim=-1, keepdim=True)
            feats.append(f_i)
        vf = torch.cat(feats, dim=0)  # [N_comp, D]
        for c in CONDS:
            margins = (vf @ (text_pos[c] - text_neg[c])).cpu().numpy()
            for p_obj, sc in zip(props, margins):
                all_scores[(lp, int(p_obj["id"]), c)] = float(sc)
    elapsed = time.perf_counter() - t0

    res_pos = select_by_clip_scores(all_scores, te_items, plabs, gt_labs, mode="margin_pos")
    res_top = select_by_clip_scores(all_scores, te_items, plabs, gt_labs, mode="top30_city")
    rec = dict(
        method=model_kind, arch=model_arch, held_out=held, params=n_params,
        ms_per_tile=1000.0 * elapsed / max(len(unique_labels), 1),
        margin_pos=res_pos, top30_city=res_top,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print(f"[{model_kind}/{held}] top30 oIoU={res_top['__all__']['oIoU']:.4f} "
          f"F1={res_top['__all__']['F1']:.4f} Pr@0.5={res_top['__all__']['Pr50']:.4f} "
          f"params={n_params/1e6:.1f}M ms/tile={rec['ms_per_tile']:.1f}", flush=True)


@torch.no_grad()
def run_grounding_dino(model_id: str, root: str, held: str, ckpt_fg: str, backbone: str,
                       limit: int, min_per_cond: int, box_thr: float, dev: str, out: str):
    """Evaluate zero-shot Grounding DINO (box mask and box-intersected-with-F_j mask)."""
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    limit_tgt = target_split(held, limit)[0]
    scans_tgt = scan_city(root, held, limit_tgt)
    thr_tgt = fit_thresholds(scans_tgt)
    te_items = build_index(scans_tgt, thr_tgt, held, min_per_cond)
    gt_labs = {f: lab for f, lab, _, _ in scans_tgt}

    # Predicted foreground masks F_j for box_fg mode
    fg = load_model(ckpt_fg, dev, backbone)
    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    t_fg = torch.from_numpy({str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}["large"]).to(dev)[None]
    unique_labels = sorted({it["label"] for it in te_items})
    fg_masks = {}
    for lp in unique_labels:
        arr = np.array(Image.open(resolve_image_path(lp)).convert("RGB"), np.float32) / 255.0
        x = (torch.from_numpy(arr).permute(2, 0, 1)[None] - MEAN) / STD
        fg_masks[lp] = torch.sigmoid(fwd(fg, x.to(dev), t_fg, arr.shape[:2])).cpu().numpy()[0, 0] > 0.5
    del fg
    if dev == "cuda":
        torch.cuda.empty_cache()

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(dev).eval()
    n_params = sum(p.numel() for p in model.parameters())

    import inspect
    pp_params = set(inspect.signature(processor.post_process_grounded_object_detection).parameters)
    thr_key = "threshold" if "threshold" in pp_params else "box_threshold"

    acc_box = ExtendedMetricAccumulator(bf1_tol=2, compute_bf1=True)
    acc_box_fg = ExtendedMetricAccumulator(bf1_tol=2, compute_bf1=True)
    t0 = time.perf_counter()
    for it in te_items:
        lp, cond = it["label"], it["cond"]
        pil = Image.open(resolve_image_path(lp)).convert("RGB")
        W_img, H_img = pil.size
        inputs = processor(images=pil, text=GDINO_PROMPTS[cond], return_tensors="pt").to(dev)
        outputs = model(**inputs)
        pp_kw = {thr_key: box_thr, "text_threshold": box_thr, "target_sizes": [(H_img, W_img)]}
        results = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, **pp_kw
        )[0]
        bmask = np.zeros((H_img, W_img), dtype=bool)
        for box in results["boxes"].cpu().numpy():
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W_img, x1), min(H_img, y1)
            if x1 > x0 and y1 > y0:
                bmask[y0:y1, x0:x1] = True
        gt_sub = np.isin(gt_labs[lp], it["ids"])
        acc_box.add(cond, bmask, gt_sub)
        acc_box_fg.add(cond, bmask & fg_masks[lp], gt_sub)
    elapsed = time.perf_counter() - t0

    res_box = acc_box.summarize()
    res_bfg = acc_box_fg.summarize()
    rec = dict(
        method="grounding_dino", model_id=model_id, held_out=held, box_thr=box_thr,
        params=n_params, ms_per_pair=1000.0 * elapsed / max(len(te_items), 1),
        box=res_box, box_fg=res_bfg,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print(f"[grounding_dino/{held}] box oIoU={res_box['__all__']['oIoU']:.4f} "
          f"box_fg oIoU={res_bfg['__all__']['oIoU']:.4f} F1={res_bfg['__all__']['F1']:.4f} "
          f"params={n_params/1e6:.1f}M ms/pair={rec['ms_per_pair']:.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--method", choices=("remoteclip", "georsclip", "grounding_dino"), default="remoteclip")
    ap.add_argument("--arch", default="ViT-B-32", help="open_clip arch for RemoteCLIP/GeoRSCLIP")
    ap.add_argument("--ckpt_vlm", default=None, help="local checkpoint path for RemoteCLIP/GeoRSCLIP")
    ap.add_argument("--model_id", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--box_thr", type=float, default=0.25)
    ap.add_argument("--root", default="data/inria/train")
    ap.add_argument("--held", default="austin", choices=CITIES)
    ap.add_argument("--ckpt_fg", default=None)
    ap.add_argument("--backbone", default="mobilenetv2")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--min_per_cond", type=int, default=30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.self_test:
        self_test()
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.method in ("remoteclip", "georsclip"):
        assert a.ckpt_vlm and a.ckpt_fg and a.out
        run_clip_family(a.method, a.arch, a.ckpt_vlm, a.root, a.held, a.ckpt_fg,
                        a.backbone, a.limit, a.min_per_cond, dev, a.out)
    else:
        assert a.ckpt_fg and a.out
        run_grounding_dino(a.model_id, a.root, a.held, a.ckpt_fg, a.backbone,
                           a.limit, a.min_per_cond, a.box_thr, dev, a.out)


if __name__ == "__main__":
    main()

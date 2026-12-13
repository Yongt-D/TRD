"""
M7: does language grounding survive a change of city?

Task (built automatically from the existing masks, no new annotation):
    given an aerial tile and an attribute phrase, segment ONLY the built
    structures satisfying that phrase.
Because a different phrase has a different correct answer, the text is
load-bearing BY CONSTRUCTION -- unlike the CRBS setup, where the task was
fixed and the text could only restate the image.

Two design rules that make the result meaningful:
  * attribute thresholds are estimated on the SOURCE cities only; using pooled
    or target statistics would leak the target domain into the task definition.
  * a (tile, phrase) pair is kept only if the phrase actually PARTITIONS the
    tile -- the sub-mask must be non-empty and must not be the whole mask.
    Trivial pairs would dilute the grounding signal.

PRE-REGISTERED (written before first execution):
  (a) in-domain   IoU(real) - IoU(shuffled) >= 0.05
      -- below this the task construction failed and nothing else is readable
  (b) out-of-domain gap must fall to <= 50% of the in-domain gap
      -- this is the phenomenon: grounding collapses when the city changes
  Both must hold. `noise` and `zero` are reported as controls, not gates.
"""
import argparse, glob, json, os, random, sys
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy import ndimage

sys.path.insert(0, ".")

CITIES = ["austin", "chicago", "kitsap", "tyrol-w", "vienna"]

# Cross-dataset targets (revision block B, 2026-10-14; CROSSDATASET_PREREG.md). Never a source:
# holding one out leaves all five CITIES as the source set ([c for c in CITIES if c != held]).
# Each has its own split of its sorted tiles: test = the first `limit`, unlabelled adaptation
# tiles = [adapt_offset, adapt_offset + adapt_n). Data root: data.
DOMAINS = {"whu": dict(limit=400, adapt_offset=400, adapt_n=400),     # WHU-Building test split, 2,416 tiles
           "mass": dict(limit=300, adapt_offset=300, adapt_n=241)}    # Massachusetts, 541 tiles


def target_split(held, limit, adapt_offset=None, adapt_n=None):
    """(test tiles, adaptation offset, adaptation n) of the held-out target. An Inria city keeps
    the old protocol: test = the first `limit` tiles (the same `limit` as each source city),
    adaptation [400, 800). A DOMAINS target caps its test tiles at its preset -- `limit` still
    bounds the source cities and can only shrink the target's test set (dry runs) -- and an
    explicit adapt_offset / adapt_n overrides its preset window."""
    d = DOMAINS.get(held, dict(limit=limit, adapt_offset=400, adapt_n=400))
    return (min(limit, d["limit"]),
            d["adapt_offset"] if adapt_offset is None else adapt_offset,
            d["adapt_n"] if adapt_n is None else adapt_n)


PHRASES = {
    "large":     "the large built structures",
    "small":     "the small built structures",
    "elongated": "the elongated built structures",
    "compact":   "the compact built structures",
    "clustered": "the built structures in dense clusters",
    "isolated":  "the isolated built structures",
}


# ----------------------------------------------------------------- attributes
def components(mask, min_area=20):
    lab, n = ndimage.label(mask)
    if n == 0:
        return lab, []
    props = []
    for i, sl in zip(range(1, n + 1), ndimage.find_objects(lab)):
        a = int((lab[sl] == i).sum())
        if a < min_area:
            continue
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        cy = (sl[0].start + sl[0].stop) / 2.0
        cx = (sl[1].start + sl[1].stop) / 2.0
        props.append(dict(id=i, area=a, elong=max(h, w) / max(1.0, min(h, w)), cy=cy, cx=cx))
    return lab, props


def neighbour_count(props, radius=120):
    """how many other structures fall within `radius` px of each centroid"""
    if not props:
        return []
    c = np.array([[p["cy"], p["cx"]] for p in props])
    d = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=-1)
    return list(((d < radius).sum(1) - 1).astype(int))


def select(props, nbrs, cond, thr):
    if cond == "large":
        return [p["id"] for p in props if p["area"] >= thr["area_hi"]]
    if cond == "small":
        return [p["id"] for p in props if p["area"] <= thr["area_lo"]]
    if cond == "elongated":
        return [p["id"] for p in props if p["elong"] >= thr["elong_hi"]]
    if cond == "compact":
        return [p["id"] for p in props if p["elong"] <= thr["elong_lo"]]
    if cond == "clustered":
        return [p["id"] for p, k in zip(props, nbrs) if k >= thr["nbr_hi"]]
    if cond == "isolated":
        return [p["id"] for p, k in zip(props, nbrs) if k <= thr["nbr_lo"]]
    raise ValueError(cond)


def scan_city(root, city, limit):
    out = []
    for f in sorted(glob.glob(f"{root}/labels/{city}*"))[:limit]:
        m = np.array(Image.open(f).convert("L")) > 127
        lab, props = components(m)
        if not props:
            continue
        out.append((f, lab, props, neighbour_count(props)))
    return out


def fit_thresholds(scans):
    """source-city statistics only"""
    A = np.array([p["area"] for _, _, ps, _ in scans for p in ps], float)
    E = np.array([p["elong"] for _, _, ps, _ in scans for p in ps], float)
    N = np.array([k for _, _, _, ks in scans for k in ks], float)
    return dict(area_hi=float(np.percentile(A, 70)), area_lo=float(np.percentile(A, 30)),
                elong_hi=float(np.percentile(E, 70)), elong_lo=float(np.percentile(E, 30)),
                nbr_hi=float(np.percentile(N, 70)), nbr_lo=float(np.percentile(N, 30)))


def build_index(scans, thr, city, min_per_cond=0):
    """keep only pairs where the phrase genuinely partitions the tile.
    `min_per_cond` drops whole conditions that are too rare to be read: on
    sparse cities a condition can end up with a handful of samples, which
    produced unusable (nan / wildly unstable) per-condition cells earlier."""
    items = []
    for f, lab, props, nbrs in scans:
        ids_all = [p["id"] for p in props]
        for cond in PHRASES:
            ids = select(props, nbrs, cond, thr)
            if not ids or len(ids) == len(ids_all):
                continue                      # empty or trivial -> text does nothing
            n_sub = float(np.isin(lab, ids).sum())
            n_all = float(np.isin(lab, ids_all).sum())
            # text-blind ceiling: IoU of answering this phrase with the WHOLE mask.
            # ~1.0 means the pair can be solved without reading the text at all.
            items.append(dict(label=f, cond=cond, ids=ids, city=city,
                              ceil=n_sub / n_all if n_all else 1.0))
    if min_per_cond > 0:
        from collections import Counter
        n = Counter(i["cond"] for i in items)
        drop = {c for c, k in n.items() if k < min_per_cond}
        if drop:
            print(f"    [{city}] dropping under-sampled conditions {sorted(drop)} "
                  f"({ {c: n[c] for c in drop} })", flush=True)
            items = [i for i in items if i["cond"] not in drop]
    return items


# -------------------------------------------------------------------- dataset
class AttrSet(torch.utils.data.Dataset):
    def __init__(self, items, text_vecs, size=512):
        self.items, self.tv, self.size = items, text_vecs, size
        self._lab = {}          # label-file -> component array (6 conds share it)
        self._img = {}          # label-file -> resolved RGB image path

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        # Resolve the RGB image from the label path with os.path, NOT a string
        # replace on "/labels/". On Windows glob returns ".../train/labels\name.tif"
        # (backslash before the filename), so the replace silently did nothing,
        # os.path.exists() then passed because the LABEL file exists, and the
        # model was trained on the ground-truth mask as its input. Every Windows
        # run before 2026-09-10 is contaminated by that leak.
        img_p = self._img.get(it["label"])
        if img_p is None:
            lab_dir, fname = os.path.split(it["label"])
            img_dir = os.path.join(os.path.dirname(lab_dir), "images")
            img_p = os.path.join(img_dir, fname)
            if not os.path.exists(img_p):
                stem = os.path.splitext(fname)[0]
                cand = sorted(glob.glob(os.path.join(img_dir, stem + ".*")))
                if not cand:
                    raise FileNotFoundError(
                        f"no image for label {it['label']} (looked in {img_dir})")
                img_p = cand[0]
            # hard guard: the input must never be the label itself
            if os.path.normcase(os.path.abspath(img_p)) == \
               os.path.normcase(os.path.abspath(it["label"])):
                raise RuntimeError(
                    f"LABEL LEAK: resolved input image == label file for "
                    f"{it['label']}. Refusing to train on the ground truth.")
            self._img[it["label"]] = img_p
        img = np.array(Image.open(img_p).convert("RGB"), np.float32) / 255.0
        lab = self._lab.get(it["label"])
        if lab is None:
            m = np.array(Image.open(it["label"]).convert("L")) > 127
            lab, _ = ndimage.label(m)
            if len(self._lab) < 4096:
                self._lab[it["label"]] = lab
        sub = np.isin(lab, it["ids"]).astype(np.float32)
        x = torch.from_numpy(img).permute(2, 0, 1)
        x = (x - torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)) / \
            torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (x, torch.from_numpy(sub)[None], torch.from_numpy(self.tv[it["cond"]]),
                it["cond"], np.float32(it["ceil"]))


def iou_from_counts(tp, fp, fn):
    return float(tp / max(tp + fp + fn, 1e-9))


@torch.no_grad()
def evaluate(model, loader, dev, transform, th=0.5, per_cond=None):
    """per_cond: optional dict accumulating tp/fp/fn separately for each phrase,
    so a within-city contrast between near-trivial and genuinely selective
    conditions can be read off without another training run."""
    tp = fp = fn = 0.0
    model.eval()
    for x, y, t, conds, _ in loader:
        x, y = x.to(dev), y.to(dev)
        t = transform(t.to(dev))
        logit = model.forward(x, t, return_intermediate=False)
        if logit.shape[-2:] != y.shape[-2:]:
            logit = torch.nn.functional.interpolate(logit, size=y.shape[-2:], mode="bilinear",
                                                    align_corners=False)
        p = (torch.sigmoid(logit) > th).float()
        b_tp = (p * y).flatten(1).sum(1); b_fp = (p * (1 - y)).flatten(1).sum(1)
        b_fn = ((1 - p) * y).flatten(1).sum(1)
        tp += float(b_tp.sum()); fp += float(b_fp.sum()); fn += float(b_fn.sum())
        if per_cond is not None:
            for i, c in enumerate(conds):
                a = per_cond.setdefault(c, [0.0, 0.0, 0.0])
                a[0] += float(b_tp[i]); a[1] += float(b_fp[i]); a[2] += float(b_fn[i])
    return iou_from_counts(tp, fp, fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/inria/train")
    ap.add_argument("--held", default="vienna", choices=CITIES + list(DOMAINS),
                    help="an Inria city, or a cross-dataset target (DOMAINS: source = all five cities)")
    ap.add_argument("--limit", type=int, default=500,
                    help="first label tiles per city; a DOMAINS target takes min(limit, its preset)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=0,
                    help="dataloader workers; throughput only, does not affect results")
    ap.add_argument("--text_model", default="E:/Remote/RSVLM_models/bge-base-en-v1.5")
    ap.add_argument("--out", default="E:/Remote/RSVLM_out")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--both_definitions", action="store_true",
                    help="M8: also score the target with SOURCE thresholds, isolating "
                         "semantic scale shift from appearance shift")
    ap.add_argument("--min_per_cond", type=int, default=0,
                    help="drop conditions with fewer than this many samples")
    ap.add_argument("--eval_shared", action="store_true",
                    help="M8 confound control: the partition filter runs AFTER "
                         "thresholding, so out_ and outsrc_ do not retain the same "
                         "(tile, phrase) pairs (a condition can vanish entirely under "
                         "one definition -- e.g. `clustered` on kitsap/tyrol-w). This "
                         "adds two further splits restricted to the pairs present "
                         "under BOTH definitions, so the only remaining difference is "
                         "the re-labelling itself. Appended after the existing splits, "
                         "so it leaves every other number bit-identical.")
    ap.add_argument("--ceiling_weight", type=float, default=0.0,
                    help="M9: down-weight training pairs that are answerable without "
                         "the text. Per-sample loss weight is (1 - ceiling)**gamma, "
                         "renormalised to keep the mean weight at 1 so the effective "
                         "learning rate is unchanged. 0.0 (default) = off and "
                         "bit-identical to before. The ceiling is free -- it comes "
                         "from the masks, needs no model and no extra annotation.")
    ap.add_argument("--inv_cond", action="store_true",
                    help="M9b: appearance-invariant conditioning. The text->region "
                         "decision (attention queries and the confidence gate) is "
                         "computed on instance-normalised features, so per-image "
                         "per-channel style statistics cannot drive it; the residual "
                         "path still carries raw appearance, so mask boundaries are "
                         "unaffected. Targets the ~69%% of the collapse that M8 "
                         "showed is NOT semantic scale. Off by default.")
    ap.add_argument("--inv_cond_ratio", type=float, default=1.0,
                    help="fraction of conditioning channels normalised (1.0 = all; "
                         "< 1.0 gives an IBN-style split). Only used with --inv_cond.")
    ap.add_argument("--backbone", default="unet",
                    help="M11: visual backbone. 'unet' (default) is the M8/M10 "
                         "path and is bit-identical to before. Alternatives come "
                         "from m11_backbones.REGISTRY and re-expose the SAME "
                         "feature contract, so CMCE, the decoder, the text "
                         "pathway and the optimiser are unchanged -- only the "
                         "feature extractor differs. Tests whether the "
                         "bottleneck located in M10 is backbone-dependent.")
    ap.add_argument("--backbone_scratch", action="store_true",
                    help="train the alternative backbone from random init "
                         "instead of its pretrained weights")
    ap.add_argument("--save_ckpt", action="store_true",
                    help="save the trained weights next to the json, so the audit can "
                         "be re-run later without retraining")
    ap.add_argument("--target_local_thresholds", action="store_true",
                    help="M7b: define the TARGET city's ground truth with the target "
                         "city's own percentiles. The model never sees these; they only "
                         "define what the word means locally, which is the shift under test.")
    ap.add_argument("--per_city_thresholds", action="store_true",
                    help="M13 (direction a): derive each SOURCE city's TRAINING labels "
                         "from that city's own 30/70 percentiles instead of the pooled "
                         "source percentiles, so 'large' means large relative to the "
                         "population the tile comes from. Test definitions are unchanged "
                         "(out_ = target-local, outsrc_ = pooled source). Default off = "
                         "bit-identical to before.")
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
    thr = fit_thresholds([s for c in src for s in scans_src[c]])   # SOURCE ONLY
    print("thresholds (source-only):", {k: round(v, 1) for k, v in thr.items()}, flush=True)

    thr_per_city = None
    if a.per_city_thresholds:
        thr_per_city = {c: fit_thresholds(scans_src[c]) for c in src}
        for c in src:
            print(f"  per-city thresholds [{c}]:",
                  {k: round(v, 1) for k, v in thr_per_city[c].items()}, flush=True)
        tr_items = [it for c in src
                    for it in build_index(scans_src[c], thr_per_city[c], c, a.min_per_cond)]
    else:
        tr_items = [it for c in src for it in build_index(scans_src[c], thr, c, a.min_per_cond)]
    thr_tgt = thr
    if a.target_local_thresholds:
        thr_tgt = fit_thresholds(scans_tgt)      # task definition only, never given to the model
        print("target-local thresholds:", {k: round(v, 1) for k, v in thr_tgt.items()}, flush=True)
    te_items = build_index(scans_tgt, thr_tgt, a.held, a.min_per_cond)

    # M8: the SAME trained model is also scored against the target set defined with
    # SOURCE thresholds. Training is identical either way, so the difference between
    # the two isolates how much of the collapse is semantic scale shift ("large"
    # means something else here) rather than appearance shift.
    te_items_src = build_index(scans_tgt, thr, a.held, a.min_per_cond) if a.both_definitions else None
    if te_items_src is not None:
        print(f"target set: local-thr={len(te_items)}  source-thr={len(te_items_src)}", flush=True)

    # matched subset: the same (tile, phrase) pairs under both definitions, so the
    # only difference left is what the phrase now points at.
    te_sh = te_sh_src = None
    if a.eval_shared and te_items_src is not None:
        k = lambda it: (it["label"], it["cond"])
        keep = {k(i) for i in te_items} & {k(i) for i in te_items_src}
        by_src = {k(i): i for i in te_items_src}
        te_sh = [i for i in te_items if k(i) in keep]
        te_sh_src = [by_src[k(i)] for i in te_sh]          # same order, same pairs
        print(f"  shared pairs: {len(te_sh)} "
              f"({len(te_sh)/max(1,len(te_items)):.1%} of local-thr, "
              f"{len(te_sh)/max(1,len(te_items_src)):.1%} of source-thr)", flush=True)
    random.shuffle(tr_items)
    n_val = max(1, int(0.1 * len(tr_items)))
    va_items, tr_items = tr_items[:n_val], tr_items[n_val:]
    from collections import Counter
    print(f"train={len(tr_items)} val(in-domain)={len(va_items)} test({a.held})={len(te_items)}", flush=True)
    print("  train conds:", dict(Counter(i['cond'] for i in tr_items)), flush=True)
    print("  test  conds:", dict(Counter(i['cond'] for i in te_items)), flush=True)

    # frozen text encoder -> one vector per phrase.
    # Precomputed vectors are used when present, so hosts without the encoder
    # (or without network access) reproduce byte-identical text conditioning.
    if os.path.exists("phrase_vecs.npz"):
        z = np.load("phrase_vecs.npz", allow_pickle=True)
        text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
        assert set(text_vecs) == set(PHRASES), "phrase_vecs.npz does not match PHRASES"
        print("  text vectors loaded from phrase_vecs.npz", flush=True)
    else:
        from transformers import AutoTokenizer, AutoModel
        tok = AutoTokenizer.from_pretrained(a.text_model)
        enc = AutoModel.from_pretrained(a.text_model).to(dev).eval()
        with torch.no_grad():
            b = tok([PHRASES[c] for c in PHRASES], padding=True, return_tensors="pt").to(dev)
            V = torch.nn.functional.normalize(enc(**b).last_hidden_state[:, 0], dim=-1).cpu().numpy()
        text_vecs = {c: V[i].astype(np.float32) for i, c in enumerate(PHRASES)}
        del enc

    def mk(items, sh):
        return torch.utils.data.DataLoader(
            AttrSet(items, text_vecs), batch_size=a.bs, shuffle=sh,
            num_workers=a.workers, pin_memory=a.workers > 0,
            persistent_workers=a.workers > 0,
            prefetch_factor=4 if a.workers > 0 else None)
    tr, va, te = mk(tr_items, True), mk(va_items, False), mk(te_items, False)
    te_src = mk(te_items_src, False) if te_items_src else None
    te_shl = mk(te_sh, False) if te_sh else None
    te_shs = mk(te_sh_src, False) if te_sh_src else None

    import yaml
    from train import create_cleaned_model
    cfg = yaml.safe_load(open("configs/seqlen_whu.yaml", encoding="utf-8"))
    model = create_cleaned_model(cfg, "cmce", "bge1")
    if a.backbone != "unet":
        from m11_backbones import build_backbone
        model.backbone = build_backbone(a.backbone, in_channels=3, out_channels=1,
                                        pretrained=not a.backbone_scratch)
        print(f"  backbone replaced: {a.backbone} "
              f"(pretrained={not a.backbone_scratch}, "
              f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M params)",
              flush=True)
    model = model.to(dev)
    if a.inv_cond:
        from alignment.cmce import DeformableVisualRefinerV5
        n = 0
        for m in model.modules():
            if isinstance(m, DeformableVisualRefinerV5):
                m.appearance_invariant = True
                m.appearance_invariant_ratio = a.inv_cond_ratio
                n += 1
        assert n > 0, "--inv_cond set but no DeformableVisualRefinerV5 found"
        print(f"  appearance-invariant conditioning ON in {n} refiner(s), "
              f"ratio={a.inv_cond_ratio}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=2.5e-4)
    lossf = nn.BCEWithLogitsLoss()
    lossf_nored = nn.BCEWithLogitsLoss(reduction="none")
    if a.ceiling_weight > 0:
        cw = np.array([(1.0 - i["ceil"]) ** a.ceiling_weight for i in tr_items], np.float64)
        cw_mean = float(cw.mean())
        print(f"  ceiling weighting gamma={a.ceiling_weight}: raw weight "
              f"mean={cw_mean:.3f} min={cw.min():.3f} max={cw.max():.3f}; "
              f"renormalised to mean 1", flush=True)

    for ep in range(a.epochs):
        model.train(); tot = 0.0
        for x, y, t, _, cl in tr:
            x, y, t = x.to(dev), y.to(dev), t.to(dev)
            logit = model.forward(x, t, return_intermediate=False)
            if logit.shape[-2:] != y.shape[-2:]:
                logit = torch.nn.functional.interpolate(logit, size=y.shape[-2:],
                                                        mode="bilinear", align_corners=False)
            if a.ceiling_weight > 0:
                w = ((1.0 - cl.to(dev)).clamp(min=0) ** a.ceiling_weight) / cw_mean
                l = (lossf_nored(logit, y).flatten(1).mean(1) * w).mean()
            else:
                l = lossf(logit, y)
            opt.zero_grad(); l.backward(); opt.step()
            tot += float(l) * x.size(0)
        print(f"  ep{ep+1}/{a.epochs} loss={tot/max(1,len(tr_items)):.4f}", flush=True)

    # ---- audit: same four conditions, in-domain vs out-of-domain
    Tstack = torch.tensor(np.stack([text_vecs[c] for c in PHRASES]))
    tmean = Tstack.mean(0, keepdim=True).to(dev)
    tstd = Tstack.std(0, keepdim=True).to(dev)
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

    conds = {"real": lambda x: x, "shuffled": shuffled,
             "noise": lambda x: tmean + tstd * torch.randn(x.shape, device=x.device),
             "mean": lambda x: tmean.expand_as(x).clone(),
             "zero": torch.zeros_like}

    res, res_pc = {}, {}
    # NOTE: order matters. `shuffled` draws from the generator `g`, so any new
    # split must be APPENDED -- inserting one would change the permutations the
    # earlier splits see and silently alter previously reported numbers.
    splits = [("in_domain", va), (f"out_{a.held}", te)]
    if te_src is not None:
        splits.append((f"outsrc_{a.held}", te_src))
    if te_shl is not None:
        splits.append((f"outshared_{a.held}", te_shl))
        splits.append((f"outsharedsrc_{a.held}", te_shs))
    for split, loader in splits:
        res[split] = {}
        for k, f in conds.items():
            pc = {}
            res[split][k] = evaluate(model, loader, dev, f, per_cond=pc)
            res_pc.setdefault(split, {})[k] = {
                c: iou_from_counts(*v) for c, v in pc.items()}
        gap = res[split]["real"] - res[split]["shuffled"]
        res[split]["gap_real_minus_shuffled"] = gap
        print(f"  [{split}] " + "  ".join(f"{k}={v:.4f}" for k, v in res[split].items()), flush=True)

    gi = res["in_domain"]["gap_real_minus_shuffled"]
    go = res[f"out_{a.held}"]["gap_real_minus_shuffled"]
    verdict = dict(
        in_domain_gap=gi, out_domain_gap=go,
        retained_fraction=float(go / gi) if gi > 1e-9 else float("nan"),
        crit_a_task_valid=bool(gi >= 0.05),
        crit_b_collapse=bool(gi > 1e-9 and (go / gi) <= 0.50),
    )
    verdict["PASS"] = bool(verdict["crit_a_task_valid"] and verdict["crit_b_collapse"])
    out = dict(held_out=a.held, thresholds=thr, backbone=a.backbone,
               backbone_pretrained=(a.backbone == "unet") or (not a.backbone_scratch),
               target_local_thresholds=a.target_local_thresholds,
               per_city_thresholds=bool(a.per_city_thresholds),
               thr_per_city=thr_per_city,
               ceiling_weight=a.ceiling_weight,
               inv_cond=bool(a.inv_cond),
               inv_cond_ratio=a.inv_cond_ratio if a.inv_cond else None, counts=dict(
        train=len(tr_items), val=len(va_items), test=len(te_items),
        test_src=len(te_items_src) if te_items_src else 0,
        test_shared=len(te_sh) if te_sh else 0),
        results=res, results_per_condition=res_pc, verdict=verdict)
    if a.held in DOMAINS:                                  # appended: Inria jsons are unchanged
        out["target_split"] = dict(source_limit=a.limit, test_tiles=limit_tgt)
    p = f"{a.out}/M7{'b' if a.target_local_thresholds else ''}_{a.held}.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    if a.save_ckpt:
        cp = p.replace(".json", f"_s{a.seed}.pt")
        torch.save(model.state_dict(), cp)
        print("wrote", cp, flush=True)
    print("\n" + json.dumps(verdict, indent=2), flush=True)
    print("wrote", p, flush=True)


if __name__ == "__main__":
    main()

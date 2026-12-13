"""Generic source-free baselines for M18 level 2 (2026-09-22; CRBS_MT/M18L2_BASELINES_PREREG.md).

Starting from the SAME source-only conditioned checkpoint as every level-2 arm, adapt only the
BatchNorm layers on the unlabelled adaptation tiles of the held-out city, then read out exactly as
m18_ruleteach.py does (m7_grounding.evaluate on the first `limit` tiles, target-local thresholds):

  adabn   : BN running statistics reset and re-estimated as a cumulative average over the adaptation
            tiles x all six phrases (no gradient). Everything else unchanged (AdaBN, Li et al. 2016).
  tent_lo : BN affine parameters trained by entropy minimisation (TENT, Wang et al. 2021): one pass,
  tent_hi   batch 4, one phrase per tile per step, BN on batch statistics, Adam lr 1e-4 / 1e-3; then the
            running statistics are re-estimated as in adabn with the adapted gamma/beta.

No source data, no labels (the adaptation label files need not exist -- tiles are indexed from the
images directory), no text beyond the six fixed phrase vectors. Before adapting, the source-only
readout is compared with --expected_init (the level-2 value); a mismatch above --init_tol stops the
cell without a result.
Usage: python m18_tta_baselines.py --root DATA --ckpt M11_mobilenetv2_<city>_s<seed>.pt --held <city>
       --seed <s> --arm adabn|tent_lo|tent_hi --out OUT [--expected_init X]"""
import argparse, copy, glob, json, os, platform, random, sys, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (CITIES, DOMAINS, PHRASES, AttrSet, build_index, evaluate, fit_thresholds, iou_from_counts,
                          scan_city, target_split)
from m10_probe import HERE, load_model
from m15_containment import ImgOnly, fwd

CONDS = list(PHRASES)
LR = {"tent_lo": 1e-4, "tent_hi": 1e-3}


class ImgIdx(ImgOnly):
    """as in m18_ruleteach.py: (image, index); ImgOnly never opens a label file"""
    def __getitem__(self, i):
        return super().__getitem__(i), i


def bn_layers(model):
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def set_bn_only_train(model):
    """eval() everywhere (dropout off), train() on BatchNorm (batch statistics)."""
    model.eval()
    for m in bn_layers(model):
        m.train()


@torch.no_grad()
def reestimate_bn(model, adset, T6, dev, bs):
    """AdaBN: reset running statistics, cumulative average over all adaptation tiles x all phrases."""
    saved = []
    for m in bn_layers(model):
        saved.append(m.momentum)
        m.reset_running_stats()
        m.momentum = None                      # cumulative moving average
    set_bn_only_train(model)
    loader = torch.utils.data.DataLoader(adset, batch_size=bs, shuffle=False, num_workers=2)
    n = 0
    for xt, _ in loader:
        xt = xt.to(dev)
        for j in range(len(CONDS)):
            tt = T6[j:j + 1].expand(xt.size(0), -1)
            fwd(model, xt, tt, xt.shape[-2:])
            n += 1
    for m, mom in zip(bn_layers(model), saved):
        m.momentum = mom
    model.eval()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dir with images/ and labels/ (labels only for the test tiles)")
    ap.add_argument("--ckpt", required=True, help="M11_mobilenetv2_<city>_s<seed>.pt (source-only conditioned)")
    ap.add_argument("--held", required=True, choices=CITIES + list(DOMAINS),
                    help="an Inria city, or a cross-dataset target (DOMAINS, with its own tile split)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", required=True, choices=["adabn", "tent_lo", "tent_hi"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default="mobilenetv2")
    ap.add_argument("--limit", type=int, default=400,
                    help="test tiles = first `limit`; a DOMAINS target takes min(limit, its preset)")
    ap.add_argument("--min_per_cond", type=int, default=30)
    ap.add_argument("--adapt_offset", type=int, default=None, help="default 400, or the DOMAINS preset")
    ap.add_argument("--adapt_n", type=int, default=None, help="default 400, or the DOMAINS preset")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--expected_init", type=float, default=None)
    ap.add_argument("--init_tol", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    t0 = time.time()
    limit_tgt, a.adapt_offset, a.adapt_n = target_split(a.held, a.limit, a.adapt_offset, a.adapt_n)

    # ---- test pairs: exactly as m18_ruleteach.py (first `limit` labelled tiles, target-local thresholds)
    scans_tgt = scan_city(a.root, a.held, limit_tgt)
    thr_tgt = fit_thresholds(scans_tgt)
    te_items = build_index(scans_tgt, thr_tgt, a.held, a.min_per_cond)
    # ---- adaptation tiles: indexed from the IMAGES directory (their label files are not shipped)
    imgs = sorted(glob.glob(os.path.join(a.root, "images", a.held + "*")))
    labs = sorted(glob.glob(os.path.join(a.root, "labels", a.held + "*")))[:limit_tgt]
    assert [os.path.basename(p) for p in imgs[:len(labs)]] == [os.path.basename(p) for p in labs], \
        "image and label orders differ on the test tiles"
    ad_names = [os.path.basename(p) for p in imgs[a.adapt_offset:a.adapt_offset + a.adapt_n]]
    assert len(ad_names) == a.adapt_n, "only %d adaptation images found" % len(ad_names)
    assert not (set(ad_names) & set(os.path.basename(p) for p in labs)), "adaptation tiles overlap the test tiles"
    adset = ImgIdx([os.path.join(a.root, "labels", n) for n in ad_names])    # resolves images/<name>; never opens a label
    if a.held in DOMAINS:
        print(f"cross-dataset target {a.held}: test = first {limit_tgt} tiles, "
              f"adaptation [{a.adapt_offset}, {a.adapt_offset + a.adapt_n})", flush=True)
    print(f"arm={a.arm} held={a.held} seed={a.seed} test pairs={len(te_items)} adapt tiles={len(ad_names)} "
          f"[{ad_names[0]} .. {ad_names[-1]}] device={dev}", flush=True)

    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
    T6 = torch.stack([torch.from_numpy(text_vecs[c]) for c in CONDS]).to(dev)
    te = torch.utils.data.DataLoader(AttrSet(te_items, text_vecs), batch_size=a.bs, shuffle=False,
                                     num_workers=a.workers, pin_memory=dev == "cuda")
    ident = lambda x: x

    def readout(model):
        pc = {}
        out = evaluate(model, te, dev, ident, per_cond=pc)
        return dict(out=out, out_per_cond={c: iou_from_counts(*v) for c, v in pc.items()})

    model = load_model(a.ckpt, dev, a.backbone)
    n_bn = len(bn_layers(model)); n_aff = sum(p.numel() for m in bn_layers(model) for p in m.parameters())
    res0 = readout(model)
    chk = None
    if a.expected_init is not None:
        d = abs(res0["out"] - a.expected_init)
        chk = dict(expected=a.expected_init, measured=res0["out"], abs_diff=d, tol=a.init_tol, ok=bool(d <= a.init_tol))
        print("init check: measured %.6f expected %.6f |diff| %.1e (tol %.0e) -> %s" % (
            res0["out"], a.expected_init, d, a.init_tol, "OK" if chk["ok"] else "MISMATCH"), flush=True)
        if not chk["ok"]:
            sys.exit("INIT MISMATCH: data, code or stack differ from level 2 -- no result written")
    print(f"init  CONDITIONED IoU out_{a.held}={res0['out']:.4f}", flush=True)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ent_log = []
    if a.arm.startswith("tent"):
        for p in model.parameters():
            p.requires_grad_(False)
        params = [p for m in bn_layers(model) for p in m.parameters()]
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=LR[a.arm], betas=(0.9, 0.999), weight_decay=0.0)
        gen = torch.Generator(device="cpu").manual_seed(a.seed + 2000)
        ad = torch.utils.data.DataLoader(adset, batch_size=a.bs, shuffle=True, num_workers=a.workers,
                                         pin_memory=dev == "cuda", drop_last=True)
        set_bn_only_train(model)
        run = 0.0
        for step, (xt, _) in enumerate(ad):
            xt = xt.to(dev)
            ci = torch.randint(0, len(CONDS), (xt.size(0),), generator=gen)
            p = torch.sigmoid(fwd(model, xt, T6[ci.to(dev)], xt.shape[-2:])).clamp(1e-6, 1 - 1e-6)
            ent = -(p * torch.log(p) + (1 - p) * torch.log(1 - p)).mean()
            opt.zero_grad(); ent.backward(); opt.step()
            run += ent.item()
            if (step + 1) % 10 == 0:
                ent_log.append(dict(step=step + 1, entropy=run / 10)); run = 0.0
        for p in params:
            p.requires_grad_(False)
        print("tent: %d steps, entropy %s" % (len(ad), [round(e["entropy"], 4) for e in ent_log]), flush=True)
    n_fwd = reestimate_bn(model, adset, T6, dev, a.bs)
    res = readout(model)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else None
    print(f"\nCONDITIONED IoU {a.arm} out_{a.held}={res['out']:.4f}   (init {res0['out']:.4f})   "
          f"{time.time() - t0:.0f} s", flush=True)
    tag = f"M18{a.arm}_{a.backbone}_{a.held}_s{a.seed}"
    rec = dict(arm=a.arm, held_out=a.held, seed=a.seed, backbone=a.backbone, ckpt=os.path.basename(a.ckpt),
               lr=LR.get(a.arm), bs=a.bs, min_per_cond=a.min_per_cond, thr_target_local=thr_tgt,
               adapt=dict(offset=a.adapt_offset, n=len(ad_names), first=ad_names[0], last=ad_names[-1]),
               counts=dict(test=len(te_items), adapt=len(ad_names)), bn_layers=n_bn, bn_affine_params=n_aff,
               bn_stat_forwards=n_fwd, init_check=chk, cond_iou_init=res0, cond_iou=res, entropy_log=ent_log,
               peak_mem_gb=peak, seconds=time.time() - t0,
               stack=dict(torch=torch.__version__, python=platform.python_version(),
                          device=(torch.cuda.get_device_name(0) if dev == "cuda" else platform.processor())))
    if a.held in DOMAINS:                                  # appended: Inria jsons are unchanged
        rec["target_split"] = dict(test_tiles=limit_tgt, adapt_offset=a.adapt_offset, adapt_n=a.adapt_n)
    json.dump(rec, open(os.path.join(a.out, tag + ".json"), "w", encoding="utf-8"), indent=2)
    print("wrote", os.path.join(a.out, tag + ".json"), flush=True)


if __name__ == "__main__":
    main()

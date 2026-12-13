"""M15 (2026-09-14): containment co-training of the FOREGROUND model on
unlabelled target-city tiles.

Pre-check M14 (HANDOFF section 8) showed that the only label-free constraint
the M11 checkpoints violate in a way that tracks error is CONTAINMENT: the
attribute-conditioned heads (large / small / ... ) predict building pixels
that the foreground model misses, and 40-79 % of those pixels are true
buildings. By construction every conditioned mask is a subset of the
foreground, so on an unlabelled target tile a confident conditioned pixel is a
label-free pseudo-positive for the foreground model.

Arms, paired by seed, all starting from the SAME M11 checkpoints:
  st    : self-training control. EMA teacher of the foreground model gives
          confidence-gated pseudo-labels on unlabelled target tiles.
  cc    : same, plus the frozen conditioned model: wherever any of the 6 phrase
          heads is confident (max_c p_c >= tau) the pseudo-label is forced to 1
          (heads-subset-of-foreground). Everything else identical.
  mic   : (level 2, M16) MIC-style masked image consistency: the STUDENT sees
          the target tile with random patches masked out (Hoyer et al., CVPR
          2023: patch 64, ratio 0.7), pseudo-labels come from the EMA teacher
          on the full image. The generic strong-UDA baseline.
  ccmic : mic + the cc head override. Tests whether the head signal is
          additive on top of MIC.
Only the foreground model is trained. The conditioned model is frozen (its own
adaptation is level 2, not this file). Zero inference cost, backbone-agnostic.

Adaptation tiles are the SORTED target tiles [adapt_offset, adapt_offset+adapt_n)
-- disjoint from the first `limit` tiles that are the M8/M10/M11 test set --
and their LABEL FILES ARE NEVER OPENED (ImgOnly below): the unlabelled set is
not filtered by label content, which would be a leak.
"""
import argparse, copy, glob, json, os, random, sys
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import CITIES, PHRASES, AttrSet, evaluate, scan_city
from m10_foreground import foreground_items
from m10_probe import HERE, load_model

CONDS = list(PHRASES)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class ImgOnly(torch.utils.data.Dataset):
    """unlabelled target tiles: resolves the RGB image from the label *path*
    exactly like AttrSet, but never opens the label file."""

    def __init__(self, label_paths):
        self.paths = []
        for lp in label_paths:
            lab_dir, fname = os.path.split(lp)
            img_dir = os.path.join(os.path.dirname(lab_dir), "images")
            ip = os.path.join(img_dir, fname)
            if not os.path.exists(ip):
                cand = sorted(glob.glob(os.path.join(img_dir, os.path.splitext(fname)[0] + ".*")))
                if not cand:
                    raise FileNotFoundError(lp)
                ip = cand[0]
            if os.path.normcase(os.path.abspath(ip)) == os.path.normcase(os.path.abspath(lp)):
                raise RuntimeError("LABEL LEAK: image path == label path for " + lp)
            self.paths.append(ip)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = np.array(Image.open(self.paths[i]).convert("RGB"), np.float32) / 255.0
        x = torch.from_numpy(img).permute(2, 0, 1)
        return (x - MEAN) / STD


def fwd(model, x, t, hw):
    logit = model.forward(x, t, return_intermediate=False)
    if logit.shape[-2:] != hw:
        logit = torch.nn.functional.interpolate(logit, size=hw, mode="bilinear", align_corners=False)
    return logit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--held", default="kitsap", choices=CITIES)
    ap.add_argument("--arm", required=True, choices=["st", "cc", "mic", "ccmic"])
    ap.add_argument("--mask_ratio", type=float, default=0.7, help="mic/ccmic: fraction of patches masked")
    ap.add_argument("--mask_patch", type=int, default=64, help="mic/ccmic: patch size in px")
    ap.add_argument("--init_fg", required=True, help="M11fg_<bb>_<city>_s<seed>.pt")
    ap.add_argument("--init_cond", required=True, help="M11_<bb>_<city>_s<seed>.pt (frozen; used only by arm cc)")
    ap.add_argument("--backbone", default="mobilenetv2")
    ap.add_argument("--limit", type=int, default=400, help="test tiles = first `limit` sorted tiles (M8 protocol)")
    ap.add_argument("--adapt_offset", type=int, default=400)
    ap.add_argument("--adapt_n", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--tau", type=float, default=0.9, help="confidence gate for pseudo-labels (both arms, both models)")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--lambda_t", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--cond_chunk", type=int, default=0,
                    help="v3 (2026-09-19, memory only): run the frozen conditioned model on this many phrases "
                         "per forward and concatenate (e.g. 1 = one phrase at a time). The model is in eval "
                         "mode, so the probabilities do not depend on the batch composition beyond float "
                         "noise. 0 = all six phrases in one forward (the v2 code path, bit-identical). Needed "
                         "on 24 GB cards: six phrases x bs 4 at 512 px do not fit next to the student's graph.")
    ap.add_argument("--split_backward", action="store_true",
                    help="v4 (2026-09-19, memory only): backward the source loss right after its forward and the "
                         "target loss after its own, then one optimizer step. Gradients add, so the update is "
                         "the one of backward(l_s + lambda_t*l_t); BN batch composition and running-stat updates "
                         "are unchanged. Default off = the v3 code path, bit-identical. As m18_ruleteach_v3.")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = "cuda"

    src = [c for c in CITIES if c != a.held]
    scans_src = {c: scan_city(a.root, c, a.limit) for c in src}
    scans_tgt = scan_city(a.root, a.held, a.limit)
    tr_items = [it for c in src for it in foreground_items(scans_src[c], c)]
    te_items = foreground_items(scans_tgt, a.held)
    random.shuffle(tr_items)
    n_val = max(1, int(0.1 * len(tr_items)))
    va_items, tr_items = tr_items[:n_val], tr_items[n_val:]
    all_tgt = sorted(glob.glob(f"{a.root}/labels/{a.held}*"))
    adapt_paths = all_tgt[a.adapt_offset:a.adapt_offset + a.adapt_n]
    test_paths = set(all_tgt[:a.limit])
    assert not (set(adapt_paths) & test_paths), "adaptation tiles overlap the test tiles"
    print(f"arm={a.arm} held={a.held} seed={a.seed}  source train={len(tr_items)} val={len(va_items)}  "
          f"test={len(te_items)}  unlabelled adapt tiles={len(adapt_paths)} "
          f"[{os.path.basename(adapt_paths[0])} .. {os.path.basename(adapt_paths[-1])}]", flush=True)

    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
    T6 = torch.stack([torch.from_numpy(text_vecs[c]) for c in CONDS]).to(dev)

    def mk(items, sh):
        return torch.utils.data.DataLoader(
            AttrSet(items, text_vecs), batch_size=a.bs, shuffle=sh, num_workers=a.workers,
            pin_memory=a.workers > 0, persistent_workers=a.workers > 0,
            prefetch_factor=4 if a.workers > 0 else None)
    tr, va, te = mk(tr_items, True), mk(va_items, False), mk(te_items, False)
    ad = torch.utils.data.DataLoader(ImgOnly(adapt_paths), batch_size=a.bs, shuffle=True,
                                     num_workers=a.workers, pin_memory=a.workers > 0, drop_last=True)

    student = load_model(a.init_fg, dev, a.backbone)
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    cond = None
    use_mask = a.arm in ("mic", "ccmic")
    gen = torch.Generator(device="cpu").manual_seed(a.seed + 1000)
    if a.arm in ("cc", "ccmic"):
        cond = load_model(a.init_cond, dev, a.backbone)
        for p in cond.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=2.5e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    ident = lambda x: x

    res0 = dict(in_domain=evaluate(student, va, dev, ident), out=evaluate(student, te, dev, ident))
    print(f"init  FOREGROUND IoU in-domain={res0['in_domain']:.4f}  {a.held}={res0['out']:.4f}", flush=True)

    stats = []
    for ep in range(a.epochs):
        student.train()
        it_ad = iter(ad)
        tot_s = tot_t = 0.0; n_pos = n_neg = n_ign = n_head = 0.0
        for x, y, t, _, _ in tr:
            x, y, t = x.to(dev), y.to(dev), t.to(dev)
            hw = y.shape[-2:]
            if a.split_backward:
                opt.zero_grad()
            l_s = bce(fwd(student, x, t, hw), y).mean()
            if a.split_backward:
                l_s.backward()
            try:
                xt = next(it_ad)
            except StopIteration:
                it_ad = iter(ad); xt = next(it_ad)
            xt = xt.to(dev)
            tt = t[:1].expand(xt.size(0), -1)
            with torch.no_grad():
                pt = torch.sigmoid(fwd(teacher, xt, tt, hw))                 # [B,1,H,W]
                pl = torch.full_like(pt, -1.0)
                pl[pt >= a.tau] = 1.0
                pl[pt <= 1.0 - a.tau] = 0.0
                if cond is not None:
                    B = xt.size(0)
                    if a.cond_chunk and a.cond_chunk < len(CONDS):
                        pcs = []
                        for j in range(0, len(CONDS), a.cond_chunk):
                            k = min(len(CONDS), j + a.cond_chunk) - j
                            xc = xt[:, None].expand(-1, k, -1, -1, -1).reshape(B * k, *xt.shape[1:])
                            tc = T6[None, j:j + k].expand(B, -1, -1).reshape(B * k, -1)
                            pcs.append(torch.sigmoid(fwd(cond, xc, tc, hw)).view(B, k, *hw))
                        pc = torch.cat(pcs, 1)
                    else:
                        xc = xt[:, None].expand(-1, len(CONDS), -1, -1, -1).reshape(B * len(CONDS), *xt.shape[1:])
                        tc = T6[None].expand(B, -1, -1).reshape(B * len(CONDS), -1)
                        pc = torch.sigmoid(fwd(cond, xc, tc, hw)).view(B, len(CONDS), *hw)
                    head_conf = pc.max(1, keepdim=True).values >= a.tau
                    n_head += float((head_conf & (pl != 1.0)).sum())         # pixels the heads ADD
                    pl[head_conf] = 1.0
                n_pos += float((pl == 1).sum()); n_neg += float((pl == 0).sum()); n_ign += float((pl < 0).sum())
            valid = (pl >= 0).float()
            xs = xt
            if use_mask:                       # MIC: student input has random patches zeroed (post-normalisation)
                B, _, H, W = xt.shape
                gh, gw = (H + a.mask_patch - 1) // a.mask_patch, (W + a.mask_patch - 1) // a.mask_patch
                keep = (torch.rand(B, 1, gh, gw, generator=gen) >= a.mask_ratio).float()
                keep = torch.nn.functional.interpolate(keep, scale_factor=a.mask_patch, mode="nearest")[:, :, :H, :W].to(dev)
                xs = xt * keep
            l_t = (bce(fwd(student, xs, tt, hw), pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
            if a.split_backward:
                (a.lambda_t * l_t).backward(); opt.step()
            else:
                loss = l_s + a.lambda_t * l_t
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                for ps, pt_ in zip(student.parameters(), teacher.parameters()):
                    pt_.mul_(a.ema).add_(ps.detach(), alpha=1 - a.ema)
            tot_s += float(l_s) * x.size(0); tot_t += float(l_t) * x.size(0)
        tot = n_pos + n_neg + n_ign
        st = dict(epoch=ep + 1, loss_src=tot_s / len(tr_items), loss_tgt=tot_t / len(tr_items),
                  pl_pos=n_pos / tot, pl_neg=n_neg / tot, pl_ignored=n_ign / tot,
                  head_added_frac_of_pos=(n_head / n_pos if n_pos else 0.0))
        stats.append(st)
        print("  ep%d/%d loss_src=%.4f loss_tgt=%.4f  pseudo: pos=%.3f neg=%.3f ign=%.3f  head-added/pos=%.3f" % (
            st["epoch"], a.epochs, st["loss_src"], st["loss_tgt"], st["pl_pos"], st["pl_neg"], st["pl_ignored"],
            st["head_added_frac_of_pos"]), flush=True)

    res = dict(in_domain=evaluate(student, va, dev, ident), out=evaluate(student, te, dev, ident))
    res_t = dict(in_domain=evaluate(teacher, va, dev, ident), out=evaluate(teacher, te, dev, ident))
    print(f"\nFOREGROUND IoU student in-domain={res['in_domain']:.4f}  {a.held}={res['out']:.4f}   "
          f"teacher(EMA) in-domain={res_t['in_domain']:.4f}  {a.held}={res_t['out']:.4f}   "
          f"(init {res0['out']:.4f})", flush=True)

    tag = f"M15{a.arm}_{a.backbone}_{a.held}_s{a.seed}"
    if a.save_ckpt:
        torch.save(student.state_dict(), os.path.join(a.out, tag + ".pt"))
    json.dump(dict(arm=a.arm, held_out=a.held, seed=a.seed, backbone=a.backbone, epochs=a.epochs,
                   lr=a.lr, tau=a.tau, ema=a.ema, lambda_t=a.lambda_t, bs=a.bs,
                   mask_ratio=(a.mask_ratio if use_mask else None), mask_patch=(a.mask_patch if use_mask else None),
                   init_fg=os.path.basename(a.init_fg), init_cond=os.path.basename(a.init_cond),
                   adapt=dict(offset=a.adapt_offset, n=len(adapt_paths),
                              first=os.path.basename(adapt_paths[0]), last=os.path.basename(adapt_paths[-1])),
                   counts=dict(train=len(tr_items), val=len(va_items), test=len(te_items)),
                   foreground_iou_init=res0, foreground_iou=res, foreground_iou_teacher=res_t,
                   cond_chunk=a.cond_chunk, split_backward=bool(a.split_backward), epochs_log=stats),
              open(os.path.join(a.out, tag + ".json"), "w", encoding="utf-8"), indent=2)
    print("wrote", os.path.join(a.out, tag + ".json"), flush=True)


if __name__ == "__main__":
    main()

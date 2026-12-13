"""M20: Component and Hyperparameter Ablation Study for TRD (Reviewer 4 Comment 3).

Pre-registered ablation suite on the two representative diagnostic cities
(Kitsap: hardest transfer / low foreground IoU; Vienna: highest architectural shift /
high foreground IoU; 3 seeds each = 6 runs per arm) on identical MobileNetV2-CMCE
checkpoints, splits, and protocol as M18L2_PREREG.md:

  Hyperparameter sensitivity (default TRD has tau=0.90, lambda_t=1.00):
    * tau075     : outside-mask EMA confidence threshold tau = 0.75
    * tau085     : outside-mask EMA confidence threshold tau = 0.85
    * tau095     : outside-mask EMA confidence threshold tau = 0.95
    * lam025     : target pseudo-label loss weight lambda = 0.25
    * lam050     : target pseudo-label loss weight lambda = 0.50
    * lam200     : target pseudo-label loss weight lambda = 2.00

  Component ablations (paired with existing Source-only, Self-training [w/o rule],
  TRD-CoFG [w/ co-adapted foreground], and Full TRD):
    * no_out_ema : rule supervision inside F_j ONLY; all pixels outside F_j ignored
    * src_thr    : rule inside F_j using source-city thresholds Theta_S instead of
                   label-free target-calibrated thresholds Theta_T
    * no_src     : target-only adaptation without labeled source loss L_S

All arms preserve ImgOnly + LABEL LEAK guard and log full extended metrics
(oIoU, mIoU, F1, Precision, Recall, Pr@0.5, Pr@0.6, Pr@0.7, BF1) + in-domain
source validation IoU + epoch pseudo-label dynamics.

Usage:
    python CRBS_MT/m20_ablation.py --self_test
"""
import argparse
import copy
import glob
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (
    CITIES, PHRASES, AttrSet, build_index, components, evaluate,
    fit_thresholds, iou_from_counts, neighbour_count, scan_city, select,
)
try:
    from m7_grounding import DOMAINS, target_split
except ImportError:
    DOMAINS = {}
    def target_split(held, limit, adapt_offset=None, adapt_n=None):
        return limit, (400 if adapt_offset is None else adapt_offset), (400 if adapt_n is None else adapt_n)
from m10_probe import HERE, load_model
from m15_containment import ImgOnly, fwd
from eval_extended_metrics import ExtendedMetricAccumulator

CONDS = list(PHRASES)

ARM_PRESETS = {
    "default":    dict(tau=0.90, lambda_t=1.00, use_out_ema=True,  use_tgt_thr=True,  use_src_loss=True),
    "tau075":     dict(tau=0.75, lambda_t=1.00, use_out_ema=True,  use_tgt_thr=True,  use_src_loss=True),
    "tau085":     dict(tau=0.85, lambda_t=1.00, use_out_ema=True,  use_tgt_thr=True,  use_src_loss=True),
    "tau095":     dict(tau=0.95, lambda_t=1.00, use_out_ema=True,  use_tgt_thr=True,  use_src_loss=True),
    "lam025":     dict(tau=0.90, lambda_t=0.25, use_out_ema=True,  use_tgt_thr=True,  use_src_loss=True),
    "lam050":     dict(tau=0.90, lambda_t=0.50, use_out_ema=True,  use_tgt_thr=True,  use_src_loss=True),
    "lam200":     dict(tau=0.90, lambda_t=2.00, use_out_ema=True,  use_tgt_thr=True,  use_src_loss=True),
    "no_out_ema": dict(tau=0.90, lambda_t=1.00, use_out_ema=False, use_tgt_thr=True,  use_src_loss=True),
    "src_thr":    dict(tau=0.90, lambda_t=1.00, use_out_ema=True,  use_tgt_thr=False, use_src_loss=True),
    "no_src":     dict(tau=0.90, lambda_t=1.00, use_out_ema=True,  use_tgt_thr=True,  use_src_loss=False),
}


class ImgIdx(ImgOnly):
    def __getitem__(self, i):
        return super().__getitem__(i), i


@torch.no_grad()
def evaluate_extended(model, loader, dev):
    model.eval()
    acc = ExtendedMetricAccumulator(bf1_tol=2, compute_bf1=True)
    for x_e, y_e, t_e, cs_e, _ in loader:
        lg = fwd(model, x_e.to(dev), t_e.to(dev), y_e.shape[-2:])
        pr = (torch.sigmoid(lg) > 0.5).cpu().numpy()[:, 0]
        gt = (y_e.numpy()[:, 0] > 0.5)
        for ii, cc in enumerate(cs_e):
            acc.add(cc, pr[ii], gt[ii])
    return acc.summarize()


def run_self_test():
    """CPU smoke test verifying all 9 ablation arms on real MobileNetV2-CMCE architecture."""
    import yaml
    from train import create_cleaned_model
    from m11_backbones import build_backbone

    print("Running M20 CPU self-test for all 9 ablation arms...")
    dev = "cpu"
    cfg_m = yaml.safe_load(open(os.path.join(HERE, "configs/seqlen_whu.yaml"), encoding="utf-8"))
    base_model = create_cleaned_model(cfg_m, "cmce", "bge1")
    base_model.backbone = build_backbone("mobilenetv2", in_channels=3, out_channels=1, pretrained=False)
    base_state = copy.deepcopy(base_model.state_dict())
    B, H, W = 2, 128, 128
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for arm, cfg in ARM_PRESETS.items():
        torch.manual_seed(0)
        student = copy.deepcopy(base_model).to(dev)
        student.load_state_dict(base_state)
        teacher = copy.deepcopy(student).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(student.parameters(), lr=5e-5, weight_decay=2.5e-4)
        x = torch.randn(B, 3, H, W)
        y = (torch.rand(B, 1, H, W) > 0.8).float()
        t = torch.randn(B, 768)
        xt = torch.randn(B, 3, H, W)
        tt = torch.randn(B, 768)
        opt.zero_grad()
        l_s_val = 0.0
        if cfg["use_src_loss"]:
            l_s = bce(fwd(student, x, t, (H, W)), y).mean()
            l_s.backward()
            l_s_val = float(l_s.detach())
        with torch.no_grad():
            pt = torch.sigmoid(fwd(teacher, xt, tt, (H, W)))
            pl = torch.full_like(pt, -1.0)
            if cfg["use_out_ema"]:
                pl[pt >= cfg["tau"]] = 1.0
                pl[pt <= 1.0 - cfg["tau"]] = 0.0
            # Synthetic predicted foreground mask & rule answer
            fgm = torch.zeros(B, H, W, dtype=torch.bool)
            fgm[:, 20:50, 20:50] = True
            rm = torch.zeros(B, H, W)
            rm[:, 20:35, 20:35] = 1.0
            for b in range(B):
                pl[b, 0][fgm[b]] = rm[b][fgm[b]]
        valid = (pl >= 0).float()
        l_t = (bce(fwd(student, xt, tt, (H, W)), pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
        (cfg["lambda_t"] * l_t).backward()
        opt.step()
        assert torch.isfinite(l_t), f"Non-finite l_t in {arm}"
        print(f"  [OK] {arm:<10} tau={cfg['tau']:.2f} lam={cfg['lambda_t']:.2f} "
              f"out_ema={cfg['use_out_ema']} tgt_thr={cfg['use_tgt_thr']} src={cfg['use_src_loss']} "
              f"ls={l_s_val:.4f} lt={float(l_t):.4f} valid={float(valid.mean()):.3f}")
    # Also verify ExtendedMetricAccumulator end-to-end
    acc = ExtendedMetricAccumulator(bf1_tol=2, compute_bf1=True)
    pr_dummy = (torch.rand(H, W).numpy() > 0.5)
    gt_dummy = (torch.rand(H, W).numpy() > 0.5)
    acc.add("large", pr_dummy, gt_dummy)
    summ = acc.summarize()
    assert "__all__" in summ and "oIoU" in summ["__all__"] and "BF1" in summ["__all__"]
    print(f"  [OK] ExtendedMetricAccumulator summary keys: {list(summ['__all__'].keys())}")
    print("M20 CPU self-test PASSED for all 9 arms + extended metrics.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--root", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--held", default="kitsap", choices=CITIES + list(DOMAINS))
    ap.add_argument("--arm", default="tau075", choices=list(ARM_PRESETS.keys()))
    ap.add_argument("--init_cond", default="")
    ap.add_argument("--init_fg", default="")
    ap.add_argument("--backbone", default="mobilenetv2")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--min_per_cond", type=int, default=30)
    ap.add_argument("--adapt_offset", type=int, default=None)
    ap.add_argument("--adapt_n", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split_backward", action="store_true")
    ap.add_argument("--save_ckpt", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        run_self_test()
        return

    assert a.root and a.out and a.init_cond and a.init_fg, "Missing required training paths"
    cfg = ARM_PRESETS[a.arm]
    tau = cfg["tau"]
    lambda_t = cfg["lambda_t"]
    use_out_ema = cfg["use_out_ema"]
    use_tgt_thr = cfg["use_tgt_thr"]
    use_src_loss = cfg["use_src_loss"]

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    limit_tgt, a.adapt_offset, a.adapt_n = target_split(a.held, a.limit, a.adapt_offset, a.adapt_n)

    src = [c for c in CITIES if c != a.held]
    scans_src = {c: scan_city(a.root, c, a.limit) for c in src}
    scans_tgt = scan_city(a.root, a.held, limit_tgt)
    thr = fit_thresholds([s for c in src for s in scans_src[c]])
    tr_items = [it for c in src for it in build_index(scans_src[c], thr, c, a.min_per_cond)]
    thr_tgt = fit_thresholds(scans_tgt)
    te_items = build_index(scans_tgt, thr_tgt, a.held, a.min_per_cond)
    random.shuffle(tr_items)
    n_val = max(1, int(0.1 * len(tr_items)))
    va_items, tr_items = tr_items[:n_val], tr_items[n_val:]

    all_tgt = sorted(glob.glob(f"{a.root}/labels/{a.held}*"))
    adapt_paths = all_tgt[a.adapt_offset:a.adapt_offset + a.adapt_n]
    assert not (set(adapt_paths) & set(all_tgt[:limit_tgt])), "adaptation tiles overlap test tiles"

    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
    T6 = torch.stack([torch.from_numpy(text_vecs[c]) for c in CONDS]).to(dev)
    t_fg = torch.from_numpy(text_vecs["large"]).to(dev)[None]

    def mk(items, sh):
        return torch.utils.data.DataLoader(
            AttrSet(items, text_vecs), batch_size=a.bs, shuffle=sh, num_workers=a.workers,
            pin_memory=a.workers > 0, persistent_workers=a.workers > 0,
            prefetch_factor=4 if a.workers > 0 else None,
        )

    tr, va, te = mk(tr_items, True), mk(va_items, False), mk(te_items, False)
    adset = ImgIdx(adapt_paths)
    ad = torch.utils.data.DataLoader(
        adset, batch_size=a.bs, shuffle=True, num_workers=a.workers,
        pin_memory=a.workers > 0, drop_last=True,
    )

    student = load_model(a.init_cond, dev, a.backbone)
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Precompute frozen foreground components & rule thresholds (label-free)
    fg = load_model(a.init_fg, dev, a.backbone)
    for p in fg.parameters():
        p.requires_grad_(False)
    plabs, pprops, pnbrs, scans_ad = [], [], [], []
    with torch.no_grad():
        for i in range(len(adset)):
            x_ad, _ = adset[i]
            pm = torch.sigmoid(fwd(fg, x_ad[None].to(dev), t_fg, x_ad.shape[-2:])).cpu().numpy()[0, 0] > 0.5
            plab, props = components(pm)
            nb = neighbour_count(props)
            plabs.append(plab.astype(np.int32))
            pprops.append(props)
            pnbrs.append(nb)
            if props:
                scans_ad.append((f"adapt{i}", plab, props, nb))
    thr_adapt = fit_thresholds(scans_ad) if scans_ad else dict(thr)
    thr_used = thr_adapt if use_tgt_thr else dict(thr)
    del fg
    if dev == "cuda":
        torch.cuda.empty_cache()

    def rule_fn(i, c):
        ids = select(pprops[i], pnbrs[i], c, thr_used)
        fgm = plabs[i] > 0
        return fgm, (np.isin(plabs[i], ids) if ids else np.zeros_like(fgm))

    gen = torch.Generator(device="cpu").manual_seed(a.seed + 2000)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=2.5e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    ident = lambda x: x

    def readout(model, with_ext=False):
        pc = {}
        out_val = evaluate(model, te, dev, ident, per_cond=pc)
        res = dict(
            in_domain=evaluate(model, va, dev, ident),
            out=out_val,
            out_per_cond={c: iou_from_counts(*v) for c, v in pc.items()},
        )
        if with_ext:
            res["extended"] = evaluate_extended(model, te, dev)
        return res

    res0 = readout(student, with_ext=False)
    print(f"arm={a.arm} held={a.held} seed={a.seed} tau={tau} lam={lambda_t} "
          f"out_ema={use_out_ema} tgt_thr={use_tgt_thr} src={use_src_loss} "
          f"init in={res0['in_domain']:.4f} out={res0['out']:.4f}", flush=True)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    stats = []
    for ep in range(a.epochs):
        student.train()
        it_ad = iter(ad)
        tot_s = tot_t = 0.0
        n_pos = n_neg = n_ign = 0.0
        n_rule = n_rule_pos = n_rule_flip = 0.0
        n_steps = 0
        for x, y, t, _, _ in tr:
            n_steps += 1
            hw = y.shape[-2:]
            if a.split_backward:
                opt.zero_grad()
            l_s_val = 0.0
            if use_src_loss:
                x, y, t = x.to(dev), y.to(dev), t.to(dev)
                l_s = bce(fwd(student, x, t, hw), y).mean()
                if a.split_backward:
                    l_s.backward()
                l_s_val = float(l_s.detach())
            try:
                xt, idx = next(it_ad)
            except StopIteration:
                it_ad = iter(ad)
                xt, idx = next(it_ad)
            xt = xt.to(dev)
            ci = torch.randint(0, len(CONDS), (xt.size(0),), generator=gen)
            tt = T6[ci.to(dev)]
            with torch.no_grad():
                pl = torch.full((xt.size(0), 1, hw[0], hw[1]), -1.0, device=dev)
                if use_out_ema:
                    pt = torch.sigmoid(fwd(teacher, xt, tt, hw))
                    pl[pt >= tau] = 1.0
                    pl[pt <= 1.0 - tau] = 0.0
                for b in range(xt.size(0)):
                    fgm, rm = rule_fn(int(idx[b]), CONDS[int(ci[b])])
                    fgm_t = torch.from_numpy(fgm).to(dev)
                    rm_t = torch.from_numpy(rm).to(dev).float()
                    before = pl[b, 0][fgm_t]
                    n_rule += float(fgm_t.sum())
                    n_rule_pos += float(rm_t.sum())
                    n_rule_flip += float(((before >= 0) & (before != rm_t[fgm_t])).sum())
                    pl[b, 0][fgm_t] = rm_t[fgm_t]
                n_pos += float((pl == 1).sum())
                n_neg += float((pl == 0).sum())
                n_ign += float((pl < 0).sum())
            valid = (pl >= 0).float()
            l_t = (bce(fwd(student, xt, tt, hw), pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
            if a.split_backward:
                (lambda_t * l_t).backward()
                opt.step()
            else:
                loss = (l_s if use_src_loss else 0.0) + lambda_t * l_t
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                for ps, pt_ in zip(student.parameters(), teacher.parameters()):
                    pt_.mul_(a.ema).add_(ps.detach(), alpha=1.0 - a.ema)
            tot_s += l_s_val
            tot_t += float(l_t.detach())
        tot = max(1.0, n_pos + n_neg + n_ign)
        st = dict(
            epoch=ep + 1,
            loss_src=tot_s / max(1, n_steps),
            loss_tgt=tot_t / max(1, n_steps),
            pl_pos=n_pos / tot,
            pl_neg=n_neg / tot,
            pl_ignored=n_ign / tot,
            rule_px_frac=n_rule / tot,
            rule_pos_frac_of_rule_px=(n_rule_pos / n_rule if n_rule else 0.0),
            rule_overruled_teacher_frac=(n_rule_flip / n_rule if n_rule else 0.0),
        )
        stats.append(st)
        print(f"  ep{ep+1}/{a.epochs} loss_s={st['loss_src']:.4f} loss_t={st['loss_tgt']:.4f} "
              f"pos={st['pl_pos']:.3f} ign={st['pl_ignored']:.3f}", flush=True)

    res = readout(student, with_ext=True)
    res_t = readout(teacher, with_ext=False)
    peak = (torch.cuda.max_memory_allocated() / 2 ** 30) if dev == "cuda" else 0.0
    tag = f"M20{a.arm}_{a.backbone}_{a.held}_s{a.seed}"
    if a.save_ckpt:
        torch.save(student.state_dict(), os.path.join(a.out, tag + ".pt"))
    rec = dict(
        arm=a.arm,
        cfg=cfg,
        held_out=a.held,
        seed=a.seed,
        backbone=a.backbone,
        epochs=a.epochs,
        lr=a.lr,
        tau=tau,
        ema=a.ema,
        lambda_t=lambda_t,
        bs=a.bs,
        min_per_cond=a.min_per_cond,
        init_cond=os.path.basename(a.init_cond),
        init_fg=os.path.basename(a.init_fg),
        thresholds_src=thr,
        thr_target_local=thr_tgt,
        thr_adapt_pred=thr_adapt,
        thr_used=thr_used,
        adapt=dict(
            offset=a.adapt_offset,
            n=len(adapt_paths),
            first=os.path.basename(adapt_paths[0]),
            last=os.path.basename(adapt_paths[-1]),
        ),
        counts=dict(train=len(tr_items), val=len(va_items), test=len(te_items)),
        cond_iou_init=res0,
        cond_iou=res,
        cond_iou_teacher=res_t,
        peak_mem_gb=peak,
        split_backward=bool(a.split_backward),
        epochs_log=stats,
    )
    out_json = os.path.join(a.out, tag + ".json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print(f"DONE arm={a.arm} held={a.held} s{a.seed}: out={res['out']:.4f} "
          f"(init {res0['out']:.4f}, delta {res['out'] - res0['out']:+.4f}) "
          f"in={res['in_domain']:.4f} peak={peak:.1f}GB wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()

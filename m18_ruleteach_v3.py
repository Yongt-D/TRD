"""M18 (2026-09-15): the population-relative RANK RULE on the predicted
foreground of UNLABELLED target tiles as a pseudo-label teacher for the
attribute-conditioned heads.

The rule (M10 `rank_predlocal`, closed as an inference policy at 5 cities, D2)
selects predicted-foreground components whose attribute passes a
30/70-percentile threshold fitted on the predicted components of the
adaptation tiles themselves (label-free). M17's pre-check showed the heads'
cross-city error is 66-75 % misses; the rule is the one label-free signal
measured to ADD recall to a head (M10: +0.083 kitsap, +0.050 vienna over the
head as a policy). Here it teaches instead of answers: zero inference cost,
no target text, no extra parameters.

Arms, paired by seed, both from the SAME M11 conditioned checkpoint:
  st : self-training control. EMA teacher of the conditioned model gives
       confidence-gated pseudo-labels (1 if p >= tau, 0 if p <= 1 - tau, else
       ignored) for one phrase drawn per target tile per step.
  rk : identical, plus: INSIDE the frozen foreground model's predicted
       foreground the pseudo-label is the rule's answer for the drawn phrase
       (1 on selected components, 0 on the other predicted components);
       outside it the teacher's pseudo-label stands. One block differs.
Only the conditioned model is trained; the foreground model is frozen (M11
init, not the M15-adapted one). Source loss, tiles [adapt_offset, +adapt_n),
schedule, gate and EMA as m15_containment.py / m17_condadapt.py; test tiles
are never adapted on and adaptation labels are never opened (ImgOnly).
"""
import argparse, copy, glob, json, os, random, sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (CITIES, DOMAINS, PHRASES, AttrSet, build_index, components, evaluate,
                          fit_thresholds, iou_from_counts, neighbour_count, scan_city, select, target_split)
from m10_probe import HERE, load_model
from m15_containment import ImgOnly, fwd

CONDS = list(PHRASES)


class ImgIdx(ImgOnly):
    def __getitem__(self, i):
        return super().__getitem__(i), i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--held", default="kitsap", choices=CITIES + list(DOMAINS),
                    help="an Inria city, or a cross-dataset target (DOMAINS: source = all five cities, own tile split)")
    ap.add_argument("--arm", required=True, choices=["st", "rk", "mic", "rk2"],
                    help="level 2 (M18L2) adds: mic = MIC-style masked student input (teacher on the full tile), "
                         "rk2 = rk with the rule computed from the M15 cc-adapted foreground (--init_fg2) instead of the M11 one")
    ap.add_argument("--init_cond", required=True, help="M11_<bb>_<city>_s<seed>.pt (trained)")
    ap.add_argument("--init_fg", required=True, help="M11fg_<bb>_<city>_s<seed>.pt (frozen; used only by arm rk)")
    ap.add_argument("--init_fg2", default=None, help="M15cc_<bb>_<city>_s<seed>.pt (frozen; the rule's foreground for arm rk2)")
    ap.add_argument("--mask_ratio", type=float, default=0.7, help="mic: fraction of patches masked (MIC default)")
    ap.add_argument("--mask_patch", type=int, default=64, help="mic: patch size in px (MIC default)")
    ap.add_argument("--backbone", default="mobilenetv2")
    ap.add_argument("--limit", type=int, default=400,
                    help="first label tiles per city; a DOMAINS target takes min(limit, its preset)")
    ap.add_argument("--min_per_cond", type=int, default=30, help="as M11 (run_m11b.sh)")
    ap.add_argument("--adapt_offset", type=int, default=None, help="default 400, or the DOMAINS preset")
    ap.add_argument("--adapt_n", type=int, default=None, help="default 400, or the DOMAINS preset")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--lambda_t", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--split_backward", action="store_true",
                    help="v3 (2026-09-18): backward the source loss right after its forward and the target "
                         "loss after its own, then one optimizer step. Gradients add, so the update is the "
                         "same as backward(l_s + lambda_t*l_t); BN batch composition and running-stat "
                         "updates are unchanged; only one batch's activations are alive at a time. "
                         "Default off = the v2 code path, bit-identical.")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = "cuda"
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
    assert not (set(adapt_paths) & set(all_tgt[:limit_tgt])), "adaptation tiles overlap the test tiles"
    if a.held in DOMAINS:
        assert len(adapt_paths) == a.adapt_n, "%s: %d of %d adaptation tiles found" % (a.held, len(adapt_paths), a.adapt_n)
        print(f"cross-dataset target {a.held}: source = first {a.limit} tiles of {src}, test = first {limit_tgt} "
              f"tiles, adaptation [{a.adapt_offset}, {a.adapt_offset + a.adapt_n})", flush=True)
    print(f"arm={a.arm} held={a.held} seed={a.seed}  source train={len(tr_items)} val={len(va_items)}  "
          f"test pairs={len(te_items)}  unlabelled adapt tiles={len(adapt_paths)} "
          f"[{os.path.basename(adapt_paths[0])} .. {os.path.basename(adapt_paths[-1])}]", flush=True)

    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
    T6 = torch.stack([torch.from_numpy(text_vecs[c]) for c in CONDS]).to(dev)
    t_fg = torch.from_numpy(text_vecs["large"]).to(dev)[None]

    def mk(items, sh):
        return torch.utils.data.DataLoader(
            AttrSet(items, text_vecs), batch_size=a.bs, shuffle=sh, num_workers=a.workers,
            pin_memory=a.workers > 0, persistent_workers=a.workers > 0,
            prefetch_factor=4 if a.workers > 0 else None)
    tr, va, te = mk(tr_items, True), mk(va_items, False), mk(te_items, False)
    adset = ImgIdx(adapt_paths)
    ad = torch.utils.data.DataLoader(adset, batch_size=a.bs, shuffle=True, num_workers=a.workers,
                                     pin_memory=a.workers > 0, drop_last=True)

    student = load_model(a.init_cond, dev, a.backbone)
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # ---- arm rk: the rule's ingredients on the unlabelled tiles, computed once (label-free)
    rule = None
    rule_fg = None
    use_mask = a.arm == "mic"
    gen_mask = torch.Generator(device="cpu").manual_seed(a.seed + 1000)   # as m15_containment.py; consumed only by mic
    if a.arm in ("rk", "rk2"):
        rule_fg = a.init_fg2 if a.arm == "rk2" else a.init_fg
        assert rule_fg, "--init_fg2 is required for arm rk2"
        fg = load_model(rule_fg, dev, a.backbone)
        for p in fg.parameters():
            p.requires_grad_(False)
        plabs, pprops, pnbrs, scans_ad = [], [], [], []
        with torch.no_grad():
            for i in range(len(adset)):
                x, _ = adset[i]
                pm = torch.sigmoid(fwd(fg, x[None].to(dev), t_fg, x.shape[-2:])).cpu().numpy()[0, 0] > 0.5
                plab, props = components(pm)
                nb = neighbour_count(props)
                plabs.append(plab.astype(np.int32)); pprops.append(props); pnbrs.append(nb)
                if props:
                    scans_ad.append(("adapt%d" % i, plab, props, nb))
        thr_adapt = fit_thresholds(scans_ad) if scans_ad else dict(thr)
        del fg
        torch.cuda.empty_cache()
        print("rule thresholds (predicted components of the %d unlabelled tiles, %d with components; foreground %s):" % (
            len(adset), len(scans_ad), os.path.basename(rule_fg)), {k: round(v, 1) for k, v in thr_adapt.items()}, flush=True)

        def rule(i, c):
            """(inside predicted fg mask, rule mask) for adaptation tile i and phrase c"""
            ids = select(pprops[i], pnbrs[i], c, thr_adapt)
            fgm = plabs[i] > 0
            return fgm, (np.isin(plabs[i], ids) if ids else np.zeros_like(fgm))

    gen = torch.Generator(device="cpu").manual_seed(a.seed + 2000)     # phrase draws, identical in both arms
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=2.5e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    ident = lambda x: x

    def readout(model):
        pc = {}
        out = evaluate(model, te, dev, ident, per_cond=pc)
        return dict(in_domain=evaluate(model, va, dev, ident), out=out,
                    out_per_cond={c: iou_from_counts(*v) for c, v in pc.items()})
    res0 = readout(student)
    print(f"init  CONDITIONED IoU in-domain={res0['in_domain']:.4f}  out_{a.held}={res0['out']:.4f}", flush=True)
    torch.cuda.reset_peak_memory_stats()

    stats = []
    for ep in range(a.epochs):
        student.train()
        it_ad = iter(ad)
        tot_s = tot_t = 0.0; n_pos = n_neg = n_ign = 0.0; n_rule = n_rule_pos = n_rule_flip = 0.0
        for x, y, t, _, _ in tr:
            x, y, t = x.to(dev), y.to(dev), t.to(dev)
            hw = y.shape[-2:]
            if a.split_backward:
                opt.zero_grad()
            l_s = bce(fwd(student, x, t, hw), y).mean()
            if a.split_backward:
                l_s.backward()
            try:
                xt, idx = next(it_ad)
            except StopIteration:
                it_ad = iter(ad); xt, idx = next(it_ad)
            xt = xt.to(dev)
            ci = torch.randint(0, len(CONDS), (xt.size(0),), generator=gen)
            tt = T6[ci.to(dev)]
            with torch.no_grad():
                pt = torch.sigmoid(fwd(teacher, xt, tt, hw))
                pl = torch.full_like(pt, -1.0)
                pl[pt >= a.tau] = 1.0
                pl[pt <= 1.0 - a.tau] = 0.0
                if rule is not None:
                    for b in range(xt.size(0)):
                        fgm, rm = rule(int(idx[b]), CONDS[int(ci[b])])
                        fgm_t = torch.from_numpy(fgm).to(dev); rm_t = torch.from_numpy(rm).to(dev).float()
                        before = pl[b, 0][fgm_t]
                        n_rule += float(fgm_t.sum()); n_rule_pos += float(rm_t.sum())
                        n_rule_flip += float(((before >= 0) & (before != rm_t[fgm_t])).sum())   # teacher label overruled
                        pl[b, 0][fgm_t] = rm_t[fgm_t]
                n_pos += float((pl == 1).sum()); n_neg += float((pl == 0).sum()); n_ign += float((pl < 0).sum())
            valid = (pl >= 0).float()
            xs = xt
            if use_mask:                       # MIC: student input has random patches zeroed (post-normalisation); teacher saw the full tile
                B, _, H, W = xt.shape
                gh, gw = (H + a.mask_patch - 1) // a.mask_patch, (W + a.mask_patch - 1) // a.mask_patch
                keep = (torch.rand(B, 1, gh, gw, generator=gen_mask) >= a.mask_ratio).float()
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
                  rule_px_frac=n_rule / tot, rule_pos_frac_of_rule_px=(n_rule_pos / n_rule if n_rule else 0.0),
                  rule_overruled_teacher_frac=(n_rule_flip / n_rule if n_rule else 0.0))
        stats.append(st)
        print("  ep%d/%d loss_src=%.4f loss_tgt=%.4f  pseudo: pos=%.3f neg=%.3f ign=%.3f  rule px=%.3f (pos %.3f, overruled teacher %.3f)" % (
            st["epoch"], a.epochs, st["loss_src"], st["loss_tgt"], st["pl_pos"], st["pl_neg"], st["pl_ignored"],
            st["rule_px_frac"], st["rule_pos_frac_of_rule_px"], st["rule_overruled_teacher_frac"]), flush=True)

    res = readout(student); res_t = readout(teacher)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"\nCONDITIONED IoU student in-domain={res['in_domain']:.4f}  out_{a.held}={res['out']:.4f}   "
          f"teacher(EMA) out_{a.held}={res_t['out']:.4f}   (init {res0['out']:.4f})   peak mem {peak:.1f} GB", flush=True)

    tag = f"M18{a.arm}_{a.backbone}_{a.held}_s{a.seed}"
    if a.save_ckpt:
        torch.save(student.state_dict(), os.path.join(a.out, tag + ".pt"))
    rec = dict(arm=a.arm, held_out=a.held, seed=a.seed, backbone=a.backbone, epochs=a.epochs,
               lr=a.lr, tau=a.tau, ema=a.ema, lambda_t=a.lambda_t, bs=a.bs, min_per_cond=a.min_per_cond,
               init_cond=os.path.basename(a.init_cond), init_fg=os.path.basename(a.init_fg),
               rule_fg=(os.path.basename(rule_fg) if rule_fg else None),
               mask_ratio=(a.mask_ratio if use_mask else None), mask_patch=(a.mask_patch if use_mask else None),
               thresholds=thr, thr_target_local=thr_tgt, thr_adapt_pred=(thr_adapt if rule is not None else None),
               adapt=dict(offset=a.adapt_offset, n=len(adapt_paths),
                          first=os.path.basename(adapt_paths[0]), last=os.path.basename(adapt_paths[-1])),
               counts=dict(train=len(tr_items), val=len(va_items), test=len(te_items)),
               cond_iou_init=res0, cond_iou=res, cond_iou_teacher=res_t, peak_mem_gb=peak,
               split_backward=bool(a.split_backward),
               epochs_log=stats)
    if a.held in DOMAINS:                                  # appended: Inria jsons are unchanged
        rec["target_split"] = dict(source_limit=a.limit, test_tiles=limit_tgt,
                                   adapt_offset=a.adapt_offset, adapt_n=a.adapt_n)
    json.dump(rec, open(os.path.join(a.out, tag + ".json"), "w", encoding="utf-8"), indent=2)
    print("wrote", os.path.join(a.out, tag + ".json"), flush=True)


if __name__ == "__main__":
    main()

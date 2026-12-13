"""M17 (2026-09-15): adapting the attribute-CONDITIONED model on unlabelled
target-city tiles, with the frozen foreground model's confident NEGATIVES as
pseudo-negatives for every phrase head.

Label construction: every conditioned mask is a subset of the building
foreground. Contrapositive, usable without any label on a target tile: where
the foreground model is confidently NOT building, no phrase may fire. M15/M16
used the forward direction to adapt the foreground; this file is the
conditioned-side direction, so the paper's own metric (conditioned IoU on the
held-out city, target-local thresholds, `out_<city>` real in the M11 json) is
what moves.

Arms, paired by seed, both starting from the SAME M11 conditioned checkpoint:
  st : self-training control. EMA teacher of the conditioned model gives
       confidence-gated pseudo-labels (1 if p >= tau, 0 if p <= 1 - tau,
       ignored otherwise) for one randomly drawn phrase per target tile per
       step. The control therefore already trains on the model's OWN confident
       negatives (the negative-learning family's control).
  fn : identical, plus: wherever the FROZEN M11 foreground model is confident
       background (p_fg <= 1 - tau) the pseudo-label is forced to 0 for the
       drawn phrase (¬foreground => ¬head). One line differs.
Only the conditioned model is trained. Zero inference cost, no target text,
backbone-agnostic. Source loss, unlabelled tiles [adapt_offset, +adapt_n),
schedule, gate and EMA follow m15_containment.py; the test tiles are never
adapted on and their labels are never opened on the adaptation set (ImgOnly).
"""
import argparse, copy, json, os, random, sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (CITIES, PHRASES, AttrSet, build_index, evaluate,
                          fit_thresholds, iou_from_counts, scan_city)
from m10_probe import HERE, load_model
from m15_containment import ImgOnly, fwd

CONDS = list(PHRASES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--held", default="kitsap", choices=CITIES)
    ap.add_argument("--arm", required=True, choices=["st", "fn"])
    ap.add_argument("--init_cond", required=True, help="M11_<bb>_<city>_s<seed>.pt (trained)")
    ap.add_argument("--init_fg", required=True, help="M11fg_<bb>_<city>_s<seed>.pt (frozen; used only by arm fn)")
    ap.add_argument("--backbone", default="mobilenetv2")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--min_per_cond", type=int, default=30, help="as M11 (run_m11b.sh)")
    ap.add_argument("--adapt_offset", type=int, default=400)
    ap.add_argument("--adapt_n", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--tau", type=float, default=0.9, help="confidence gate: teacher pseudo-labels and the fg negative (p_fg <= 1 - tau)")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--lambda_t", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_ckpt", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = "cuda"

    # ---- items exactly as m7_grounding.py with --target_local_thresholds --min_per_cond (M11 pipeline)
    src = [c for c in CITIES if c != a.held]
    scans_src = {c: scan_city(a.root, c, a.limit) for c in src}
    scans_tgt = scan_city(a.root, a.held, a.limit)
    thr = fit_thresholds([s for c in src for s in scans_src[c]])
    tr_items = [it for c in src for it in build_index(scans_src[c], thr, c, a.min_per_cond)]
    thr_tgt = fit_thresholds(scans_tgt)
    te_items = build_index(scans_tgt, thr_tgt, a.held, a.min_per_cond)
    random.shuffle(tr_items)
    n_val = max(1, int(0.1 * len(tr_items)))
    va_items, tr_items = tr_items[:n_val], tr_items[n_val:]
    all_tgt = sorted(__import__("glob").glob(f"{a.root}/labels/{a.held}*"))
    adapt_paths = all_tgt[a.adapt_offset:a.adapt_offset + a.adapt_n]
    assert not (set(adapt_paths) & set(all_tgt[:a.limit])), "adaptation tiles overlap the test tiles"
    print(f"arm={a.arm} held={a.held} seed={a.seed}  source train={len(tr_items)} val={len(va_items)}  "
          f"test pairs={len(te_items)}  unlabelled adapt tiles={len(adapt_paths)} "
          f"[{os.path.basename(adapt_paths[0])} .. {os.path.basename(adapt_paths[-1])}]", flush=True)

    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
    T6 = torch.stack([torch.from_numpy(text_vecs[c]) for c in CONDS]).to(dev)
    t_fg = torch.from_numpy(text_vecs["large"]).to(dev)[None]          # the foreground model's constant phrase (m10_foreground)

    def mk(items, sh):
        return torch.utils.data.DataLoader(
            AttrSet(items, text_vecs), batch_size=a.bs, shuffle=sh, num_workers=a.workers,
            pin_memory=a.workers > 0, persistent_workers=a.workers > 0,
            prefetch_factor=4 if a.workers > 0 else None)
    tr, va, te = mk(tr_items, True), mk(va_items, False), mk(te_items, False)
    ad = torch.utils.data.DataLoader(ImgOnly(adapt_paths), batch_size=a.bs, shuffle=True,
                                     num_workers=a.workers, pin_memory=a.workers > 0, drop_last=True)

    student = load_model(a.init_cond, dev, a.backbone)
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    fg = None
    if a.arm == "fn":
        fg = load_model(a.init_fg, dev, a.backbone)
        for p in fg.parameters():
            p.requires_grad_(False)
    gen = torch.Generator(device="cpu").manual_seed(a.seed + 2000)     # phrase draw, identical in both arms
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
        tot_s = tot_t = 0.0; n_pos = n_neg = n_ign = 0.0; n_fgneg = n_fg_over_pos = 0.0
        for x, y, t, _, _ in tr:
            x, y, t = x.to(dev), y.to(dev), t.to(dev)
            hw = y.shape[-2:]
            l_s = bce(fwd(student, x, t, hw), y).mean()
            try:
                xt = next(it_ad)
            except StopIteration:
                it_ad = iter(ad); xt = next(it_ad)
            xt = xt.to(dev)
            ci = torch.randint(0, len(CONDS), (xt.size(0),), generator=gen)
            tt = T6[ci.to(dev)]
            with torch.no_grad():
                pt = torch.sigmoid(fwd(teacher, xt, tt, hw))
                pl = torch.full_like(pt, -1.0)
                pl[pt >= a.tau] = 1.0
                pl[pt <= 1.0 - a.tau] = 0.0
                if fg is not None:
                    pfg = torch.sigmoid(fwd(fg, xt, t_fg.expand(xt.size(0), -1), hw))
                    neg = pfg <= 1.0 - a.tau
                    n_fg_over_pos += float((neg & (pl == 1.0)).sum())     # teacher-positives vetoed
                    n_fgneg += float((neg & (pl != 0.0)).sum())           # negatives the fg ADDS
                    pl[neg] = 0.0
                n_pos += float((pl == 1).sum()); n_neg += float((pl == 0).sum()); n_ign += float((pl < 0).sum())
            valid = (pl >= 0).float()
            l_t = (bce(fwd(student, xt, tt, hw), pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
            loss = l_s + a.lambda_t * l_t
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                for ps, pt_ in zip(student.parameters(), teacher.parameters()):
                    pt_.mul_(a.ema).add_(ps.detach(), alpha=1 - a.ema)
            tot_s += float(l_s) * x.size(0); tot_t += float(l_t) * x.size(0)
        tot = n_pos + n_neg + n_ign
        st = dict(epoch=ep + 1, loss_src=tot_s / len(tr_items), loss_tgt=tot_t / len(tr_items),
                  pl_pos=n_pos / tot, pl_neg=n_neg / tot, pl_ignored=n_ign / tot,
                  fg_added_neg_frac_of_neg=(n_fgneg / n_neg if n_neg else 0.0),
                  fg_vetoed_teacher_pos_px=n_fg_over_pos)
        stats.append(st)
        print("  ep%d/%d loss_src=%.4f loss_tgt=%.4f  pseudo: pos=%.3f neg=%.3f ign=%.3f  fg-added/neg=%.3f vetoed-pos-px=%.3g" % (
            st["epoch"], a.epochs, st["loss_src"], st["loss_tgt"], st["pl_pos"], st["pl_neg"], st["pl_ignored"],
            st["fg_added_neg_frac_of_neg"], st["fg_vetoed_teacher_pos_px"]), flush=True)

    res = readout(student); res_t = readout(teacher)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"\nCONDITIONED IoU student in-domain={res['in_domain']:.4f}  out_{a.held}={res['out']:.4f}   "
          f"teacher(EMA) out_{a.held}={res_t['out']:.4f}   (init {res0['out']:.4f})   peak mem {peak:.1f} GB", flush=True)

    tag = f"M17{a.arm}_{a.backbone}_{a.held}_s{a.seed}"
    if a.save_ckpt:
        torch.save(student.state_dict(), os.path.join(a.out, tag + ".pt"))
    json.dump(dict(arm=a.arm, held_out=a.held, seed=a.seed, backbone=a.backbone, epochs=a.epochs,
                   lr=a.lr, tau=a.tau, ema=a.ema, lambda_t=a.lambda_t, bs=a.bs, min_per_cond=a.min_per_cond,
                   init_cond=os.path.basename(a.init_cond), init_fg=os.path.basename(a.init_fg),
                   thresholds=thr, thr_target_local=thr_tgt,
                   adapt=dict(offset=a.adapt_offset, n=len(adapt_paths),
                              first=os.path.basename(adapt_paths[0]), last=os.path.basename(adapt_paths[-1])),
                   counts=dict(train=len(tr_items), val=len(va_items), test=len(te_items)),
                   cond_iou_init=res0, cond_iou=res, cond_iou_teacher=res_t, peak_mem_gb=peak,
                   epochs_log=stats),
              open(os.path.join(a.out, tag + ".json"), "w", encoding="utf-8"), indent=2)
    print("wrote", os.path.join(a.out, tag + ".json"), flush=True)


if __name__ == "__main__":
    main()

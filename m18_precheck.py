"""M18 pre-check (2026-09-15): is the population-relative RANK RULE, computed on
the predicted foreground of UNLABELLED target tiles, a usable pseudo-label
teacher for the attribute-conditioned heads?

The M10 rank rule (`rank_predlocal`, D2) answers a phrase by selecting predicted
foreground components whose attribute (area / elongation / neighbour count)
passes a 30/70-percentile threshold. As an inference policy it beat the trained
heads on kitsap (+0.083) and vienna (+0.050) but lost on tyrol-w (-0.069) and
was closed at 5 cities (HANDOFF section 2 row 14). M18 asks instead whether it
can TEACH the heads on unlabelled target tiles: inside the predicted foreground
the rule says which components carry the phrase; outside it the head keeps its
own (EMA-teacher) pseudo-labels. This script measures, with inference only:

  * thresholds fitted on the predicted components of the ADAPTATION tiles
    [adapt_offset, +adapt_n) (label-free, the population the method would use),
    not on the test tiles as m10_probe does;
  * on the test tiles: `model`, `rule` (rule everywhere, 0 outside predicted
    foreground), `compose` (rule inside predicted foreground, model outside),
    and for reference `rank_predlocal` (thresholds from the test tiles, as M10);
  * inside the predicted foreground only: pooled IoU of model vs rule against
    the GT, i.e. the teacher's quality exactly where it would be used;
  * agreement between rule and model inside the predicted foreground (how much
    the teacher would actually change).

`model` must reproduce the M11 json out_<city> real (min_per_cond 30,
target-local thresholds). Nothing is trained. Reading rule, fixed before the
numbers: the lever has substance if `compose` > `model` on both cities with
3/3 seeds (the rule is a better labeller than the head where it is applied)
and the inside-foreground rule IoU exceeds the inside-foreground model IoU;
`compose` is then the post-processing floor a training run must be read
against (M17 A4 logic), not its target.
"""
import argparse, glob, json, os, sys
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (CITIES, DOMAINS, PHRASES, AttrSet, build_index, components, fit_thresholds,
                          iou_from_counts, neighbour_count, scan_city, select, target_split)
from m10_probe import HERE, load_model
from m15_containment import ImgOnly

CONDS = list(PHRASES)


@torch.no_grad()
def prob(model, x, t, hw, dev):
    logit = model.forward(x.to(dev), t.to(dev), return_intermediate=False)
    if logit.shape[-2:] != hw:
        logit = torch.nn.functional.interpolate(logit, size=hw, mode="bilinear", align_corners=False)
    return torch.sigmoid(logit).cpu().numpy()[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt_cond", required=True)
    ap.add_argument("--ckpt_fg", required=True)
    ap.add_argument("--held", default="kitsap", choices=CITIES + list(DOMAINS),
                    help="an Inria city, or a cross-dataset target (DOMAINS, with its own tile split)")
    ap.add_argument("--limit", type=int, default=400,
                    help="test tiles = first `limit`; a DOMAINS target takes min(limit, its preset)")
    ap.add_argument("--adapt_offset", type=int, default=None, help="default 400, or the DOMAINS preset")
    ap.add_argument("--adapt_n", type=int, default=None, help="default 400, or the DOMAINS preset")
    ap.add_argument("--min_per_cond", type=int, default=30)
    ap.add_argument("--backbone", default="mobilenetv2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    limit_tgt, a.adapt_offset, a.adapt_n = target_split(a.held, a.limit, a.adapt_offset, a.adapt_n)

    scans_tgt = scan_city(a.root, a.held, limit_tgt)
    thr_loc = fit_thresholds(scans_tgt)
    te_items = build_index(scans_tgt, thr_loc, a.held, a.min_per_cond)
    all_tgt = sorted(glob.glob(f"{a.root}/labels/{a.held}*"))
    adapt_paths = all_tgt[a.adapt_offset:a.adapt_offset + a.adapt_n]
    assert not (set(adapt_paths) & set(all_tgt[:limit_tgt]))
    if a.held in DOMAINS:
        assert len(adapt_paths) == a.adapt_n, "%s: %d of %d adaptation tiles found" % (a.held, len(adapt_paths), a.adapt_n)
        print("cross-dataset target %s: test = first %d tiles, adaptation [%d, %d)" % (
            a.held, limit_tgt, a.adapt_offset, a.adapt_offset + a.adapt_n), flush=True)
    print("held-out %s  test pairs %d  adapt tiles %d  device %s" % (a.held, len(te_items), len(adapt_paths), dev), flush=True)

    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
    m_cond = load_model(a.ckpt_cond, dev, a.backbone)
    m_fg = load_model(a.ckpt_fg, dev, a.backbone)
    t_fg = torch.from_numpy(text_vecs["large"])[None]

    # ---- pass 0: predicted-foreground component population on the UNLABELLED adaptation tiles
    ad = ImgOnly(adapt_paths)                                   # labels never opened
    pred_scans_ad = []
    for i in range(len(ad)):
        x = ad[i]
        pm = prob(m_fg, x[None], t_fg, x.shape[-2:], dev)[0] > 0.5
        plab, pprops = components(pm)
        if pprops:
            pred_scans_ad.append(("adapt%d" % i, plab, pprops, neighbour_count(pprops)))
    thr_adapt = fit_thresholds(pred_scans_ad) if pred_scans_ad else dict(thr_loc)
    print("thr adapt(pred):", {k: round(v, 1) for k, v in thr_adapt.items()}, " from %d tiles" % len(pred_scans_ad), flush=True)

    # ---- pass 1: predicted foreground on the test tiles (for the M10-style rank_predlocal reference)
    by_lab = {}
    for it in te_items:
        by_lab.setdefault(it["label"], []).append(it)
    order = sorted(by_lab)
    pred_by = {}
    pred_scans_te = []
    tgt_scan = {f: (lab, ps) for f, lab, ps, _ in scans_tgt}
    for f in order:
        lab, ps = tgt_scan[f]
        probe = AttrSet([dict(label=f, cond="large", ids=[p["id"] for p in ps], city=a.held, ceil=1.0)], text_vecs)
        x, y, t, _, _ = probe[0]
        pfg = prob(m_fg, x[None], t[None], y.shape[-2:], dev)[0]
        plab, pprops = components(pfg > 0.5)
        pn = neighbour_count(pprops)
        pred_by[f] = (pfg, plab, pprops, pn)
        pred_scans_te.append((f, plab, pprops, pn))
    thr_predlocal = fit_thresholds(pred_scans_te) if any(p for _, _, p, _ in pred_scans_te) else dict(thr_loc)
    print("thr pred-local(test):", {k: round(v, 1) for k, v in thr_predlocal.items()}, flush=True)
    print("thr GT-local(test)  :", {k: round(v, 1) for k, v in thr_loc.items()}, flush=True)

    # ---- pass 2: policies on the test tiles
    names = ["model", "rule", "compose", "rank_predlocal"]
    Z = lambda: {c: [0.0, 0.0, 0.0] for c in CONDS + ["__all__"]}
    acc = {k: Z() for k in names}
    inside = {"model": Z(), "rule": Z()}           # restricted to predicted-foreground pixels
    agree = {c: [0.0, 0.0] for c in CONDS}          # inside pred fg: pixels where rule != model, pixels
    fg_acc = [0.0, 0.0, 0.0]
    for n, f in enumerate(order):
        items = by_lab[f]
        pfg, plab, pprops, pn = pred_by[f]
        pred_fg = pfg > 0.5
        ds = AttrSet(items, text_vecs)
        rows = [ds[i] for i in range(len(ds))]
        hw = rows[0][1].shape[-2:]
        X = torch.stack([r[0] for r in rows]); T = torch.stack([r[2] for r in rows])
        P = prob(m_cond, X, T, hw, dev) > 0.5
        lab, ps = tgt_scan[f]
        gt_fg = lab > 0
        fg_acc[0] += float((pred_fg & gt_fg).sum()); fg_acc[1] += float((pred_fg & ~gt_fg).sum()); fg_acc[2] += float((~pred_fg & gt_fg).sum())
        for j, it in enumerate(items):
            c = it["cond"]; gt = rows[j][1].numpy()[0] > 0.5
            ids_ad = select(pprops, pn, c, thr_adapt)
            rule = np.isin(plab, ids_ad) if ids_ad else np.zeros(hw, bool)
            ids_pl = select(pprops, pn, c, thr_predlocal)
            rpl = np.isin(plab, ids_pl) if ids_pl else np.zeros(hw, bool)
            comp = np.where(pred_fg, rule, P[j])
            for k, m in (("model", P[j]), ("rule", rule), ("compose", comp), ("rank_predlocal", rpl)):
                tp = float((m & gt).sum()); fp = float((m & ~gt).sum()); fn = float((~m & gt).sum())
                for kk in (c, "__all__"):
                    acc[k][kk][0] += tp; acc[k][kk][1] += fp; acc[k][kk][2] += fn
            for k, m in (("model", P[j]), ("rule", rule)):
                mi, gi = m & pred_fg, gt & pred_fg
                tp = float((mi & gi).sum()); fp = float((mi & ~gi).sum()); fn = float((~mi & gi).sum())
                for kk in (c, "__all__"):
                    inside[k][kk][0] += tp; inside[k][kk][1] += fp; inside[k][kk][2] += fn
            agree[c][0] += float(((rule != P[j]) & pred_fg).sum()); agree[c][1] += float(pred_fg.sum())
        if (n + 1) % 50 == 0:
            print("  %d/%d" % (n + 1, len(order)), flush=True)

    R = lambda d: {k: iou_from_counts(*v) for k, v in d.items()}
    out = dict(held_out=a.held, backbone=a.backbone, ckpt_cond=os.path.basename(a.ckpt_cond), ckpt_fg=os.path.basename(a.ckpt_fg),
               n_test_pairs=len(te_items), n_adapt_tiles=len(adapt_paths), n_adapt_tiles_with_pred_components=len(pred_scans_ad),
               thr_adapt_pred=thr_adapt, thr_pred_local_test=thr_predlocal, thr_gt_local_test=thr_loc,
               foreground_iou_target=iou_from_counts(*fg_acc),
               policies={k: R(acc[k]) for k in names}, inside_pred_fg={k: R(inside[k]) for k in inside},
               rule_vs_model_disagreement_inside_pred_fg={c: (agree[c][0] / agree[c][1] if agree[c][1] else float("nan")) for c in CONDS})
    if a.held in DOMAINS:                                  # appended: Inria jsons are unchanged
        out["target_split"] = dict(test_tiles=limit_tgt, adapt_offset=a.adapt_offset, adapt_n=a.adapt_n)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    w = 12
    print("fg IoU %.4f" % out["foreground_iou_target"])
    print("%-16s" % "" + "".join("%*s" % (w, c) for c in CONDS) + "%*s" % (w, "__all__"))
    for k in names:
        print("%-16s" % k + "".join("%*.4f" % (w, out["policies"][k].get(c, float("nan"))) for c in CONDS) + "%*.4f" % (w, out["policies"][k]["__all__"]))
    for k in inside:
        print("%-16s" % ("in-fg " + k) + "".join("%*.4f" % (w, out["inside_pred_fg"][k].get(c, float("nan"))) for c in CONDS) + "%*.4f" % (w, out["inside_pred_fg"][k]["__all__"]))
    print("rule!=model in pred fg:", {c: round(v, 3) for c, v in out["rule_vs_model_disagreement_inside_pred_fg"].items()})
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()

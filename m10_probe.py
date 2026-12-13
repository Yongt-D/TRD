"""M10 probe: the one measurement that gates all three method directions.

Everything is scored with GLOBAL tp/fp/fn pooling, the convention used by
evaluate() in m7_grounding.py and by m8_ceiling.py -- so `model` here must
reproduce M8's out_<city> real numbers, and `gt_ceiling` must reproduce
m8_ceiling.json. Both are checked, not assumed.

Policies compared on the held-out city, target-local ground truth (M8 `out_`):

  model            the trained conditioned model                     (baseline)
  gt_ceiling       answer with the GROUND-TRUTH foreground     (unreachable ref)
  pred_ceiling     answer with the PREDICTED foreground     <- D1 realisable floor
  union6           answer with the union of the 6 conditioned predictions
  rank_src         predicted components + SOURCE thresholds          <- D2 (a)
  rank_predlocal   predicted components + thresholds fitted on the PREDICTED
                   components of the whole target city (no labels)   <- D2 (b)
  rank_gtlocal     predicted components + GT target-local thresholds
                   (isolates mask error from threshold error)
  rank_src_gtmask  GT components + source thresholds        (rank-family ceiling)
  oracle_sel       per-condition max(model, pred_ceiling) chosen by GT  <- D1 bound
  rule_srcceil     fall back to pred_ceiling exactly where the SOURCE in-domain
                   text-blind ceiling exceeds --fallback_thr  (label-free rule)
"""
import argparse, json, os, sys
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (CITIES, DOMAINS, PHRASES, AttrSet, build_index, components,
                          fit_thresholds, iou_from_counts, neighbour_count,
                          scan_city, select, target_split)

HERE = os.path.dirname(os.path.abspath(__file__))


def load_model(ckpt, dev, backbone="unet"):
    import yaml
    from train import create_cleaned_model
    cfg = yaml.safe_load(open(os.path.join(HERE, "configs/seqlen_whu.yaml"),
                              encoding="utf-8"))
    m = create_cleaned_model(cfg, "cmce", "bge1")
    if backbone != "unet":
        from m11_backbones import build_backbone
        # pretrained=False: the weights are about to be overwritten by the
        # checkpoint anyway, and this keeps the probe runnable offline.
        m.backbone = build_backbone(backbone, in_channels=3, out_channels=1,
                                    pretrained=False)
    m = m.to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev), strict=True)
    m.eval()
    return m


@torch.no_grad()
def predict(model, x, t, hw, dev):
    logit = model.forward(x.to(dev), t.to(dev), return_intermediate=False)
    if logit.shape[-2:] != hw:
        logit = torch.nn.functional.interpolate(logit, size=hw, mode="bilinear",
                                                align_corners=False)
    return torch.sigmoid(logit).cpu().numpy()[:, 0] > 0.5


class Acc:
    """global tp/fp/fn, split per condition and pooled"""

    def __init__(self):
        self.d = defaultdict(lambda: [0.0, 0.0, 0.0])

    def add(self, cond, pred, gt):
        tp = float(np.logical_and(pred, gt).sum())
        fp = float(np.logical_and(pred, np.logical_not(gt)).sum())
        fn = float(np.logical_and(np.logical_not(pred), gt).sum())
        for k in (cond, "__all__"):
            a = self.d[k]
            a[0] += tp
            a[1] += fp
            a[2] += fn

    def iou(self):
        return {k: iou_from_counts(*v) for k, v in self.d.items()}


def iou_pair(p, g):
    u = float(np.logical_or(p, g).sum())
    return float(np.logical_and(p, g).sum()) / u if u else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt_cond", required=True)
    ap.add_argument("--ckpt_fg", required=True)
    ap.add_argument("--held", default="kitsap", choices=CITIES + list(DOMAINS),
                    help="an Inria city, or a cross-dataset target (DOMAINS: source = all five cities)")
    ap.add_argument("--limit", type=int, default=400,
                    help="first label tiles per city; a DOMAINS target takes min(limit, its preset)")
    ap.add_argument("--min_per_cond", type=int, default=30)
    ap.add_argument("--fallback_thr", type=float, default=0.30)
    ap.add_argument("--backbone", default="unet",
                    help="must match the backbone the checkpoints were trained with")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    src = [c for c in CITIES if c != a.held]
    print("source = %s\nheld-out = %s\ndevice = %s" % (src, a.held, dev), flush=True)
    limit_tgt = target_split(a.held, a.limit)[0]          # == a.limit for an Inria city
    if a.held in DOMAINS:
        print("  cross-dataset target: test = first %d %s tiles, source = first %d tiles per city"
              % (limit_tgt, a.held, a.limit), flush=True)
    scans_src = {c: scan_city(a.root, c, a.limit) for c in src}
    scans_tgt = scan_city(a.root, a.held, limit_tgt)
    thr_src = fit_thresholds([s for c in src for s in scans_src[c]])
    thr_loc = fit_thresholds(scans_tgt)
    te_items = build_index(scans_tgt, thr_loc, a.held, a.min_per_cond)
    print("test pairs = %d" % len(te_items), flush=True)

    # source in-domain text-blind ceiling per condition -- the label-free signal
    it_in = [it for c in src for it in build_index(scans_src[c], thr_src, c, a.min_per_cond)]
    sub_n, all_n = defaultdict(float), defaultdict(float)
    by_lab_src = {f: (lab, ps) for c in src for f, lab, ps, _ in scans_src[c]}
    for it in it_in:
        lab, ps = by_lab_src[it["label"]]
        sub_n[it["cond"]] += float(np.isin(lab, it["ids"]).sum())
        all_n[it["cond"]] += float(np.isin(lab, [p["id"] for p in ps]).sum())
    src_ceiling = {c: sub_n[c] / all_n[c] for c in sub_n if all_n[c]}
    print("source in-domain ceiling:",
          {k: round(v, 3) for k, v in sorted(src_ceiling.items())}, flush=True)

    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
    m_cond = load_model(a.ckpt_cond, dev, a.backbone)
    m_fg = load_model(a.ckpt_fg, dev, a.backbone)

    by_lab = defaultdict(list)
    for it in te_items:
        by_lab[it["label"]].append(it)
    tgt_scan = {f: (lab, ps) for f, lab, ps, _ in scans_tgt}
    order = sorted(by_lab)

    # ---- pass 1: predicted foreground -> component statistics over the whole city
    print("pass 1: predicted-foreground component statistics", flush=True)
    fg_acc = [0.0, 0.0, 0.0]
    pred_scans = []
    for n, f in enumerate(order):
        lab, ps = tgt_scan[f]
        probe = AttrSet([dict(label=f, cond="large", ids=[p["id"] for p in ps],
                              city=a.held, ceil=1.0)], text_vecs)
        x, y, t, _, _ = probe[0]
        gt_fg = y.numpy()[0] > 0.5
        pm = predict(m_fg, x[None], t[None], gt_fg.shape, dev)[0]
        fg_acc[0] += float(np.logical_and(pm, gt_fg).sum())
        fg_acc[1] += float(np.logical_and(pm, np.logical_not(gt_fg)).sum())
        fg_acc[2] += float(np.logical_and(np.logical_not(pm), gt_fg).sum())
        plab, pprops = components(pm)
        pred_scans.append((f, plab, pprops, neighbour_count(pprops)))
        if (n + 1) % 50 == 0:
            print("  %d/%d" % (n + 1, len(order)), flush=True)
    fg_iou = iou_from_counts(*fg_acc)
    has_props = any(p for _, _, p, _ in pred_scans)
    thr_predlocal = fit_thresholds(pred_scans) if has_props else dict(thr_src)
    print("FOREGROUND IoU (%s) = %.4f" % (a.held, fg_iou), flush=True)
    print("thr source     :", {k: round(v, 1) for k, v in thr_src.items()}, flush=True)
    print("thr GT-local   :", {k: round(v, 1) for k, v in thr_loc.items()}, flush=True)
    print("thr pred-local :", {k: round(v, 1) for k, v in thr_predlocal.items()}, flush=True)

    # ---- pass 2: score every policy
    print("pass 2: scoring policies", flush=True)
    names = ["model", "gt_ceiling", "pred_ceiling", "union6", "rank_src",
             "rank_predlocal", "rank_gtlocal", "rank_src_gtmask",
             "oracle_sel", "rule_srcceil"]
    acc = {k: Acc() for k in names}
    pred_by = {f: (pl, pp, pn) for f, pl, pp, pn in pred_scans}

    for n, f in enumerate(order):
        items = by_lab[f]
        lab, ps = tgt_scan[f]
        ids_all = [p["id"] for p in ps]
        plab, pprops, pnbrs = pred_by[f]

        ds = AttrSet(items + [dict(label=f, cond="large", ids=ids_all,
                                   city=a.held, ceil=1.0)], text_vecs)
        rows = [ds[i] for i in range(len(ds))]
        gt_fg = rows[-1][1].numpy()[0] > 0.5
        hw = gt_fg.shape
        X = torch.stack([r[0] for r in rows[:-1]])
        T = torch.stack([r[2] for r in rows[:-1]])
        P = predict(m_cond, X, T, hw, dev)
        pred_fg = predict(m_fg, rows[-1][0][None], rows[-1][2][None], hw, dev)[0]
        union6 = np.zeros(hw, bool)
        for j in range(len(items)):
            union6 = np.logical_or(union6, P[j])

        rank_masks = {}
        for tag, thr, props, nbrs, larr in (
                ("rank_src", thr_src, pprops, pnbrs, plab),
                ("rank_predlocal", thr_predlocal, pprops, pnbrs, plab),
                ("rank_gtlocal", thr_loc, pprops, pnbrs, plab),
                ("rank_src_gtmask", thr_src, ps, neighbour_count(ps), lab)):
            rank_masks[tag] = {}
            for c in PHRASES:
                ids = select(props, nbrs, c, thr)
                rank_masks[tag][c] = (np.isin(larr, ids) if ids
                                      else np.zeros(hw, bool))

        for j, it in enumerate(items):
            c = it["cond"]
            gt = rows[j][1].numpy()[0] > 0.5
            acc["model"].add(c, P[j], gt)
            acc["gt_ceiling"].add(c, gt_fg, gt)
            acc["pred_ceiling"].add(c, pred_fg, gt)
            acc["union6"].add(c, union6, gt)
            for tag in rank_masks:
                acc[tag].add(c, rank_masks[tag][c], gt)
            better = iou_pair(pred_fg, gt) > iou_pair(P[j], gt)
            acc["oracle_sel"].add(c, pred_fg if better else P[j], gt)
            acc["rule_srcceil"].add(
                c, pred_fg if src_ceiling.get(c, 0.0) > a.fallback_thr else P[j], gt)
        if (n + 1) % 50 == 0:
            print("  %d/%d" % (n + 1, len(order)), flush=True)

    table = {k: acc[k].iou() for k in names}
    conds = sorted({c for v in table.values() for c in v if c != "__all__"})
    w = max(len(k) for k in names) + 2
    print("\n" + " " * w + "".join("%12s" % c for c in conds) + "%12s" % "__all__")
    for k in names:
        print("%-*s" % (w, k)
              + "".join("%12.4f" % table[k].get(c, float("nan")) for c in conds)
              + "%12.4f" % table[k]["__all__"])

    out = dict(held_out=a.held, fallback_thr=a.fallback_thr, backbone=a.backbone,
               n_test_pairs=len(te_items), foreground_iou_target=fg_iou,
               thr_source=thr_src, thr_gt_local=thr_loc, thr_pred_local=thr_predlocal,
               source_in_domain_ceiling=src_ceiling, policies=table)
    if a.held in DOMAINS:                                  # appended: Inria jsons are unchanged
        out["target_split"] = dict(source_limit=a.limit, test_tiles=limit_tgt)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("\nwrote " + a.out, flush=True)


if __name__ == "__main__":
    main()

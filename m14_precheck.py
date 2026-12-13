"""M14 pre-check (2026-09-14): how much do the EXISTING conditioned checkpoints
violate the partition structure of the labels on target-city tiles?

The labels are built per connected component with source-fitted 30/70
percentile thresholds, so by construction, on any tile:
  D  disjointness : large & small = 0 (likewise elongated/compact, clustered/isolated)
  C  containment  : every conditioned mask lies inside the building foreground
  I  integrity    : a component is wholly in or wholly out of a conditioned mask
  O  ordering     : any component called `large` has area >= any called `small`
                    (elongation for elongated/compact, neighbour count for
                    clustered/isolated)
None of these needs a label, so they are candidate self-supervised signals on
unlabelled target tiles (HANDOFF section 8, lever 1). This script measures the
current violation rates with the M11 checkpoints and whether per-tile violation
tracks per-tile error. Inference only; nothing is trained.
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (CITIES, PHRASES, AttrSet, components, fit_thresholds,
                          iou_from_counts, neighbour_count, scan_city, select)
from m10_probe import HERE, load_model, predict

PAIRS = [("large", "small", "area"), ("elongated", "compact", "elong"),
         ("clustered", "isolated", "nbr")]
CONDS = list(PHRASES)


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return float("nan"), int(ok.sum())
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return (float((ra * rb).sum() / den) if den else float("nan")), int(ok.sum())


@torch.no_grad()
def predict_tau(model, x, t, hw, dev, tau):
    """m10_probe.predict with the head threshold `tau` instead of 0.5 (>= tau, as in the M15 training gate)."""
    logit = model.forward(x.to(dev), t.to(dev), return_intermediate=False)
    if logit.shape[-2:] != hw:
        logit = torch.nn.functional.interpolate(logit, size=hw, mode="bilinear", align_corners=False)
    return torch.sigmoid(logit).cpu().numpy()[:, 0] >= tau


def quartile_split(v, err):
    v, err = np.asarray(v, float), np.asarray(err, float)
    ok = np.isfinite(v) & np.isfinite(err)
    v, err = v[ok], err[ok]
    if len(v) < 8:
        return dict(n=int(len(v)))
    q1, q3 = np.percentile(v, 25), np.percentile(v, 75)
    return dict(n=int(len(v)), err_low_violation=float(err[v <= q1].mean()),
                err_high_violation=float(err[v >= q3].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt_cond", required=True)
    ap.add_argument("--ckpt_fg", required=True)
    ap.add_argument("--held", default="kitsap", choices=CITIES)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--backbone", default="unet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau", type=float, default=0.5,
                    help="probability threshold for the 6 conditioned heads (M16 B7): 0.5 = the M14 "
                         "measurement (bit-identical to before this flag), 0.9 = the gate used in "
                         "M15/M16 training (max_c p_c >= tau). The foreground mask stays at 0.5.")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    src = [c for c in CITIES if c != a.held]
    scans_src = [s for c in src for s in scan_city(a.root, c, a.limit)]
    scans_tgt = scan_city(a.root, a.held, a.limit)
    thr_src, thr_loc = fit_thresholds(scans_src), fit_thresholds(scans_tgt)
    print("held-out %s  tiles with buildings %d  device %s" % (a.held, len(scans_tgt), dev), flush=True)
    print("thr source  :", {k: round(v, 1) for k, v in thr_src.items()}, flush=True)
    print("thr GT-local:", {k: round(v, 1) for k, v in thr_loc.items()}, flush=True)

    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
    m_cond = load_model(a.ckpt_cond, dev, a.backbone)
    m_fg = load_model(a.ckpt_fg, dev, a.backbone)
    T = torch.stack([torch.from_numpy(text_vecs[c]) for c in CONDS])

    Z = lambda: {k: 0.0 for k in CONDS}
    ZP = lambda: {"%s|%s" % (x, y): 0.0 for x, y, _ in PAIRS}
    D_int, D_uni, D_int_gt, D_uni_gt = ZP(), ZP(), ZP(), ZP()
    U_pred, U_gtloc, U_gtsrc = ZP(), ZP(), ZP()
    FG_pred, FG_gt = 0.0, 0.0
    C_out_pfg, C_out_gfg, C_size = Z(), Z(), Z()
    C_viol_true, C_viol = Z(), Z()             # of the pixels violating containment, how many are true buildings
    FG_miss, FG_miss_recov = 0.0, 0.0           # fg misses (gt & ~pred_fg) recoverable from the union of the 6 heads
    I_imp, I_tot = Z(), Z()
    O_viol, O_pairs = ZP(), ZP()
    fg_tp = fg_fp = fg_fn = 0.0
    cond_tp, cond_fp, cond_fn = Z(), Z(), Z()
    n_valid = Z()
    rows = []

    for n, (f, lab, props, nbrs) in enumerate(scans_tgt):
        ids_all = [p["id"] for p in props]
        ds = AttrSet([dict(label=f, cond="large", ids=ids_all, city=a.held, ceil=1.0)], text_vecs)
        x, y, t_large, _, _ = ds[0]
        gt_fg = y.numpy()[0] > 0.5
        hw = gt_fg.shape
        assert lab.shape == hw
        X = x[None].expand(len(CONDS), -1, -1, -1).contiguous()
        P = predict(m_cond, X, T, hw, dev) if a.tau == 0.5 else predict_tau(m_cond, X, T, hw, dev, a.tau)   # [6,H,W] bool
        pred_fg = predict(m_fg, x[None], t_large[None], hw, dev)[0]
        Pm = {c: P[i] for i, c in enumerate(CONDS)}
        G_loc = {c: np.isin(lab, select(props, nbrs, c, thr_loc)) for c in CONDS}
        G_src = {c: np.isin(lab, select(props, nbrs, c, thr_src)) for c in CONDS}

        # foreground and conditioned IoU (sanity against the M11 json)
        tp_ = float((pred_fg & gt_fg).sum()); fp_ = float((pred_fg & ~gt_fg).sum()); fn_ = float((~pred_fg & gt_fg).sum())
        fg_tp += tp_; fg_fp += fp_; fg_fn += fn_
        tile_fg_iou = tp_ / (tp_ + fp_ + fn_) if (tp_ + fp_ + fn_) else float("nan")
        tile_c_tp = tile_c_fp = tile_c_fn = 0.0
        for c in CONDS:
            ids = select(props, nbrs, c, thr_loc)
            if not ids or len(ids) == len(ids_all):
                continue                                          # same filter as build_index
            n_valid[c] += 1
            tp = float((Pm[c] & G_loc[c]).sum()); fp = float((Pm[c] & ~G_loc[c]).sum()); fn = float((~Pm[c] & G_loc[c]).sum())
            cond_tp[c] += tp; cond_fp[c] += fp; cond_fn[c] += fn
            tile_c_tp += tp; tile_c_fp += fp; tile_c_fn += fn

        # D (disjointness) and U (pair union over foreground)
        t_int = t_uni = 0.0
        for x1, x2, _ in PAIRS:
            k = "%s|%s" % (x1, x2)
            i_ = float((Pm[x1] & Pm[x2]).sum()); u_ = float((Pm[x1] | Pm[x2]).sum())
            D_int[k] += i_; D_uni[k] += u_; t_int += i_; t_uni += u_
            D_int_gt[k] += float((G_loc[x1] & G_loc[x2]).sum()); D_uni_gt[k] += float((G_loc[x1] | G_loc[x2]).sum())
            U_pred[k] += u_; U_gtloc[k] += float((G_loc[x1] | G_loc[x2]).sum()); U_gtsrc[k] += float((G_src[x1] | G_src[x2]).sum())
        FG_pred += float(pred_fg.sum()); FG_gt += float(gt_fg.sum())

        # C (containment)
        t_out = t_size = 0.0
        for c in CONDS:
            s_ = float(Pm[c].sum()); o_ = float((Pm[c] & ~pred_fg).sum())
            C_size[c] += s_; C_out_pfg[c] += o_; C_out_gfg[c] += float((Pm[c] & ~gt_fg).sum())
            t_out += o_; t_size += s_
            C_viol[c] += o_; C_viol_true[c] += float((Pm[c] & ~pred_fg & gt_fg).sum())
        u6 = np.zeros(hw, bool)
        for c in CONDS:
            u6 |= Pm[c]
        FG_miss += float((gt_fg & ~pred_fg).sum()); FG_miss_recov += float((gt_fg & ~pred_fg & u6).sum())

        # I (integrity) and O (ordering) on predicted-foreground components
        plab, pprops = components(pred_fg)
        pnbrs = neighbour_count(pprops)
        t_imp = t_tot = 0.0
        frac = {c: [] for c in CONDS}
        for p in pprops:
            K = plab == p["id"]; kz = float(K.sum())
            for c in CONDS:
                fr = float((Pm[c] & K).sum()) / kz
                frac[c].append(fr)
                I_imp[c] += kz * min(fr, 1 - fr); I_tot[c] += kz
                t_imp += kz * min(fr, 1 - fr); t_tot += kz
        attr = {"area": [p["area"] for p in pprops], "elong": [p["elong"] for p in pprops], "nbr": list(pnbrs)}
        t_ov = t_op = 0.0
        for x1, x2, key in PAIRS:
            k = "%s|%s" % (x1, x2)
            A = [i for i in range(len(pprops)) if frac[x1][i] > 0.5 and frac[x2][i] <= 0.5]
            B = [i for i in range(len(pprops)) if frac[x2][i] > 0.5 and frac[x1][i] <= 0.5]
            v = attr[key]
            for i in A:
                for j in B:
                    O_pairs[k] += 1; t_op += 1
                    if v[i] < v[j]:
                        O_viol[k] += 1; t_ov += 1

        rows.append(dict(
            tile=os.path.basename(f), n_gt=len(props), n_pred=len(pprops), fg_iou=tile_fg_iou,
            cond_iou=(tile_c_tp / (tile_c_tp + tile_c_fp + tile_c_fn)) if (tile_c_tp + tile_c_fp + tile_c_fn) else float("nan"),
            D=(t_int / t_uni) if t_uni else float("nan"),
            C=(t_out / t_size) if t_size else float("nan"),
            I=(t_imp / t_tot) if t_tot else float("nan"),
            O=(t_ov / t_op) if t_op else float("nan")))
        if (n + 1) % 50 == 0:
            print("  %d/%d" % (n + 1, len(scans_tgt)), flush=True)

    R = lambda num, den: {k: (num[k] / den[k] if den[k] else float("nan")) for k in num}
    out = dict(
        held_out=a.held, backbone=a.backbone, ckpt_cond=os.path.basename(a.ckpt_cond),
        ckpt_fg=os.path.basename(a.ckpt_fg), n_tiles=len(scans_tgt), tau=a.tau,
        thr_src=thr_src, thr_loc=thr_loc,
        sanity=dict(fg_iou=iou_from_counts(fg_tp, fg_fp, fg_fn),
                    cond_iou_pooled=iou_from_counts(sum(cond_tp.values()), sum(cond_fp.values()), sum(cond_fn.values())),
                    cond_iou_per_cond={c: iou_from_counts(cond_tp[c], cond_fp[c], cond_fn[c]) for c in CONDS},
                    n_valid_items=n_valid),
        D_disjoint_violation=R(D_int, D_uni), D_disjoint_violation_gt=R(D_int_gt, D_uni_gt),
        C_outside_pred_fg=R(C_out_pfg, C_size), C_outside_gt_fg=R(C_out_gfg, C_size),
        I_component_impurity=R(I_imp, I_tot),
        C_violating_pixels_true_building=R(C_viol_true, C_viol),
        fg_miss_recoverable_by_union6=(FG_miss_recov / FG_miss if FG_miss else float('nan')),
        O_order_violation=R(O_viol, O_pairs), O_pairs_counted=O_pairs,
        U_pair_union_over_fg=dict(pred={k: U_pred[k] / FG_pred for k in U_pred},
                                  gt_local={k: U_gtloc[k] / FG_gt for k in U_gtloc},
                                  gt_src={k: U_gtsrc[k] / FG_gt for k in U_gtsrc}),
        per_tile_correlation={}, per_tile=rows)
    for v in ("D", "C", "I", "O"):
        for e in ("fg_iou", "cond_iou"):
            rho, nn = spearman([r[v] for r in rows], [r[e] for r in rows])
            qs = quartile_split([r[v] for r in rows], [r[e] for r in rows])
            qs.update(spearman=rho, n_corr=nn)
            out["per_tile_correlation"]["%s_vs_%s" % (v, e)] = qs
    json.dump(out, open(a.out, "w"), indent=1)

    P3 = lambda d: {k: round(v, 4) for k, v in d.items()}
    print("SANITY fg IoU %.4f  cond IoU pooled %.4f" % (out["sanity"]["fg_iou"], out["sanity"]["cond_iou_pooled"]))
    print("D disjoint violation (pred) ", P3(out["D_disjoint_violation"]))
    print("D disjoint violation (GT)   ", P3(out["D_disjoint_violation_gt"]))
    print("C outside pred fg           ", P3(out["C_outside_pred_fg"]))
    print("C outside GT fg             ", P3(out["C_outside_gt_fg"]))
    print("I component impurity        ", P3(out["I_component_impurity"]))
    print("C violating px = true bldg  ", P3(out["C_violating_pixels_true_building"]))
    print("fg misses recoverable by U6  %.4f" % out["fg_miss_recoverable_by_union6"])
    print("O order violation           ", P3(out["O_order_violation"]), {k: int(v) for k, v in O_pairs.items()})
    print("U union/fg pred             ", P3(out["U_pair_union_over_fg"]["pred"]))
    print("U union/fg GT-local         ", P3(out["U_pair_union_over_fg"]["gt_local"]))
    for k, v in out["per_tile_correlation"].items():
        print("corr %-16s rho=%+.3f n=%d  err@lowV=%.3f err@highV=%.3f" % (
            k, v["spearman"], v["n_corr"], v.get("err_low_violation", float("nan")), v.get("err_high_violation", float("nan"))))
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()

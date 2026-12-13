"""M17 pre-check (2026-09-15): is the FOREGROUND model's confident *negative*
a usable label-free signal for the attribute-conditioned heads on target tiles?

Label construction: every conditioned mask is a subset of the building
foreground. Contrapositive: where the foreground model is confidently NOT
building, no head may fire. M15/M16 used the forward direction (confident head
=> foreground pseudo-positive). M17 is the conditioned-side direction: a
confident foreground negative => pseudo-NEGATIVE for all six heads on an
unlabelled target tile. Before pre-registering that, this script measures,
with inference only and the same M11 checkpoints, what the signal is worth:

  * at head threshold 0.5 and foreground-negative gate g in {0.5, 0.1, 0.05, 0.01}
    (pixel counted as fg-negative if p_fg <= g), how much of the heads' FALSE
    positive mass the veto removes, how much TRUE positive mass it costs, and
    what the pooled / per-condition conditioned IoU becomes if the veto is
    applied at inference (`veto_g` policies vs `model`).
  * the same restricted to the ADAPTATION tiles [400, 800) is not measured
    (labels of those tiles are never opened by the method; the test tiles are
    the M14 precedent for a diagnostic).

The `model` row must reproduce the M11 json `out_<city>` real IoU (min_per_cond
30, target-local thresholds), which is the G1-style sanity check. Nothing is
trained. Reading rule, fixed before the numbers: the lever has substance only
if some gate removes clearly more FP than TP on BOTH cities (the veto must not
lose on vienna, where 66-79 % of head pixels outside the predicted foreground
are true buildings at gate 0.5, M14) AND the inference-time veto alone moves
the pooled IoU by less than a training run could plausibly add (if the veto
already gives the whole gain, the method is a post-processing rule, not
adaptation).
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (CITIES, PHRASES, AttrSet, build_index, fit_thresholds,
                          iou_from_counts, scan_city)
from m10_probe import HERE, load_model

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
    ap.add_argument("--held", default="kitsap", choices=CITIES)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--min_per_cond", type=int, default=30)
    ap.add_argument("--backbone", default="mobilenetv2")
    ap.add_argument("--gates", default="0.5,0.1,0.05,0.01")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gates = [float(g) for g in a.gates.split(",")]

    scans_tgt = scan_city(a.root, a.held, a.limit)
    thr_loc = fit_thresholds(scans_tgt)
    te_items = build_index(scans_tgt, thr_loc, a.held, a.min_per_cond)
    print("held-out %s  test pairs %d  device %s  gates %s" % (a.held, len(te_items), dev, gates), flush=True)

    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
    m_cond = load_model(a.ckpt_cond, dev, a.backbone)
    m_fg = load_model(a.ckpt_fg, dev, a.backbone)

    by_lab = {}
    for it in te_items:
        by_lab.setdefault(it["label"], []).append(it)
    Z = lambda: {c: [0.0, 0.0, 0.0] for c in CONDS + ["__all__"]}
    acc = {"model": Z()}
    for g in gates:
        acc["veto_%g" % g] = Z()
    # pixel bookkeeping per gate: head FP removed, head TP removed, head FP total, head TP total, fg-neg pixels
    fp_rm = {g: {c: 0.0 for c in CONDS} for g in gates}
    tp_rm = {g: {c: 0.0 for c in CONDS} for g in gates}
    fp_tot = {c: 0.0 for c in CONDS}; tp_tot = {c: 0.0 for c in CONDS}; fn_tot = {c: 0.0 for c in CONDS}
    fgneg_frac = {g: [0.0, 0.0] for g in gates}          # fg-negative pixels / all pixels; of those, true building
    fgneg_true = {g: 0.0 for g in gates}
    fg_acc = [0.0, 0.0, 0.0]
    scan = {f: lab for f, lab, _, _ in scans_tgt}

    for n, f in enumerate(sorted(by_lab)):
        items = by_lab[f]
        ids_all = sorted(set(int(v) for v in np.unique(scan[f]) if v))
        ds = AttrSet(items + [dict(label=f, cond="large", ids=ids_all, city=a.held, ceil=1.0)], text_vecs)
        rows = [ds[i] for i in range(len(ds))]
        gt_fg = rows[-1][1].numpy()[0] > 0.5
        hw = gt_fg.shape
        X = torch.stack([r[0] for r in rows[:-1]]); T = torch.stack([r[2] for r in rows[:-1]])
        P = prob(m_cond, X, T, hw, dev)                                   # [k,H,W]
        pfg = prob(m_fg, rows[-1][0][None], rows[-1][2][None], hw, dev)[0]  # [H,W]
        pred_fg = pfg > 0.5
        fg_acc[0] += float((pred_fg & gt_fg).sum()); fg_acc[1] += float((pred_fg & ~gt_fg).sum()); fg_acc[2] += float((~pred_fg & gt_fg).sum())
        for g in gates:
            neg = pfg <= g
            fgneg_frac[g][0] += float(neg.sum()); fgneg_frac[g][1] += float(neg.size)
            fgneg_true[g] += float((neg & gt_fg).sum())
        for j, it in enumerate(items):
            c = it["cond"]; gt = rows[j][1].numpy()[0] > 0.5; pr = P[j] > 0.5
            tp = float((pr & gt).sum()); fp = float((pr & ~gt).sum()); fn = float((~pr & gt).sum())
            for k in (c, "__all__"):
                acc["model"][k][0] += tp; acc["model"][k][1] += fp; acc["model"][k][2] += fn
            fp_tot[c] += fp; tp_tot[c] += tp; fn_tot[c] += fn
            for g in gates:
                neg = pfg <= g
                pv = pr & ~neg
                tp2 = float((pv & gt).sum()); fp2 = float((pv & ~gt).sum()); fn2 = float((~pv & gt).sum())
                for k in (c, "__all__"):
                    acc["veto_%g" % g][k][0] += tp2; acc["veto_%g" % g][k][1] += fp2; acc["veto_%g" % g][k][2] += fn2
                fp_rm[g][c] += fp - fp2; tp_rm[g][c] += tp - tp2
        if (n + 1) % 50 == 0:
            print("  %d/%d" % (n + 1, len(by_lab)), flush=True)

    R = lambda d: {k: iou_from_counts(*v) for k, v in d.items()}
    pol = {k: R(v) for k, v in acc.items()}
    out = dict(held_out=a.held, backbone=a.backbone, ckpt_cond=os.path.basename(a.ckpt_cond),
               ckpt_fg=os.path.basename(a.ckpt_fg), n_test_pairs=len(te_items), min_per_cond=a.min_per_cond,
               gates=gates, foreground_iou_target=iou_from_counts(*fg_acc), policies=pol,
               head_px=dict(tp=tp_tot, fp=fp_tot, fn=fn_tot),
               veto=dict(), fg_negative=dict())
    for g in gates:
        k = "veto_%g" % g
        out["veto"][k] = dict(
            fp_removed_frac={c: (fp_rm[g][c] / fp_tot[c] if fp_tot[c] else float("nan")) for c in CONDS},
            tp_removed_frac={c: (tp_rm[g][c] / tp_tot[c] if tp_tot[c] else float("nan")) for c in CONDS},
            fp_removed_px=sum(fp_rm[g].values()), tp_removed_px=sum(tp_rm[g].values()),
            removed_px_that_were_fp=(sum(fp_rm[g].values()) / max(sum(fp_rm[g].values()) + sum(tp_rm[g].values()), 1e-9)))
        out["fg_negative"][k] = dict(pixel_frac=fgneg_frac[g][0] / max(fgneg_frac[g][1], 1e-9),
                                     true_building_frac=fgneg_true[g] / max(fgneg_frac[g][0], 1e-9))
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)

    print("fg IoU %.4f   head px: tp %.3g fp %.3g fn %.3g  (FP share of head error %.3f)" % (
        out["foreground_iou_target"], sum(tp_tot.values()), sum(fp_tot.values()), sum(fn_tot.values()),
        sum(fp_tot.values()) / max(sum(fp_tot.values()) + sum(fn_tot.values()), 1e-9)))
    w = 12
    print("%-12s" % "" + "".join("%*s" % (w, c) for c in CONDS) + "%*s" % (w, "__all__"))
    for k in pol:
        print("%-12s" % k + "".join("%*.4f" % (w, pol[k].get(c, float("nan"))) for c in CONDS) + "%*.4f" % (w, pol[k]["__all__"]))
    for g in gates:
        k = "veto_%g" % g; v = out["veto"][k]; fn_ = out["fg_negative"][k]
        print("%s: fg-neg covers %.3f of pixels (%.3f of them true bldg) | removed px: %.3g of which FP %.3f | FP removed %s | TP removed %s" % (
            k, fn_["pixel_frac"], fn_["true_building_frac"], v["fp_removed_px"] + v["tp_removed_px"], v["removed_px_that_were_fp"],
            {c: round(v["fp_removed_frac"][c], 3) for c in CONDS}, {c: round(v["tp_removed_frac"][c], 3) for c in CONDS}))
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()

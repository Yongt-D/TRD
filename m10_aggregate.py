"""Aggregate the M10 probe sweep.

Reports two units, because they answer different questions and conflating them
is what HANDOFF 7.13 warns about:

  per-run  (n = cities x seeds)  -- spread including seed noise
  per-city (n = cities, seeds averaged first) -- the honest unit for any
           CROSS-CITY claim; seeds within a city are replicates, not cities.

A paired test is used throughout: every policy is scored on exactly the same
(city, seed) cells as the baseline, so the pairing is real.
"""
import argparse, glob, json, math, os
from collections import defaultdict

ORDER = ["model", "gt_ceiling", "pred_ceiling", "union6", "rank_src",
         "rank_gtlocal", "rank_predlocal", "oracle_sel", "rule_srcceil",
         "rank_src_gtmask"]
LABEL = {
    "model": "trained conditioned model (baseline)",
    "gt_ceiling": "GT foreground [unreachable]",
    "pred_ceiling": "predicted foreground [D1 floor]",
    "union6": "union of 6 conditioned preds",
    "rank_src": "pred components + source thr [D2a]",
    "rank_gtlocal": "pred components + GT target thr",
    "rank_predlocal": "pred components + pred-local thr [D2b, label-free]",
    "oracle_sel": "max(model, pred_fg) by GT [D1 bound]",
    "rule_srcceil": "fallback where source ceiling > thr [D1 label-free]",
    "rank_src_gtmask": "GT components + source thr [rank-family ceiling]",
}


def mean(v):
    return sum(v) / len(v)


def sd(v):
    if len(v) < 2:
        return float("nan")
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def ttest_rel(d):
    """paired t against 0; returns (t, two-sided p) via a normal approximation
    refined with a Student-t survival function computed by continued fraction."""
    n = len(d)
    if n < 2:
        return float("nan"), float("nan")
    m, s = mean(d), sd(d)
    if s == 0:
        return float("inf") if m else 0.0, 0.0 if m else 1.0
    t = m / (s / math.sqrt(n))
    df = n - 1
    x = df / (df + t * t)
    p = _betainc(df / 2.0, 0.5, x)
    return t, max(0.0, min(1.0, p))


def _betainc(a, b, x):
    """regularised incomplete beta I_x(a,b), Lentz continued fraction"""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta) / a
    f, c, d = 1.0, 1.0, 0.0
    for i in range(0, 300):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + num * d
        d = 1e-30 if abs(d) < 1e-30 else d
        d = 1.0 / d
        c = 1.0 + num / c
        c = 1e-30 if abs(c) < 1e-30 else c
        f *= c * d
        if abs(1.0 - c * d) < 1e-12:
            break
    return front * (f - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--patterns", nargs="+", default=["M10probe_*.json"],
                    help="probe filename globs to pool. Each must be the SAME "
                         "protocol and backbone -- pooling M11 (alternative "
                         "backbone) cells with M10/M12 (UNet) ones would be a "
                         "category error.")
    ap.add_argument("--baseline", default="model")
    a = ap.parse_args()

    runs = {}
    for d in a.dirs:
        for pat in a.patterns:
            for f in sorted(glob.glob(os.path.join(d, pat))):
                b = os.path.basename(f)[:-5].split("_")
                key = (b[1], b[2])
                if key in runs:
                    raise SystemExit(f"duplicate cell {key} from {f}")
                runs[key] = json.load(open(f))
    if not runs:
        print("no probe results found")
        return
    cities = sorted({c for c, _ in runs})
    print("cells: %d   cities: %s" % (len(runs), cities))
    fg = {(c, s): r["foreground_iou_target"] for (c, s), r in runs.items()}
    print("\nforeground IoU on the held-out city")
    for c in cities:
        v = [fg[k] for k in fg if k[0] == c]
        print("  %-9s %.4f +- %.4f   (n=%d)" % (c, mean(v), sd(v), len(v)))
    allfg = list(fg.values())
    print("  %-9s %.4f +- %.4f   (n=%d)" % ("POOLED", mean(allfg), sd(allfg), len(allfg)))

    got = {k: {p: r["policies"][p]["__all__"] for p in ORDER if p in r["policies"]}
           for k, r in runs.items()}

    print("\n=== per-city (seeds averaged) ===")
    w = max(len(LABEL[p]) for p in ORDER) + 2
    print(" " * w + "".join("%12s" % c for c in cities) + "%14s" % "mean over city")
    citymean = defaultdict(dict)
    for p in ORDER:
        row = []
        for c in cities:
            v = [got[k][p] for k in got if k[0] == c]
            citymean[p][c] = mean(v)
            row.append(mean(v))
        print("%-*s" % (w, LABEL[p]) + "".join("%12.4f" % x for x in row)
              + "%14.4f" % mean(row))

    base = a.baseline
    print("\n=== paired gain over '%s' ===" % base)
    print("%-*s%10s%10s%9s%9s%10s%9s" % (w, "policy", "per-run", "sd", "t", "p",
                                         "per-city", "p"))
    for p in ORDER:
        if p == base:
            continue
        dr = [got[k][p] - got[k][base] for k in sorted(got)]
        dc = [citymean[p][c] - citymean[base][c] for c in cities]
        tr, pr = ttest_rel(dr)
        tc, pc = ttest_rel(dc)
        print("%-*s%+10.4f%10.4f%9.2f%9.4f%+10.4f%9.4f"
              % (w, LABEL[p], mean(dr), sd(dr), tr, pr, mean(dc), pc))
    print("\nn per-run = %d, n per-city = %d. For a CROSS-CITY claim the city is"
          % (len(runs), len(cities)))
    print("the unit; the per-run column includes seed noise and must not be read")
    print("as %d independent cities (HANDOFF 7.13)." % len(runs))

    print("\n=== per-condition, per-city means, key policies ===")
    conds = sorted({c for r in runs.values() for c in r["policies"]["model"]
                    if c != "__all__"})
    for p in ("model", "pred_ceiling", "rank_predlocal"):
        print("\n%s" % LABEL[p])
        print("  %-9s" % "city" + "".join("%12s" % c for c in conds))
        for c in cities:
            ks = [k for k in got if k[0] == c]
            row = []
            for cd in conds:
                v = [runs[k]["policies"][p].get(cd) for k in ks]
                v = [x for x in v if x is not None]
                row.append(mean(v) if v else float("nan"))
            print("  %-9s" % c + "".join("%12.4f" % x for x in row))


if __name__ == "__main__":
    main()

"""
M8 aggregation: how much of the cross-city grounding collapse is SEMANTIC SCALE
shift rather than appearance shift?

Every M8 run scores one trained model on the held-out city twice:
    out_<city>     target GT defined with the TARGET city's own percentiles
                   -> appearance shift + semantic scale shift
    outsrc_<city>  target GT defined with the SOURCE percentiles
                   -> appearance shift only
Training is identical for both, so the difference is the scale component.

    retained = out-of-domain gap / in-domain gap,   gap = IoU(real) - IoU(shuffled)
    scale_component = retained(outsrc) - retained(out)

Reported per city over seeds and pooled. Per HANDOFF 7.8 nothing is read off
fewer than 3 seeds; cells with fewer are printed but flagged.
"""
import argparse, glob, json, os, re
from collections import defaultdict
import numpy as np

RE = re.compile(r"M8_(?P<city>[a-z\-]+)_s(?P<seed>\d+)(?:_(?P<host>\w+))?\.json$")


def load(paths):
    runs = []
    for p in sorted(paths):
        m = RE.search(os.path.basename(p))
        if not m:
            continue
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        city = d["held_out"]
        r = d["results"]
        if f"outsrc_{city}" not in r:
            print(f"  ! {os.path.basename(p)}: no outsrc split "
                  f"(run without --both_definitions), skipped")
            continue
        runs.append(dict(path=p, city=city, seed=int(m["seed"]),
                         host=m["host"] or "primary", res=r,
                         per_cond=d.get("results_per_condition", {})))
    return runs


def gaps(res, key):
    return res[key]["real"] - res[key]["shuffled"]


def fmt(v, n=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "  nan"
    return f"{v:.{n}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["E:/Remote/RSVLM_out/m8_all"])
    ap.add_argument("--ceiling", default="E:/Remote/RSVLM_out/m8_ceiling.json")
    ap.add_argument("--setcheck", default="E:/Remote/RSVLM_out/m8_setcheck.json",
                    help="output of m8_setcheck.py; used to flag conditions that "
                         "exist under one GT definition but not the other")
    ap.add_argument("--out", default="E:/Remote/RSVLM_out/M8_summary.json")
    ap.add_argument("--no_dedup", action="store_true",
                    help="treat cross-machine duplicates of the same (city, seed) as "
                         "independent runs. They are NOT: chicago and kitsap were "
                         "deliberately run on two machines as a reproducibility check "
                         "(HANDOFF 5), so counting both inflates n and shrinks the sd. "
                         "By default duplicates are averaged into one run; this flag "
                         "restores the naive pooling so both can be reported.")
    ap.add_argument("--min_gap_in", type=float, default=0.05,
                    help="a per-condition cell is only readable as a RATIO if the "
                         "in-domain gap is itself meaningful. 0.05 is the "
                         "pre-registered task-validity threshold (criterion a). "
                         "Cells below it are listed separately with raw gaps, "
                         "never silently dropped.")
    a = ap.parse_args()

    paths = [p for d in a.dirs for p in glob.glob(os.path.join(d, "M8_*.json"))]
    runs = load(paths)
    if not runs:
        print("no M8 runs found")
        return
    print(f"loaded {len(runs)} runs from {len(a.dirs)} dir(s)\n")

    ceil = {}
    if os.path.exists(a.ceiling):
        with open(a.ceiling, encoding="utf-8") as fh:
            ceil = json.load(fh)
    setck = {}
    if os.path.exists(a.setcheck):
        with open(a.setcheck, encoding="utf-8") as fh:
            setck = json.load(fh)

    def unmatched(city):
        """conditions that exist under one GT definition but not the other.
        out_ and outsrc_ are then not the same test set and the aggregate
        difference between them is confounded by composition."""
        s = setck.get(city)
        if not s:
            return set()
        co, cs = s.get("conds_out", {}), s.get("conds_outsrc", {})
        return {c for c in set(co) | set(cs)
                if co.get(c, 0) == 0 or cs.get(c, 0) == 0}

    # ---------------------------------------------------------------- per run
    print("== per run ==")
    print(f"  {'city':<9}{'seed':>5}  {'host':<12}{'gap_in':>8}{'gap_out':>9}"
          f"{'gap_osrc':>10}{'ret_out':>9}{'ret_osrc':>10}{'scale':>8}")
    by_city = defaultdict(list)
    for r in sorted(runs, key=lambda x: (x["city"], x["seed"], x["host"])):
        c = r["city"]
        gi = gaps(r["res"], "in_domain")
        go = gaps(r["res"], f"out_{c}")
        gs = gaps(r["res"], f"outsrc_{c}")
        ro, rs = go / gi, gs / gi
        r.update(gap_in=gi, gap_out=go, gap_outsrc=gs,
                 ret_out=ro, ret_outsrc=rs, scale=rs - ro)
        by_city[c].append(r)
        print(f"  {c:<9}{r['seed']:>5}  {r['host']:<12}{gi:>8.3f}{go:>9.3f}"
              f"{gs:>10.3f}{ro:>9.3f}{rs:>10.3f}{rs - ro:>+8.3f}")

    # ------------------------------------------------- collapse duplicates
    # One (city, seed) trained on two machines is ONE sample of the seed, not two.
    # Averaging keeps the reproducibility information in the mean while stopping
    # the duplicated cities from dominating the pooled test.
    raw_runs = list(runs)
    if not a.no_dedup:
        grp = defaultdict(list)
        for r in runs:
            grp[(r["city"], r["seed"])].append(r)
        merged, n_dup = [], 0
        for (c, s), v in sorted(grp.items()):
            if len(v) == 1:
                merged.append(v[0]); continue
            n_dup += 1
            base = dict(v[0])
            for k in ("gap_in", "gap_out", "gap_outsrc", "ret_out", "ret_outsrc", "scale"):
                base[k] = float(np.mean([x[k] for x in v]))
            base["host"] = f"mean{len(v)}"
            merged.append(base)
        if n_dup:
            print(f"  collapsed {n_dup} (city, seed) pair(s) run on more than one "
                  f"machine: {len(runs)} runs -> {len(merged)} independent samples\n")
        runs = merged
        by_city = defaultdict(list)
        for r in runs:
            by_city[r["city"]].append(r)

    # -------------------------------------------------------------- per city
    print("\n== per city (mean +- sd over seeds) ==")
    print(f"  {'city':<9}{'n':>3}{'ret_out':>16}{'ret_outsrc':>18}{'scale_component':>20}")
    summary = {}

    def sd(v):
        return f" +- {v.std(ddof=1):.3f}" if len(v) > 1 else "       "

    for c in sorted(by_city):
        rs_ = by_city[c]
        ro = np.array([x["ret_out"] for x in rs_])
        rsc = np.array([x["ret_outsrc"] for x in rs_])
        sc = rsc - ro
        flag = "" if len(rs_) >= 3 else "   <3 seeds, not readable"
        summary[c] = dict(
            n=len(rs_), seeds=sorted({x["seed"] for x in rs_}),
            ret_out=[float(ro.mean()), float(ro.std(ddof=1)) if len(ro) > 1 else None],
            ret_outsrc=[float(rsc.mean()), float(rsc.std(ddof=1)) if len(rsc) > 1 else None],
            scale=[float(sc.mean()), float(sc.std(ddof=1)) if len(sc) > 1 else None])
        print(f"  {c:<9}{len(rs_):>3}   {ro.mean():.3f}{sd(ro)}    "
              f"{rsc.mean():.3f}{sd(rsc)}      {sc.mean():+.3f}{sd(sc)}{flag}")

    # ---------------------------------------------------------------- pooled
    allr = [x for v in by_city.values() for x in v]
    ro = np.array([x["ret_out"] for x in allr])
    rsc = np.array([x["ret_outsrc"] for x in allr])
    sc = rsc - ro
    print(f"\n== pooled over {len(allr)} runs / {len(by_city)} cities ==")
    print(f"  retained (target-local GT, out)     : {ro.mean():.3f} +- {ro.std(ddof=1):.3f}")
    print(f"  retained (source GT,       outsrc)  : {rsc.mean():.3f} +- {rsc.std(ddof=1):.3f}")
    print(f"  scale component (outsrc - out)      : {sc.mean():+.3f} +- {sc.std(ddof=1):.3f}")
    try:
        from scipy import stats
        tt, pt = stats.ttest_rel(rsc, ro)
        print(f"  paired t-test  outsrc vs out        : t={tt:+.2f}  p={pt:.4f}")
        if len(allr) >= 6:
            w, pw = stats.wilcoxon(rsc, ro)
            print(f"  Wilcoxon signed-rank                 : W={w:.1f}  p={pw:.4f}")
    except Exception as e:
        print("  (stats unavailable)", e)
    lost_total = 1.0 - ro.mean()
    if lost_total > 1e-6:
        print(f"  collapse attributable to scale      : "
              f"{sc.mean() / lost_total * 100:.1f}% of the {lost_total:.3f} lost")
    else:
        print("  no collapse to decompose")

    # ------------------------------------------------- per condition + ceiling
    print("\n== per condition, pooled over seeds (retained; text-blind ceiling) ==")
    print(f"   raw gaps shown alongside: a retained RATIO is only meaningful when the")
    print(f"   in-domain gap it divides by is itself >= {a.min_gap_in:.2f}.")
    unreadable = []
    for c in sorted(by_city):
        print(f"\n  --- {c} (n={len(by_city[c])} seeds) ---")
        print(f"    {'cond':<11}{'g_in':>7}{'g_out':>8}{'g_osrc':>8}"
              f"{'ret_out':>9}{'ret_osrc':>10}{'scale':>8}"
              f"{'ceil_out':>10}{'ceil_osrc':>11}")
        conds = set()
        for r in by_city[c]:
            conds |= set(r["per_cond"].get("in_domain", {}).get("real", {}))
        for cond in sorted(conds):
            gi_, go_, gs_ = [], [], []
            for r in by_city[c]:
                pc = r["per_cond"]
                try:
                    gi = pc["in_domain"]["real"][cond] - pc["in_domain"]["shuffled"][cond]
                    go = pc[f"out_{c}"]["real"][cond] - pc[f"out_{c}"]["shuffled"][cond]
                    gs = pc[f"outsrc_{c}"]["real"][cond] - pc[f"outsrc_{c}"]["shuffled"][cond]
                except KeyError:
                    continue
                gi_.append(gi); go_.append(go); gs_.append(gs)
            if not gi_:
                continue
            mi, mo, ms = np.mean(gi_), np.mean(go_), np.mean(gs_)
            co = ceil.get(c, {}).get("out", {}).get(cond)
            cs = ceil.get(c, {}).get("outsrc", {}).get(cond)
            head = (f"    {cond:<11}{mi:>7.3f}{mo:>8.3f}{ms:>8.3f}")
            if mi < a.min_gap_in:
                # the condition is not even grounded in domain -> a ratio is noise
                print(head + f"{'--':>9}{'--':>10}{'--':>8}"
                             f"{fmt(co):>10}{fmt(cs):>11}   (g_in<{a.min_gap_in})")
                unreadable.append((c, cond, mi))
                continue
            vo = [g / i for g, i in zip(go_, gi_)]
            vs = [g / i for g, i in zip(gs_, gi_)]
            print(head + f"{np.mean(vo):>9.3f}{np.mean(vs):>10.3f}"
                         f"{np.mean(vs) - np.mean(vo):>+8.3f}"
                         f"{fmt(co):>10}{fmt(cs):>11}")
    if unreadable:
        print(f"\n  {len(unreadable)} (city, condition) cells have in-domain gap "
              f"< {a.min_gap_in} and carry no readable ratio:")
        for c, cond, mi in unreadable:
            print(f"    {c:<9} {cond:<11} g_in={mi:+.3f}")

    # -------------------------------------------- composition confound check
    # out_ and outsrc_ are NOT the same test set: the partition filter is applied
    # after thresholding, so a condition can survive under one definition and
    # vanish under the other. Where that happens the aggregate outsrc-out
    # difference mixes semantic re-labelling with test-set composition.
    if setck:
        print("\n== composition confound (m8_setcheck) ==")
        print(f"  {'city':<9}{'n_out':>7}{'n_osrc':>8}{'shared':>8}{'%of_out':>9}"
              f"{'relabelIoU':>12}{'identical':>11}  unmatched conditions")
        for c in sorted(by_city):
            s = setck.get(c)
            if not s:
                continue
            um = sorted(unmatched(c))
            print(f"  {c:<9}{s['n_out']:>7}{s['n_outsrc']:>8}{s['n_shared']:>8}"
                  f"{s['frac_of_out']:>8.1%}{s['relabel_iou_mean']:>12.3f}"
                  f"{s['frac_pairs_identical']:>10.1%}   "
                  f"{', '.join(um) if um else '-'}")
        print("  relabelIoU = IoU between the out- and outsrc- target masks on the")
        print("  SHARED pairs: 1.0 would mean the word did not change meaning at all.")

        # matched-condition re-analysis: unweighted mean over conditions that
        # (i) exist under both definitions and (ii) are grounded in domain.
        # APPROXIMATE -- per-condition tp/fp/fn are not stored, only IoU, so this
        # cannot be pooled exactly. Reported alongside the exact aggregate, never
        # instead of it.
        print("\n== matched-condition re-analysis (approximate, unweighted over conditions) ==")
        print(f"  {'city':<9}{'k':>3}{'ret_out':>10}{'ret_osrc':>10}{'scale':>9}"
              f"{'  vs aggregate scale':>22}")
        m_sc, m_ro, m_rs = [], [], []
        for c in sorted(by_city):
            um = unmatched(c)
            ro_, rs_ = [], []
            conds = set()
            for r in by_city[c]:
                conds |= set(r["per_cond"].get("in_domain", {}).get("real", {}))
            for cond in sorted(conds - um):
                gi_, go_, gs_ = [], [], []
                for r in by_city[c]:
                    pc = r["per_cond"]
                    try:
                        gi_.append(pc["in_domain"]["real"][cond]
                                   - pc["in_domain"]["shuffled"][cond])
                        go_.append(pc[f"out_{c}"]["real"][cond]
                                   - pc[f"out_{c}"]["shuffled"][cond])
                        gs_.append(pc[f"outsrc_{c}"]["real"][cond]
                                   - pc[f"outsrc_{c}"]["shuffled"][cond])
                    except KeyError:
                        pass
                if not gi_ or np.mean(gi_) < a.min_gap_in:
                    continue
                ro_.append(np.mean(go_) / np.mean(gi_))
                rs_.append(np.mean(gs_) / np.mean(gi_))
            if not ro_:
                continue
            agg = summary[c]["scale"][0]
            print(f"  {c:<9}{len(ro_):>3}{np.mean(ro_):>10.3f}{np.mean(rs_):>10.3f}"
                  f"{np.mean(rs_) - np.mean(ro_):>+9.3f}{agg:>+22.3f}")
            m_ro.append(np.mean(ro_)); m_rs.append(np.mean(rs_))
            m_sc.append(np.mean(rs_) - np.mean(ro_))
        if m_sc:
            print(f"  {'POOLED':<9}{'':>3}{np.mean(m_ro):>10.3f}{np.mean(m_rs):>10.3f}"
                  f"{np.mean(m_sc):>+9.3f}{sc.mean():>+22.3f}")
            print("  If the two scale columns disagree in SIGN or by more than ~0.05,")
            print("  the aggregate decomposition is driven by composition, not scale.")

    # ------------------------------------------------------- reproducibility
    dup = defaultdict(list)
    for r in raw_runs:
        dup[(r["city"], r["seed"])].append(r)
    cross = {k: v for k, v in dup.items() if len(v) > 1}
    if cross:
        print("\n== cross-machine reproducibility (same city+seed, different torch) ==")
        for (c, s), v in sorted(cross.items()):
            vals = "  ".join(f"{x['host']}:{x['ret_out']:.3f}" for x in v)
            spread = max(x["ret_out"] for x in v) - min(x["ret_out"] for x in v)
            print(f"  {c} s{s}: {vals}   spread={spread:.3f}")

    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(dict(n_runs=len(allr), per_city=summary,
                       pooled=dict(
                           ret_out=[float(ro.mean()), float(ro.std(ddof=1))],
                           ret_outsrc=[float(rsc.mean()), float(rsc.std(ddof=1))],
                           scale=[float(sc.mean()), float(sc.std(ddof=1))]),
                       runs=[{k: v for k, v in r.items()
                              if k not in ("res", "per_cond")} for r in allr]),
                  fh, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

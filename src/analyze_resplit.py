"""Mondrian conformal coverage (logit score, eps 0.1) of slide-label MIL models on random re-splits,
for comparison with the official split. Usage: python3 -I analyze_resplit.py RESPLIT_CSV"""
import sys, csv, numpy as np
rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    r["y"] = int(r["y"]); r["logit"] = float(r["logit"]); r["n_g_pos"] = float(r["n_g_pos"])
def mondrian(cal, te, bins, eps=0.1):
    grp = lambda r: int(np.digitize(r["n_g_pos"], bins)); C = {}
    for r in cal:
        C.setdefault((r["y"], grp(r)), []).append(-r["logit"] if r["y"] else r["logit"])
    out = []
    for r in te:
        S = []
        for yv in (0, 1):
            a = -r["logit"] if yv else r["logit"]; c = C.get((yv, grp(r)), [])
            if (1 + sum(v >= a for v in c)) / (1 + len(c)) > eps: S.append(yv)
        out.append(S)
    return out
for m in ("att", "dual"):
    for bn, bins in (("one group", []), ("size bins", [1, 10])):
        st = []
        for rs in sorted({r["resplit"] for r in rows}):
            cal = [r for r in rows if r["model"] == m and r["resplit"] == rs and r["split"] == "cal"]
            te = [r for r in rows if r["model"] == m and r["resplit"] == rs and r["split"] == "test"]
            S = mondrian(cal, te, bins)
            f = lambda g: np.mean([r["y"] in s for r, s in zip(te, S) if g(r)])
            st.append((f(lambda r: r["y"] == 0), f(lambda r: r["cls"] == "micro"), f(lambda r: r["cls"] == "macro"),
                       np.mean([len(s) == 2 for s in S])))
        a = np.array(st)
        print(f"{m} | {bn} | {len(st)} re-splits: cov_neg {a[:,0].mean():.2f} (range {a[:,0].min():.2f}-{a[:,0].max():.2f}) cov_micro {a[:,1].mean():.2f} cov_macro {a[:,2].mean():.2f} refer {a[:,3].mean():.2f}")

"""Summaries of the MIL runs: accuracy, misses by lesion size, Theorem 1 check,
and Mondrian conformal sets. Usage: python3 -I analyze_mil.py RESULTS_DIR OUT_JSON"""
import sys, os, csv, glob, json, math
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

res_dir, out_json = sys.argv[1], sys.argv[2]
rows = []
for p in glob.glob(os.path.join(res_dir, "mil_seed*.csv")):
    rows += list(csv.DictReader(open(p)))
for r in rows:
    for k in ("y", "N", "k", "k50", "n_g_pos", "seed"):
        r[k] = int(float(r[k]))
    for k in ("logit", "g_max", "g_top5", "A_w", "s_min", "s_max", "delta_lse", "gbar_w", "gbar_n", "n_eff"):
        r[k] = float(r[k]) if r.get(k) not in (None, "") else float("nan")
models = sorted({(r["model"], r["B"]) for r in rows})
seeds = sorted({r["seed"] for r in rows})
sig = lambda x: 1 / (1 + math.exp(-x))
out = {"seeds": seeds, "models": {}}

def sel(m, B, split, seed):
    return [r for r in rows if r["model"] == m and r["B"] == B and r["split"] == split and r["seed"] == seed]

for m, B in models:
    per = []
    for sd in seeds:
        cal, te = sel(m, B, "cal", sd), sel(m, B, "test", sd)
        if not te:
            continue
        y = np.array([r["y"] for r in te]); l = np.array([r["logit"] for r in te])
        auc = roc_auc_score(y, l)
        # threshold: 95% specificity on calibration negatives
        thr = np.quantile([r["logit"] for r in cal if r["y"] == 0], 0.95)
        call = l > thr
        sens = {c: float(np.mean([cl for cl, r in zip(call, te) if r["cls"] == c])) for c in ("micro", "macro")}
        spec = float(np.mean(~call[y == 0]))
        d = dict(seed=sd, auc=auc, sens_micro=sens["micro"], sens_macro=sens["macro"], spec=spec)
        if m != "max":
            pos = [r for r in te if r["y"] == 1 and r["k"] > 0 and r["k"] < r["N"]]
            # Theorem 1 (needs B): slides the theorem says must be called negative (logit <= 0)
            if B != "none":
                b = float(B); forced = []; 
                for r in pos:
                    G = max(r["gbar_w"], 1e-9); gam = -r["gbar_n"]
                    if gam > 0:
                        rhoB = gam / (gam + G * math.exp(2 * b))
                        rho = r["k"] / r["N"]
                        forced.append((rho <= rhoB, r["logit"] <= 0))
                d["thm1_forced"] = sum(f for f, _ in forced)
                d["thm1_forced_and_neg"] = sum(f and n for f, n in forced)
                d["thm1_checked"] = len(forced)
            d["delta_lse_median_pos"] = float(np.nanmedian([r["delta_lse"] for r in pos]))
            d["A_w_median_micro"] = float(np.nanmedian([r["A_w"] for r in pos if r["cls"] == "micro"]))
            d["A_w_median_macro"] = float(np.nanmedian([r["A_w"] for r in pos if r["cls"] == "macro"]))
            d["score_range_median"] = float(np.median([r["s_max"] - r["s_min"] for r in te]))
        per.append(d)
    agg = {k: (float(np.mean([p[k] for p in per])), float(np.std([p[k] for p in per]))) for k in per[0] if k != "seed"}
    out["models"][f"{m}|B={B}"] = dict(per_seed=per, mean_sd=agg)

# Mondrian conformal on the unconstrained attention model and the dual model
def mondrian(cal, te, score, bins, eps):
    """Label-conditional Mondrian sets; group = (label, size bin of n_g_pos)."""
    def grp(r): return int(np.digitize(r["n_g_pos"], bins))
    calsc = {}
    for r in cal:
        a = -score(r) if r["y"] == 1 else score(r)
        calsc.setdefault((r["y"], grp(r)), []).append(a)
    sets = []
    for r in te:
        S = []
        for yv in (0, 1):
            a = -score(r) if yv == 1 else score(r)
            c = calsc.get((yv, grp(r)), [])
            pval = (1 + sum(v >= a for v in c)) / (1 + len(c))
            if pval > eps: S.append(yv)
        sets.append(S)
    return sets

conf = {}
for m, B in (("att", "none"), ("dual", "none")):
    for sname in ("logit", "dilution_aware"):
        for bins_name, bins in (("one group", []), ("size bins", [1, 10])):
            stats = []
            for sd in seeds:
                tr, cal, te = sel(m, B, "train", sd), sel(m, B, "cal", sd), sel(m, B, "test", sd)
                if not te: continue
                if sname == "logit":
                    score = lambda r: r["logit"]
                else:
                    F = lambda r: [r["logit"], r["g_max"], r["g_top5"], math.log(r["N"])]
                    lr = LogisticRegression(C=1.0, max_iter=1000).fit([F(r) for r in tr], [r["y"] for r in tr])
                    score = lambda r, lr=lr, F=F: float(lr.decision_function([F(r)])[0])
                sets = mondrian(cal, te, score, bins, 0.1)
                def cov(f): 
                    s = [(r["y"] in S) for r, S in zip(te, sets) if f(r)]; return float(np.mean(s)) if s else float("nan")
                def amb(f):
                    s = [len(S) == 2 for r, S in zip(te, sets) if f(r)]; return float(np.mean(s)) if s else float("nan")
                stats.append(dict(cov_neg=cov(lambda r: r["y"] == 0), cov_micro=cov(lambda r: r["cls"] == "micro"),
                                  cov_macro=cov(lambda r: r["cls"] == "macro"), refer_all=amb(lambda r: True),
                                  refer_neg=amb(lambda r: r["y"] == 0), refer_micro=amb(lambda r: r["cls"] == "micro"),
                                  confident_wrong=float(np.mean([len(S) == 1 and r["y"] not in S for r, S in zip(te, sets)]))))
            conf[f"{m}|{sname}|{bins_name}"] = {k: (float(np.nanmean([s[k] for s in stats])), float(np.nanstd([s[k] for s in stats]))) for k in stats[0]}
out["conformal_eps0.1"] = conf
json.dump(out, open(out_json, "w"), indent=1)
for k, v in out["models"].items():
    print(k, {a: f"{b[0]:.3f}±{b[1]:.3f}" for a, b in v["mean_sd"].items()})
for k, v in conf.items():
    print(k, {a: f"{b[0]:.2f}" for a, b in v.items()})

"""Summaries of the CAMELYON17 runs (mil_c17.py): AUC by lesion stage against negatives,
sensitivity at 95% specificity (threshold set on that experiment's own negatives), and median
witness attention for the 100 masked slides. Leave-one-hospital-out scores are pooled over the
five held-out hospitals, and the mean of the per-hospital AUCs is also given.
Usage: python3 -I analyze_c17.py RESULTS_DIR OUT_JSON"""
import sys, os, csv, glob, json
import numpy as np
from sklearn.metrics import roc_auc_score

res_dir, out_json = sys.argv[1], sys.argv[2]
rows = []
for p in glob.glob(os.path.join(res_dir, "mil_c17_seed*.csv")):
    rows += list(csv.DictReader(open(p)))
for r in rows:
    r["y"] = int(float(r["y"])); r["logit"] = float(r["logit"]); r["seed"] = int(float(r["seed"]))
    r["A_w"] = float(r["A_w"]) if r.get("A_w") not in (None, "") else np.nan
    r["has_mask"] = int(float(r["has_mask"]))
    r["k"] = int(float(r["k"]))
    r["exp2"] = "transfer" if r["exp"] == "transfer" else "loho"

def summarize(rs):
    y = np.array([r["y"] for r in rs]); s = np.array([r["logit"] for r in rs])
    cls = np.array([r["cls"] for r in rs]); out = {"n": len(rs), "auc": float(roc_auc_score(y, s))}
    thr = np.quantile(s[y == 0], 0.95)
    for st in ("itc", "micro", "macro"):
        m = (cls == st) | (y == 0)
        out[f"auc_{st}"] = float(roc_auc_score(y[m], s[m]))
        out[f"sens95_{st}"] = float((s[cls == st] > thr).mean())
        aw = [r["A_w"] for r in rs if r["cls"] == st and r["has_mask"] and r["k"] > 0 and not np.isnan(r["A_w"])]
        out[f"Aw_median_{st}"] = float(np.median(aw)) if aw else None
        out[f"n_{st}"] = int((cls == st).sum())
    return out

summary = {}
for exp in ("transfer", "loho"):
    for m, B in sorted({(r["model"], r["B"]) for r in rows}):
        per = []
        for sd in sorted({r["seed"] for r in rows}):
            rs = [r for r in rows if r["exp2"] == exp and r["model"] == m and r["B"] == B and r["seed"] == sd]
            if not rs: continue
            d = summarize(rs)
            if exp == "loho":
                aucs = [roc_auc_score([r["y"] for r in rs if r["center"] == c], [r["logit"] for r in rs if r["center"] == c])
                        for c in sorted({r["center"] for r in rs})]
                d["auc_per_hospital_mean"] = float(np.mean(aucs)); d["auc_per_hospital"] = [float(a) for a in aucs]
                for st in ("itc", "micro", "macro"):
                    hs = []
                    for c in sorted({r["center"] for r in rs}):
                        sub = [r for r in rs if r["center"] == c and r["cls"] in (st, "negative")]
                        yy = [int(r["cls"] != "negative") for r in sub]
                        if 0 < sum(yy) < len(yy): hs.append(roc_auc_score(yy, [r["logit"] for r in sub]))
                    d[f"auc_{st}_within_hospital_mean"] = float(np.mean(hs))
                    d[f"auc_{st}_within_hospital"] = [float(h) for h in hs]
            per.append(d)
        keys = [k for k in per[0] if isinstance(per[0][k], float)]
        summary[f"{exp}|{m}|B={B}"] = {k: [float(np.mean([p[k] for p in per if p.get(k) is not None])),
                                           float(np.std([p[k] for p in per if p.get(k) is not None]))] for k in keys}
        summary[f"{exp}|{m}|B={B}"]["n_seeds"] = len(per)
        summary[f"{exp}|{m}|B={B}"]["counts"] = {k: per[0][k] for k in per[0] if k.startswith("n")}
json.dump(summary, open(out_json, "w"), indent=1)
for k, v in summary.items():
    print(k, {a: (round(b[0], 3) if isinstance(b, list) else b) for a, b in v.items() if a != "counts"})

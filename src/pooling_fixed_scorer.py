"""Pooling rules on a fixed tile scorer (isolates the pooling question from MIL training).

A gradient-boosted tile classifier is trained on tile labels from the training
slides (5-fold by slide, so every training slide gets out-of-fold scores) and
applied to the test slides. Each slide is then reduced to one number by
different pooling rules, and also used for Mondrian conformal sets.
Usage: python3 -I pooling_fixed_scorer.py FEAT_DIR REFERENCE_CSV OUT_DIR"""
import sys, os, glob, csv, json, math
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

feat_dir, ref_csv, out_dir = sys.argv[1:4]
ref = {r["image"][:-4]: r for r in csv.DictReader(open(ref_csv))}
D = {}
for p in sorted(glob.glob(os.path.join(feat_dir, "*.npz"))):
    n = os.path.basename(p)[:-4]; d = np.load(p)
    D[n] = dict(x=d["x"].astype(np.float32), t=d["tumour"], y=int(ref[n]["type"] == "tumor"), cls=ref[n]["class"])
train = sorted(n for n in D if not n.startswith("test")); test = sorted(n for n in D if n.startswith("test"))
rng = np.random.default_rng(0)

def fit(names):
    x = np.concatenate([D[n]["x"] for n in names]); y = np.concatenate([D[n]["t"] > 0 for n in names])
    pos = np.where(y)[0]; neg = np.where(~y)[0]
    idx = np.concatenate([pos, rng.choice(neg, min(len(neg), 4 * len(pos)), replace=False)])
    return HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(x[idx], y[idx])

def logit(m, x):
    p = np.clip(m.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

folds = np.array_split(rng.permutation(train), 5)
Z = {}
for f in folds:
    m = fit([n for n in train if n not in set(f)])
    for n in f: Z[n] = logit(m, D[n]["x"])
m = fit(train)
for n in test: Z[n] = logit(m, D[n]["x"])
np.savez_compressed(os.path.join(out_dir, "tile_scores_fixed_scorer.npz"), **{n: Z[n].astype(np.float32) for n in Z})

allz = np.concatenate([Z[n] for n in train]); zs = allz.std()
def att(z, s):  # attention-weighted mean of evidence z with scores s
    w = np.exp(s - s.max()); return float((w * z).sum() / w.sum())
def lse(z, lam):
    s = lam * z; return float(np.log(np.mean(np.exp(s - s.max()))) + s.max()) / lam
rules = {"mean": lambda z: float(z.mean()), "max": lambda z: float(z.max()),
         "top5 mean": lambda z: float(np.sort(z)[-5:].mean())}
for B in (1, 2, 4, 8):
    rules[f"attention |s|<={B}"] = (lambda B: lambda z: att(z, B * np.tanh(z / zs)))(B)
# temperature chosen on training slides (out-of-fold scores): best AUC over a grid
ytr = np.array([D[n]["y"] for n in train])
best = {}
for name, fam in (("attention, learned temperature", lambda lam: lambda z: att(z, lam * z)),
                  ("log-sum-exp, learned temperature", lambda lam: lambda z: lse(z, lam))):
    grid = [0.25, 0.5, 1, 2, 4, 8]
    aucs = [roc_auc_score(ytr, [fam(l)(Z[n]) for n in train]) for l in grid]
    lam = grid[int(np.argmax(aucs))]; best[name] = lam; rules[name] = fam(lam)
S = {r: {n: f(Z[n]) for n in D} for r, f in rules.items()}
# "either" rule: larger of the two null CDF values (training negatives) of tuned attention and max
negs = [n for n in train if D[n]["y"] == 0]
def cdf(rule, v): a = np.array([S[rule][n] for n in negs]); return float((a < v).mean() + 0.5 * (a == v).mean())
S["attention or max (either)"] = {n: max(cdf("attention, learned temperature", S["attention, learned temperature"][n]), cdf("max", S["max"][n])) for n in D}

def boot_auc(y, s, B=2000):
    y = np.array(y); s = np.array(s); r = np.random.default_rng(1); v = []
    for _ in range(B):
        i = r.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y): v.append(roc_auc_score(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])
summary = {"learned_temperatures": best, "tile_auc_test": float(roc_auc_score(np.concatenate([D[n]["t"] > 0 for n in test]), np.concatenate([Z[n] for n in test]))), "rules": {}}
yte = [D[n]["y"] for n in test]
for r_ in S:
    thr = np.quantile([S[r_][n] for n in negs], 0.95)
    s = [S[r_][n] for n in test]
    lo, hi = boot_auc(yte, s)
    summary["rules"][r_] = dict(auc=float(roc_auc_score(yte, s)), auc_ci=[float(lo), float(hi)],
        sens_micro=float(np.mean([S[r_][n] > thr for n in test if D[n]["cls"] == "micro"])),
        sens_macro=float(np.mean([S[r_][n] > thr for n in test if D[n]["cls"] == "macro"])),
        spec=float(np.mean([S[r_][n] <= thr for n in test if D[n]["y"] == 0])))
with open(os.path.join(out_dir, "pooling_fixed_scorer_slides.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["slide", "split", "y", "cls", "N", "k_any"] + list(S))
    for n in sorted(D):
        w.writerow([n, "test" if n in test else "train", D[n]["y"], D[n]["cls"], len(D[n]["t"]), int((D[n]["t"] > 0).sum())] + [S[r_][n] for r_ in S])
json.dump(summary, open(os.path.join(out_dir, "pooling_fixed_scorer_summary.json"), "w"), indent=1)
print("tile AUC (test tiles):", round(summary["tile_auc_test"], 3), "learned temperatures:", best)
for r_, v in summary["rules"].items():
    print(f"{r_:34s} AUC {v['auc']:.3f} [{v['auc_ci'][0]:.3f}, {v['auc_ci'][1]:.3f}]  sens micro {v['sens_micro']:.2f} macro {v['sens_macro']:.2f} spec {v['spec']:.2f}")

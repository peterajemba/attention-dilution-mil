"""Mondrian conformal slide sets on the fixed tile scorer.
Groups: (label, band of estimated witness count = tiles with tile probability > 0.5).
Scores: attention (learned temperature) alone, or a dilution-aware logistic score.
Splits: the official challenge split, and 20 random exchangeable re-splits of all slides.
Usage: python3 -I conformal_fixed_scorer.py RESULTS_DIR"""
import sys, os, csv, json, math
import numpy as np
from sklearn.linear_model import LogisticRegression
res = sys.argv[1]
Z = dict(np.load(os.path.join(res, "tile_scores_fixed_scorer.npz")))
rows = list(csv.DictReader(open(os.path.join(res, "pooling_fixed_scorer_slides.csv"))))
for r in rows:
    z = Z[r["slide"]]; r["y"] = int(r["y"]); r["N"] = int(r["N"])
    r["att"] = float(r["attention, learned temperature"]); r["mx"] = float(r["max"]); r["top5"] = float(r["top5 mean"])
    r["khat"] = int((z > 0).sum())
EPS = 0.1
def feats(r): return [r["att"], r["mx"], r["top5"], math.log(r["N"])]
def run(fit, cal, te, score_kind, bins):
    if score_kind == "dilution-aware":
        lr = LogisticRegression(max_iter=2000).fit([feats(r) for r in fit], [r["y"] for r in fit])
        sc = lambda r: float(lr.decision_function([feats(r)])[0])
    else:
        sc = lambda r: r["att"]
    g = lambda r: int(np.digitize(r["khat"], bins))
    C = {}
    for r in cal:
        C.setdefault((r["y"], g(r)), []).append(-sc(r) if r["y"] else sc(r))
    out = []
    for r in te:
        S = []
        for yv in (0, 1):
            a = -sc(r) if yv else sc(r); c = C.get((yv, g(r)), [])
            if (1 + sum(v >= a for v in c)) / (1 + len(c)) > EPS: S.append(yv)
        out.append((r, S))
    f = lambda cond: [S for r, S in out if cond(r)]
    cov = lambda cond: float(np.mean([r["y"] in S for r, S in out if cond(r)]))
    ref_ = lambda cond: float(np.mean([len(S) == 2 for r, S in out if cond(r)]))
    return dict(cov_neg=cov(lambda r: r["y"] == 0), cov_pos=cov(lambda r: r["y"] == 1), cov_micro=cov(lambda r: r["cls"] == "micro"), cov_macro=cov(lambda r: r["cls"] == "macro"),
                refer=ref_(lambda r: True), refer_neg=ref_(lambda r: r["y"] == 0), refer_micro=ref_(lambda r: r["cls"] == "micro"),
                refer_macro=ref_(lambda r: r["cls"] == "macro"),
                wrong_confident=float(np.mean([len(S) == 1 and r["y"] not in S for r, S in out])))
summary = {}
rng = np.random.default_rng(0)
tr = [r for r in rows if r["split"] == "train"]; te = [r for r in rows if r["split"] == "test"]
for sk in ("attention logit", "dilution-aware"):
    for bn, bins in (("one group", []), ("size bands 0 / 1-9 / 10+", [1, 10])):
        # official split: fit on 2/3 of training slides, calibrate on 1/3, test on the official test slides
        res_off = []
        for rep in range(20):
            p = rng.permutation(len(tr)); cut = len(tr) * 2 // 3
            res_off.append(run([tr[i] for i in p[:cut]], [tr[i] for i in p[cut:]], te, sk, bins))
        res_rand = []
        for rep in range(20):
            p = rng.permutation(len(rows)); a, b = len(rows) // 3, 2 * len(rows) // 3
            res_rand.append(run([rows[i] for i in p[:a]], [rows[i] for i in p[a:b]], [rows[i] for i in p[b:]], sk, bins))
        for name, rr in (("official split", res_off), ("random re-splits", res_rand)):
            summary[f"{sk} | {bn} | {name}"] = {k: float(np.nanmean([x[k] for x in rr])) for k in rr[0]}
json.dump(summary, open(os.path.join(res, "conformal_fixed_scorer.json"), "w"), indent=1)
for k, v in summary.items():
    print(f"{k:70s} " + " ".join(f"{a}={b:.2f}" for a, b in v.items()))

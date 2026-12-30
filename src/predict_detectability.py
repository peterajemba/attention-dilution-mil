"""Predict slide sensitivity from (N, k) and the tile score distributions alone.

Builds each test tumour slide again from independent draws: N-k tiles from the
pool of out-of-fold tile scores on training negative slides, k from the pool of
witness-tile scores on training slides of the same class (micro or macro).
Compares predicted and observed sensitivity at the same global threshold, and
asks how much better witness tiles would need to score for micro detection.
Usage: python3 -I predict_detectability.py RESULTS_DIR FEAT_DIR REFERENCE_CSV"""
import sys, os, csv, json, glob
import numpy as np
res, feat_dir, ref_csv = sys.argv[1:4]
ref = {r["image"][:-4]: r for r in csv.DictReader(open(ref_csv))}
Z = dict(np.load(os.path.join(res, "tile_scores_fixed_scorer.npz")))
T = {os.path.basename(p)[:-4]: np.load(p)["tumour"] for p in glob.glob(os.path.join(feat_dir, "*.npz"))}
train = [n for n in Z if not n.startswith("test")]; test = [n for n in Z if n.startswith("test")]
null_pool = np.concatenate([Z[n] for n in train if ref[n]["type"] == "normal"])
wit_pool = {c: np.concatenate([Z[n][T[n] > 0] for n in train if ref[n]["class"] == c]) for c in ("micro", "macro")}
zs = np.concatenate([Z[n] for n in train]).std()
rules = {"max": lambda z: z.max(1), "mean": lambda z: z.mean(1)}
def att(z, s):
    w = np.exp(s - s.max(1, keepdims=True)); return (w * z).sum(1) / w.sum(1)
for B in (1, 2, 4):
    rules[f"attention |s|<={B}"] = (lambda B: lambda z: att(z, B * np.tanh(z / zs)))(B)
rules["attention, temperature 1"] = lambda z: att(z, z)
negs = [n for n in train if ref[n]["type"] == "normal"]
thr = {r: np.quantile([f(Z[n][None, :])[0] for n in negs], 0.95) for r, f in rules.items()}
rng = np.random.default_rng(0)
def predict(cls, shift=0.0, reps=400):
    out = {r: [] for r in rules}
    for n in test:
        if ref[n]["class"] != cls: continue
        N = len(Z[n]); k = int((T[n] > 0).sum())
        if k == 0: continue
        z = rng.choice(null_pool, (reps, N))
        z[:, :k] = rng.choice(wit_pool[cls], (reps, k)) + shift
        for r, f in rules.items():
            out[r].append(float((f(z) > thr[r]).mean()))
    return {r: float(np.mean(v)) for r, v in out.items()}
obs = {}
rows = list(csv.DictReader(open(os.path.join(res, "pooling_fixed_scorer_slides.csv"))))
summary = {"observed": {}, "predicted": {}, "shift_curve_micro": {}}
for c in ("micro", "macro"):
    summary["predicted"][c] = predict(c)
print("predicted (independent tiles) vs observed sensitivity at 95% specificity")
ob = json.load(open(os.path.join(res, "pooling_fixed_scorer_summary.json")))["rules"]
for c in ("micro", "macro"):
    for r in ("max", "mean", "attention |s|<=1", "attention |s|<=2", "attention |s|<=4"):
        print(f"  {c:5s} {r:22s} predicted {summary['predicted'][c][r]:.2f}  observed {ob[r]['sens_' + c]:.2f}")
from sklearn.metrics import roc_auc_score
for sh in (0, 1, 2, 3, 4, 6):
    p = predict("micro", sh, reps=200)
    w = wit_pool["micro"] + sh
    auc = roc_auc_score(np.r_[np.zeros(20000), np.ones(len(w[:20000]))], np.r_[rng.choice(null_pool, 20000), w[:20000]])
    summary["shift_curve_micro"][str(sh)] = dict(tile_auc=float(auc), **p)
    print(f"shift {sh}: witness-vs-null tile AUC {auc:.3f} | " + "  ".join(f"{r} {v:.2f}" for r, v in p.items()))
json.dump(summary, open(os.path.join(res, "predicted_detectability.json"), "w"), indent=1)

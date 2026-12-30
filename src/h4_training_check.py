"""Does adding Philips-scanned (hospital 4) slides to training fix hospital 4? Linear tile
classifier (tumour > 0.5 against tumour-free tiles), Phikon about-9x features, CAMELYON17 tile
labels from the Camelyon+ outlines where a slide has one and from the official masks otherwise;
negative slides count as tumour-free. Hospital 4 patients are split in two halves (by patient);
each half is tested in turn. Usage: python3 -I h4_training_check.py FEAT_DIR REF_C17_CPLUS TUMOUR_NPZ"""
import sys, os, csv, glob, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
feat, ref_csv, tnpz = sys.argv[1:4]
ref = {r["image"]: r for r in csv.DictReader(open(ref_csv))}; T = np.load(tnpz)
rng = np.random.default_rng(0); data = {}
for n, r in ref.items():
    d = np.load(os.path.join(feat, n + ".npz")); x = d["x"].astype(np.float32)
    if r["stage"] == "negative": t = np.zeros(len(x))
    elif n in T.files: t = T[n]
    elif int(r["has_mask"]): t = np.nan_to_num(d["tumour"], nan=0.0)
    else: continue                                  # positive slide without any outline
    pos = np.where(t > 0.5)[0]; negi = np.where(t == 0)[0]
    negi = rng.choice(negi, min(len(negi), 150), replace=False) if len(negi) else negi
    idx = np.concatenate([pos, negi]); data[n] = (x[idx], (t[idx] > 0.5).astype(int), r["center"], n[:11])
h4_pat = sorted({v[3] for v in data.values() if v[2] == "4"}); halves = [set(h4_pat[0::2]), set(h4_pat[1::2])]
def fit_eval(train, test):
    X = np.concatenate([data[n][0] for n in train]); y = np.concatenate([data[n][1] for n in train])
    sc = StandardScaler().fit(X); m = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(X), y)
    Xt = np.concatenate([data[n][0] for n in test]); yt = np.concatenate([data[n][1] for n in test])
    return roc_auc_score(yt, m.predict_proba(sc.transform(Xt))[:, 1]), int(yt.sum()), len(yt)
others = [n for n in data if data[n][2] != "4"]
for i, h in enumerate(halves):
    test = [n for n in data if data[n][2] == "4" and data[n][3] in h]
    train_h4 = [n for n in data if data[n][2] == "4" and data[n][3] not in h]
    a = fit_eval(others, test); b = fit_eval(others + train_h4, test); c = fit_eval(train_h4, test)
    print(f"hospital 4 half {i}: test {a[2]} tiles ({a[1]} tumour) | hospitals 0-3 only AUC {a[0]:.3f} | 0-3 plus other half of 4 {b[0]:.3f} | other half of 4 only {c[0]:.3f}", flush=True)

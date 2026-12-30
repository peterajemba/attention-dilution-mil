"""Attention MIL on random re-splits of all 399 CAMELYON16 slides, to test whether the
official-split coverage shortfall comes from the official test set differing from the training pool.
Each re-split draws a test set with the official test set's class counts (80 negative, 27 micro,
22 macro with the original labels),
then a stratified third of the rest for calibration. Usage:
python3 -I mil_resplit.py FEAT_DIR REF_CSV OUT_CSV N_SPLITS [PARTS_DIR]
With PARTS_DIR, each finished re-split is saved there as its own file and skipped on a rerun
(every re-split has its own random seed, so the order of runs does not matter), and OUT_CSV is
written once all N parts exist."""
import sys, os, csv, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mil import load, train, evaluate

feat_dir, ref_csv, out_csv, R = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
parts = sys.argv[5] if len(sys.argv) > 5 else None
if parts: os.makedirs(parts, exist_ok=True)
def part(rs): return os.path.join(parts, f"resplit_{rs:02d}.csv")
bags = load(feat_dir, ref_csv)
cls = {r["image"][:-4]: r["class"] for r in csv.DictReader(open(ref_csv))}
names = sorted(bags)
COUNTS = {}                                   # the official test set's class counts
for n in names:
    if n.startswith("test_"): COUNTS[cls[n]] = COUNTS.get(cls[n], 0) + 1
rows = []
for rs in range(R):
    if parts and os.path.exists(part(rs)): continue
    n_before = len(rows)
    rng = np.random.default_rng(5000 + rs)
    test = []
    for c in ["negative", "micro", "macro"] + sorted(set(COUNTS) - {"negative", "micro", "macro"}):
        k = COUNTS.get(c, 0)
        grp = [n for n in names if cls[n] == c]
        test += list(rng.choice(grp, size=k, replace=False))
    st = set(test); rest = [n for n in names if n not in st]
    cal = []
    for yv in (0, 1):
        grp = [n for n in rest if bags[n]["y"] == yv]
        cal += list(rng.choice(grp, size=len(grp) // 3, replace=False))
    sc = set(cal); tr = [n for n in rest if n not in sc]
    allx = np.concatenate([bags[n]["x"] for n in tr]); mu, sd = allx.mean(0), allx.std(0) + 1e-6
    for kind, B in (("att", None), ("dual", None)):
        t0 = time.time()
        p = train(bags, tr, kind, B, rs, mu=mu, sd=sd)
        for split, nm in (("cal", cal), ("test", test)):
            for r in evaluate(p, bags, nm, kind, B, mu, sd):
                r.update(model=kind, B="none", resplit=rs, split=split); rows.append(r)
        print(rs, kind, f"{time.time() - t0:.0f}s", flush=True)
    if parts:
        new = rows[n_before:]; keys = sorted({k for r in new for k in r})
        with open(part(rs) + ".tmp", "w", newline="") as fh:
            w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(new)
        os.replace(part(rs) + ".tmp", part(rs)); rows = []
    else:
        keys = sorted({k for r in rows for k in r})
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
if parts and all(os.path.exists(part(rs)) for rs in range(R)):
    allrows = [r for rs in range(R) for r in csv.DictReader(open(part(rs)))]
    keys = sorted({k for r in allrows for k in r})
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(allrows)
    print("ALL RESPLITS DONE", flush=True)

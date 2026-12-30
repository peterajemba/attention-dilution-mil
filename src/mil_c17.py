"""CAMELYON17 experiments on Phikon features (slide labels: negative / itc / micro / macro).

A. Transfer: each MIL rule is trained on all 399 CAMELYON16 slides and scored on the 500
   labelled CAMELYON17 training slides (5 hospitals never seen in training).
B. Leave one hospital out within CAMELYON17: train on 4 hospitals (400 slides), score the 5th.
Per slide it records the slide logit, the witness attention mass A_w (only for the 100 slides
with a CAMELYON17 mask) and the lesion stage. Uses train/evaluate from mil.py.
Usage: python3 -I mil_c17.py C16_FEAT C16_REF C17_FEAT C17_REF OUT_DIR SEED
"""
import sys, os, csv, glob, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mil

def load_c17(feat_dir, ref_csv):
    ref = {r["image"]: r for r in csv.DictReader(open(ref_csv))}
    bags = {}
    for p in sorted(glob.glob(os.path.join(feat_dir, "*.npz"))):
        n = os.path.basename(p)[:-4]; d = np.load(p); r = ref[n]
        t = np.nan_to_num(d["tumour"].astype(np.float32), nan=0.0)
        bags[n] = dict(x=d["x"].astype(np.float32), tumour=t, y=int(r["stage"] != "negative"),
                       cls=r["stage"], center=r["center"], test=True, has_mask=int(r["has_mask"]))
    return bags

def main():
    c16f, c16r, c17f, c17r, out_dir, seed = *sys.argv[1:6], int(sys.argv[6])
    os.makedirs(out_dir, exist_ok=True)
    b16 = mil.load(c16f, c16r); b17 = load_c17(c17f, c17r)
    configs = [("att", None), ("att", 0.5), ("att", 2.0), ("att", 8.0), ("max", None)]
    rows = []
    def run(tag, train_bags, train_names, eval_bags, eval_names):
        allx = np.concatenate([train_bags[n]["x"] for n in train_names])
        mu, sd = allx.mean(0), allx.std(0) + 1e-6
        for kind, B in configs:
            t0 = time.time()
            p = mil.train(train_bags, train_names, kind, B, seed, mu=mu, sd=sd)
            for r in mil.evaluate(p, eval_bags, eval_names, kind, B, mu, sd):
                r.update(model=kind, B=B if B is not None else "none", seed=seed, exp=tag,
                         has_mask=eval_bags[r["slide"]]["has_mask"])
                rows.append(r)
            print(tag, kind, B, f"{time.time() - t0:.0f}s", flush=True)
    run("transfer", b16, sorted(b16), b17, sorted(b17))
    for c in sorted({b["center"] for b in b17.values()}):
        tr = sorted(n for n in b17 if b17[n]["center"] != c); te = sorted(n for n in b17 if b17[n]["center"] == c)
        run(f"loho{c}", b17, tr, b17, te)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(out_dir, f"mil_c17_seed{seed}.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys); wr.writeheader(); wr.writerows(rows)

if __name__ == "__main__":
    main()

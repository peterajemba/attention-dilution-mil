"""CAMELYON17 experiments at 20x (Section V-G of the draft), with the original labels and with
the Camelyon+ labels and outlines. Runs on the CPU (JAX). Finished seeds are skipped.

A. Transfer: MIL rules trained on CAMELYON16 (parameters shipped in this kit, trained on the
   20x CAMELYON16 features) are scored on the CAMELYON17 slides.
B. Leave one hospital out: train on four hospitals, score the fifth.

Usage: python run_experiments.py [--seeds 0,1,2] [--labels original,cplus] [--features features]
"""
import os, sys, csv, glob, time, argparse
import numpy as np, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mil
CONFIGS = [("att", None), ("att", 0.5), ("att", 2.0), ("att", 8.0), ("max", None)]

def load(feat_dir, labels):
    ref = {r["image"]: r for r in csv.DictReader(open(os.path.join(HERE, "data", f"reference_c17_{labels}.csv")))}
    tc = np.load(os.path.join(HERE, "data", "tumour_c17_cplus.npz")) if labels == "cplus" else None
    bags = {}
    for p in sorted(glob.glob(os.path.join(feat_dir, "*.npz"))):
        n = os.path.basename(p)[:-4]
        if n not in ref: continue                      # Camelyon+ dropped this slide
        d, r = np.load(p), ref[n]
        t = np.nan_to_num(d["tumour"].astype(np.float32), nan=0.0); has = int(r["has_mask"])
        if labels == "cplus":
            if r["stage"] == "negative": t, has = np.zeros_like(t), 0
            elif n in tc.files: t, has = tc[n].astype(np.float32), 1
        bags[n] = dict(x=d["x"].astype(np.float32), tumour=t, y=int(r["stage"] != "negative"),
                       cls=r["stage"], center=r["center"], test=True, has_mask=has)
    return bags

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--labels", default="original,cplus")
    ap.add_argument("--features", default=os.path.join(HERE, "features"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--configs", default="", help="for a quick test only, e.g. att:2.0")
    a = ap.parse_args()
    global CONFIGS
    if a.configs: CONFIGS = [(c.split(":")[0], None if c.split(":")[1] == "none" else float(c.split(":")[1])) for c in a.configs.split(",")]
    for labels in a.labels.split(","):
        b17 = load(a.features, labels); out = os.path.join(a.out, labels); os.makedirs(out, exist_ok=True)
        print(f"{labels} labels: {len(b17)} slides", flush=True)
        if len(b17) < 400: sys.exit("Fewer than 400 slides embedded: finish embed_20x.py first.")
        pdir = os.path.join(HERE, "data", "c16_params_" + labels); sc = np.load(os.path.join(pdir, "scaling.npz"))
        for seed in [int(s) for s in a.seeds.split(",")]:
            f = os.path.join(out, f"mil_c17_seed{seed}.csv")
            if os.path.exists(f): print("seed", seed, "already done"); continue
            rows = []
            names = sorted(b17)
            for kind, B in CONFIGS:                              # A. transfer
                p = dict(np.load(os.path.join(pdir, f"{kind}_B{B if B is not None else 'none'}_seed{seed}.npz")))
                p = {k: jnp.asarray(v) for k, v in p.items()}
                for r in mil.evaluate(p, b17, names, kind, B, sc["mu"], sc["sd"]):
                    r.update(model=kind, B=B if B is not None else "none", seed=seed, exp="transfer",
                             has_mask=b17[r["slide"]]["has_mask"]); rows.append(r)
            for c in sorted({b["center"] for b in b17.values()}):  # B. leave one hospital out
                tr = [n for n in names if b17[n]["center"] != c]; te = [n for n in names if b17[n]["center"] == c]
                allx = np.concatenate([b17[n]["x"] for n in tr]); mu, sd = allx.mean(0), allx.std(0) + 1e-6
                for kind, B in CONFIGS:
                    t0 = time.time(); p = mil.train(b17, tr, kind, B, seed, mu=mu, sd=sd)
                    for r in mil.evaluate(p, b17, te, kind, B, mu, sd):
                        r.update(model=kind, B=B if B is not None else "none", seed=seed, exp=f"loho{c}",
                                 has_mask=b17[r["slide"]]["has_mask"]); rows.append(r)
                    print(f"{labels} seed {seed} hospital {c} {kind} B={B}: {time.time() - t0:.0f}s", flush=True)
            keys = sorted({k for r in rows for k in r})
            with open(f + ".tmp", "w", newline="") as fh:
                w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
            os.replace(f + ".tmp", f)
        os.system(f'"{sys.executable}" -I "{os.path.join(HERE, "analyze_c17.py")}" "{out}" "{os.path.join(out, "summary.json")}" > "{os.path.join(out, "summary.txt")}"')
    print("EXPERIMENTS DONE")

if __name__ == "__main__":
    main()

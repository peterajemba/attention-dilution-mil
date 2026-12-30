"""Trains the CAMELYON16 MIL rules used for the CAMELYON17 transfer test and saves their
parameters and feature scaling, so the transfer can be scored where the CAMELYON17 features are.
Usage: python3 -I train_c16_params.py C16_FEAT C16_REF OUT_DIR SEED"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mil
feat, ref, out, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
os.makedirs(out, exist_ok=True)
b = mil.load(feat, ref); names = sorted(b)
allx = np.concatenate([b[n]["x"] for n in names]); mu, sd = allx.mean(0), allx.std(0) + 1e-6
np.savez(os.path.join(out, "scaling.npz"), mu=mu, sd=sd, n_slides=len(names))
for kind, B in [("att", None), ("att", 0.5), ("att", 2.0), ("att", 8.0), ("max", None)]:
    f = os.path.join(out, f"{kind}_B{B if B is not None else 'none'}_seed{seed}.npz")
    if os.path.exists(f): continue
    t0 = time.time(); p = mil.train(b, names, kind, B, seed, mu=mu, sd=sd)
    np.savez(f, **{k: np.asarray(v) for k, v in p.items()}); print(kind, B, seed, f"{time.time() - t0:.0f}s", flush=True)

"""Witness counts per CAMELYON16 tumour slide from the tile grids.
Usage: python3 -I witness_stats.py IDX_DIR REFERENCE_CSV OUT_CSV"""
import sys, os, csv, numpy as np
idx, ref, out = sys.argv[1:4]
R = {r["image"][:-4]: r for r in csv.DictReader(open(ref))}
rows = []
for n, r in sorted(R.items()):
    p = os.path.join(idx, n + ".npz")
    if not os.path.exists(p):
        continue
    d = np.load(p); t = d["tumour"]; N = len(t)
    k = int((t > 0.5).sum()); ka = int((t > 0).sum())
    rows.append(dict(slide=n, type=r["type"], cls=r["class"], center=r["center"], N=N, k=k, k_any=ka,
                     rho=k / N if N else 0, rho_any=ka / N if N else 0,
                     beta=(1 - np.log(k) / np.log(N)) if k > 0 else float("nan"),
                     beta_any=(1 - np.log(ka) / np.log(N)) if ka > 0 else float("nan")))
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "slides")
for c in ("micro", "macro"):
    s = [x for x in rows if x["cls"] == c]
    k = np.array([x["k"] for x in s]); N = np.array([x["N"] for x in s]); b = np.array([x["beta_any"] for x in s])
    rho = np.array([x["rho_any"] for x in s])
    print(c, len(s), "N median", np.median(N), "k(>50%) median", np.median(k), "k=0:", (k == 0).sum(),
          "k_any median", np.median([x["k_any"] for x in s]), "rho_any median %.4f" % np.median(rho),
          "beta_any median %.2f" % np.nanmedian(b), "beta_any>0.75:", int(np.nansum(b > 0.75)))
neg = [x for x in rows if x["type"] == "normal"]
print("normal", len(neg), "N median", np.median([x["N"] for x in neg]), "any tumour tiles in normals:", sum(x["k_any"] for x in neg))

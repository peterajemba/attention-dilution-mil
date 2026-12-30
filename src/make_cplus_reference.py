"""Builds CAMELYON16 and CAMELYON17 reference files with the Camelyon+ slide labels
(ScienceDB doi 10.57760/sciencedb.16442, CC0) and a copy of a CAMELYON16 feature folder that leaves out
the slides Camelyon+ removed. Slides Camelyon+ calls negative get their tumour fractions set to 0.

With an optional TUMOUR_NPZ (from cplus_outlines.py), tile tumour fractions come from the
Camelyon+ outlines wherever a slide has one; other positives keep the original fractions.

Usage: python3 -I make_cplus_reference.py LABELS_CSV REF16 REF17 FEAT16 OUT_REF16 OUT_REF17 OUT_FEAT16 [TUMOUR_NPZ]
"""
import sys, os, csv, shutil, numpy as np
lab_csv, ref16, ref17, feat16, out16, out17, outfeat = sys.argv[1:8]
TF = np.load(sys.argv[8]) if len(sys.argv) > 8 else None
lab = {r["orig"]: r["label"] for r in csv.DictReader(open(lab_csv))}
os.makedirs(outfeat, exist_ok=True)
rows = list(csv.DictReader(open(ref16))); kept = []
for r in rows:
    n = r["image"][:-4]
    if n not in lab: continue
    c = lab[n]; r = dict(r, **{"class": c, "type": "normal" if c == "negative" else "tumor", "orig_class": r["class"]})
    kept.append(r)
    src, dst = os.path.abspath(os.path.join(feat16, n + ".npz")), os.path.join(outfeat, n + ".npz")
    if os.path.lexists(dst): os.remove(dst)
    if c == "negative" and r["orig_class"] != "negative":
        d = dict(np.load(src)); d["tumour"] = np.zeros_like(d["tumour"]); np.savez_compressed(dst, **d)
    elif TF is not None and c != "negative" and n in TF.files:
        d = dict(np.load(src)); d["tumour"] = TF[n].astype(d["tumour"].dtype); np.savez_compressed(dst, **d)
    else:
        shutil.copyfile(src, dst)
with open(out16, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(kept[0])); w.writeheader(); w.writerows(kept)
rows = list(csv.DictReader(open(ref17))); kept = []
for r in rows:
    n = r["image"]
    if n not in lab: continue
    kept.append(dict(r, stage=lab[n], orig_stage=r["stage"]))
with open(out17, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(kept[0])); w.writeheader(); w.writerows(kept)
print(len(os.listdir(outfeat)), "CAMELYON16 slides kept;", len(kept), "CAMELYON17 slides kept")

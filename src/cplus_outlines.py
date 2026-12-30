"""Tumour fraction per tile from the Camelyon+ pixel annotations (ASAP XML, level-0 coordinates).

Polygons in groups _0, _1, Tumor and metastases, and ungrouped ones (None), are tumour; _2, Exclusion and normal are cut out.
They are drawn at 1/32 scale (the level-5 grid that slide_index.py used for the original masks)
and averaged over each tile of the TILE0 grid, in the same row/column order as the index files.

Usage: python3 -I cplus_outlines.py XML_DIR NAME_CONVERT_XLSX OUT_NPZ INDEX_DIR [INDEX_DIR ...]
OUT_NPZ maps slide name -> tumour fraction array (aligned with that slide's rc).
"""
import sys, os, glob, xml.etree.ElementTree as ET
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
DS, TUM, EXC = 32, {"_0", "_1", "Tumor", "metastases", "None"}, {"_2", "Exclusion", "normal"}
xml_dir, conv_x, out = sys.argv[1:4]; idx_dirs = sys.argv[4:]
conv = pd.read_excel(conv_x); m = dict(zip(conv["New Name"], conv["Origin Name"]))
rcs = {}
for d in idx_dirs:
    for p in glob.glob(os.path.join(d, "*.npz")):
        rcs.setdefault(os.path.basename(p)[:-4], p)
res, groups = {}, {}
for p in sorted(glob.glob(os.path.join(xml_dir, "*.xml"))):
    n = os.path.basename(p)[:-4]; n = m.get(n, n)
    if n not in rcs: continue
    d = np.load(rcs[n]); rc = d["rc"]; t = 1024 // DS
    H, W = (int(rc[:, 0].max()) + 2) * t, (int(rc[:, 1].max()) + 2) * t
    tum, exc = [], []
    for a in ET.parse(p).getroot().iter("Annotation"):
        g = a.get("PartOfGroup"); groups[g] = groups.get(g, 0) + 1
        pts = [(float(c.get("X")) / DS, float(c.get("Y")) / DS) for c in a.iter("Coordinate")]
        if len(pts) < 3: continue
        (tum if g in TUM else exc if g in EXC else []).append(pts)
    img = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(img)
    for q in tum: dr.polygon(q, fill=1)
    for q in exc: dr.polygon(q, fill=0)
    a = np.asarray(img, np.float32)
    frac = a[:H // t * t, :W // t * t].reshape(H // t, t, W // t, t).mean((1, 3))
    res[n] = frac[rc[:, 0], rc[:, 1]].astype(np.float32)
np.savez_compressed(out, **res)
print(len(res), "slides; groups seen:", groups)

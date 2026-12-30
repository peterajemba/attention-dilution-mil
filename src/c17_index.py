"""Tile grids for the 500 labelled CAMELYON17 training slides (same rules as slide_index.py).

Tissue comes from pyramid level 5 of each image; tumour fraction per tile comes from the
level-5 mask where CAMELYON17 provides one (100 slides: 50 annotated positives, 50
negatives) and is NaN otherwise (slide label only). Also writes data/reference_c17.csv.
Usage: python3 -I c17_index.py OUT_DIR [TILE0=1024]
"""
import sys, os, csv, io, concurrent.futures as cf
import numpy as np, fsspec, tifffile, requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slide_index import tissue_mask, read_level, LEVEL, DS

BUCKET = "https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON17"

def index_slide(name, has_mask, out_dir, tile0):
    out = os.path.join(out_dir, name + ".npz")
    if os.path.exists(out): return name, "cached"
    img = read_level(f"{BUCKET}/images/{name}.tif", LEVEL)[..., :3]
    h, w = img.shape[:2]
    tis = tissue_mask(img).astype(np.float32)
    if has_mask:
        msk = read_level(f"{BUCKET}/masks/{name}_mask.tif", LEVEL)
        h = min(h, msk.shape[0]); w = min(w, msk.shape[1])
        tum = (msk[:h, :w] == 2).astype(np.float32); tis = np.maximum(tis[:h, :w], tum)
    t = tile0 // DS; H, W = h // t, w // t
    pool = lambda a: a[:H * t, :W * t].reshape(H, t, W, t).mean(axis=(1, 3))
    tf = pool(tis); keep = tf > 0.5; rc = np.argwhere(keep)
    uf = pool(tum)[keep] if has_mask else np.full(len(rc), np.nan, np.float32)
    np.savez_compressed(out, rc=rc.astype(np.int32), tissue=tf[keep], tumour=uf.astype(np.float32),
                        grid=np.array([H, W]), tile0=tile0, has_mask=has_mask)
    return name, f"{len(rc)} tissue tiles" + (f", {(uf > 0.5).sum()} witness" if has_mask else "")

if __name__ == "__main__":
    out_dir = sys.argv[1]; tile0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    os.makedirs(out_dir, exist_ok=True)
    rows = list(csv.DictReader(io.StringIO(requests.get(f"{BUCKET}/stages.csv", timeout=60).text)))
    slides = [r for r in rows if r["patient"].endswith(".tif")]
    ls = requests.get("https://camelyon-dataset.s3.us-west-2.amazonaws.com/?list-type=2&prefix=CAMELYON17/masks/", timeout=60).text
    masks = {k.split("/")[-1].replace("_mask.tif", "") for k in __import__("re").findall(r"<Key>([^<]+)</Key>", ls)}
    ref = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "reference_c17.csv")
    with open(ref, "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["image", "stage", "center", "type", "has_mask"])
        for r in slides:
            n = r["patient"][:-4]
            wr.writerow([n, r["stage"], r["center"], "normal" if r["stage"] == "negative" else "tumor", int(n in masks)])
    with cf.ThreadPoolExecutor(3) as ex:
        futs = {ex.submit(index_slide, r["patient"][:-4], r["patient"][:-4] in masks, out_dir, tile0): r for r in slides}
        for fu in cf.as_completed(futs):
            try: print(*fu.result(), flush=True)
            except Exception as e: print(futs[fu]["patient"], "ERROR", repr(e), flush=True)

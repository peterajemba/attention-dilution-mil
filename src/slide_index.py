"""Build a tile grid for every CAMELYON16 slide from low-resolution levels.

For each slide, reads pyramid level 5 (1/32 of full resolution) of the image
and of the tumour mask straight from the public CC0 AWS bucket (HTTP range
reads, nothing large is stored), then marks tiles of TILE0 x TILE0 full-
resolution pixels as tissue and as witness (tumour) tiles.

Output: one .npz per slide in OUT with
  rc        (n,2) int  tile row/col on the TILE0 grid (tissue tiles only)
  tissue    (n,)  float tissue fraction of the tile
  tumour    (n,)  float tumour fraction of the tile (from the mask)
Usage: python3 -I slide_index.py OUT_DIR [TILE0=1024]
"""
import sys, os, csv, io, concurrent.futures as cf
import numpy as np, fsspec, tifffile
from skimage.filters import threshold_otsu

BUCKET = "https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON16"
LEVEL = 5            # 1/32 downsample
DS = 2 ** LEVEL

def read_level(url, level):
    with fsspec.open(url, block_size=2 ** 20) as f:
        t = tifffile.TiffFile(f)
        return t.pages[level].asarray()

def tissue_mask(rgb):
    mx = rgb.max(axis=2).astype(np.float32); mn = rgb.min(axis=2).astype(np.float32)
    v = mx / 255.0
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0).astype(np.float32)
    thr = max(threshold_otsu(s[v > 0.1]), 0.07)
    return (s > thr) & (v > 0.15)

def index_slide(name, out_dir, tile0):
    out = os.path.join(out_dir, name + ".npz")
    if os.path.exists(out):
        return name, "cached"
    img = read_level(f"{BUCKET}/images/{name}.tif", LEVEL)
    msk = read_level(f"{BUCKET}/masks/{name}_mask.tif", LEVEL)
    h = min(img.shape[0], msk.shape[0]); w = min(img.shape[1], msk.shape[1])
    tis = tissue_mask(img[:h, :w, :3]).astype(np.float32)
    tum = (msk[:h, :w] == 2).astype(np.float32)
    tissue_px = np.maximum(tis, tum)          # tumour always counts as tissue
    t = tile0 // DS
    H, W = h // t, w // t
    def pool(a):
        return a[:H * t, :W * t].reshape(H, t, W, t).mean(axis=(1, 3))
    tf, uf = pool(tissue_px), pool(tum)
    keep = tf > 0.5
    rc = np.argwhere(keep)
    np.savez_compressed(out, rc=rc.astype(np.int32), tissue=tf[keep], tumour=uf[keep],
                        grid=np.array([H, W]), tile0=tile0)
    return name, f"{len(rc)} tissue tiles, {(uf[keep] > 0.5).sum()} witness"

def main():
    out_dir = sys.argv[1]; tile0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    os.makedirs(out_dir, exist_ok=True)
    ref = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "reference.csv")
    names = [r["image"].replace(".tif", "") for r in csv.DictReader(open(ref))]
    names += [f"normal_{i:03d}" for i in range(1, 161) if i != 86]
    names += [f"tumor_{i:03d}" for i in range(1, 112)]
    names = list(dict.fromkeys(names))
    with cf.ThreadPoolExecutor(3) as ex:
        futs = {ex.submit(index_slide, n, out_dir, tile0): n for n in names}
        for fu in cf.as_completed(futs):
            n = futs[fu]
            try:
                print(*fu.result(), flush=True)
            except Exception as e:
                print(n, "ERROR", repr(e), flush=True)

if __name__ == "__main__":
    main()

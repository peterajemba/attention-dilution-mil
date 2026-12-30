"""Hand-crafted tile features for CAMELYON16 (no pretrained network needed).

Reads only the JPEG tiles of pyramid level 2 (1/4 of full resolution, about
1 um per pixel) that hold tissue, straight from the public CC0 AWS bucket by
HTTP range requests, cuts them into 256 x 256 tiles that match the 1024-pixel
grid made by slide_index.py, and computes a fixed 62-number colour/texture
description per tile. Pixels are not stored.

Usage: python3 -I features.py INDEX_DIR OUT_DIR [workers]
"""
import sys, os, glob, concurrent.futures as cf, threading
import numpy as np, requests, tifffile, fsspec, imagecodecs
from skimage.color import rgb2hed, rgb2gray
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from scipy import ndimage

BUCKET = "https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON16"
LEVEL = 2
T = 256  # tile side at level 2
NF = 62  # features per tile

def tile_features(rgb):
    rgb = rgb[..., :3]
    f = []
    x = rgb.reshape(-1, 3).astype(np.float32) / 255.0
    f += list(x.mean(0)) + list(x.std(0))
    hed = rgb2hed(rgb).reshape(-1, 3)
    for c in range(3):
        v = hed[:, c]
        f += [v.mean(), v.std(), *np.percentile(v, [10, 50, 90])]
    g = rgb2gray(rgb)
    f.append((g > 0.85).mean())                                  # white fraction
    h = hed[:, 0].reshape(rgb.shape[:2])
    hm = h > np.percentile(hed[:, 0], 75)
    lab, n = ndimage.label(ndimage.binary_opening(hm, iterations=1))
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([0])
    f += [hm.mean(), n / 1000.0, sizes.mean() / 100.0, sizes.std() / 100.0]
    g8 = (g[::2, ::2] * 255).astype(np.uint8)   # texture on a half-size copy, for speed
    for P, R in ((8, 1), (16, 2)):
        lbp = local_binary_pattern(g8, P, R, "uniform")
        hist = np.bincount(lbp.astype(int).ravel(), minlength=P + 2) / lbp.size
        f += list(hist)
    q = (g8 // 8).astype(np.uint8)
    gl = graycomatrix(q, [1, 3], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
    for prop in ("contrast", "homogeneity", "energy", "correlation"):
        f += list(graycoprops(gl, prop).mean(axis=1))
    return np.asarray(f, np.float32)

_local = threading.local()
def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s

def fetch(url, off, n):
    for attempt in range(4):
        try:
            r = session().get(url, headers={"Range": f"bytes={off}-{off + n - 1}"}, timeout=60)
            r.raise_for_status()
            return r.content
        except Exception:
            if attempt == 3:
                raise

def slide_features(name, idx_dir, out_dir, workers=16):
    out = os.path.join(out_dir, name + ".npz")
    if os.path.exists(out):
        return name, "cached"
    os.makedirs(out_dir, exist_ok=True)
    d = np.load(os.path.join(idx_dir, name + ".npz"))
    rc = d["rc"]
    url = f"{BUCKET}/images/{name}.tif"
    with fsspec.open(url, block_size=2 ** 20) as fh:
        tf = tifffile.TiffFile(fh)
        p = tf.pages[LEVEL]
        tw, th = p.tilewidth, p.tilelength
        ntc = -(-p.imagewidth // tw)
        offs, cnts = list(p.dataoffsets), list(p.databytecounts)
        jt = p.jpegtables
    assert tw == 2 * T and th == 2 * T
    need = {}
    for i, (r, c) in enumerate(rc):
        need.setdefault((r // 2, c // 2), []).append(i)
    feats = np.zeros((len(rc), NF), np.float32)
    def work(key):
        tr, tc = key
        k = tr * ntc + tc
        if cnts[k] == 0:
            return key, None
        buf = fetch(url, offs[k], cnts[k])
        img = imagecodecs.jpeg_decode(buf, tables=jt, colorspace="RGB", outcolorspace="RGB")
        res = []
        for i in need[key]:
            r, c = rc[i]
            sub = img[(r % 2) * T:(r % 2 + 1) * T, (c % 2) * T:(c % 2 + 1) * T]
            if sub.shape[:2] != (T, T):
                sub = np.pad(sub, ((0, T - sub.shape[0]), (0, T - sub.shape[1]), (0, 0)), constant_values=255)
            res.append((i, tile_features(sub)))
        return key, res
    with cf.ThreadPoolExecutor(workers) as ex:
        for key, res in ex.map(work, list(need)):
            if res:
                for i, v in res:
                    feats[i] = v
    np.savez_compressed(out, x=feats.astype(np.float16), rc=rc, tumour=d["tumour"], tissue=d["tissue"])
    return name, f"{len(rc)} tiles"

if __name__ == "__main__":
    idx_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(idx_dir, "*.npz")))
    if len(sys.argv) > 3:
        names = [n for n in names if n in sys.argv[3].split(",")]
    with cf.ProcessPoolExecutor(4) as ex:
        futs = {ex.submit(slide_features, n, idx_dir, out_dir, 8): n for n in names}
        for fu in cf.as_completed(futs):
            try:
                print(*fu.result(), flush=True)
            except Exception as e:
                print(futs[fu], "ERROR", repr(e), flush=True)

"""Phikon tile embeddings for CAMELYON16 on the same tile grid as features.py.

Reads the level-2 JPEG tiles (about 1 um per pixel) from the public CC0 AWS bucket by
HTTP range requests, cuts the same 256 x 256 tiles that features.py uses, resizes each
to 224 x 224 (about 1.1 um per pixel, roughly 9x; Phikon was pretrained at 20x), applies
ImageNet normalisation and stores Phikon's CLS embedding (768 numbers). Pixels are not
stored. Runs on CPU in bfloat16.

Usage: python3 -I phikon_features.py MODEL_DIR INDEX_DIR OUT_DIR [names,comma,separated]
INDEX_DIR can be the hand-made feature folder (its .npz files carry rc, tumour, tissue).
"""
import sys, os, glob, time, threading, concurrent.futures as cf
import numpy as np, requests, tifffile, fsspec, imagecodecs, torch
import torch.nn.functional as F
from transformers import ViTModel

BUCKET = os.environ.get("CAMELYON_BUCKET", "https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON16")
LEVEL, T, BATCH = 2, 256, 64
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

_local = threading.local()
def fetch(url, off, n):
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    for attempt in range(5):
        try:
            r = _local.s.get(url, headers={"Range": f"bytes={off}-{off + n - 1}"}, timeout=60)
            r.raise_for_status(); return r.content
        except Exception:
            if attempt == 4: raise
            time.sleep(2 ** attempt)

def embed(model, tiles):
    x = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=224, mode="bilinear", antialias=True, align_corners=False)
    x = (x - MEAN) / STD
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        h = model(pixel_values=x).last_hidden_state[:, 0]
    return h.float().numpy()

def slide(model, name, idx_dir, out_dir, ex):
    out = os.path.join(out_dir, name + ".npz")
    if os.path.exists(out): return "cached"
    d = np.load(os.path.join(idx_dir, name + ".npz")); rc = d["rc"]
    url = f"{BUCKET}/images/{name}.tif"
    with fsspec.open(url, block_size=2 ** 20) as fh:
        p = tifffile.TiffFile(fh).pages[LEVEL]
        tw, ntc = p.tilewidth, -(-p.imagewidth // p.tilewidth)
        offs, cnts, jt = list(p.dataoffsets), list(p.databytecounts), p.jpegtables
    assert tw == 2 * T
    need = {}
    for i, (r, c) in enumerate(rc): need.setdefault((r // 2, c // 2), []).append(i)
    def work(key):
        k = key[0] * ntc + key[1]
        if cnts[k] == 0: return []
        img = imagecodecs.jpeg_decode(fetch(url, offs[k], cnts[k]), tables=jt, colorspace="RGB", outcolorspace="RGB")[..., :3]
        res = []
        for i in need[key]:
            r, c = rc[i]
            sub = img[(r % 2) * T:(r % 2 + 1) * T, (c % 2) * T:(c % 2 + 1) * T]
            if sub.shape[:2] != (T, T):
                sub = np.pad(sub, ((0, T - sub.shape[0]), (0, T - sub.shape[1]), (0, 0)), constant_values=255)
            res.append((i, np.ascontiguousarray(sub)))
        return res
    feats = np.zeros((len(rc), 768), np.float32); done = np.zeros(len(rc), bool)
    keys = list(need); buf_i, buf_t = [], []
    for s in range(0, len(keys), 48):                       # bounded prefetch
        for res in ex.map(work, keys[s:s + 48]):
            for i, t in res:
                buf_i.append(i); buf_t.append(t)
                if len(buf_t) == BATCH:
                    feats[buf_i] = embed(model, buf_t); done[buf_i] = True; buf_i, buf_t = [], []
    if buf_t: feats[buf_i] = embed(model, buf_t); done[buf_i] = True
    np.savez_compressed(out + ".tmp.npz", x=feats.astype(np.float16), rc=rc, tumour=d["tumour"],
                        tissue=d["tissue"], embedded=done)
    os.replace(out + ".tmp.npz", out)
    return f"{len(rc)} tiles, {int((~done).sum())} empty"

if __name__ == "__main__":
    model_dir, idx_dir, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(4)
    model = ViTModel.from_pretrained(model_dir, add_pooling_layer=False, use_safetensors=True).eval()
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(idx_dir, "*.npz")))
    if len(sys.argv) > 4: names = [n for n in names if n in sys.argv[4].split(",")]
    t0 = time.time()
    with cf.ThreadPoolExecutor(8) as ex:
        for j, n in enumerate(names):
            t = time.time()
            try: msg = slide(model, n, idx_dir, out_dir, ex)
            except Exception as e: msg = "ERROR " + repr(e)
            print(j + 1, len(names), n, msg, f"{time.time() - t:.0f}s", f"total {time.time() - t0:.0f}s", flush=True)

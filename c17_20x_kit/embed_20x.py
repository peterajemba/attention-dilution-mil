"""Phikon tile embeddings at about 20x for the 500 labelled CAMELYON17 slides.

Each 1,024-pixel tile is one 512 x 512 JPEG tile at pyramid level 1. It is cut into four
256 x 256 crops, each resized to 224 (about 0.56 um per pixel, close to Phikon's 20x), and the
four class tokens are stored as their mean (x) and elementwise max (xmax). Tiles are read from
the public CC0 CAMELYON17 bucket on AWS by HTTP range requests: no slide is downloaded whole,
and no pixels are kept. Finished slides are skipped, so the run can be stopped and restarted.

Usage: python embed_20x.py [--device auto|mps|cpu] [--slides a,b,...] [--out features]
"""
import sys, os, glob, time, json, argparse, threading, concurrent.futures as cf
import numpy as np, requests, tifffile, fsspec, imagecodecs, torch
import torch.nn.functional as F
from transformers import ViTModel

HERE = os.path.dirname(os.path.abspath(__file__))
BUCKET = "https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON17"
LEVEL, T, BATCH = 1, 512, 64
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_local = threading.local()

def fetch(url, off, n):
    if not hasattr(_local, "s"): _local.s = requests.Session()
    for attempt in range(6):
        try:
            r = _local.s.get(url, headers={"Range": f"bytes={off}-{off + n - 1}"}, timeout=60)
            r.raise_for_status(); return r.content
        except Exception:
            if attempt == 5: raise
            time.sleep(2 ** attempt)

def pick_device(arg):
    if arg != "auto": return arg
    f = os.path.join(HERE, "check_device.json")
    if os.path.exists(f): return json.load(open(f))["use_device"]
    return "cpu"

def load_model(device):
    m = ViTModel.from_pretrained(os.path.join(HERE, "phikon"), add_pooling_layer=False, use_safetensors=True).eval()
    return m.to(device)

def embed(model, tiles, device):
    x = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=224, mode="bilinear", antialias=True, align_corners=False)
    x = ((x - MEAN) / STD).to(device)
    with torch.inference_mode():
        if device == "cpu":
            with torch.autocast("cpu", dtype=torch.bfloat16):   # as in the reference run
                h = model(pixel_values=x).last_hidden_state[:, 0]
        else:
            h = model(pixel_values=x).last_hidden_state[:, 0]
    return h.float().cpu().numpy()

def slide(model, device, name, out_dir, ex, max_tiles=None):
    out = os.path.join(out_dir, name + ".npz") if out_dir else None
    if max_tiles is None and os.path.exists(out): return "cached", 0
    d = np.load(os.path.join(HERE, "data", "index_c17", name + ".npz")); rc = d["rc"]
    if max_tiles: rc = rc[:max_tiles]
    url = f"{BUCKET}/images/{name}.tif"
    with fsspec.open(url, block_size=2 ** 20) as fh:
        p = tifffile.TiffFile(fh).pages[LEVEL]
        tw, ntc = p.tilewidth, -(-p.imagewidth // p.tilewidth)
        offs, cnts, jt = list(p.dataoffsets), list(p.databytecounts), p.jpegtables
    assert tw == T, f"unexpected tile width {tw}"
    need = {(int(r), int(c)): i for i, (r, c) in enumerate(rc)}
    def work(key):
        k = key[0] * ntc + key[1]
        if cnts[k] == 0: return []
        img = imagecodecs.jpeg_decode(fetch(url, offs[k], cnts[k]), tables=jt, colorspace="RGB", outcolorspace="RGB")[..., :3]
        if img.shape[:2] != (T, T):
            img = np.pad(img, ((0, T - img.shape[0]), (0, T - img.shape[1]), (0, 0)), constant_values=255)
        h, i = T // 2, need[key]
        return [(4 * i + q, np.ascontiguousarray(img[(q // 2) * h:(q // 2 + 1) * h, (q % 2) * h:(q % 2 + 1) * h])) for q in range(4)]
    feats = np.zeros((4 * len(rc), 768), np.float32); done = np.zeros(4 * len(rc), bool)
    keys = list(need); bi, bt = [], []
    for s in range(0, len(keys), 48):
        for res in ex.map(work, keys[s:s + 48]):
            for i, t in res:
                bi.append(i); bt.append(t)
                if len(bt) == BATCH:
                    feats[bi] = embed(model, bt, device); done[bi] = True; bi, bt = [], []
    if bt: feats[bi] = embed(model, bt, device); done[bi] = True
    f4 = feats.reshape(len(rc), 4, 768)
    res = dict(x=f4.mean(1).astype(np.float16), xmax=f4.max(1).astype(np.float16), rc=rc,
               tumour=d["tumour"][:len(rc)], tissue=d["tissue"][:len(rc)], embedded=done.reshape(-1, 4).all(1))
    if max_tiles: return res, len(rc)
    np.savez_compressed(out + ".tmp.npz", **res); os.replace(out + ".tmp.npz", out)
    return f"{len(rc)} tiles, {int((~done).sum())} empty crops", len(rc)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto"); ap.add_argument("--slides", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "features"))
    a = ap.parse_args(); device = pick_device(a.device)
    if device == "cpu": torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    os.makedirs(a.out, exist_ok=True)
    model = load_model(device)
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(HERE, "data", "index_c17", "*.npz")))
    if a.slides: names = [n for n in names if n in a.slides.split(",")]
    total = {n: len(np.load(os.path.join(HERE, "data", "index_c17", n + ".npz"))["rc"]) for n in names}
    left = sum(v for n, v in total.items() if not os.path.exists(os.path.join(a.out, n + ".npz")))
    print(f"device {device}; {len(names)} slides; {left:,} tiles left", flush=True)
    t0, nt = time.time(), 0
    with cf.ThreadPoolExecutor(8) as ex:
        for j, n in enumerate(names):
            t = time.time()
            try: msg, k = slide(model, device, n, a.out, ex)
            except Exception as e: msg, k = "ERROR " + repr(e), 0
            nt += k; left -= k
            rate = (time.time() - t0) / nt if nt else 0
            eta = f", about {left * rate / 3600:.1f} h left" if nt else ""
            print(f"{j + 1}/{len(names)} {n}: {msg} ({time.time() - t:.0f}s{eta})", flush=True)
    bad = [n for n in names if not os.path.exists(os.path.join(a.out, n + ".npz"))]
    print("ALL SLIDES DONE" if not bad else f"{len(bad)} slides missing: run the same command again", flush=True)

if __name__ == "__main__":
    main()

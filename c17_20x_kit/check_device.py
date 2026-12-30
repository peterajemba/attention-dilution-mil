"""First step on a new machine. Embeds two slides that were already embedded on the reference
CPU run, compares each tile's class token with the reference (cosine similarity), and times the
run. It picks the Apple GPU (mps) if its tokens match the reference as closely as a second CPU
run would, and otherwise the CPU. It then prints an estimate of the full run's length.
Writes check_device.json, which embed_20x.py reads."""
import os, json, time, glob, concurrent.futures as cf
import numpy as np, torch
import embed_20x as E
HERE = E.HERE
REF = np.load(os.path.join(HERE, "data", "reference_features.npz"))
SLIDES = ["patient_000_node_0", "patient_000_node_4"]
MAX_TILES = 160
total_tiles = sum(len(np.load(p)["rc"]) for p in glob.glob(os.path.join(HERE, "data", "index_c17", "*.npz")))
out = {"total_tiles": total_tiles, "devices": {}}
devices = (["mps"] if torch.backends.mps.is_available() else []) + ["cpu"]
for dev in devices:
    if dev == "cpu": torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    model = E.load_model(dev); cos, n, t0 = [], 0, None
    with cf.ThreadPoolExecutor(8) as ex:
        E.slide(model, dev, SLIDES[0], None, ex, max_tiles=16)          # warm-up
        t0 = time.time()
        for s in SLIDES:
            res, k = E.slide(model, dev, s, None, ex, max_tiles=MAX_TILES); n += k
            a = res["x"].astype(np.float32); b = REF[s][:k].astype(np.float32)
            cos += list((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))
    sec = (time.time() - t0) / n; cos = np.array(cos)
    out["devices"][dev] = dict(seconds_per_tile=float(sec), hours_full_run=float(sec * total_tiles / 3600),
                               cosine_median=float(np.median(cos)), cosine_min=float(cos.min()), tiles=n)
    print(f"{dev}: {sec:.3f} s per tile, about {sec * total_tiles / 3600:.1f} h for all {total_tiles:,} tiles; "
          f"match to reference: median cosine {np.median(cos):.4f}, lowest {cos.min():.4f}", flush=True)
    del model
mps = out["devices"].get("mps")
ok = mps is not None and mps["cosine_median"] >= 0.999 and mps["cosine_min"] >= 0.99
out["use_device"] = "mps" if ok else "cpu"
if mps is not None and not ok: print("The Apple GPU's tokens differ too much from the reference, so the CPU will be used.")
print("Using", out["use_device"], f"- about {out['devices'][out['use_device']]['hours_full_run']:.1f} h for the full run.")
json.dump(out, open(os.path.join(HERE, "check_device.json"), "w"), indent=1)

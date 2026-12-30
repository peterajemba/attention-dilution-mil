"""Packs the small result files (no image data, no tile features) into c17_20x_results.zip,
next to this script, for attaching in the pathology thread."""
import os, glob, zipfile, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); feat = os.path.join(HERE, "features")
stats = {}
for p in sorted(glob.glob(os.path.join(feat, "*.npz"))):
    d = np.load(p); stats[os.path.basename(p)[:-4]] = dict(tiles=int(len(d["rc"])), all_embedded=bool(d["embedded"].all()),
                                                          x_mean=float(d["x"].astype(np.float32).mean()))
json.dump(stats, open(os.path.join(HERE, "feature_check.json"), "w"))
out = os.path.join(HERE, "c17_20x_results.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["check_device.json", "feature_check.json"] + sorted(glob.glob("results/*/*", root_dir=HERE)):
        if os.path.exists(os.path.join(HERE, f)): z.write(os.path.join(HERE, f), f)
print(out, f"{os.path.getsize(out) / 1e6:.1f} MB")

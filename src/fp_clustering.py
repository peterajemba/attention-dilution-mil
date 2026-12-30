"""Do high-scoring tiles on tumour-free test slides cluster in space? For each official test
negative slide, tiles above the pooled 99th percentile of test-negative tile scores (fixed
scorer) are 'false-positive tiles'. We count 8-neighbour pairs among them and compare with
random placement of the same number of tiles over that slide's tissue tiles (permutation).
Usage: python3 -I fp_clustering.py RESULTS_DIR FEAT_DIR REF_CSV [N_PERM]"""
import sys, os, csv, json, numpy as np
res, feat, ref_csv = sys.argv[1:4]; P = int(sys.argv[4]) if len(sys.argv) > 4 else 500
ref = {r["image"][:-4]: r for r in csv.DictReader(open(ref_csv))}
Z = np.load(os.path.join(res, "tile_scores_fixed_scorer.npz"))
neg = sorted(n for n in Z.files if n.startswith("test_") and n in ref and ref[n]["type"] == "normal")
thr = np.quantile(np.concatenate([Z[n] for n in neg]), 0.99)
rng = np.random.default_rng(0)
def pairs(rc, m):
    s = {tuple(x) for x in rc[m]}
    return sum((r + dr, c + dc) in s for r, c in s for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr or dc)) // 2
obs_tot, exp_tot, sig, used, rows = 0, 0.0, 0, 0, []
for n in neg:
    z = Z[n]; rc = np.load(os.path.join(feat, n + ".npz"))["rc"]; m = z > thr; k = int(m.sum())
    if k < 2: continue
    o = pairs(rc, m); null = np.array([pairs(rc, rng.permutation(m)) for _ in range(P)])
    p = (1 + (null >= o).sum()) / (1 + P); used += 1; sig += p < 0.05
    obs_tot += o; exp_tot += null.mean(); rows.append(dict(slide=n, tiles=len(z), fp_tiles=k, pairs=o, expected=float(null.mean()), p=float(p)))
out = dict(threshold=float(thr), slides_with_2plus_fp_tiles=used, test_negatives=len(neg), observed_pairs=obs_tot,
           expected_pairs=exp_tot, ratio=obs_tot / exp_tot if exp_tot else None, slides_p_below_0_05=int(sig), per_slide=rows)
json.dump(out, open(os.path.join(res, "fp_clustering.json"), "w"), indent=1)
print({k: v for k, v in out.items() if k != "per_slide"})

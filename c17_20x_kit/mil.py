"""Attention MIL, max-pool MIL and dual-stream MIL on tile features (JAX).

Trained from slide labels only; the tumour masks are used only to score the
trained models (witness attention mass, lesion size).

Usage: python3 -I mil.py FEAT_DIR REFERENCE_CSV OUT_DIR SEED
"""
import sys, os, csv, json, glob, time
import numpy as np, jax, jax.numpy as jnp, optax

H, D_ATT = 64, 32

def load(feat_dir, ref_csv):
    ref = {r["image"][:-4]: r for r in csv.DictReader(open(ref_csv))}
    bags = {}
    for p in sorted(glob.glob(os.path.join(feat_dir, "*.npz"))):
        n = os.path.basename(p)[:-4]
        d = np.load(p)
        x = d["x"].astype(np.float32)
        bags[n] = dict(x=x, tumour=d["tumour"], y=int(ref[n]["type"] == "tumor"),
                       cls=ref[n]["class"], center=ref[n]["center"], test=n.startswith("test_"))
    return bags

def init(key, d_in, kind):
    ks = jax.random.split(key, 8)
    g = lambda k, s, sc: jax.random.normal(k, s) * sc
    p = dict(W1=g(ks[0], (d_in, H), 1 / np.sqrt(d_in)), b1=jnp.zeros(H),
             c=g(ks[1], (H,), 1 / np.sqrt(H)), b=jnp.zeros(()))
    if kind != "max":
        p.update(V=g(ks[2], (H, D_ATT), 1 / np.sqrt(H)), U=g(ks[3], (H, D_ATT), 1 / np.sqrt(H)),
                 w=g(ks[4], (D_ATT,), 1 / np.sqrt(D_ATT)))
    return p

def forward(p, x, mask, kind, B, temp=1.0):
    """x (n,d) padded, mask (n,) bool. Returns slide logit and per-tile pieces."""
    h = jax.nn.relu(x @ p["W1"] + p["b1"])
    g = h @ p["c"] + p["b"]                       # tile evidence
    out = dict(g=g)
    if kind == "max":
        ell = jnp.max(jnp.where(mask, g, -1e9))
        return ell, out
    w = p["w"]
    if B is not None:                              # exact score range: |s_i| <= B
        w = B * w / (jnp.sum(jnp.abs(w)) + 1e-8)
    s = (jnp.tanh(h @ p["V"]) * jax.nn.sigmoid(h @ p["U"])) @ w
    s = temp * s
    s = jnp.where(mask, s, -1e9)
    a = jax.nn.softmax(s)
    ell_att = jnp.sum(a * g)                       # = c^T z + b for a linear head
    out.update(s=s, a=a)
    if kind == "att":
        return ell_att, out
    ell_max = jnp.max(jnp.where(mask, g, -1e9))
    return 0.5 * (ell_att + ell_max), out          # dual stream (DSMIL-style average)

def pad(x, n):
    m = np.zeros(n, bool); m[:len(x)] = True
    xp = np.zeros((n, x.shape[1]), np.float32); xp[:len(x)] = x
    return xp, m

def bucket(n):
    return int(2 ** np.ceil(np.log2(max(n, 64))))

def train(bags, names, kind, B, seed, epochs=40, lr=1e-3, wd=1e-4, mu=None, sd=None):
    key = jax.random.PRNGKey(seed)
    p = init(key, bags[names[0]]["x"].shape[1], kind)
    opt = optax.adamw(lr, weight_decay=wd)
    st = opt.init(p)
    def loss(p, x, m, y):
        ell, _ = forward(p, x, m, kind, B)
        return optax.sigmoid_binary_cross_entropy(ell, y)
    @jax.jit
    def step(p, st, x, m, y):
        l, gr = jax.value_and_grad(loss)(p, x, m, y)
        up, st = opt.update(gr, st, p)
        return optax.apply_updates(p, up), st, l
    rng = np.random.default_rng(seed)
    data = {n: pad((bags[n]["x"] - mu) / sd, bucket(len(bags[n]["x"]))) for n in names}
    for ep in range(epochs):
        tot = 0.0
        for n in rng.permutation(names):
            xp, m = data[n]
            p, st, l = step(p, st, xp, m, float(bags[n]["y"]))
            tot += float(l)
    return p

def evaluate(p, bags, names, kind, B, mu, sd, temp=1.0):
    rows = []
    f = jax.jit(lambda p, x, m, t: forward(p, x, m, kind, B, t))
    for n in names:
        b = bags[n]
        xp, m = pad((b["x"] - mu) / sd, bucket(len(b["x"])))
        ell, out = f(p, xp, m, temp)
        N = len(b["x"]); wit = b["tumour"] > 0       # witness = tile holding any annotated tumour
        g = np.asarray(out["g"])[:N]
        row = dict(slide=n, y=b["y"], cls=b["cls"], center=b["center"], test=b["test"], N=N,
                   k=int(wit.sum()), k50=int((b["tumour"] > 0.5).sum()), logit=float(ell),
                   g_max=float(g.max()), g_top5=float(np.sort(g)[-5:].mean()),
                   n_g_pos=int((g > 0).sum()))
        if "a" in out:
            a = np.asarray(out["a"])[:N]; s = np.asarray(out["s"])[:N]
            row.update(A_w=float(a[wit].sum()), s_min=float(s.min()), s_max=float(s.max()),
                       n_eff=float(1 / np.sum(a ** 2)))
            if wit.any() and (~wit).any():
                lse = lambda v: float(np.log(np.mean(np.exp(v - v.max()))) + v.max())
                row["delta_lse"] = lse(s[wit]) - lse(s[~wit])
                row["gbar_w"] = float((a[wit] * g[wit]).sum() / a[wit].sum())
                row["gbar_n"] = float((a[~wit] * g[~wit]).sum() / a[~wit].sum())
        rows.append(row)
    return rows

def main():
    feat_dir, ref_csv, out_dir, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    os.makedirs(out_dir, exist_ok=True)
    bags = load(feat_dir, ref_csv)
    test = sorted(n for n in bags if bags[n]["test"])
    trainval = sorted(n for n in bags if not bags[n]["test"])
    rng = np.random.default_rng(1000 + seed)          # train / calibration split, stratified
    cal = []
    for yv in (0, 1):
        grp = [n for n in trainval if bags[n]["y"] == yv]
        cal += list(rng.choice(grp, size=len(grp) // 3, replace=False))
    tr = [n for n in trainval if n not in set(cal)]
    allx = np.concatenate([bags[n]["x"] for n in tr])
    mu, sd = allx.mean(0), allx.std(0) + 1e-6
    configs = [("att", None), ("att", 0.5), ("att", 1.0), ("att", 2.0), ("att", 4.0), ("att", 8.0),
               ("max", None), ("dual", None)]
    allrows = []
    for kind, B in configs:
        t0 = time.time()
        p = train(bags, tr, kind, B, seed, mu=mu, sd=sd)
        for split, names in (("cal", cal), ("test", test), ("train", tr)):
            for r in evaluate(p, bags, names, kind, B, mu, sd):
                r.update(model=kind, B=B if B is not None else "none", seed=seed, split=split)
                allrows.append(r)
        print(kind, B, f"{time.time() - t0:.0f}s", flush=True)
    keys = sorted({k for r in allrows for k in r})
    with open(os.path.join(out_dir, f"mil_seed{seed}.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys); wr.writeheader(); wr.writerows(allrows)

if __name__ == "__main__":
    main()

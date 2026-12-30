"""Simulation of slide-level detection in the sparse Gaussian tile model.

Null slide: N tile statistics X_i ~ N(0,1). Positive slide: k = round(N^(1-beta))
witness tiles shifted by mu = sqrt(2 r log N). Compares pooling rules at a
5% false-positive rate set from null simulations. Writes a CSV of power.
Usage: python3 -I sim_boundary.py OUT.csv N REPS SEED
"""
import sys, numpy as np

def pools(X, mu, logN):
    """X: (reps, N). Returns dict of slide statistics."""
    out = {"mean": X.mean(1), "max": X.max(1)}
    for name, lam in (("att_lam1", 1.0), ("att_lam_sqrtlogN", np.sqrt(logN)), ("att_lam_mu", mu)):
        s = lam * X
        m = s.max(1, keepdims=True)
        w = np.exp(s - m)
        out[name] = (w * X).sum(1) / w.sum(1)
        if name == "att_lam_mu":
            out["lse_lam_mu"] = np.log(w.sum(1)) + m[:, 0]
    # bounded scores, as in tanh / gated attention: s_i = B tanh(X_i), so |s_i| <= B
    t = np.tanh(X)
    for B in (1.0, 2.0, 4.0):
        w = np.exp(B * (t - 1.0))
        out[f"att_bounded_B{int(B)}"] = (w * X).sum(1) / w.sum(1)
    return out

def main():
    out, N, reps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    rng = np.random.default_rng(seed)
    logN = np.log(N)
    betas = np.round(np.arange(0.30, 0.951, 0.05), 3)
    rs = np.round(np.arange(0.05, 1.001, 0.05), 3)
    chunk = max(1, int(2e7 // N))
    rows = []
    for r in rs:
        mu = np.sqrt(2 * r * logN)
        # null distribution for this mu (attention temperature depends on mu)
        null = {}
        for c0 in range(0, reps, chunk):
            X = rng.standard_normal((min(chunk, reps - c0), N)).astype(np.float32)
            for k_, v in pools(X, mu, logN).items():
                null.setdefault(k_, []).append(v)
        thr = {k_: np.quantile(np.concatenate(v), 0.95) for k_, v in null.items()}
        nullv = {k_: np.concatenate(v) for k_, v in null.items()}
        for b in betas:
            k = max(1, int(round(N ** (1 - b))))
            alt = {}
            for c0 in range(0, reps, chunk):
                X = rng.standard_normal((min(chunk, reps - c0), N)).astype(np.float32)
                X[:, :k] += mu
                for k_, v in pools(X, mu, logN).items():
                    alt.setdefault(k_, []).append(v)
            alt = {k_: np.concatenate(v) for k_, v in alt.items()}
            for k_ in alt:
                rows.append((N, b, r, k, k_, float((alt[k_] > thr[k_]).mean())))
            # combined attention(lam=mu) + max, each at 2.5%
            ta = np.quantile(nullv["att_lam_mu"], 0.975); tm = np.quantile(nullv["max"], 0.975)
            rows.append((N, b, r, k, "att_mu_or_max", float(((alt["att_lam_mu"] > ta) | (alt["max"] > tm)).mean())))
        print("r", r, "done", flush=True)
    with open(out, "w") as f:
        f.write("N,beta,r,k,test,power\n")
        for row in rows:
            f.write(",".join(map(str, row)) + "\n")

if __name__ == "__main__":
    main()

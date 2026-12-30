"""Figure: r at 50% power against beta, per pooling rule, with the detection boundary.
Usage: python3 -I fig_sim.py RESULTS_DIR FIG_DIR"""
import sys, os, csv, math
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
res, figd = sys.argv[1], sys.argv[2]
def thr(path):
    rows = list(csv.DictReader(open(path)))
    P = {(r["test"], float(r["beta"]), float(r["r"])): float(r["power"]) for r in rows}
    bs = sorted({float(r["beta"]) for r in rows}); rs = sorted({float(r["r"]) for r in rows})
    tests = sorted({r["test"] for r in rows})
    out = {}
    for t in tests:
        out[t] = [next((r for r in rs if P[(t, b, r)] >= 0.5), np.nan) for b in bs]
    return bs, out
rho = lambda b: 0 if b <= .5 else (b - .5 if b <= .75 else (1 - math.sqrt(1 - b)) ** 2)
fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, N in zip(axs, ("1e3", "1e4", "1e5")):
    bs, T = thr(os.path.join(res, f"sim_N{N}.csv"))
    bb = np.linspace(0.3, 0.95, 200)
    ax.plot(bb, [rho(b) for b in bb], "k--", lw=1, label="information limit rho*(beta)")
    for t, st, lab in (("mean", ":", "mean"), ("max", "-", "max"), ("att_lam_mu", "-", "attention, tuned temperature"),
                       ("lse_lam_mu", "-", "log-sum-exp, tuned"), ("att_bounded_B1", "-", "attention, |s|<=1"),
                       ("att_bounded_B2", "-", "attention, |s|<=2"), ("att_bounded_B4", "-", "attention, |s|<=4")):
        ax.plot(bs, T[t], st, marker="o", ms=3, label=lab)
    ax.set_title(f"N = {N.replace('1e', '10^')} tiles"); ax.set_xlabel("sparsity beta (k = N^(1-beta))")
axs[0].set_ylabel("signal r at 50% power (5% false positives)")
axs[0].set_ylim(0, 1.05); axs[2].legend(fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(figd, "fig_sim_boundary.png"), dpi=150)
print("saved")

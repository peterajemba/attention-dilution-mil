"""TMI figures. Usage: python3 -I make_tmi_figures.py RESULTS_DIR FIG_DIR
Fig. 1: signal r at 50% power against sparsity, three slide sizes (results/sim_N1e*.csv).
Fig. 2: witness share of tissue tiles in CAMELYON16 tumour slides at 20x (results/witness_stats_tile512.csv)."""
import sys, os, csv, math
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})
res, figd = sys.argv[1], sys.argv[2]
rho = lambda b: np.nan if b <= .5 else (b - .5 if b <= .75 else (1 - math.sqrt(1 - b)) ** 2)
def thr(path):
    rows = list(csv.DictReader(open(path)))
    P = {(r["test"], float(r["beta"]), float(r["r"])): float(r["power"]) for r in rows}
    bs = sorted({float(r["beta"]) for r in rows}); rs = sorted({float(r["r"]) for r in rows})
    return bs, {t: [next((r for r in rs if P[(t, b, r)] >= 0.5), np.nan) for b in bs] for t in {r["test"] for r in rows}}
rules = (("mean", dict(ls=":", c="0.5"), "mean"), ("max", dict(ls="-", c="k"), "max"),
         ("att_lam_mu", dict(ls="-", c="tab:blue"), "attention, tuned temperature"),
         ("att_bounded_B1", dict(ls="--", c="tab:red"), r"attention, $|s|\leq 1$"),
         ("att_bounded_B2", dict(ls="--", c="tab:orange"), r"attention, $|s|\leq 2$"),
         ("att_bounded_B4", dict(ls="--", c="tab:green"), r"attention, $|s|\leq 4$"))
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.75), sharey=True)
for ax, N, lab in zip(axs, ("1e3", "1e4", "1e5"), ("$10^3$", "$10^4$", "$10^5$")):
    bs, T = thr(os.path.join(res, f"sim_N{N}.csv"))
    bb = np.linspace(0.5, 0.99, 200)
    ax.plot(bb, [rho(b) for b in bb], color="k", lw=2.2, alpha=0.25, label=r"limit $\rho^*(\beta)$")
    for t, st, l in rules: ax.plot(bs, T[t], marker="o", ms=2.5, lw=1, label=l, **st)
    ax.set_title(f"N = {lab} tiles", fontsize=8); ax.set_xlabel(r"sparsity $\beta$ ($k = N^{1-\beta}$)")
    ax.set_xlim(0.28, 0.97); ax.grid(alpha=0.25, lw=0.5)
axs[0].set_ylabel(r"signal $r$ at 50% power"); axs[0].set_ylim(0, 1.02)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.5, frameon=False)
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(os.path.join(figd, "fig1_sim_boundary.pdf"))
R = list(csv.DictReader(open(os.path.join(res, "witness_stats_tile512.csv"))))
fig, ax = plt.subplots(figsize=(3.4, 2.2))
bins = np.logspace(-4, 0, 33)
for c, col in (("micro", "tab:orange"), ("macro", "tab:blue")):
    v = np.array([float(r["k_any"]) / float(r["N"]) for r in R if r["cls"] == c])
    ax.hist(np.clip(v, 1e-4, 1), bins=bins, alpha=0.6, color=col, label=f"{c} ({len(v)} slides)")
ax.axvline(1 / (1 + math.exp(4)), color="k", ls="--", lw=1)
ax.set_ylim(0, 21); ax.set_xlim(2e-4, 1.2)
ax.text(1 / (1 + math.exp(4)) * 1.15, 18.8, r"$\rho_B$ for $B=2$", fontsize=7)
ax.yaxis.get_major_locator().set_params(integer=True)
ax.set_xscale("log"); ax.set_xlabel(r"witness fraction $\rho$ (log scale)")
ax.set_ylabel("slides"); ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.0))
fig.tight_layout(); fig.savefig(os.path.join(figd, "fig2_witness_share.pdf"))
print("saved")

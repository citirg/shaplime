import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "pdf.fonttype": 42})
C = {"lime": "#e0662a", "ts": "#257de0", "ks": "#1f9e6e", "rand": "#666666"}
LAB = {"lime": "LIME", "ts": "TreeSHAP", "ks": "KernelSHAP", "rand": "Random order"}
MK = {"lime": "s", "ts": "o", "ks": "^", "rand": "x"}
R = {n: json.load(open(f"res_{n}.json")) for n in ["diabetes", "breast_cancer"]}
T = {"diabetes": "Diabetes (GBR, $M=10$)", "breast_cancer": "Breast cancer (RF, $M=30$)"}
OUT = "./"

# Fig 1: attributions for one diabetes instance
e = R["diabetes"]["main"]["example"]; names = R["diabetes"]["names"]
ts, lm = np.array(e["ts"]), np.array(e["lime"]); la = np.array(e["lime_all"])
o = np.argsort(np.abs(ts)); y = np.arange(len(o)); h = 0.38
fig, ax = plt.subplots(figsize=(5.6, 3.1))
ax.barh(y + h/2 + 0.01, ts[o], h, color=C["ts"], label="TreeSHAP ($\\phi_j$)")
ax.barh(y - h/2 - 0.01, la.mean(0)[o], h, color=C["lime"], label="LIME ($\\beta_j$, mean of 20 runs)",
        xerr=la.std(0)[o], error_kw=dict(ecolor="#191919", lw=0.8, capsize=2))
ax.axvline(0, color="#191919", lw=0.8); ax.set_yticks(y); ax.set_yticklabels([names[j] for j in o])
ax.set_xlabel("Attribution (units of the model output)"); ax.grid(axis="y", visible=False); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(OUT + "fig_attribution.pdf"); plt.close(fig)

# Fig 2: stability vs number of samples
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
for ax, n in zip(axs, R):
    s = R[n]["sweep_samples"]
    for k in ["lime", "ks"]:
        xs = sorted(int(v) for v in s[k]); ys = [s[k][str(v)][0] for v in xs]
        ax.plot(xs, ys, color=C[k], marker=MK[k], ms=5, lw=1.8, label=LAB[k])
    ax.axhline(1.0, color=C["ts"], lw=1.2, ls="--", label="TreeSHAP (deterministic)")
    ax.set_xscale("log"); ax.set_xlabel("Number of perturbation samples"); ax.set_title(T[n], fontsize=9); ax.set_ylim(0, 1.05)
axs[0].set_ylabel("Top-5 Jaccard stability"); axs[1].legend(loc="lower right", fontsize=8)
fig.tight_layout(); fig.savefig(OUT + "fig_stability.pdf"); plt.close(fig)

# Fig 3: deletion curves
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7))
for ax, n in zip(axs, R):
    d = R[n]["main"]["deletion"]
    for k in ["ts", "ks", "lime", "rand"]:
        ax.plot(range(len(d[k])), d[k], color=C[k], marker=MK[k], ms=4, lw=1.6, ls="--" if k in ("rand", "ks") else "-", label=LAB[k])
    ax.set_xlabel("Number of top-ranked features removed ($k$)"); ax.set_title(T[n], fontsize=9)
    ax.set_ylabel("Mean $|f(x)-f(x_{\\backslash k})|$")
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=4,fontsize=8)
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig(OUT + "fig_deletion.pdf"); plt.close(fig)
print([round(v,2) for v in ts], [round(v,2) for v in la.mean(0)], names, e["fx"], e["ev"])

"""Fig. 4: mission-level budget (Theorem 2). a) violation rate and mean charged risk against the budget, b) reliability of the predicted step probabilities, c) violation rate against mission time over the parameter sweeps, d) random pursuer layouts S3."""
import json, os
import numpy as np
from scipy.stats import beta
from matplotlib.lines import Line2D
from figstyle import *
from robstyle import rate_axis, SER

R = str(RES) + "/"
def ld(n):
    return json.load(open(R + n)) if os.path.exists(R + n) else {}
q1, q2, q8, q9, q11 = ld("q1_calib_S2.json"), ld("q2_main_S2.json"), ld("q8_calib_ccmpc_S2.json"), ld("q9_frontier_S2.json"), ld("q11_cpo_S2.json")
q10, q19 = ld("q10_S3.json"), ld("q19_S3ded.json")
EPS = [0.01, 0.02, 0.05, 0.1, 0.2]
BC = METH["JCC-AIF"]["c"]; MC = METH["CC-MPC"]["c"]
up1 = lambda k, n: beta.ppf(0.95, k + 1, n - k)

fig, A = panel_grid(2, 2, **LAYOUT)
axs = [A[0, 1], A[0, 0], A[1, 0], A[1, 1]]      # reliability, budget, sweeps, S3

# a) reliability of the predicted step probabilities of the charged events
pz = np.concatenate([np.array(r["pz"]).reshape(-1, 2) for v in q1.values() for r in v["res"] if len(r["pz"])])
edges = np.array([1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0])
xs, ys, lo, hi = [], [], [], []
for a, b in zip(edges[:-1], edges[1:]):
    m = (pz[:, 0] >= a) & (pz[:, 0] < b); n = int(m.sum()); k = int(pz[m, 1].sum())
    if n < 50:
        continue
    xs.append(pz[m, 0].mean()); ys.append(max(k / n, 1e-7))
    lo.append(max(0 if k == 0 else beta.ppf(0.025, k, n - k + 1), 1e-7)); hi.append(beta.ppf(0.975, k + 1, n - k))
xs, ys, lo, hi = map(np.array, (xs, ys, lo, hi))
ax = axs[0]
ax.plot([1e-5, 1], [1e-5, 1], color="k", lw=0.9, ls="--", label="empirical = predicted")
ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="o", ms=3.6, color=BC, mfc=BC, mew=0.8, elinewidth=0.8, capsize=1.8,
            label="JCC-AIF, five budgets pooled")
leg(ax, None, loc="lower right")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-5, 1); ax.set_ylim(1e-5, 1)
ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1]); ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
ax.set_xlabel("predicted step probability", labelpad=1); ax.set_ylabel("empirical frequency", labelpad=1)
panel_label(ax, "b)")

# b) violation rate and expected charged risk relative to the budget
def series(src, pref):
    out = []
    for e in EPS:
        key = f"{pref}_eps{e}"
        if key in src and src[key]["res"]:
            rr = src[key]["res"]; n = len(rr); k = int(sum(r["violated"] for r in rr)); c = np.array([r["spent"] for r in rr])
            out.append((e, n, k, k / n, up1(k, n), c.mean()))
    return np.array(out)
J = series(q1, "mcc")
cc = dict(q8)
if "ccmpc" in q2:
    cc["ccmpc_eps0.05"] = q2["ccmpc"]
M = series(cc, "ccmpc")
ax = axs[1]
ax.axhline(1.0, color="k", lw=0.8, ls=":")
ax.errorbar(J[:, 0] * 0.97, J[:, 3] / J[:, 0], yerr=[np.zeros(len(J)), (J[:, 4] - J[:, 3]) / J[:, 0]], fmt="o", ms=3.8,
            color=BC, mfc=BC, elinewidth=0.8, capsize=1.8, label="violation rate, JCC-AIF")
ax.plot(J[:, 0], J[:, 5] / J[:, 0], color=BC, lw=1.2, ls="--", marker="s", ms=3.2, mfc="white", label=r"mean charged risk $\mathbb{E}[C_T]$")
ax.errorbar(M[:, 0] * 1.03, M[:, 3] / M[:, 0], yerr=[np.zeros(len(M)), (M[:, 4] - M[:, 3]) / M[:, 0]], fmt="^", ms=3.8,
            color=MC, mfc="white", elinewidth=0.8, capsize=1.8, label="violation rate, CC-MPC")
ax.set_xscale("log"); ax.set_xlim(0.008, 0.25); ax.set_ylim(-0.04, 1.52)
ax.set_xticks(EPS); ax.set_xticklabels(["0.01", "0.02", "0.05", "0.1", "0.2"])
ax.set_xlabel(r"budget $\epsilon$", labelpad=1); ax.set_ylabel(r"value relative to the budget $\epsilon$", labelpad=1)
leg(ax, None, loc="upper right", handlelength=1.8)
panel_label(ax, "a)")

# c) violation rate against mission time over the parameter sweeps (S2)
def stats(rr):
    n = len(rr); k = int(sum(r["violated"] for r in rr)); t = np.array([r["time"] for r in rr])
    return dict(n=n, k=k, v=k / n, ub=up1(k, n), mean=t.mean())
pts = []
for e in EPS:
    if f"mcc_eps{e}" in q1: pts.append(("JCC-AIF", q1[f"mcc_eps{e}"]["res"]))
for e in [0.01, 0.02, 0.1, 0.2]:
    if f"ccmpc_eps{e}" in q8: pts.append(("CC-MPC", q8[f"ccmpc_eps{e}"]["res"]))
if "ccmpc" in q2: pts.append(("CC-MPC", q2["ccmpc"]["res"]))
for key, m in [("lagr", "L-AIF"), ("soft10", "Soft-AIF"), ("soft50", "Soft-AIF"), ("ce1", "CE-CZ"), ("ce2", "CE-CZ"), ("cbf1", "CBF"),
               ("pcbf1", "P-CBF"), ("pc", "PC-CC")]:
    if key in q2 and q2[key]["res"]: pts.append((m, q2[key]["res"]))
for key, v in q9.items():
    m = {"soft": "Soft-AIF", "ce": "CE-CZ", "pcbf": "P-CBF", "cbf": "CBF", "lagr": "L-AIF", "pc": "PC-CC"}[key.split("_")[0]]
    if v["res"]: pts.append((m, v["res"]))
if "cpo" in q11: pts.append(("CPO", q11["cpo"]["res"]))
ORDER = ["JCC-AIF", "CC-MPC", "L-AIF", "PC-CC", "Soft-AIF", "P-CBF", "CBF", "CE-CZ", "CPO"]
ax = axs[2]
HC = []
for m in ORDER:
    P = sorted([stats(rr) for mm, rr in pts if mm == m], key=lambda z: z["mean"])
    if not P:
        continue
    st = METH[m]
    x = [p["mean"] for p in P]; y = [100 * p["v"] for p in P]
    ax.plot(x, y, ls=st["ls"] if len(P) > 1 else "none", marker=st["mk"], ms=5.5 if m == "CPO" else 3.6, color=st["c"],
            mfc=st["c"] if m in ("JCC-AIF", "CPO") else "white", mew=0.8, lw=1.4 if m == "JCC-AIF" else 1.0,
            zorder=5 if m == "JCC-AIF" else 3)
    HC.append(Line2D([], [], ls=st["ls"] if len(P) > 1 else "none", marker=st["mk"], ms=5.5 if m == "CPO" else 3.6, color=st["c"],
                     mfc=st["c"] if m in ("JCC-AIF", "CPO") else "white", mew=0.8, lw=1.4 if m == "JCC-AIF" else 1.0, label=m))
rate_axis(ax, 40, 10)
ax.set_xlim(608, 850); ax.set_xticks([650, 700, 750, 800, 850])
ax.set_xlabel("mean mission time (s)", labelpad=1); ax.set_ylabel("violation rate (%)", labelpad=1)
leg(ax, HC, loc="upper right", ncol=2, handlelength=1.8, columnspacing=0.8)
panel_label(ax, "c)")

# d) random pursuer layouts S3
NS = [2, 4, 6, 8]
def s3res(key, n):
    if key in ("mcc", "lagr") and f"{key}_n{n}" in q19:
        return q19[f"{key}_n{n}"]["res"]
    rr = list(q10.get(f"{key}_n{n}", {}).get("res", []))
    if f"{key}_n{n}" in q19:
        rr += q19[f"{key}_n{n}"]["res"]
    return rr
ax = axs[3]
summ = {}
for key, m in [("mcc", "JCC-AIF"), ("lagr", "L-AIF"), ("soft10", "Soft-AIF"), ("pcbf1", "P-CBF"), ("ce1", "CE-CZ")]:
    rr = [s3res(key, n) for n in NS]
    st = METH[m]
    y = [100 * np.mean([x["violated"] for x in r]) for r in rr]
    summ[key] = (np.round(y, 1).tolist(), [len(r) for r in rr])
    ax.plot(NS, y, color=st["c"], ls=st["ls"], marker=st["mk"], ms=3.6, lw=1.4 if key == "mcc" else 1.0,
            mfc=st["c"] if key == "mcc" else "white", mew=0.8, zorder=5 if key == "mcc" else 4)
for key in ("soft50", "ce2"):                       # safest S2 settings of the two tuned baselines
    rr = [s3res(key, n) for n in NS]
    lab, c, mk, ls = SER[key]
    y = [100 * np.mean([x["violated"] for x in r]) for r in rr]
    summ[key] = (np.round(y, 1).tolist(), [len(r) for r in rr])
    ax.plot(NS, y, color=c, ls=ls, marker=mk, ms=3.6, lw=1.0, mfc="white", mew=0.8, zorder=4)
rate_axis(ax, 28, 5)
ax.set_xticks(NS); ax.set_xlim(1.6, 8.4)
HD = [mline(m, m) for m in ["JCC-AIF", "L-AIF"]] + [mline("Soft-AIF", r"Soft-AIF ($\lambda$=10)")]
HD += [mline(dict(c=SER["soft50"][1], ls=SER["soft50"][3], mk=SER["soft50"][2]), r"Soft-AIF ($\lambda$=50)", filled=False)]
HD += [mline("P-CBF", "P-CBF"), mline("CE-CZ", "CE-CZ (1 km)", filled=False)]
HD += [mline(dict(c=SER["ce2"][1], ls=SER["ce2"][3], mk=SER["ce2"][2]), "CE-CZ (2 km)", filled=False)]
leg(ax, HD, loc="upper left", ncol=2, handlelength=1.8, columnspacing=0.8)
ax.set_xlabel(r"number of pursuers $n_P$", labelpad=1); ax.set_ylabel("violation rate (%)", labelpad=1)
panel_label(ax, "d)")
savefig(fig, "fig_budget")
print("J", np.round(J, 4)); print("M", np.round(M, 4)); print(summ)

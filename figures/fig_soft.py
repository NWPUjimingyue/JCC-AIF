"""Fig. 3: soft safety preferences in S1 (Lemma 2 and Theorem 1). a) one mission with eta = 16, b) precision required for a safe choice at the binding steps, c) violation rate against the epistemic precision, d) violation rate against the close-range bearing noise."""
import json, os, pickle
import numpy as np
from matplotlib.lines import Line2D
from figstyle import *
from robstyle import SER, rate_axis
import ccaif as C

R = str(RES) + "/"
runs = pickle.load(open(R + "show/fig_s1_10007.pkl", "rb"))
s1 = C.scenario_S1(); T1 = s1.threats[0]; th = runs["JCC-AIF"]["thetas"][0]
STY = {k: dict(lab=v[0], c=v[1], mk=v[2], ls=v[3]) for k, v in SER.items()}
STY["soft10"]["lab"] = r"Soft-AIF ($\lambda$=10)"; STY["soft50"]["lab"] = r"Soft-AIF ($\lambda$=50)"
STY["softeta"]["lab"] = r"Soft-AIF ($\lambda$=10$\eta$)"; STY["ce2"]["lab"] = "CE-CZ (2 km)"

fig, A = panel_grid(2, 2, **LAYOUT)
summ = {}
hst = lambda k: Line2D([], [], color=STY[k]["c"], ls=STY[k]["ls"], marker=STY[k]["mk"], ms=3.6, mfc=STY[k]["c"] if k == "mcc" else "white",
                       mew=0.8, lw=1.4 if k == "mcc" else 1.0, label=STY[k]["lab"])

# a) one S1 mission with eta = 16: JCC-AIF and Soft-AIF (lambda = 10)
lgS = runs["Soft-AIF"]["log"]; XS = np.array(lgS["x"]); dS = np.asarray(lgS["r1c"])
KS = np.where(dS >= 2e-3)[0]            # steps of Soft-AIF with a charge of at least 0.002
kmax = int(KS[np.argmax(dS[KS])])
SC = STY["soft10"]["c"]
ax = A[0, 0]
lgJ = runs["JCC-AIF"]["log"]
bx, by = C.ez_boundary(th, T1, lgS["psi"][kmax])
bcz(ax, bx, by)
pursuer(ax, th[:2])
for nm, key in [("Soft-AIF", "soft10"), ("JCC-AIF", "mcc")]:
    r = runs[nm]; X = np.array(r["log"]["x"]); st = STY[key]
    ax.plot(X[:, 0], X[:, 1], color=st["c"], ls="-" if key == "mcc" else "--", lw=1.4 if key == "mcc" else 1.1, zorder=3 if key == "mcc" else 2)
    Lk = np.array([l[0] for l in r["log"]["locks"]])
    summ[("locks", nm)] = [int(Lk.sum())]
ax.plot(XS[KS + 1, 0], XS[KS + 1, 1], ls="none", marker="o", ms=3.4, mfc=SC, mec="k", mew=0.4, zorder=7)
rotor(ax, XS[kmax, 0], XS[kmax, 1], SC, ms=10.5, zorder=9)      # Soft-AIF at its largest charged step
XJ = np.array(lgJ["x"]); PJ = np.asarray(lgJ["psi"])
for k in along(XJ, [0.18, 0.42, 0.55, 0.95]):
    rotor(ax, XJ[k, 0], XJ[k, 1], METH["JCC-AIF"]["c"], ms=10.5)
from matplotlib.patches import Circle
ax.plot(0, 0, marker="s", color="k", ms=3.5); ax.add_patch(Circle(s1.goal, C.GOAL_R, fc="none", ec="k", lw=0.8))
fit_equal(ax, (-2, 52), (-11.5, 27.5))
leg(ax, [Line2D([], [], color=METH["JCC-AIF"]["c"], lw=1.4, label="JCC-AIF"),
         Line2D([], [], color=SC, ls="--", lw=1.1, label=r"Soft-AIF ($\lambda$=10)"),
         Line2D([], [], color=EZ_C, lw=1.0, label="true BCZ"),
         Line2D([], [], ls="none", marker="o", ms=3.4, mfc=SC, mec="k", mew=0.4, label="charged step")],
    loc="upper center", ncol=2)
ax.set_xlabel(r"$x$ (km)", labelpad=1); ax.set_ylabel(r"$y$ (km)", labelpad=1)
panel_label(ax, "a)")


# b) precision that soft selection needs for a safe choice at the binding steps of 30 S1 missions (eta = 4)
from scipy.optimize import curve_fit
dz = np.load(R + "soft_threshold_S1.npz")
sg = dz["sigma_deg"]; lam = np.where(np.isfinite(dz["lam"]), dz["lam"], np.nan)
P = {q: np.nanpercentile(lam, q, 0) for q in (10, 25, 50, 75, 90)}
law = lambda s, a, lb, c: a * np.log1p(np.exp(lb) / s ** 2) + c          # form of Eq. (19)
(pa, plb, pc), _ = curve_fit(law, sg, P[50], p0=(5.0, 0.0, 2.0))
ss = np.geomspace(sg.min(), sg.max(), 200)
ax = A[0, 1]
ax.plot(ss, law(ss, pa, plb, pc), color="k", lw=1.9, zorder=2, label="form of Theorem 1")
ax.plot(sg, P[50], color=METH["JCC-AIF"]["c"], lw=1.0, marker="o", ms=3.0, mfc="white", mew=0.8, zorder=4, label="median")
ax.plot(sg, P[25], color=METH["JCC-AIF"]["c"], lw=0.8, ls="--", zorder=3, label="25th and 75th percentiles")
ax.plot(sg, P[75], color=METH["JCC-AIF"]["c"], lw=0.8, ls="--", zorder=3)
ax.plot(sg, P[10], color=METH["JCC-AIF"]["c"], lw=0.8, ls=":", zorder=3, label="10th and 90th percentiles")
ax.plot(sg, P[90], color=METH["JCC-AIF"]["c"], lw=0.8, ls=":", zorder=3)
for key, lv in [("soft10", 10.0), ("soft50", 50.0)]:
    ax.axhline(lv, color=STY[key]["c"], lw=1.0, ls=STY[key]["ls"], zorder=1)
    ax.text(7.6, lv + 2.0, rf"$\lambda={lv:.0f}$", color="k", fontsize=8, ha="left", va="bottom")
ax.set_xscale("log"); ax.set_xlim(8.5, 0.045); ax.set_ylim(0, 165)
ax.set_xticks([5, 2, 1, 0.5, 0.2, 0.1, 0.05]); ax.set_xticklabels(["5", "2", "1", "0.5", "0.2", "0.1", "0.05"])
ax.minorticks_off()
ax.set_xlabel(r"close-range bearing noise $\sigma_{\beta,\mathrm{cr}}$ (deg)", labelpad=1)
ax.set_ylabel(r"required precision $\lambda^{\mathrm{s}}$", labelpad=1)
leg(ax, None, loc="upper left")
panel_label(ax, "b)")
summ[("fit", "a, exp(lb), c, slope per e-fold")] = [round(pa, 2), round(float(np.exp(plb)), 3), round(pc, 2), round(2 * pa, 2)]
for lv in (10, 50):
    summ[("share above", lv)] = np.round(np.nanmean(lam > lv, 0)[[13, 10, 6, 3]], 3).tolist()   # sigma = 1, 0.5, 0.2, 0.1 deg
summ[("binding steps", "")] = [int(lam.shape[0])]

# c) violation rate against the epistemic precision in S1 (300 missions per point)
d = json.load(open(R + "q3_eta_S1.json"))
etas = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]; xs = np.arange(len(etas))
ax = A[1, 0]
for j, key in enumerate(["mcc", "lagr", "soft10", "softeta"]):
    st = STY[key]; V, lo, hi = [], [], []
    for e in etas:
        rr = d[f"{key}_eta{e}"]["res"]; n = len(rr); k = int(sum(r["violated"] for r in rr))
        a, b = clopper_pearson(k, n); V.append(100 * k / n); lo.append(100 * a); hi.append(100 * b)
    V, lo, hi = map(np.array, (V, lo, hi)); off = (j - 1.5) * 0.09
    ax.vlines(xs + off, lo, hi, color=st["c"], lw=0.7)
    ax.plot(xs + off, V, color=st["c"], ls=st["ls"], marker=st["mk"], ms=3.6, lw=1.4 if key == "mcc" else 1.0,
            mfc=st["c"] if key == "mcc" else "white", mew=0.8, zorder=4)
    summ[("eta", key)] = V.round(1).tolist()
ax.axhline(5, color="k", lw=0.7, ls=":")
ax.set_xticks(xs); ax.set_xticklabels(["0", "1", "2", "4", "8", "16"]); ax.set_xlim(-0.4, 5.4)
ax.set_ylim(-0.5, 10.5); ax.set_xlabel(r"epistemic precision $\eta$", labelpad=1); ax.set_ylabel("violation rate (%)", labelpad=1)
leg(ax, [hst(k) for k in ["mcc", "lagr", "soft10", "softeta"]], loc="upper left")
panel_label(ax, "c)")

# d) violation rate against the close-range bearing noise in S1 (eta = 4, 150 missions per point), no retuning
d1 = json.load(open(R + "q7_robust_S1.json"))
keys = ["nom", "sb0.5", "sb0.2", "sb0.1"]
ax = A[1, 1]
for key in ["mcc", "lagr", "soft10", "soft50", "softeta", "ce2"]:
    st = STY[key]; ys = []
    for kk in keys:
        rr = d1.get(f"{key}_{kk}", {}).get("res", [])
        ys.append(100 * np.mean([r["violated"] for r in rr]) if rr else np.nan)
    ax.plot(range(len(keys)), ys, color=st["c"], ls=st["ls"], marker=st["mk"], ms=3.6, lw=1.4 if key == "mcc" else 1.0,
            mfc=st["c"] if key == "mcc" else "white", mew=0.8, zorder=5 if key == "mcc" else 4)
    summ[("sb", key)] = np.round(ys, 1).tolist()
rate_axis(ax, 55, 10)
ax.set_xticks(range(len(keys))); ax.set_xticklabels(["1", "0.5", "0.2", "0.1"]); ax.set_xlim(-0.25, len(keys) - 0.75)
ax.set_xlabel(r"close-range bearing noise $\sigma_{\beta,\mathrm{cr}}$ (deg)", labelpad=1); ax.set_ylabel("violation rate (%)", labelpad=1)
leg(ax, [hst(k) for k in ["mcc", "lagr", "soft10", "soft50", "softeta", "ce2"]], loc="upper left")
panel_label(ax, "d)")

savefig(fig, "fig_soft")
for k, v in summ.items():
    print(k, v)

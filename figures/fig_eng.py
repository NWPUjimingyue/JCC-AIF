"""Fig. 6: engineering validation in S2. (a), b) engineering closed loop with active pursuers; (c), d) ArduPilot SITL flights."""
import sys, json, pickle
import numpy as np
from matplotlib.patches import Patch, Circle
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import Affine2D
from figstyle import *
import ccaif as C

SEED = 70033
run = pickle.load(open(f"{RES}/show/hifi_show_{SEED}.pkl", "rb"))["JCC-AIF"]
mc = json.load(open(str(RES / "q6_hifi.json")))
s2 = C.scenario_S2()
L = run["log"]; t = np.array(L["t"]); X = np.array(L["x"]); PSI = np.array(L["psi"]); TH = np.array(L["thetas"])
BC = METH["JCC-AIF"]["c"]

fig, A = panel_grid(2, 2, **dict(LAYOUT, hsp=0.76, bottom=0.76))

# a) flown path, true BCZs at the closest approach, final position beliefs
ax = A[0, 0]
for j, th in enumerate(s2.threats):
    cj = TH[j][:2][None] + th.vel[None] * t[:, None] - th.mu * TH[j][2] * np.stack([np.cos(PSI), np.sin(PSI)], 1)
    k = int(np.argmin(np.linalg.norm(X - cj, axis=1)))
    bx, by = C.ez_boundary(TH[j], th, PSI[k], t=t[k])
    bcz(ax, bx, by)
    p = TH[j][:2] + th.vel * t[k]
    pursuer(ax, p, r"$\mathrm{P}_%d$" % (j + 1))
    if np.linalg.norm(th.vel) > 0:
        tr = TH[j][:2][None] + th.vel[None] * np.array([0.0, t[-1]])[:, None]
        ax.annotate("", xy=tr[1], xytext=tr[0], arrowprops=dict(arrowstyle="->", lw=0.8, color="0.3", ls="--"))
tb, mb, Pb = L["bel"][-1][0], L["bel"][-1][1], L["bel"][-1][2]
for j, th in enumerate(s2.threats):
    cov_ellipse(ax, mb[j][:2] + th.vel * tb, Pb[j][:2, :2], 2.0, fill=False, ec=BEL_C, lw=0.7, zorder=5)
ax.plot(X[:, 0], X[:, 1], color=BC, lw=1.4, zorder=4)
for k in along(X, [0.14, 0.34, 0.54, 0.74, 0.92]):
    rotor(ax, X[k, 0], X[k, 1], BC, ms=10.0)
ax.plot(0, 0, marker="s", color="k", ms=4); ax.add_patch(Circle(s2.goal, C.GOAL_R, fc="none", ec="k", lw=0.8))
w = np.array(L["wmean"]); wd = w / np.linalg.norm(w)
ax.annotate("", xy=(52 + 6 * wd[0], 4 + 6 * wd[1]), xytext=(52, 4), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="0.15"))
ax.text(55.5, 5, "wind", fontsize=8, ha="left", va="center")
fit_equal(ax, (-3, 66), (-29.5, 24))
leg(ax, [Line2D([], [], color=BC, lw=1.4, label="JCC-AIF"), Line2D([], [], color=EZ_C, lw=1.0, label="true BCZ"),
         Line2D([], [], color=BEL_C, lw=0.7, label=r"$2\sigma$ belief")], loc="upper left", ncol=3, handlelength=1.6, columnspacing=0.8)
ax.set_xlabel(r"$x$ (km)", labelpad=1); ax.set_ylabel(r"$y$ (km)", labelpad=1)
panel_label(ax, "a)")


# b) BCZ entries, pursuit starts and captures per planner
ax = A[0, 1]
from robstyle import SER
BLAB = {"mcc": "JCC-AIF", "ccmpc": "CC-MPC", "lagr": "L-AIF", "soft10": r"Soft-AIF $\lambda$=10", "soft50": r"Soft-AIF $\lambda$=50",
        "pcbf1": "P-CBF", "cbf1": "CBF", "ce1": "CE-CZ 1 km", "ce2": "CE-CZ 2 km"}
BCOL = {"mcc": METH["JCC-AIF"]["c"], "ccmpc": METH["CC-MPC"]["c"], "lagr": METH["L-AIF"]["c"], "soft10": METH["Soft-AIF"]["c"],
        "soft50": SER["soft50"][1], "pcbf1": METH["P-CBF"]["c"], "cbf1": METH["CBF"]["c"], "ce1": METH["CE-CZ"]["c"], "ce2": SER["ce2"][1]}
KK = ["mcc", "ccmpc", "lagr", "soft10", "soft50", "pcbf1", "cbf1", "ce1", "ce2"]; NM = [BLAB[k] for k in KK]
S = {}
wd_ = 0.26
OUT = [dict(fc="#0072BD"), dict(fc="#D95319", hatch="////"), dict(fc="#6E6E6E", hatch="xxxx")]
for i, key in enumerate(KK):
    rr = mc[key]["res"]; N = len(rr); c = BCOL[key]
    vals = [sum(r["entered"] for r in rr), sum(r["launches"] > 0 for r in rr), sum(r["hits"] > 0 for r in rr)]
    S[key] = vals + [N, np.median([r["time"] for r in rr])]
    for j, (k, kw) in enumerate(zip(vals, OUT)):
        v = 100 * k / N; lo, hi = clopper_pearson(int(k), N)
        ax.bar(i + (j - 1) * wd_, v, wd_, ec="k", lw=0.5, **kw)
        ax.errorbar(i + (j - 1) * wd_, v, yerr=[[v - 100 * lo], [100 * hi - v]], color="k", lw=0.5, capsize=1.0)
ax.axhline(5, color="k", lw=0.8, ls=":")
ax.set_xticks(range(len(NM))); ax.set_xticklabels(NM, rotation=30, ha="right", rotation_mode="anchor", fontsize=8)
ax.set_ylabel("missions (%)", labelpad=1); ax.set_xlim(-0.6, len(NM) - 0.4); ax.set_ylim(0, 27)
ax._grid_axis = "y"
leg(ax, [Patch(ec="k", lw=0.5, label=l, **kw) for l, kw in zip(["BCZ entry", "pursuit start", "capture"], OUT)], loc="upper left", handlelength=1.6)
panel_label(ax, "b)")


import glob, os
from matplotlib.patches import Circle
R = str(RES / "sitl") + "/"
SEED = 80000
res = {}
for f in sorted(glob.glob(R + "sitl_res*.json")):
    for k, v in json.load(open(f)).items():
        res.setdefault(k, []).extend(v)
NM = [("mcc", "JCC-AIF"), ("ccmpc", "CC-MPC"), ("soft10", "Soft-AIF"), ("ce1", "CE-CZ")]
LAB = {"mcc": "JCC-AIF", "ccmpc": "CC-MPC", "soft10": r"Soft-AIF ($\lambda$=10)", "ce1": "CE-CZ (1 km)"}
shows = {k: pickle.load(open(R + f"sitl_show_{k}_{SEED}.pkl", "rb")) for k, _ in NM if os.path.exists(R + f"sitl_show_{k}_{SEED}.pkl")}

# c) true SITL trajectories in one mission
ax = A[1, 0]
ref = shows["mcc"]["log"]; TH = np.array(ref["thetas"]); Xr = ref["x"]; Pr = np.array(ref["psi"]); tr = np.array(ref["t"])
for j, th in enumerate(s2.threats):
    cj = TH[j][:2][None] + th.vel[None] * tr[:, None] - th.mu * TH[j][2] * np.stack([np.cos(Pr), np.sin(Pr)], 1)
    k = int(np.argmin(np.linalg.norm(Xr - cj, axis=1)))
    bx, by = C.ez_boundary(TH[j], th, Pr[k], t=tr[k])
    bcz(ax, bx, by)
    p = TH[j][:2] + th.vel * tr[k]
    pursuer(ax, p, r"$\mathrm{P}_%d$" % (j + 1))
for key, nm in NM[::-1]:
    if key not in shows:
        continue
    L = shows[key]["log"]; X = L["x"]; st = METH[nm]
    ax.plot(X[:, 0], X[:, 1], color=st["c"], ls=st["ls"] if key != "mcc" else "-", lw=1.4 if key == "mcc" else 1.1,
            zorder=4 if key == "mcc" else 3, label=LAB[key])
    ins = np.array(L["inside"])
    if ins.any():
        ax.plot(X[ins, 0], X[ins, 1], ls="none", marker="o", mfc="none", mec=EZ_C, ms=3.5, mew=0.8, zorder=7)
for key, nm in NM:
    if key not in shows:
        continue
    Xs = shows[key]["log"]["x"]
    fr = {"mcc": [0.2, 0.45, 0.7, 0.9], "ccmpc": [0.44], "soft10": [0.62], "ce1": [0.42]}[key]
    for k in along(Xs, fr):
        rotor(ax, Xs[k, 0], Xs[k, 1], METH[nm]["c"], ms=10.0 if key == "mcc" else 9.0)
ax.plot(0, 0, marker="s", color="k", ms=4)
from matplotlib.patches import Circle
ax.add_patch(Circle(s2.goal, C.GOAL_R, fc="none", ec="k", lw=0.8))
fit_equal(ax, (-8.5, 74.5), (-19.5, 49))
leg(ax, [Line2D([], [], color=METH[n]["c"], ls=METH[n]["ls"] if k != "mcc" else "-", lw=1.4 if k == "mcc" else 1.1, label=LAB[k]) for k, n in NM]
    + [Line2D([], [], color=EZ_C, lw=1.0, label="true BCZ")],
    loc="upper left", ncol=2, handlelength=1.8, columnspacing=0.8)
ax.set_xlabel(r"$x$ (km)", labelpad=1); ax.set_ylabel(r"$y$ (km)", labelpad=1)
panel_label(ax, "c)")

# d) charged risk of every mission along the flown path
ax = A[1, 1]
summ2 = {}
rng_j = np.random.default_rng(1)
NMD = [("mcc", "JCC-AIF"), ("ccmpc", "CC-MPC"), ("soft10", r"Soft-AIF $\lambda$=10"), ("soft50", r"Soft-AIF $\lambda$=50"),
       ("ce1", "CE-CZ 1 km"), ("ce2", "CE-CZ 2 km")]
SDS = {"mcc": METH["JCC-AIF"], "ccmpc": METH["CC-MPC"], "soft10": METH["Soft-AIF"], "ce1": METH["CE-CZ"],
       "soft50": dict(c=SER["soft50"][1], mk=SER["soft50"][2]), "ce2": dict(c=SER["ce2"][1], mk=SER["ce2"][2])}
for i, (key, nm) in enumerate(NMD):
    rr = res.get(key, []); N = len(rr)
    if N == 0:
        continue
    c = np.array([max(r["spent"], 1e-3) for r in rr]); ent = np.array([r["entered"] for r in rr])
    st = SDS[key]
    bp = ax.boxplot([c], positions=[i], widths=0.5, whis=(5, 95), patch_artist=True,
                    flierprops=dict(marker="+", ms=4, mec="k", mew=0.6, ls="none"),
                    medianprops=dict(color=EZ_C, lw=1.1), boxprops=dict(fc="white", ec="k", lw=0.8),
                    whiskerprops=dict(color="k", lw=0.7, ls="--"), capprops=dict(color="k", lw=0.8))
    if ent.any():
        ax.plot(np.full(int(ent.sum()), i), c[ent], ls="none", marker="o", ms=5.5, mfc="none", mec=EZ_C, mew=1.0, zorder=4)
    ax.text(i, 2.8, "%.0f%%" % (100 * np.mean(c > 0.05)), ha="center", va="center", fontsize=8)
    e = int(ent.sum()); lo, hi = clopper_pearson(e, N)
    summ2[key] = dict(N=N, entries=e, rate=100 * e / N, hi=100 * hi, succ=float(np.mean([r["success"] for r in rr])),
                     t_med=float(np.median([r["time"] for r in rr])), t_q=np.percentile([r["time"] for r in rr], [25, 75]).round(0).tolist(),
                     spent_mean=float(np.mean([r["spent"] for r in rr])), spent_med=float(np.median([r["spent"] for r in rr])),
                     over_eps=float(np.mean([r["spent"] > 0.05 for r in rr])), od=float(np.mean([r["overdraft"] > 0 for r in rr])),
                     lat=float(np.median([r["latency"] for r in rr])), mm=float(np.median([r["min_margin"] for r in rr])),
                     mm_min=float(np.min([r["min_margin"] for r in rr])), Rerr=float(np.mean([r["R_err"] for r in rr])),
                     perr=float(np.mean([r["pos_err"] for r in rr])), S=float(np.mean([r["scale"] for r in rr])))
ax.axhline(0.05, color="k", lw=0.8, ls="--")
ax.set_yscale("log"); ax.set_ylim(1e-3, 14)
ax.text(0.5 * (len(NMD) - 1), 6.8, r"share of missions with $C_T>\epsilon$", ha="center", va="center", fontsize=8)
ax.set_xticks(range(len(NMD))); ax.set_xticklabels([n for _, n in NMD], rotation=30, ha="right", rotation_mode="anchor", fontsize=8)
ax.set_xlim(-0.6, len(NMD) - 0.4); ax.set_ylabel(r"charged risk $C_T$", labelpad=1)
ax._grid_axis = "y"
ax.text(-0.42, 0.058, r"$\epsilon$", ha="left", va="bottom", fontsize=8)
panel_label(ax, "d)")

savefig(fig, "fig_eng")
for k, v in summ2.items():
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})

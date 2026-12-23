"""Fig. 5: boundary seeking (Theorem 3 and Corollary 1). a) S2 transit, b) one-step subproblem in S1, c) slack against the resolution, d) margin standard deviation on the binding steps of 100 S1 missions."""
import os, pickle
import numpy as np
from scipy.special import ndtri
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from figstyle import *
import ccaif as C

R = str(RES) + "/"
runs = pickle.load(open(R + "show/fig_s2_20061.pkl", "rb"))
s2 = C.scenario_S2()
NAMES = ["JCC-AIF", "Soft-AIF", "CE-CZ"]
TH = runs["JCC-AIF"]["thetas"]



fig, A = panel_grid(2, 2, **LAYOUT)

# a) S2 transit
ax = A[0, 0]
LJ = runs["JCC-AIF"]["log"]; XJ = np.array(LJ["x"]); PJ = np.array(LJ["psi"])
for j, th in enumerate(s2.threats):
    tt_ = np.arange(len(XJ)) * C.DT
    cj = TH[j][:2][None] + th.vel[None] * tt_[:, None] - th.mu * TH[j][2] * np.stack([np.cos(PJ), np.sin(PJ)], 1)
    kst = int(np.argmin(np.linalg.norm(XJ - cj, axis=1))); t_mid = kst * C.DT
    bx, by = C.ez_boundary(TH[j], th, PJ[kst], t=t_mid)
    bcz(ax, bx, by)
    p = TH[j][:2] + th.vel * t_mid
    pursuer(ax, p, r"$\mathrm{P}_%d$" % (j + 1))
    if np.linalg.norm(th.vel) > 0:
        tr = TH[j][:2][None] + th.vel[None] * (np.array([0, s2.T_max]) * C.DT)[:, None]
        ax.annotate("", xy=tr[1], xytext=tr[0], arrowprops=dict(arrowstyle="->", lw=0.8, color="0.35", ls="--"))
for j in range(len(s2.threats)):
    m = LJ["m"][-1][j]; P = LJ["P"][-1][j]
    cov_ellipse(ax, m[:2] + s2.threats[j].vel * (len(XJ) - 1) * C.DT, P[:2, :2], 2.0, fill=False, ec=BEL_C, lw=0.6)
for nm in NAMES[::-1]:
    r = runs[{"CE-CZ": "CE-EZ"}.get(nm, nm)]; X = np.array(r["log"]["x"]); st = METH[nm]   # stored runs keep the original key "CE-EZ"
    ax.plot(X[:, 0], X[:, 1], color=st["c"], ls=st["ls"], lw=1.4 if nm == "JCC-AIF" else 1.1, zorder=4 if nm == "JCC-AIF" else 3, label=nm)
    V = np.array([False] + list(r["log"]["viol"]))
    if V.any():
        ax.plot(X[V, 0], X[V, 1], ls="none", marker="o", mfc="none", mec=EZ_C, ms=4, mew=0.9, zorder=7)
for nm, fr in [("JCC-AIF", [0.2, 0.47, 0.72]), ("Soft-AIF", [0.4]), ("CE-CZ", [0.66])]:
    X = np.array(runs[{"CE-CZ": "CE-EZ"}.get(nm, nm)]["log"]["x"])
    for k in along(X, fr):
        rotor(ax, X[k, 0], X[k, 1], METH[nm]["c"], ms=10.0 if nm == "JCC-AIF" else 9.0)
ax.plot(0, 0, marker="s", color="k", ms=4); ax.add_patch(Circle(s2.goal, C.GOAL_R, fc="none", ec="k", lw=0.8))
fit_equal(ax, (-3, 66), (-19, 34))
leg(ax, [Line2D([], [], color=METH[nm]["c"], ls=METH[nm]["ls"], lw=1.4 if nm == "JCC-AIF" else 1.1, label=nm) for nm in NAMES]
    + [Line2D([], [], color=EZ_C, lw=1.0, label="true BCZ"),
       Line2D([], [], color=BEL_C, lw=0.6, label=r"$2\sigma$ position belief"),
       Line2D([], [], ls="none", marker="o", mfc="none", mec=EZ_C, ms=4, mew=0.9, label="BCZ entry")],
    loc="upper center", ncol=3, handlelength=1.8, columnspacing=0.8)
ax.set_xlabel(r"$x$ (km)", labelpad=1); ax.set_ylabel(r"$y$ (km)", labelpad=1)
panel_label(ax, "a)")


# b) one-step subproblem: clearance against margin std, 61 headings, three risk levels
T3 = pickle.load(open(R + "thm3_check.pkl", "rb"))
ax = A[0, 1]; HB = []
for dl, mk, col, lsd in [(1e-2, "o", "#6E6E6E", (0, (4, 1.5))), (1e-3, "s", "#0072BD", (0, (6, 1.5, 1.5, 1.5))), (1e-4, "^", "#000000", "-")]:
    rr = [r for r in T3 if r["grid"] == "fine" and r["delta"] == dl]
    sv = np.array([r["s"] for r in rr]); gv = np.array([r["gbar"] for r in rr]); okc = np.array([r["improving_nb"] for r in rr])
    ax.plot(sv[okc], gv[okc], ls="none", marker=mk, ms=2.4, mfc="none", mec=col, mew=0.55)
    ax.plot(sv[~okc], gv[~okc], ls="none", marker="x", ms=3.2, color=EZ_C, mew=0.8, zorder=5)
    xx = np.linspace(0, 1.86, 10); z = float(ndtri(1 - dl))
    ax.plot(xx, z * xx, color=col, lw=0.9, ls=lsd)
    HB.append(Line2D([], [], color=col, lw=0.9, ls=lsd, marker=mk, ms=3.0, mfc="none", mew=0.6, label=r"$z_\delta s_j$, $\delta=10^{%d}$" % round(np.log10(dl))))
ax.set_xlim(-0.04, 1.86); ax.set_ylim(-0.2, 7.2)
ax.set_xlabel(r"margin std $s_j(\xi^{\mathrm{o}})$ (km)", labelpad=1); ax.set_ylabel(r"clearance $\bar g_j(\xi^{\mathrm{o}})$ (km)", labelpad=1)
HB.append(Line2D([], [], ls="none", marker="x", ms=3.2, color=EZ_C, mew=0.8, label="no improving neighbor"))
leg(ax, HB, loc="upper left", handlelength=2.0)
panel_label(ax, "b)")

# c) slack against the resolution of the heading set
ax = A[1, 0]
for grid, mk, col, lab in [("coarse", "s", "#6E6E6E", "5 headings"), ("fine", "o", METH["JCC-AIF"]["c"], "61 headings")]:
    rr = [r for r in T3 if r["grid"] == grid]
    ok = np.array([r["improving_nb"] for r in rr])
    sl = np.maximum(np.array([r["slack"] for r in rr]), 1e-4); el = np.array([r["ell"] for r in rr])
    ax.plot(el[ok], sl[ok], ls="none", marker=mk, ms=2.4, mfc="none", mec=col, mew=0.55, label=lab)
    ax.plot(el[~ok], sl[~ok], ls="none", marker="x", ms=3.2, color=EZ_C, mew=0.8, zorder=5)
xx = np.array([1e-3, 10]); ax.plot(xx, xx, color="k", lw=0.8, ls="--", label=r"$m_k=\ell_k$")
ax.plot([], [], ls="none", marker="x", ms=3.2, color=EZ_C, mew=0.8, label="no improving neighbor")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.004, 5); ax.set_ylim(6e-5, 1.2e3); ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
leg(ax, None, loc="upper left", ncol=2, handlelength=1.8, columnspacing=0.8)
ax.set_xlabel(r"resolution $\ell_k$ (km)", labelpad=1); ax.set_ylabel(r"slack $m_k(\xi^{\mathrm{o}})$ (km)", labelpad=1)
panel_label(ax, "c)")
# d) closed loop: margin std on binding steps against the smallest eigenvalue of the information matrix (Corollary 1)
ax = A[1, 1]
Dp = pickle.load(open(R + "show/boundary_logs_P.pkl", "rb"))
SW, MU = 0.05, 0.5; CJ = 1 + (1 + MU) ** 2
pts = []
for d in Dp:
    K = min(len(d["P"]), len(d["S1"]), len(d["binding"]))
    for k in range(K):
        if d["binding"][k] and np.isfinite(d["S1"][k]):
            pts.append((np.linalg.eigvalsh(np.linalg.inv(d["P"][k])).min(), d["S1"][k], k * C.DT))
pts = np.array(pts)
TG = [(0, 400, "o", "#6E6E6E", r"$t<400$ s"), (400, 800, "s", "#0072BD", r"$400\leq t<800$ s"), (800, 1e9, "^", "#000000", r"$t\geq800$ s")]
HD = []
for t0, t1, mk, col, lab in TG:
    m = (pts[:, 2] >= t0) & (pts[:, 2] < t1)
    ax.plot(pts[m, 0], pts[m, 1], ls="none", marker=mk, ms=2.8, mfc="none", mec=col, mew=0.6, zorder=3)
    HD.append(Line2D([], [], ls="none", marker=mk, ms=3.4, mfc="none", mec=col, mew=0.7, label=lab))
ll = np.logspace(-1.2, 2.3, 200)
ax.plot(ll, np.sqrt(SW ** 2 + CJ / ll), color="k", lw=1.1, ls="--", zorder=4)
HD.append(Line2D([], [], color="k", lw=1.1, ls="--", label=r"bound on $s_j$"))
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.06, 200); ax.set_ylim(0.02, 6)
ax.set_xlabel(r"least parameter information ${\underline{J}}_{\,j,k}$ (km$^{-2}$)", labelpad=1)
ax.set_ylabel(r"margin std $s_j(\xi^{\mathrm{o}})$ (km)", labelpad=1)
leg(ax, HD, loc="lower left", handlelength=1.8)
panel_label(ax, "d)")
print("binding steps", len(pts), "max s/bound", round(float((pts[:, 1] / np.sqrt(SW ** 2 + CJ / pts[:, 0])).max()), 3))
savefig(fig, "fig_bnd")
for nm, r in runs.items():
    print(nm, r["violated"], r["time"], round(r["cert_chain"], 4))

"""Fig. 1: half-space bound under the belief, and chained accounting of the segment events."""
import numpy as np
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from figstyle import *
from scipy.stats import multivariate_normal
from scipy.special import ndtri

fig, A = panel_grid(1, 2, **dict(LAYOUT, h=2.15, top=0.62, bottom=0.3))
axs = A[0]
for ax in axs:
    ax.set_aspect("equal", adjustable="datalim")
    ax.tick_params(labelleft=False, labelbottom=False, left=False, bottom=False, top=False, right=False)
    for s in ax.spines.values():
        s.set_linewidth(0.6); s.set_color("0.25")
BC = METH["JCC-AIF"]["c"]; OC = METH["Soft-AIF"]["c"]


def hatch_line(ax, P0, P1, side, n=26, L=0.09, **kw):
    """Draw a boundary line with short hatch ticks on the forbidden side (engineering wall symbol)."""
    ax.plot([P0[0], P1[0]], [P0[1], P1[1]], **kw)
    d = (P1 - P0) / np.linalg.norm(P1 - P0)
    for u in np.linspace(0.02, 0.98, n):
        q = P0 + u * (P1 - P0)
        e = q + L * (side * 0.8 - d * 0.6)
        ax.plot([q[0], e[0]], [q[1], e[1]], color=kw.get("color", "k"), lw=0.45)


# ---------------- a) half-space bound under the belief ----------------
ax = axs[0]
p = np.array([0.0, 0.0]); mR, sR, sp, r, mu = 1.0, 0.18, 0.15, 0.25, 0.6
hk = np.array([1.0, 0.0])                      # heading of the segment
cm = p - mu * mR * hk                          # posterior-mean BCZ centre
z = ndtri(1 - 0.005)
rng = np.random.default_rng(3)
t = np.linspace(0, 2 * np.pi, 300)
for _ in range(8):
    pp = rng.normal(0, sp, 2); RR = rng.normal(mR, sR); cc = pp - mu * RR * hk
    ax.plot(cc[0] + (RR + r) * np.cos(t), cc[1] + (RR + r) * np.sin(t), color=EZ_C, lw=0.6)
ax.plot(cm[0] + (mR + r) * np.cos(t), cm[1] + (mR + r) * np.sin(t), color=EZ_C, lw=1.2, ls="--")


def srad(aa):
    c3 = mu * (aa @ hk) - 1
    return np.sqrt(sp ** 2 + c3 ** 2 * sR ** 2)


rad = np.array([mR + r + z * srad(np.array([np.cos(u), np.sin(u)])) for u in t])
ax.plot(cm[0] + rad * np.cos(t), cm[1] + rad * np.sin(t), color=BC, lw=1.3)
# end point on the tightened boundary, turn point one step back along the heading
ang = np.deg2rad(-62)
a = np.array([np.cos(ang), np.sin(ang)])
x1 = cm + (mR + r + z * srad(a)) * a
x0 = x1 - 0.95 * hk
tp = cm + (mR + r) * a; tv = np.array([-a[1], a[0]])
hatch_line(ax, tp - 1.9 * tv, tp + 1.9 * tv, side=-a, color="k", lw=0.9)
ax.annotate("", xy=x1, xytext=tp, arrowprops=dict(arrowstyle="<->", lw=0.7, color="k", shrinkA=0, shrinkB=2))
ax.annotate("", xy=cm + 0.55 * a, xytext=cm, arrowprops=dict(arrowstyle="-|>", lw=0.8, color="k"))
ax.text(*(cm + 0.42 * a + 0.13 * tv), r"$\boldsymbol{a}$", fontsize=8, ha="center", va="center")
mid = 0.5 * (tp + x1)
ax.text(mid[0] + 0.42 * tv[0] + 0.12, mid[1] + 0.42 * tv[1] - 0.12, r"$z_{\delta}s_j$", fontsize=8, ha="left", va="center",
        zorder=7, bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none"))
ax.annotate("", xy=x1, xytext=x0, arrowprops=dict(arrowstyle="-|>", lw=1.0, color=BC, shrinkA=6.0, shrinkB=2.5))
rotor(ax, x0[0], x0[1], BC, ms=11.0, zorder=7)       # UAV at the turn point, heading along the segment
ax.plot(*x1, marker="o", ms=4.2, color=BC, mec="k", mew=0.4, zorder=6)
for q, lab, kw in [(x0 + np.array([-0.24, -0.02]), r"$\boldsymbol{x}_k$", dict(ha="right", va="center")),
                   (x1 + np.array([0.12, -0.05]), r"$\boldsymbol{x}_{k+1}$", dict(ha="left", va="center"))]:
    ax.text(*q, lab, fontsize=8, color=BC, zorder=7, bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none"), **kw)
ax.plot(*p, marker="^", color="k", ms=5.5)
ax.text(p[0] + 0.16, p[1] + 0.02, r"$\hat{\boldsymbol{p}}_j$", fontsize=8, ha="left", va="center")
ax.plot(*cm, marker="x", color=EZ_C, ms=5, mew=1.1)
ax.text(cm[0] - 0.08, cm[1] + 0.1, r"$\hat{\boldsymbol{c}}_j$", fontsize=8, color=EZ_C, ha="right")
ax.set_xlim(-2.9, 2.2); ax.set_ylim(-2.2, 2.1)
handles = [Line2D([], [], color=EZ_C, lw=0.6, label=r"BCZ samples, $\boldsymbol{\theta}_j\sim b_k$"),
           Line2D([], [], color=EZ_C, lw=1.2, ls="--", label="posterior-mean BCZ"),
           Line2D([], [], color=BC, lw=1.3, label=r"tightened boundary"),
           Line2D([], [], color="k", lw=0.9, label=r"half-space boundary $g_j=0$")]
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=2, handlelength=2.0, columnspacing=1.0, frameon=True, fontsize=8)
panel_label(ax, "a)")

# ---------------- b) chained accounting in the plane of the BCZ centre ----------------
ax = axs[1]
Sc = np.array([[0.10, 0.02], [0.02, 0.06]]); mc = np.array([0.0, 0.0])
X, Y = np.meshgrid(np.linspace(-2.6, 2.6, 700), np.linspace(-1.45, 1.45, 400))
G = np.dstack([X, Y])
pdf = multivariate_normal(mc, Sc).pdf(G)
ax.contour(X, Y, pdf, levels=np.max(pdf) * np.array([0.05, 0.2, 0.5, 0.8]), colors="0.2", linewidths=0.55)
ak = np.array([np.cos(np.deg2rad(-80)), np.sin(np.deg2rad(-80))]); bk = 0.62
a1 = np.array([np.cos(np.deg2rad(-68)), np.sin(np.deg2rad(-68))]); bT = 0.70; b1 = 0.50
Ok = (G @ ak) >= bk; T1 = (G @ a1) >= bT; O1 = (G @ a1) >= b1
ax.contourf(X, Y, Ok.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
ax.contourf(X, Y, (T1 & ~Ok).astype(float), levels=[0.5, 1.5], colors=[OC])
ax.contourf(X, Y, (O1 & ~T1 & ~Ok).astype(float), levels=[0.5, 1.5], colors=[BC])
ax.contour(X, Y, (G @ ak) - bk, levels=[0], colors="k", linewidths=0.9, linestyles="--")
ax.contour(X, Y, (G @ a1) - bT, levels=[0], colors="k", linewidths=0.9, linestyles=":")
ax.contour(X, Y, (G @ a1) - b1, levels=[0], colors="k", linewidths=0.9)
ax.text(0.03, 0.96, r"belief of $\boldsymbol{c}_j$", fontsize=8, ha="left", va="top", transform=ax.transAxes)
ax.annotate(r"$\mathcal{O}_{k+1}\setminus(\mathcal{T}_{k+1}\cup\mathcal{O}_k)$", xy=(1.0, -0.12), xytext=(0.45, 0.6), fontsize=8,
            arrowprops=dict(arrowstyle="-", lw=0.6, color="k", connectionstyle="angle,angleA=0,angleB=90,rad=0"), ha="center", va="bottom")
ax.annotate(r"$\mathcal{T}_{k+1}\setminus\mathcal{O}_k$", xy=(1.17, -0.38), xytext=(0.5, -1.05), fontsize=8,
            arrowprops=dict(arrowstyle="-", lw=0.6, color="k", connectionstyle="angle,angleA=0,angleB=90,rad=0"), ha="center", va="top",
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
handles = [Line2D([], [], color="k", lw=0.9, ls="--", label=r"$\partial\mathcal{O}_k$"),
           Line2D([], [], color="k", lw=0.9, ls=":", label=r"$\partial\mathcal{T}_{k+1}$"),
           Line2D([], [], color="k", lw=0.9, label=r"$\partial\mathcal{O}_{k+1}$"),
           Patch(fc="white", ec="k", lw=0.5, hatch="////", label="charged before"),
           Patch(fc=OC, ec="k", lw=0.5, label="new, turn point"),
           Patch(fc=BC, ec="k", lw=0.5, label="new, end point")]
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=3, handlelength=2.0, columnspacing=1.0, frameon=True, fontsize=8)
ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.35)
panel_label(ax, "b)")
savefig(fig, "fig_concept", grid=False)

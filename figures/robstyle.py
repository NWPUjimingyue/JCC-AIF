"""Shared series styles and compressed violation-rate axis for the robustness and stress figures."""
import numpy as np
from figstyle import METH

SER = {
    "mcc":     ("JCC-AIF",                     METH["JCC-AIF"]["c"], "o", "-"),
    "ccmpc":   ("CC-MPC",                      METH["CC-MPC"]["c"], "^", "-."),
    "lagr":    ("L-AIF",                       METH["L-AIF"]["c"], "d", (0, (5, 1.5))),
    "soft10":  (r"Soft-AIF $\lambda$=10",       METH["Soft-AIF"]["c"], "s", "--"),
    "soft50":  (r"Soft-AIF $\lambda$=50",       "#A2142F", "v", ":"),
    "softeta": (r"Soft-AIF $\lambda$=10$\eta$", "#B8860B", "D", "-."),
    "ce1":     ("CE-CZ 1 km",                  "#000000", "P", (0, (3, 1))),
    "ce2":     ("CE-CZ 2 km",                  "#6E6E6E", "X", "--"),
    "pcbf1":   ("P-CBF",                       METH["P-CBF"]["c"], "<", (0, (3, 1, 1, 1, 1, 1))),
    "mccinfl": (r"JCC-AIF, prior std$\times$1.5", "k", "s", "-"),
    "mcck16":  (r"JCC-AIF, $\hat\kappa$=1.6",   "k", "h", "-"),
}


def rate_axis(ax, top, step=None):
    """Linear violation-rate axis with the budget line at 5 %."""
    step = step or (10 if top > 25 else 5)
    ax.set_ylim(-0.025 * top, top)
    ax.set_yticks(np.arange(0, top + 1e-9, step))
    ax.axhline(5, color="k", lw=0.7, ls=":", zorder=1)


def dot(ax, x, v, lo, hi, key, filled=None, ms=3.8, zorder=4):
    lab, c, mk, ls = SER[key]
    f = (key == "mcc") if filled is None else filled
    ax.vlines(x, lo, hi, color=c, lw=0.7, zorder=zorder - 1)
    ax.plot(x, v, ls="none", marker=mk, ms=ms, color=c, mfc=c if f else "white", mec=c, mew=0.8, zorder=zorder)


def handle(key, line=True):
    from matplotlib.lines import Line2D
    lab, c, mk, ls = SER[key]
    return Line2D([], [], color=c, ls=ls if line else "none", marker=mk, ms=3.8, mfc=c if key == "mcc" else "white", mew=0.8, lw=0.9, label=lab)

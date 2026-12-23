"""Shared figure style: vector PDF, Times-compatible STIX fonts, fixed method colours."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import sys as _sys
import os as _os
from pathlib import Path as _Path
RES = _Path(__file__).resolve().parents[1] / "results"
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "sim"))

COLW = 252.0 / 72.27      # single-column width (in)
TEXTW = 6.5               # AIAA journal text width (in)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "0.15",
    "axes.labelpad": 2.0,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.8, "ytick.major.size": 2.8,
    "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
    "lines.linewidth": 1.15,
    "lines.markersize": 3.8,
    "patch.linewidth": 0.6,
    "hatch.linewidth": 0.45,
    "legend.frameon": True, "legend.framealpha": 1.0, "legend.edgecolor": "0.15", "legend.facecolor": "white",
    "legend.fancybox": False, "legend.borderpad": 0.4, "legend.handlelength": 2.2,
    "legend.handletextpad": 0.5, "legend.labelspacing": 0.28, "legend.borderaxespad": 0.5, "legend.columnspacing": 1.0,
    "axes.grid": False,
    "axes.axisbelow": True,
    "errorbar.capsize": 1.8,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
    "figure.dpi": 150,
    "figure.subplot.left": 0.065, "figure.subplot.right": 0.988,
    "figure.subplot.bottom": 0.16, "figure.subplot.top": 0.9,
})

# fixed categorical order (validated palette); secondary encoding via line style / marker
METH = {
    "JCC-AIF":  dict(c="#0072BD", ls="-",  mk="o"),
    "L-AIF":    dict(c="#4DBEEE", ls=(0, (5, 1.5)), mk="d"),
    "Soft-AIF": dict(c="#D95319", ls="--", mk="s"),
    "CC-MPC":   dict(c="#7E2F8E", ls="-.", mk="^"),
    "PC-CC":    dict(c="#C51B7D", ls=":",  mk="D"),
    "CBF":      dict(c="#5B3219", ls=(0, (5, 1, 1, 1)), mk="v"),
    "P-CBF":    dict(c="#A0522D", ls=(0, (3, 1, 1, 1, 1, 1)), mk="<"),
    "CE-CZ":    dict(c="#000000", ls=(0, (3, 1)), mk="P"),
    "CPO":      dict(c="#6E6E6E", ls=(0, (1, 1)), mk="*"),
}
EZ_C = "#D40000"       # true capture zone
BEL_C = "0.35"         # belief elements
INK = "#0b0b0b"; INK2 = "#52514e"


def cov_ellipse(ax, mean, cov, nsig=2.0, **kw):
    w, v = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    e = Ellipse(mean, 2 * nsig * np.sqrt(w[1]), 2 * nsig * np.sqrt(w[0]), angle=ang, **kw)
    ax.add_patch(e)
    return e


def panel_grid(nrows, ncols, h, w=None, left=0.42, right=0.06, top=0.2, bottom=0.4, wsp=0.5, hsp=0.45, width=None):
    """Equal-size panels on a fixed canvas (inches); returns fig and a 2-D array of axes."""
    width = TEXTW if width is None else width
    if w is None:
        w = (width - left - right - (ncols - 1) * wsp) / ncols
    H = top + nrows * h + (nrows - 1) * hsp + bottom
    fig = plt.figure(figsize=(width, H))
    axs = np.empty((nrows, ncols), dtype=object)
    for r in range(nrows):
        for c in range(ncols):
            x0 = left + c * (w + wsp); y0 = H - top - (r + 1) * h - r * hsp
            axs[r, c] = fig.add_axes([x0 / width, y0 / H, w / width, h / H])
    return fig, axs


def panel_label(ax, s, x=None, y=None, **kw):
    """Subfigure label "(a)" centred below the panel, placed in savefig once the layout is final."""
    ax._plabel = s
def _place_panel_labels(fig, gap_pt=3.0):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        s = getattr(ax, "_plabel", None)
        if s is None:
            continue
        bb = ax.get_tightbbox(r).transformed(fig.transFigure.inverted())
        pos = ax.get_position()
        y = bb.y0 - gap_pt / 72.0 / fig.get_size_inches()[1]
        lab = s[1:-1] + ")" if s.startswith("(") and s.endswith(")") else s   # AIAA style a), b), ...
        fig.text(0.5 * (pos.x0 + pos.x1), y, lab, ha="center", va="top", fontsize=9)
def _grid(fig):
    for ax in fig.axes:
        if ax.get_label() == "<colorbar>" or getattr(ax, "_nogrid", False):
            continue
        ax.grid(True, which="major", axis=getattr(ax, "_grid_axis", "both"), ls="-", lw=0.4, color="0.86")
        ax.set_axisbelow(True)
def fit_equal(ax, xlim, ylim):
    """Equal data aspect without cutting: widen the shorter range to the box ratio of the axes."""
    pos = ax.get_position(); W, H = ax.figure.get_size_inches()
    box = (pos.width * W) / (pos.height * H)
    (x0, x1), (y0, y1) = xlim, ylim
    dx, dy = x1 - x0, y1 - y0
    if dx / dy < box:
        e = 0.5 * (dy * box - dx); x0, x1 = x0 - e, x1 + e
    else:
        e = 0.5 * (dx / box - dy); y0, y1 = y0 - e, y1 + e
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal", adjustable="box")
def clopper_pearson(k, n, alpha=0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return lo, hi


CHECK = None      # optional layout check hook, set by the plotting kernel


def savefig(fig, name, full=True, grid=True):
    """full=True saves the exact figure canvas (needed when a 3-D axes overhangs the canvas)."""
    import os
    from matplotlib.transforms import Bbox
    if grid:
        _grid(fig)
    _place_panel_labels(fig)
    kw = dict(bbox_inches=Bbox([[0, 0], list(fig.get_size_inches())])) if full else {}
    out = str(_Path(__file__).resolve().parents[1] / "figures_out")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name + ".pdf"), **kw)
    fig.savefig(os.path.join(out, name + ".png"), dpi=200, **kw)
    if CHECK is not None:
        CHECK(fig, name)
    plt.close(fig)
# One layout for every multi-panel figure of the paper: identical panel size, margins and spacing.
LAYOUT = dict(h=1.74, left=0.52, right=0.08, wsp=0.62, hsp=0.7, top=0.1, bottom=0.55)


def top_legend(fig, handles, ncol, labels=None):
    """Shared legend in the top band of the figure, one style for all figures; drops columns until it fits."""
    h0, l0 = list(handles), (None if labels is None else list(labels))
    while True:
        n = len(h0); nr = -(-n // ncol)
        hs, ls_ = h0, l0
        if nr > 1:                  # fill the rows in reading order
            order = [r * ncol + c for c in range(ncol) for r in range(nr) if r * ncol + c < n]
            hs = [h0[i] for i in order]
            ls_ = None if l0 is None else [l0[i] for i in order]
        kw = dict(handles=hs) if ls_ is None else dict(handles=hs, labels=ls_)
        leg = fig.legend(**kw, handler_map=HANDLERS, loc="upper center", bbox_to_anchor=(0.5, 0.998), ncol=ncol, frameon=False,
                         edgecolor="0.3", fancybox=False, borderpad=0.35, handlelength=2.0, columnspacing=1.0, fontsize=8)
        fig.canvas.draw()
        if leg.get_window_extent(fig.canvas.get_renderer()).width <= 0.985 * fig.bbox.width or ncol == 1:
            return leg
        leg.remove(); ncol -= 1


# ---------------------------------------------------------------- UAV glyph for the navigation maps
from matplotlib.path import Path as _MPath
from matplotlib.markers import MarkerStyle as _MS
from matplotlib.lines import Line2D as _L2D

# top view of a fixed-wing UAV, nose along +x (fuselage, swept main wing, tailplane)
_UAV_UP = [(1.00, 0.0), (0.80, 0.085), (0.30, 0.09), (0.02, 0.92), (-0.13, 0.92), (-0.10, 0.09),
           (-0.66, 0.065), (-0.80, 0.33), (-0.93, 0.33), (-0.88, 0.055), (-1.0, 0.03)]
_UAV_V = _UAV_UP + [(x, -y) for (x, y) in reversed(_UAV_UP[1:])] + [_UAV_UP[0]]
UAV_PATH = _MPath(_UAV_V, [_MPath.MOVETO] + [_MPath.LINETO] * (len(_UAV_V) - 2) + [_MPath.CLOSEPOLY])


def uav(ax, x, y, psi, color, ms=8.5, zorder=8, mew=0.45):
    """UAV glyph at (x, y) pointing along the heading psi (rad); needs an equal-aspect axes."""
    m = _MS(UAV_PATH).rotated(rad=float(psi))
    ax.plot([x], [y], marker=m, ms=ms, mfc=color, mec="k", mew=mew, ls="none", zorder=zorder)


def uav_handle(color, label="UAV and its heading", ms=7.0):
    return _L2D([], [], marker=_MS(UAV_PATH), ms=ms, mfc=color, mec="k", mew=0.45, ls="none", label=label)


def along(X, fracs):
    """Indices of a path at the given fractions of its arc length."""
    X = np.asarray(X)[:, :2]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
    return [int(np.searchsorted(s, f * s[-1])) for f in fracs]


def heading_at(X, k, lag=3):
    X = np.asarray(X)[:, :2]; a = max(k - lag, 0); b = min(k + lag, len(X) - 1)
    d = X[b] - X[a]
    return float(np.arctan2(d[1], d[0]))


# ---------------------------------------------------------------- quadrotor glyph (top view) for the kinematic maps
from matplotlib.patches import Circle as _Circle
def _rect(p, q, w):
    p, q = np.asarray(p, float), np.asarray(q, float); d = q - p; n = np.array([-d[1], d[0]]) / np.hypot(*d) * w / 2
    return [tuple(p + n), tuple(q + n), tuple(q - n), tuple(p - n), tuple(p + n)]
_RA, _RR = 0.62, 0.36                     # arm reach and rotor radius (unit square)
_EXT = _RA + _RR
def _closed(pts):
    return _MPath(pts, [_MPath.MOVETO] + [_MPath.LINETO] * (len(pts) - 2) + [_MPath.CLOSEPOLY])
_PAD = _closed([(_EXT, _EXT), (_EXT, _EXT), (_EXT, _EXT), (_EXT, _EXT)])      # fixes the common scale of both layers
_ROT = _MPath.make_compound_path(*[_MPath.circle((sx * _RA, sy * _RA), _RR) for sx in (-1, 1) for sy in (-1, 1)], _PAD)
_BODY = _MPath.make_compound_path(_closed(_rect((-_RA, -_RA), (_RA, _RA), 0.13)), _closed(_rect((-_RA, _RA), (_RA, -_RA), 0.13)),
                                  _MPath.circle((0, 0), 0.24), _PAD)


def rotor(ax, x, y, color, ms=10.0, zorder=8):
    """Quadrotor symbol (top view) at (x, y): rotor discs outlined, arms and hub filled."""
    ax.plot([x], [y], ls="none", marker=_ROT, ms=ms, mfc="none", mec=color, mew=0.8, zorder=zorder)
    ax.plot([x], [y], ls="none", marker=_BODY, ms=ms, mfc=color, mec="none", mew=0, zorder=zorder + 0.1)


class RotorProxy(_L2D):
    """Legend proxy that the shared legend draws as the quadrotor symbol."""


from matplotlib.legend_handler import HandlerBase as _HB
class _RotorHandler(_HB):
    def create_artists(self, legend, orig, xd, yd, w, h, fontsize, trans):
        x, y = xd + w / 2, yd + h / 2; ms = orig.get_markersize(); c = orig.get_color()
        a = _L2D([x], [y], ls="none", marker=_ROT, ms=ms, mfc="none", mec=c, mew=0.8, transform=trans)
        b = _L2D([x], [y], ls="none", marker=_BODY, ms=ms, mfc=c, mec="none", mew=0, transform=trans)
        return [a, b]


HANDLERS = {RotorProxy: _RotorHandler()}


def rotor_handle(color, label="UAV", ms=9.0):
    return RotorProxy([], [], color=color, ms=ms, label=label)


# ---------------------------------------------------------------- shared map and legend elements
def bcz(ax, bx, by, lw=1.0, zorder=2):
    """True capture zone: plain red outline."""
    ax.plot(bx, by, color=EZ_C, lw=lw, zorder=zorder)


def pursuer(ax, p, label=None, dx=-1.2, dy=-0.3):
    ax.plot(*p, marker="^", color=EZ_C, mec="k", mew=0.45, ms=5.2, ls="none", zorder=6)
    if label:
        ax.text(p[0] + dx, p[1] + dy, label, fontsize=8, ha="right", va="top", zorder=8,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))


def leg(ax, handles, loc="upper left", ncol=1, **kw):
    """Framed legend inside the axes (one style for every panel)."""
    return ax.legend(handles=handles, loc=loc, ncol=ncol, handler_map=HANDLERS, fontsize=8, **kw)


def mline(key_or_style, label, filled=None, lw=None, ms=3.8):
    """Legend/plot handle for a method style dict(c, ls, mk)."""
    st = METH[key_or_style] if isinstance(key_or_style, str) else key_or_style
    f = (label == "JCC-AIF") if filled is None else filled
    return _L2D([], [], color=st["c"], ls=st["ls"], marker=st["mk"], ms=ms, mfc=st["c"] if f else "white", mec=st["c"],
                mew=0.8, lw=lw or (1.4 if f else 1.0), label=label)

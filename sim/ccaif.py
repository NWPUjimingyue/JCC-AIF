"""
Chance-constrained active inference (CC-AIF) around uncertain engagement zones.

Core library: scenario definitions, basic-engagement-zone (BEZ) geometry,
Gaussian belief updates (iterated EKF for bearings, probit ADF for radar alerts),
half-space chance-constraint bounds, Fisher-information epistemic value,
geodesic guidance, receding-horizon tree-search planners and the episode runner.

Units: km, s, rad.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.special import ndtr, ndtri, log_ndtr, owens_t

# ----------------------------------------------------------------------------
# Global simulation constants
# ----------------------------------------------------------------------------
DT = 10.0            # s, decision period
V = 0.1              # km/s, UAV speed
L = V * DT           # km travelled per step
Q_STD = 0.05         # km, per-step process-noise std (wind / navigation drift)
SIG_B = np.deg2rad(4.0)   # rad, ESM bearing noise std
P_EMIT = 0.3         # probability that a threat search radar radiates in a given step
D_ESM = 60.0         # km, passive ESM detection range
SIG_A = 0.6          # km, radar-alert onset softness
GOAL_R = 1.5         # km, goal acceptance radius
WIND = np.zeros(2)   # km/s, wind estimate used in rollouts (high-fidelity study only)
P_FA_MODEL = 0.0     # RWR false-alarm probability assumed by the filter (high-fidelity study only)
TURNS = np.deg2rad(np.array([-30.0, -15.0, 0.0, 15.0, 30.0]))
SIG_L = 0.3          # km, fire-control lock onset softness (lock range = R)
SIG_BL = np.deg2rad(1.0)  # rad, bearing noise of fire-control (track-mode) emissions

TURNPT = False       # set per decision step from PlanCfg.turnpt
LAST_OBS = None      # latest observation tuple list (for learned policies)
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(7)  # probabilists' Hermite
GH_W = GH_W / GH_W.sum()


@dataclass
class Threat:
    m0: np.ndarray          # prior mean of theta = (p_x, p_y, R)
    P0: np.ndarray          # prior covariance (3x3)
    mu: float = 0.5         # agent/pursuer speed ratio
    r: float = 0.5          # capture radius (km)
    kappa: float = 1.5      # radar acquisition range / weapon reach
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))  # km/s (known)


@dataclass
class Scenario:
    name: str
    start: np.ndarray       # (x, y, psi)
    goal: np.ndarray        # (x, y)
    threats: list
    bounds: tuple           # (xmin, xmax, ymin, ymax)
    T_max: int = 160


def make_threat(px, py, R, sp=2.0, sR=1.5, mu=0.5, r=0.5, kappa=2.0, vel=(0.0, 0.0)):
    P0 = np.diag([sp ** 2, sp ** 2, sR ** 2])
    return Threat(np.array([px, py, R], float), P0, mu, r, kappa, np.array(vel, float))


def scenario_S1(sp=2.0, sR=1.5):
    return Scenario("S1", np.array([0.0, 0.0, 0.0]), np.array([50.0, 0.0]),
                    [make_threat(25.0, 2.0, 6.5, sp, sR)],
                    (-6.0, 56.0, -26.0, 26.0), T_max=140)


def scenario_S2(sp=2.0, sR=1.5):
    th = [make_threat(22.0, 9.0, 6.0, sp, sR),
          make_threat(22.0, -9.0, 6.0, sp, sR),
          make_threat(41.0, 13.0, 5.5, sp, sR, mu=0.45, vel=(0.0, -0.008)),  # moving ship
          make_threat(44.0, -10.0, 7.0, sp, sR)]
    return Scenario("S2", np.array([0.0, 0.0, 0.0]), np.array([62.0, 0.0]), th,
                    (-6.0, 68.0, -32.0, 32.0), T_max=180)


def scenario_S2H(chi_lo=0.5, chi_hi=2.0, sp=2.0, sR=1.5):
    """S2 with heterogeneous prior uncertainty: T1 and T3 well characterised, T2 and T4 poorly characterised."""
    scn = scenario_S2(sp, sR)
    for j, th in enumerate(scn.threats):
        c = chi_lo if j in (0, 2) else chi_hi
        th.P0 = th.P0 * c ** 2
    scn.name = "S2H"
    return scn


def scenario_S3(seed=0, n=4, sp=2.0, sR=1.5):
    """Random threat field with n static threats (positions/reaches drawn from the seed)."""
    rng = np.random.default_rng(10_000_000 + seed)
    pts = []
    while len(pts) < n:
        p = np.array([rng.uniform(14, 52), rng.uniform(-16, 16)])
        if all(np.linalg.norm(p - q) >= 9.0 for q in pts):
            pts.append(p)
    th = [make_threat(p[0], p[1], rng.uniform(5.0, 7.0), sp, sR) for p in pts]
    return Scenario("S3", np.array([0.0, 0.0, 0.0]), np.array([66.0, 0.0]), th, (-6.0, 72.0, -34.0, 34.0), T_max=200)


def scenario_S4(sp=0.5, sR=1.0, gap=9.0):
    """Long corridor between two rows of four static sites with well-known positions (S4)."""
    th = []
    for xc in (12.0, 26.0, 40.0, 54.0):
        th.append(make_threat(xc, gap, 6.0, sp, sR))
        th.append(make_threat(xc, -gap, 6.0, sp, sR))
    return Scenario("S4", np.array([0.0, 0.0, 0.0]), np.array([66.0, 0.0]), th, (-6.0, 72.0, -36.0, 36.0), T_max=200)


def segment_enters(x0, x1, psi1, t0, theta, th):
    """True if the straight segment x0 -> x1 flown with heading psi1 over [t0, t0 + DT] meets the (moving) BEZ."""
    h = np.array([np.cos(psi1), np.sin(psi1)])
    c0 = theta[:2] + th.vel * t0 - th.mu * theta[2] * h
    d0 = x0 - c0
    dd = (x1 - x0) - th.vel * DT
    nn = dd @ dd
    s_ = 0.0 if nn < 1e-12 else float(np.clip(-(d0 @ dd) / nn, 0.0, 1.0))
    return np.linalg.norm(d0 + s_ * dd) <= theta[2] + th.r


def sample_truth(scn: Scenario, rng, inflate=1.0, bias=None):
    out = []
    for j, th in enumerate(scn.threats):
        mean = th.m0 if bias is None else th.m0 + bias[j]
        t = rng.multivariate_normal(mean, (inflate ** 2) * th.P0)
        t[2] = max(t[2], 1.0)
        out.append(t)
    return np.array(out)


# ----------------------------------------------------------------------------
# Engagement-zone geometry
# ----------------------------------------------------------------------------
def ez_contains(x, psi, theta, th: Threat, t):
    """True if position x with heading psi lies in the BEZ of threat (theta) at time t."""
    p = theta[:2] + th.vel * t
    h = np.array([np.cos(psi), np.sin(psi)])
    c = p - th.mu * theta[2] * h
    return np.linalg.norm(x - c) <= theta[2] + th.r


def ez_boundary(theta, th: Threat, psi, t=0.0, n=200):
    p = theta[:2] + th.vel * t
    h = np.array([np.cos(psi), np.sin(psi)])
    c = p - th.mu * theta[2] * h
    a = np.linspace(0, 2 * np.pi, n)
    rho = theta[2] + th.r
    return c[0] + rho * np.cos(a), c[1] + rho * np.sin(a)


def abeam_radius(R, th: Threat):
    return np.sqrt(np.maximum((R + th.r) ** 2 - (th.mu * R) ** 2, 0.0))


# ----------------------------------------------------------------------------
# Belief updates
# ----------------------------------------------------------------------------
def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def update_bearing(m, P, x, t, z, th: Threat, iters=3, sig_b=SIG_B):
    m_i = m.copy()
    for _ in range(iters):
        p = m_i[:2] + th.vel * t
        d = p - x
        rr = d @ d
        pred = np.arctan2(d[1], d[0])
        H = np.array([-d[1] / rr, d[0] / rr, 0.0])
        S = H @ P @ H + sig_b ** 2
        K = P @ H / S
        innov = wrap(z - pred - H @ (m - m_i))
        m_i = m + K * innov
    IKH = np.eye(3) - np.outer(K, H)
    P_new = IKH @ P @ IKH.T + np.outer(K, K) * sig_b ** 2
    return m_i, 0.5 * (P_new + P_new.T)


def update_alert(m, P, x, t, a, th: Threat, kappa=None, sig=None, p_fa=0.0):
    """Assumed-density (moment-matching) update for a probit observation P(a=1)=Phi((kappa R - d)/sig)."""
    kappa = th.kappa if kappa is None else kappa
    sig = SIG_A if sig is None else sig
    p = m[:2] + th.vel * t
    dvec = p - x
    d = np.linalg.norm(dvec) + 1e-9
    e = dvec / d
    b = np.array([-e[0], -e[1], kappa])
    mu_u = kappa * m[2] - d
    Pb = P @ b
    s2 = b @ Pb
    tau = np.sqrt(sig ** 2 + s2)
    y = 1.0 if a else -1.0
    z = y * mu_u / tau
    if a and p_fa > 0:
        # alert likelihood p_fa + (1 - p_fa) Phi(z): moment matching with the mixture normaliser
        Zn = p_fa + (1 - p_fa) * ndtr(z)
        ratio = (1 - p_fa) * np.exp(-0.5 * z * z - 0.5 * np.log(2 * np.pi)) / Zn
    else:
        ratio = np.exp(-0.5 * z * z - 0.5 * np.log(2 * np.pi) - log_ndtr(z))
    m_new = m + y * Pb * ratio / tau
    P_new = P - np.outer(Pb, Pb) * (ratio * (z + ratio)) / tau ** 2
    P_new = 0.5 * (P_new + P_new.T)
    # numerical guard
    w, U = np.linalg.eigh(P_new)
    P_new = (U * np.maximum(w, 1e-8)) @ U.T
    return m_new, P_new


def observe(x, t, thetas, scn: Scenario, rng):
    """Generate bearings and alerts from the true threat parameters."""
    obs = []
    for j, th in enumerate(scn.threats):
        p = thetas[j][:2] + th.vel * t
        d = np.linalg.norm(p - x)
        bear = None
        if d <= D_ESM and rng.random() < P_EMIT:
            bear = np.arctan2(p[1] - x[1], p[0] - x[0]) + SIG_B * rng.standard_normal()
        pa = ndtr((th.kappa * thetas[j][2] - d) / SIG_A)
        alert = rng.random() < pa
        lock = rng.random() < ndtr((thetas[j][2] - d) / SIG_L)
        if lock:  # track-mode emission: precise direction finding
            bear = np.arctan2(p[1] - x[1], p[0] - x[0]) + SIG_BL * rng.standard_normal()
        obs.append((bear, alert, lock))
    return obs


def assimilate(beliefs, x, t, obs, scn: Scenario):
    out = []
    for j, th in enumerate(scn.threats):
        m, P = beliefs[j]
        bear, alert, lock = obs[j]
        if bear is not None:
            m, P = update_bearing(m, P, x, t, bear, th, sig_b=SIG_BL if lock else SIG_B)
        m, P = update_alert(m, P, x, t, alert, th, p_fa=P_FA_MODEL)
        m, P = update_alert(m, P, x, t, lock, th, kappa=1.0, sig=SIG_L)
        out.append((m, P))
    return out


# ----------------------------------------------------------------------------
# Geodesic guidance (goal-shaped prior preference)
# ----------------------------------------------------------------------------
class Guidance:
    def __init__(self, bounds, goal, res=0.75, inside_cost=25.0):
        xmin, xmax, ymin, ymax = bounds
        self.xs = np.arange(xmin, xmax + 1e-9, res)
        self.ys = np.arange(ymin, ymax + 1e-9, res)
        self.res = res
        self.nx, self.ny = len(self.xs), len(self.ys)
        self.inside_cost = inside_cost
        GX, GY = np.meshgrid(self.xs, self.ys, indexing="ij")
        self.GX, self.GY = GX, GY
        offs = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)]
        src, dst, ln = [], [], []
        idx = np.arange(self.nx * self.ny).reshape(self.nx, self.ny)
        for di, dj in offs:
            i0, i1 = max(0, -di), self.nx - max(0, di)
            j0, j1 = max(0, -dj), self.ny - max(0, dj)
            a = idx[i0:i1, j0:j1].ravel()
            b = idx[i0 + di:i1 + di, j0 + dj:j1 + dj].ravel()
            src.append(a); dst.append(b); ln.append(np.full(a.size, res * np.hypot(di, dj)))
        self.src = np.concatenate(src); self.dst = np.concatenate(dst); self.len = np.concatenate(ln)
        gi = int(np.argmin(np.abs(self.xs - goal[0]))); gj = int(np.argmin(np.abs(self.ys - goal[1])))
        self.goal_idx = gi * self.ny + gj
        self.D = None
        n = self.nx * self.ny
        rows = np.concatenate([self.src, self.dst]); cols = np.concatenate([self.dst, self.src])
        eid = np.arange(1, rows.size + 1, dtype=float)
        G0 = csr_matrix((eid, (rows, cols)), shape=(n, n))
        self._perm = G0.data.astype(np.int64) - 1
        self._G = G0

    def compute(self, discs):
        """discs: list of (cx, cy, radius); cells inside cost inside_cost per km."""
        c = np.ones((self.nx, self.ny))
        for cx, cy, rad in discs:
            inside = (self.GX - cx) ** 2 + (self.GY - cy) ** 2 <= rad ** 2
            c[inside] = self.inside_cost
        c = c.ravel()
        w = self.len * 0.5 * (c[self.src] + c[self.dst])
        G = self._G
        G.data = np.concatenate([w, w])[self._perm]
        D = dijkstra(G, directed=True, indices=self.goal_idx)
        self.D = D.reshape(self.nx, self.ny)
        return self.D

    def interp(self, X, Y):
        fx = (X - self.xs[0]) / self.res
        fy = (Y - self.ys[0]) / self.res
        oob = np.maximum(0, -fx) + np.maximum(0, fx - (self.nx - 1)) + \
            np.maximum(0, -fy) + np.maximum(0, fy - (self.ny - 1))
        fx = np.clip(fx, 0, self.nx - 1.001); fy = np.clip(fy, 0, self.ny - 1.001)
        i = fx.astype(int); j = fy.astype(int)
        tx = fx - i; ty = fy - j
        D = self.D
        v = (D[i, j] * (1 - tx) * (1 - ty) + D[i + 1, j] * tx * (1 - ty) +
             D[i, j + 1] * (1 - tx) * ty + D[i + 1, j + 1] * tx * ty)
        return v + 5.0 * self.res * oob


# ----------------------------------------------------------------------------
# Policy rollouts and per-policy quantities
# ----------------------------------------------------------------------------
_SEQ_CACHE = {}


def seq_table(H):
    if H not in _SEQ_CACHE:
        idx = np.array(list(itertools.product(range(len(TURNS)), repeat=H)))
        u = TURNS[idx]
        _SEQ_CACHE[H] = (idx, u, np.cumsum(u, axis=1))
    return _SEQ_CACHE[H]


def rollout(x, psi, H):
    idx, u, dpsi = seq_table(H)
    ang = psi + dpsi
    hx, hy = np.cos(ang), np.sin(ang)
    steps = np.arange(1, H + 1)[None, :]
    X = x[0] + L * np.cumsum(hx, axis=1) + WIND[0] * DT * steps
    Y = x[1] + L * np.cumsum(hy, axis=1) + WIND[1] * DT * steps
    return X, Y, hx, hy, u, idx


def margin_stats(X, Y, hx, hy, tvec, beliefs, scn, q_var):
    """Mean margin M, std s and half-space risk bound r for all (sequence, step, threat)."""
    S, H = X.shape
    J = len(scn.threats)
    M = np.empty((S, H, J)); Sd = np.empty((S, H, J))
    for j, th in enumerate(scn.threats):
        m, P = beliefs[j]
        px = m[0] + th.vel[0] * tvec; py = m[1] + th.vel[1] * tvec
        cx = px - th.mu * m[2] * hx; cy = py - th.mu * m[2] * hy
        dx = X - cx; dy = Y - cy
        dist = np.maximum(np.sqrt(dx * dx + dy * dy), 1e-6)
        ax, ay = dx / dist, dy / dist
        M[..., j] = dist - m[2] - th.r
        c3 = th.mu * (ax * hx + ay * hy) - 1.0
        var = (P[0, 0] * ax * ax + P[1, 1] * ay * ay + 2 * P[0, 1] * ax * ay
               - 2 * c3 * (P[0, 2] * ax + P[1, 2] * ay) + P[2, 2] * c3 * c3) + q_var
        Sd[..., j] = np.sqrt(np.maximum(var, 1e-12))
    r = ndtr(-M / Sd)
    return M, Sd, r


def bvn_cdf(h, k, rho):
    """Standard bivariate normal CDF P(Z1<=h, Z2<=k) with correlation rho (Owen's T)."""
    rho = np.clip(rho, -0.9999999, 0.9999999)
    h = np.where(np.abs(h) < 1e-12, 1e-12, h)
    k = np.where(np.abs(k) < 1e-12, 1e-12, k)
    sq = np.sqrt(1 - rho * rho)
    ah = (k - rho * h) / (h * sq)
    ak = (h - rho * k) / (k * sq)
    beta = np.where(h * k > 0, 0.0, 0.5)
    out = 0.5 * ndtr(h) + 0.5 * ndtr(k) - owens_t(h, ah) - owens_t(k, ak) - beta
    return np.clip(out, 0.0, 1.0)


def _strides(S, H):
    """Leaf stride of the prefix nodes at each horizon step for S lexicographically ordered sequences."""
    nU = len(TURNS)
    return [nU ** (H - 1 - tau) for tau in range(H)]


def chain_inc(h1, h2, rho, r1, tol=1e-13):
    """min(Phi2(h1, h2; rho), r1) evaluated only where the per-step bound r1 exceeds tol."""
    out = np.zeros_like(r1)
    msk = r1 > tol
    if msk.any():
        out[msk] = np.minimum(bvn_cdf(h1[msk], np.broadcast_to(h2, r1.shape)[msk],
                                      np.broadcast_to(rho, r1.shape)[msk]), r1[msk])
    return out


def threat_risk(x, psi, a0, X, Y, hx, hy, tk, tvec, m, P, th, q_var):
    """Per-threat margin statistics and chained half-space increments (evaluated on tree nodes)."""
    S, H = X.shape
    st = _strides(S, H)
    hk = np.array([np.cos(psi), np.sin(psi)])
    pk = m[:2] + th.vel * tk
    c0 = np.array([-a0[0], -a0[1], th.mu * (a0 @ hk) - 1.0])
    m0 = a0 @ (x - pk + th.mu * m[2] * hk) - m[2] - th.r
    s0 = np.sqrt(max(c0 @ P @ c0, 1e-12))
    Mj = np.empty((S, H)); sd = np.empty((S, H)); r = np.empty((S, H)); rc = np.empty((S, H))
    leaf = np.arange(S)
    prev = None
    a_first = None
    for tau in range(H):
        sl = slice(None, None, st[tau])
        Xn, Yn, hxn, hyn = X[sl, tau], Y[sl, tau], hx[sl, tau], hy[sl, tau]
        if tau == 0:
            Xpar = np.full(Xn.size, x[0]); Ypar = np.full(Xn.size, x[1]); tpar = tk
        else:
            parx = np.arange(Xn.size) // len(TURNS)
            Xpar = prev[5][parx]; Ypar = prev[6][parx]; tpar = tvec[tau - 1]
        px = m[0] + th.vel[0] * tvec[tau]; py = m[1] + th.vel[1] * tvec[tau]
        cx = px - th.mu * m[2] * hxn; cy = py - th.mu * m[2] * hyn
        dx = Xn - cx; dy = Yn - cy
        dist = np.maximum(np.sqrt(dx * dx + dy * dy), 1e-6)
        ax, ay = dx / dist, dy / dist
        Mn = dist - m[2] - th.r
        c3 = th.mu * (ax * hxn + ay * hyn) - 1.0
        Cn = np.stack([-ax, -ay, c3], -1)
        PCn = Cn @ P
        qv = q_var[0, tau]
        var = np.einsum('ni,ni->n', PCn, Cn) + qv
        sdn = np.sqrt(np.maximum(var, 1e-12))
        nn = Mn.size
        if tau == 0:
            Mp = np.full(nn, m0); Sp = np.full(nn, s0); Cp = np.broadcast_to(c0, (nn, 3))
            adot = np.zeros(nn); qprev = 0.0
        else:
            par = np.arange(nn) // len(TURNS)
            Mp, Sp, Cp, axp, ayp = prev[0][par], prev[1][par], prev[2][par], prev[3][par], prev[4][par]
            adot = ax * axp + ay * ayp; qprev = q_var[0, tau - 1]
        cov = np.einsum('ni,ni->n', PCn, Cp) + adot * qprev
        rn = ndtr(-Mn / sdn)
        if TURNPT:
            # turn-point event: parent position, new heading, the same normal as the end-point event, so that
            # the straight segment between the two points lies in the union of the two half-space events
            gPg = var - qv
            cxT = m[0] + th.vel[0] * tpar - th.mu * m[2] * hxn
            cyT = m[1] + th.vel[1] * tpar - th.mu * m[2] * hyn
            MT = ax * (Xpar - cxT) + ay * (Ypar - cyT) - m[2] - th.r
            sT = np.sqrt(np.maximum(gPg + qprev, 1e-12))
            rT = ndtr(-MT / sT)
            incT = chain_inc(-MT / sT, Mp / Sp, -cov / (sT * Sp), rT)
            # end-point event: charge the smaller of P(O \ T) and P(O \ O_prev), both of which bound
            # P(O \ (T u O_prev)) from above
            incO = np.minimum(chain_inc(-Mn / sdn, MT / sT, -sT / sdn, rn),
                              chain_inc(-Mn / sdn, Mp / Sp, -cov / (sdn * Sp), rn))
            rcn = incT + incO
            rn = rn + rT
        else:
            rho = cov / (sdn * Sp)
            rcn = chain_inc(-Mn / sdn, Mp / Sp, -rho, rn)
        inv = leaf // st[tau]
        Mj[:, tau] = Mn[inv]; sd[:, tau] = sdn[inv]; r[:, tau] = rn[inv]; rc[:, tau] = rcn[inv]
        if tau == 0:
            a_first = np.stack([ax[inv], ay[inv]], -1)
        prev = (Mn, sdn, Cn, ax, ay, Xn, Yn)
    return Mj, sd, r, rc, a_first


def risk_terms(x, psi, a_prev, X, Y, hx, hy, tk, tvec, beliefs, scn, q_var):
    """Half-space risk bounds for every (sequence, step, threat).

    Returns M, Sd (mean / std of the margin), r (per-step half-space bound),
    rc (chained increments P(O_{k+i} minus O_{k+i-1})) and the first-step normals.
    a_prev: (J,2) normals defining O_k for the current (executed) position.
    """
    S, H = X.shape
    J = len(scn.threats)
    M = np.empty((S, H, J)); Sd = np.empty((S, H, J)); R = np.empty((S, H, J)); RC = np.empty((S, H, J))
    A1 = np.empty((S, J, 2))
    for j, th in enumerate(scn.threats):
        m, P = beliefs[j]
        M[..., j], Sd[..., j], R[..., j], RC[..., j], A1[:, j] = threat_risk(
            x, psi, a_prev[j], X, Y, hx, hy, tk, tvec, m, P, th, q_var)
    return M, Sd, R, RC, A1


def alert_prob(m, P, x, t, th):
    p = m[:2] + th.vel * t
    dvec = p - x
    d = np.linalg.norm(dvec) + 1e-9
    e = dvec / d
    b = np.array([-e[0], -e[1], th.kappa])
    return float(ndtr((th.kappa * m[2] - d) / np.sqrt(SIG_A ** 2 + b @ P @ b)))


def contingency_risk(x, psi, k, a_prev, X, Y, hx, hy, idx, tvec, beliefs, scn, q_var, rc, p_min=1e-3, p_worst=0.02):
    """One-step observation branching on radar alerts (sophisticated-inference contingency).

    For every first action f and threat j, the alert branch updates the belief of j and the
    least-risk continuation (steps 2..H) is found.  Returns arrays (n_first,) of the expected
    branch risk and the worst branch risk among branches with non-negligible probability.
    """
    nF = len(TURNS)
    exp_r = np.zeros(nF); worst = np.zeros(nF)
    t1 = tvec[0]
    other = rc[:, 1:, :].sum(1)  # (S,J) continuation risk under current beliefs
    for f in range(nF):
        sel = idx[:, 0] == f
        x1 = np.array([X[sel][0, 0], Y[sel][0, 0]])
        for j, th in enumerate(scn.threats):
            m, P = beliefs[j]
            pa = alert_prob(m, P, x1, t1, th)
            if pa < p_min:
                continue
            m2, P2 = update_alert(m, P, x1, t1, True, th)
            _, _, _, rcj, _ = threat_risk(x, psi, a_prev[j], X[sel], Y[sel], hx[sel], hy[sel],
                                          k * DT, tvec, m2, P2, th, q_var)
            cont = rcj[:, 1:].sum(1) + other[sel].sum(1) - other[sel, j]
            br = cont.min()
            exp_r[f] += pa * br
            worst[f] = max(worst[f], br if pa >= p_worst else 0.0)
    return exp_r, worst


def first_step_retained(x, psi, k, a_prev, beliefs, scn):
    """Chained first-step increments (n_first, J) when the normal of the previous event is retained."""
    nF = len(TURNS)
    t0, t1 = k * DT, (k + 1) * DT
    hk = np.array([np.cos(psi), np.sin(psi)])
    out = np.zeros((nF, len(scn.threats)))
    psi1 = psi + TURNS
    h1 = np.stack([np.cos(psi1), np.sin(psi1)], -1)            # (nF,2)
    x1 = x[None] + L * h1 + WIND[None] * DT                      # predicted means
    for j, th in enumerate(scn.threats):
        m, P = beliefs[j]
        a = a_prev[j]
        p0 = m[:2] + th.vel * t0; p1 = m[:2] + th.vel * t1
        c0 = np.array([-a[0], -a[1], th.mu * (a @ hk) - 1.0])
        g0 = a @ (x - p0 + th.mu * m[2] * hk) - m[2] - th.r
        s0 = np.sqrt(max(c0 @ P @ c0, 1e-12))
        c1 = np.stack([np.full(nF, -a[0]), np.full(nF, -a[1]), th.mu * (h1 @ a) - 1.0], -1)
        g1 = (x1 - p1[None]) @ a + th.mu * m[2] * (h1 @ a) - m[2] - th.r
        v1 = np.einsum('fi,ij,fj->f', c1, P, c1) + Q_STD ** 2
        s1 = np.sqrt(np.maximum(v1, 1e-12))
        cov = c1 @ P @ c0
        rho = cov / (s1 * s0)
        out[:, j] = chain_inc(-g1 / s1, np.full(nF, g0 / s0), -rho, ndtr(-g1 / s1))
    return out


def continuation_risk(X, Y, hx, hy, tvec, beliefs, scn, n_term):
    """Least chained risk of three terminal continuations (hold, hard left, hard right) over n_term steps.

    Returns (S,) arrays: the minimum over the continuations of the summed chained increments after the
    leaf of every sequence, with geometric normals and process noise growing along the continuation.
    """
    S, H = X.shape
    psiH = np.arctan2(hy[:, -1], hx[:, -1])
    turns = np.array([0.0, TURNS.max(), -TURNS.max()])
    i = np.arange(1, n_term + 1)
    ang = psiH[:, None, None] + turns[None, :, None] * i[None, None, :]          # (S,3,n)
    chx, chy = np.cos(ang), np.sin(ang)
    CX = X[:, -1][:, None, None] + L * np.cumsum(chx, -1) + WIND[0] * DT * i
    CY = Y[:, -1][:, None, None] + L * np.cumsum(chy, -1) + WIND[1] * DT * i
    # prepend the leaf so that the first continuation increment is chained to the leaf event
    PX = np.concatenate([np.broadcast_to(X[:, -1][:, None, None], (S, 3, 1)), CX], -1)
    PY = np.concatenate([np.broadcast_to(Y[:, -1][:, None, None], (S, 3, 1)), CY], -1)
    HX = np.concatenate([np.broadcast_to(hx[:, -1][:, None, None], (S, 3, 1)), chx], -1)
    HY = np.concatenate([np.broadcast_to(hy[:, -1][:, None, None], (S, 3, 1)), chy], -1)
    tt = tvec[-1] + DT * np.arange(n_term + 1)
    qv = Q_STD ** 2 * (H + np.arange(n_term + 1))
    tot = np.zeros((S, 3))
    for j, th in enumerate(scn.threats):
        m, P = beliefs[j]
        px = m[0] + th.vel[0] * tt; py = m[1] + th.vel[1] * tt
        cx = px - th.mu * m[2] * HX; cy = py - th.mu * m[2] * HY
        dx = PX - cx; dy = PY - cy
        dist = np.maximum(np.hypot(dx, dy), 1e-6)
        ax, ay = dx / dist, dy / dist
        Mn = dist - m[2] - th.r
        c3 = th.mu * (ax * HX + ay * HY) - 1.0
        Cn = np.stack([-ax, -ay, c3], -1)
        PCn = Cn @ P
        sd = np.sqrt(np.maximum(np.einsum('scni,scni->scn', PCn, Cn) + qv, 1e-12))
        cov = np.einsum('scni,scni->scn', PCn[..., 1:, :], Cn[..., :-1, :]) + \
            (ax[..., 1:] * ax[..., :-1] + ay[..., 1:] * ay[..., :-1]) * qv[:-1]
        rho = cov / (sd[..., 1:] * sd[..., :-1])
        r1 = ndtr(-Mn[..., 1:] / sd[..., 1:])
        inc = chain_inc(-Mn[..., 1:] / sd[..., 1:], Mn[..., :-1] / sd[..., :-1], -rho, r1)
        tot += inc.sum(-1)
    return tot.min(1)


def initial_normals(x, psi, beliefs, scn, t=0.0):
    h = np.array([np.cos(psi), np.sin(psi)])
    out = np.zeros((len(scn.threats), 2))
    for j, th in enumerate(scn.threats):
        m, _ = beliefs[j]
        c = m[:2] + th.vel * t - th.mu * m[2] * h
        d = x - c
        out[j] = d / max(np.linalg.norm(d), 1e-9)
    return out


def fisher_info(X, Y, tvec, beliefs, scn):
    """Information gain 0.5 logdet(I + P J) per sequence and threat (S, J), evaluated on tree nodes."""
    S, H = X.shape
    J = len(scn.threats)
    st = _strides(S, H)
    leaf = np.arange(S)
    IG = np.zeros((S, J))
    for j, th in enumerate(scn.threats):
        m, P = beliefs[j]
        Jm = np.zeros((S, 3, 3))
        for tau in range(H):
            sl = slice(None, None, st[tau])
            Xn, Yn = X[sl, tau], Y[sl, tau]
            px = m[0] + th.vel[0] * tvec[tau]; py = m[1] + th.vel[1] * tvec[tau]
            ddx = px - Xn; ddy = py - Yn
            d2 = ddx * ddx + ddy * ddy + 1e-9; d = np.sqrt(d2)
            on = (d <= D_ESM).astype(float)
            gb0 = -ddy / d2; gb1 = ddx / d2
            wb = P_EMIT * on / SIG_B ** 2
            ex, ey = ddx / d, ddy / d
            gu = np.stack([-ex, -ey, np.full_like(ex, th.kappa)], -1)
            zbar = (th.kappa * m[2] - d) / SIG_A
            sz = np.sqrt(np.einsum('ni,ij,nj->n', gu, P, gu)) / SIG_A
            zz = zbar[:, None] + sz[:, None] * GH_X
            lphi = -0.5 * zz ** 2 - 0.5 * np.log(2 * np.pi)
            wfa = np.exp(2 * lphi - log_ndtr(zz) - log_ndtr(-zz)) @ GH_W / SIG_A ** 2
            gl = np.stack([-ex, -ey, np.ones_like(ex)], -1)
            zl = (m[2] - d) / SIG_L
            szl = np.sqrt(np.einsum('ni,ij,nj->n', gl, P, gl)) / SIG_L
            zz = zl[:, None] + szl[:, None] * GH_X
            lphi = -0.5 * zz ** 2 - 0.5 * np.log(2 * np.pi)
            wfl = np.exp(2 * lphi - log_ndtr(zz) - log_ndtr(-zz)) @ GH_W / SIG_L ** 2
            plock = ndtr(zl / np.sqrt(1 + szl ** 2))
            wb = wb + plock / SIG_BL ** 2
            Jn = np.zeros((Xn.size, 3, 3))
            Jn[:, 0, 0] = wb * gb0 * gb0; Jn[:, 1, 1] = wb * gb1 * gb1
            Jn[:, 0, 1] = Jn[:, 1, 0] = wb * gb0 * gb1
            Jn += wfa[:, None, None] * gu[:, :, None] * gu[:, None, :]
            Jn += wfl[:, None, None] * gl[:, :, None] * gl[:, None, :]
            Jm += Jn[leaf // st[tau]]
        A = np.eye(3)[None] + P[None] @ Jm
        IG[:, j] = 0.5 * np.linalg.slogdet(A)[1]
    return IG


def entropy_gauss(P):
    return 0.5 * np.linalg.slogdet(2 * np.pi * np.e * P)[1]


# ----------------------------------------------------------------------------
# Planner configuration
# ----------------------------------------------------------------------------
@dataclass
class PlanCfg:
    method: str = "ccaif"      # ccaif | ccmpc | soft | ce | pc | cbf
    eps: float = 0.05          # mission-level risk budget
    H: int = 4                 # planning horizon (steps)
    eta: float = 1.0           # epistemic precision
    ell: float = 4.0           # km per nat (goal-preference scale)
    c_turn: float = 0.05       # control-prior precision
    omega: float = 0.5         # risk-spending rate
    lam: float = 50.0          # soft-preference precision (soft)
    buffer: float = 0.0        # deterministic buffer (ce / cbf)
    n_samples: int = 100       # particle chance constraint (pc)
    cbf_gamma: float = 0.2     # discrete-time CBF decay
    ledger: str = "chain"      # chain | union
    contingency: bool = True   # one-step alert branching (sophisticated inference)
    p_worst: float = 0.02      # branches above this probability must remain feasible
    debug: bool = False        # return all rollouts (figures only)
    zg_fixed: float = 2.0      # guidance inflation for unconstrained methods
    eps_floor: float = 0.05    # planning-budget floor (fraction of eps) once the ledger is exhausted
    zg: float = 1.0            # guidance optimism for chance-constrained methods (-1: budget-consistent)
    guide_every: int = 1
    fallback: str = "horizon"  # horizon (least horizon risk) | escape (least first-step charge)
    normal_choice: bool = False  # charge the smaller increment of the geometric and the retained normal
    lam_mode: str = "fixed"    # soft: fixed | eta (lam*max(eta,1)) | dual (per-step dual-optimal precision)
    lam_max: float = 1e6       # upper end of the dual search grid
    n_term: int = 0            # steps of the terminal continuation whose chained risk is reserved (0: off)
    turnpt: bool = False       # chain the turn-point event (x_k, psi_{k+1}) before every end-point event


def guidance_discs(beliefs, scn, z, extra=0.0, t=0.0):
    discs = []
    for j, th in enumerate(scn.threats):
        m, P = beliefs[j]
        s = np.sqrt(np.linalg.eigvalsh(P[:2, :2]).max() + P[2, 2])
        rad = abeam_radius(m[2], th) + z * s + extra
        discs.append((m[0] + th.vel[0] * t, m[1] + th.vel[1] * t, rad))
    return discs


def plan(x, psi, k, beliefs, scn, cfg: PlanCfg, eps_rem, guide: Guidance, rng=None, a_prev=None):
    """Return (turn, info dict)."""
    global TURNPT
    TURNPT = cfg.turnpt
    H = cfg.H
    X, Y, hx, hy, u, idx = rollout(x, psi, H)
    tvec = (k + 1 + np.arange(H)) * DT
    q_var = Q_STD ** 2 * (1 + np.arange(H))[None, :]
    if a_prev is None:
        a_prev = initial_normals(x, psi, beliefs, scn, k * DT)
    M, Sd, r, rc, A1 = risk_terms(x, psi, a_prev, X, Y, hx, hy, k * DT, tvec, beliefs, scn, q_var)
    rl = rc if cfg.ledger == "chain" else r   # risk used for the constraint / ledger
    prag = guide.interp(X, Y).sum(1) / cfg.ell + cfg.c_turn * ((u / TURNS.max()) ** 2).sum(1)
    eta = cfg.eta if cfg.method in ("ccaif", "soft", "cbf", "pcbf") else 0.0
    IG = fisher_info(X, Y, tvec, beliefs, scn) if eta > 0 else np.zeros((X.shape[0], len(scn.threats)))
    G = prag - eta * IG.sum(1)
    r_tot = rl.sum((1, 2))
    r_first = rl[:, 0, :].sum(1)
    r_tot_union = r.sum((1, 2))
    info = {}
    feasible = True
    budget = cfg.omega * max(eps_rem, cfg.eps_floor * cfg.eps, 0.0)
    room_all = max(eps_rem, cfg.eps_floor * cfg.eps, 0.0)
    f_all = idx[:, 0]
    if cfg.normal_choice or cfg.fallback == "escape":
        nF = len(TURNS)
        first_rows = np.array([np.argmax(f_all == f) for f in range(nF)])
        r1_geo = rl[first_rows, 0, :]                                  # (nF,J)
        r1_ret = first_step_retained(x, psi, k, a_prev, beliefs, scn) if cfg.ledger == "chain" else r1_geo
        use_ret = r1_ret < r1_geo
        r1_min = np.where(use_ret, r1_ret, r1_geo) if cfg.normal_choice else r1_geo
    if cfg.method in ("ccaif", "ccmpc"):
        if cfg.n_term > 0:
            r_term = continuation_risk(X, Y, hx, hy, tvec, beliefs, scn, cfg.n_term)
            r_tot = r_tot + r_term
            info["r_term"] = r_term
        mask = r_tot <= budget
        if cfg.contingency:
            exp_r, worst = contingency_risk(x, psi, k, a_prev, X, Y, hx, hy, idx, tvec, beliefs, scn, q_var, rl, p_worst=cfg.p_worst)
            f = idx[:, 0]
            room = room_all
            mask &= (r_tot + exp_r[f] <= budget) & (r_first + worst[f] <= room)
            info["cont_exp"] = exp_r; info["cont_worst"] = worst
        # implied safety precision (Proposition 3): maximiser of the Lagrange dual over a log grid
        nu_ = r_tot + (exp_r[idx[:, 0]] if cfg.contingency else 0.0)
        lam_grid = np.concatenate([[0.0], np.logspace(-2, 6, 161)])
        dual = (G[None, :] + lam_grid[:, None] * nu_[None, :]).min(1) - lam_grid * budget
        info["lam_star"] = float(lam_grid[int(np.argmax(dual))])
        info["binding"] = bool(not mask[int(G.argmin())])
        if not mask.any():
            feasible = False
            if cfg.fallback == "escape":
                # least first-step charge (escape) with goal-directed tie-breaking
                c1 = r1_min.sum(1)
                okf = c1 <= c1.min() + 1e-4 * cfg.eps
                mask = okf[f_all]
            else:
                # least-risk fallback with goal-directed tie-breaking
                mask = r_tot <= 1.2 * r_tot.min() + 1e-12
        s = np.where(mask, G, np.inf).argmin()
    elif cfg.method == "soft":
        if cfg.lam_mode == "dual":
            lam_grid = np.concatenate([[0.0], np.logspace(-2, np.log10(cfg.lam_max), 161)])
            dual = (G[None, :] + lam_grid[:, None] * r_tot[None, :]).min(1) - lam_grid * budget
            lam_k = float(lam_grid[int(np.argmax(dual))])
            info["lam_star"] = lam_k
            s = (G + lam_k * r_tot).argmin()
        else:
            lam_k = cfg.lam * (max(cfg.eta, 1.0) if cfg.lam_mode == "eta" else 1.0)
            s = (G + lam_k * r_tot_union).argmin()
    elif cfg.method == "pcbf":
        # predictive (horizon) CBF safety filter on posterior-mean margins with a deterministic buffer
        hk = np.array([np.cos(psi), np.sin(psi)])
        h0 = np.empty(len(scn.threats))
        for j, th in enumerate(scn.threats):
            m, P = beliefs[j]
            c = m[:2] + th.vel * (k * DT) - th.mu * m[2] * hk
            h0[j] = np.linalg.norm(x - c) - m[2] - th.r - cfg.buffer
        dec = (1 - cfg.cbf_gamma) ** np.arange(1, H + 1)
        slack = (M - cfg.buffer) - dec[None, :, None] * h0[None, None, :]
        slack_min = slack.min((1, 2))
        okp = slack_min >= 0
        if okp.any():
            s = np.where(okp, G, np.inf).argmin()
        else:
            feasible = False
            s = int(slack_min.argmax())
    elif cfg.method == "ce":
        ok = (M >= cfg.buffer).all((1, 2))
        if ok.any():
            s = np.where(ok, G, np.inf).argmin()
        else:
            feasible = False
            s = M.min((1, 2)).argmax()
    elif cfg.method == "pc":
        N = cfg.n_samples
        S_ = X.shape[0]
        st = _strides(S_, H); leaf = np.arange(S_)
        viol_any = np.zeros((S_, N), bool)
        viol_first = np.zeros((S_, N), bool)
        for j, th in enumerate(scn.threats):
            m, P = beliefs[j]
            th_s = rng.multivariate_normal(m, P, size=N)  # (N,3)
            Rn = th_s[:, 2]
            for tau in range(H):
                sl = slice(None, None, st[tau])
                Xn, Yn, hxn, hyn = X[sl, tau], Y[sl, tau], hx[sl, tau], hy[sl, tau]
                px = th_s[:, 0] + th.vel[0] * tvec[tau]; py = th_s[:, 1] + th.vel[1] * tvec[tau]
                wx = rng.standard_normal(N) * np.sqrt(q_var[0, tau]); wy = rng.standard_normal(N) * np.sqrt(q_var[0, tau])
                cx = px[None] - th.mu * Rn[None] * hxn[:, None]
                cy = py[None] - th.mu * Rn[None] * hyn[:, None]
                dd = (Xn[:, None] + wx[None] - cx) ** 2 + (Yn[:, None] + wy[None] - cy) ** 2
                ins = dd <= (Rn + th.r)[None] ** 2
                viol_any |= ins[leaf // st[tau]]
                if tau == 0:
                    viol_first |= ins[leaf // st[tau]]
        viol = viol_any[:, None, :]
        p_joint = viol_any.mean(1)
        p_first = viol_first.mean(1)
        mask = p_joint <= budget
        if not mask.any():
            feasible = False
            mask = p_joint <= p_joint.min() + 1e-12
        s = np.where(mask, G, np.inf).argmin()
        info["pc_first"] = p_first[s]
    elif cfg.method == "cbf":
        s_nom = G.argmin()
        u_nom = u[s_nom, 0]
        # candidate one-step actions
        cand = psi + TURNS
        hxc, hyc = np.cos(cand), np.sin(cand)
        Xc = x[0] + L * hxc; Yc = x[1] + L * hyc
        t1 = (k + 1) * DT; t0 = k * DT
        hcur = np.array([np.cos(psi), np.sin(psi)])
        cond = np.full(len(TURNS), np.inf)
        for j, th in enumerate(scn.threats):
            m, P = beliefs[j]
            p1 = m[:2] + th.vel * t1; p0 = m[:2] + th.vel * t0
            h0 = np.linalg.norm(x - (p0 - th.mu * m[2] * hcur)) - m[2] - th.r - cfg.buffer
            h1 = np.hypot(Xc - (p1[0] - th.mu * m[2] * hxc), Yc - (p1[1] - th.mu * m[2] * hyc)) - m[2] - th.r - cfg.buffer
            cond = np.minimum(cond, h1 - (1 - cfg.cbf_gamma) * h0)
        okc = cond >= 0
        if okc.any():
            cands = np.where(okc)[0]
            ui = cands[np.argmin(np.abs(TURNS[cands] - u_nom))]
        else:
            feasible = False
            ui = int(np.argmax(cond))
        # pick the best sequence starting with that action for logging
        s_mask = idx[:, 0] == ui
        s = np.where(s_mask, G, np.inf).argmin()
    else:
        raise ValueError(cfg.method)
    if cfg.debug:
        info.update(dbg_X=X, dbg_Y=Y, dbg_G=G, dbg_rtot=r_tot, dbg_budget=budget,
                    dbg_mask=(mask if cfg.method in ("ccaif", "ccmpc") else np.ones(len(G), bool)), dbg_IG=IG.sum(1))
    a_next = A1[s].copy(); r_first_s = float(r_first[s]); r_first_chain = float(rc[s, 0, :].sum())
    if cfg.normal_choice and cfg.ledger == "chain":
        fs = int(f_all[s])
        a_next = np.where(use_ret[fs][:, None], a_prev, a_next)
        r_first_chain = float(r1_min[fs].sum())
        r_first_s = r_first_chain
    info.update(dict(feasible=feasible, r_first=r_first_s, r_tot=float(r_tot[s]),
                     r_first_union=float(r[s, 0, :].sum()), r_first_chain=r_first_chain,
                     a_next=a_next,
                     IG=float(IG[s].sum()), prag=float(prag[s]), seq=s,
                     M1=M[s, 0, :].copy(), S1=Sd[s, 0, :].copy(),
                     plan_xy=np.stack([X[s], Y[s]], 1)))
    return float(u[s, 0]), info


# ----------------------------------------------------------------------------
# Episode runner
# ----------------------------------------------------------------------------
def run_episode(scn: Scenario, cfg: PlanCfg, seed: int, thetas=None, log=False,
                inflate_truth=1.0, prior_scale=1.0, policy=None):
    rng = np.random.default_rng(seed)
    if thetas is None:
        thetas = sample_truth(scn, rng, inflate=inflate_truth)
    beliefs = [(th.m0.copy(), th.P0.copy() * prior_scale ** 2) for th in scn.threats]
    H0 = sum(entropy_gauss(P) for _, P in beliefs)
    x = scn.start[:2].copy(); psi = float(scn.start[2])
    guide = Guidance(scn.bounds, scn.goal)
    eps_rem = cfg.eps
    obs = observe(x, 0.0, thetas, scn, rng)
    beliefs = assimilate(beliefs, x, 0.0, obs, scn)
    a_prev = initial_normals(x, psi, beliefs, scn, 0.0)
    cert_union = 0.0; cert_chain = 0.0
    violated = False; first_viol = -1; success = False; steps = scn.T_max
    path_len = 0.0; infeasible = 0; tplan = []
    LOG = dict(x=[x.copy()], psi=[psi], m=[[b[0].copy() for b in beliefs]],
               P=[[b[1].copy() for b in beliefs]], eps_rem=[eps_rem], r1=[], IG=[], M1=[], S1=[],
               alerts=[[o[1] for o in obs]], locks=[[o[2] for o in obs]], viol=[], plan=[], feas=[]) if log else None
    for k in range(scn.T_max):
        t0 = time.perf_counter()
        if policy is not None:
            u, info = policy(x, psi, k, beliefs, scn, eps_rem)
        else:
            # guidance field
            if cfg.method in ("ccaif", "ccmpc", "pc"):
                if cfg.zg < 0:
                    zg = float(np.clip(ndtri(1 - max(cfg.omega * max(eps_rem, cfg.eps_floor * cfg.eps) / cfg.H, 1e-9)), 0, 4.5))
                else:
                    zg = cfg.zg
                extra = 0.0
            elif cfg.method in ("ce", "cbf"):
                zg, extra = 0.0, cfg.buffer
            else:
                zg, extra = cfg.zg_fixed, 0.0
            if k % cfg.guide_every == 0 or guide.D is None:
                guide.compute(guidance_discs(beliefs, scn, zg, extra, t=k * DT))
            u, info = plan(x, psi, k, beliefs, scn, cfg, eps_rem, guide, rng, a_prev=a_prev)
        tplan.append(time.perf_counter() - t0)
        if not info.get("feasible", True):
            infeasible += 1
        spent = info.get("pc_first", info.get("r_first", 0.0)) if cfg.method == "pc" else info.get("r_first", 0.0)
        eps_rem -= spent
        cert_union += info.get("r_first_union", 0.0); cert_chain += info.get("r_first_chain", 0.0)
        if "a_next" in info:
            a_prev = info["a_next"]
        psi = wrap(psi + u)
        h = np.array([np.cos(psi), np.sin(psi)])
        x_new = x + L * h + Q_STD * rng.standard_normal(2)
        path_len += np.linalg.norm(x_new - x)
        x = x_new
        t = (k + 1) * DT
        v_now = any(ez_contains(x, psi, thetas[j], th, t) for j, th in enumerate(scn.threats))
        if v_now and not violated:
            violated = True; first_viol = k + 1
        obs = observe(x, t, thetas, scn, rng)
        beliefs = assimilate(beliefs, x, t, obs, scn)
        if log:
            LOG["x"].append(x.copy()); LOG["psi"].append(psi)
            LOG["m"].append([b[0].copy() for b in beliefs]); LOG["P"].append([b[1].copy() for b in beliefs])
            LOG["eps_rem"].append(eps_rem); LOG["r1"].append(info.get("r_first", 0.0))
            LOG.setdefault("r1u", []).append(info.get("r_first_union", 0.0)); LOG.setdefault("r1c", []).append(info.get("r_first_chain", 0.0))
            LOG.setdefault("lam", []).append(info.get("lam_star", np.nan)); LOG.setdefault("rtot", []).append(info.get("r_tot", 0.0)); LOG.setdefault("budget", []).append(cfg.omega * max(eps_rem + spent, cfg.eps_floor * cfg.eps))
            LOG["IG"].append(info.get("IG", 0.0)); LOG["M1"].append(info.get("M1"))
            LOG["S1"].append(info.get("S1")); LOG["alerts"].append([o[1] for o in obs]); LOG["locks"].append([o[2] for o in obs])
            LOG["viol"].append(v_now); LOG["plan"].append(info.get("plan_xy")); LOG["feas"].append(info.get("feasible", True))
        if np.linalg.norm(x - scn.goal) <= GOAL_R:
            success = True; steps = k + 1
            break
    H1 = sum(entropy_gauss(P) for _, P in beliefs)
    pos_err = np.mean([np.linalg.norm(beliefs[j][0][:2] - thetas[j][:2]) for j in range(len(scn.threats))])
    R_err = np.mean([abs(beliefs[j][0][2] - thetas[j][2]) for j in range(len(scn.threats))])
    res = dict(violated=violated, first_viol=first_viol, success=success, steps=steps,
               time=steps * DT, path=path_len, info_gain=H0 - H1, pos_err=pos_err, R_err=R_err,
               spent=cfg.eps - eps_rem, overdraft=max(0.0, -eps_rem), infeasible=infeasible,
               cert_union=cert_union, cert_chain=cert_chain,
               tplan=float(np.mean(tplan)), seed=seed)
    if log:
        res["log"] = LOG
        res["thetas"] = thetas
    return res


# ----------------------------------------------------------------------------
# Revised episode runner: robustness modes, pop-up threats and filter-consistency diagnostics
# ----------------------------------------------------------------------------
def scenario_S2_popup(seed=0, sp=2.0, sR=1.5):
    """S2 with a fifth, silent threat that is unknown a priori and emits only within D_POP of the UAV."""
    scn = scenario_S2(sp, sR)
    rng = np.random.default_rng(30_000_000 + seed)
    while True:
        p = np.array([rng.uniform(28.0, 40.0), rng.uniform(-6.0, 6.0)])
        if all(np.linalg.norm(p - th.m0[:2]) >= 9.0 for th in scn.threats):
            break
    scn.threats.append(make_threat(p[0], p[1], rng.uniform(5.0, 6.5), sp, sR))
    scn.name = "S2P"
    return scn


D_POP = 25.0      # km, range within which a pop-up threat starts to emit
POP_R0 = 20.0     # km, initial range assumed along the first bearing of a pop-up threat


def _bias_vectors(scn, beta):
    """Prior-mean offsets of beta standard deviations towards the start-goal line and towards a longer reach."""
    a = scn.start[:2]; b = scn.goal
    u = (b - a) / np.linalg.norm(b - a)
    out = []
    for th in scn.threats:
        p = th.m0[:2]
        foot = a + u * ((p - a) @ u)
        n = foot - p
        n = n / max(np.linalg.norm(n), 1e-9)
        sp = np.sqrt(th.P0[0, 0]); sR = np.sqrt(th.P0[2, 2])
        out.append(beta * np.array([sp * n[0], sp * n[1], sR]))
    return np.array(out)


def margin_true(x, psi, t, a, theta, th):
    h = np.array([np.cos(psi), np.sin(psi)])
    p = theta[:2] + th.vel * t
    return a @ (x - p + th.mu * theta[2] * h) - theta[2] - th.r


def run_episode2(scn: Scenario, cfg: PlanCfg, seed: int, thetas=None, log=False, inflate_truth=1.0,
                 prior_scale=1.0, bias=0.0, truth_mu=None, truth_r=None, assoc=0.0, hidden=(), policy=None,
                 init_bel=None, keep_bel=False, truth_kappa=None, gate=0.0, deduct_init=False, reserve=0.0):
    """Episode runner used in the revised study.

    bias: prior-mean offset of the truth in prior standard deviations (towards the route and longer reach).
    truth_mu, truth_r: true speed ratio / capture radius (the planner keeps the nominal model values).
    assoc: probability that a received ESM bearing is associated with a wrong threat.
    hidden: indices of threats unknown a priori; they emit only within D_POP and are initialised on detection.
    """
    import copy
    global LAST_OBS
    rng = np.random.default_rng(seed)
    if thetas is None:
        bvec = _bias_vectors(scn, bias) if bias else None
        thetas = sample_truth(scn, rng, inflate=inflate_truth, bias=bvec)
    tscn = copy.deepcopy(scn)
    for th in tscn.threats:
        if truth_mu is not None:
            th.mu = truth_mu
        if truth_r is not None:
            th.r = truth_r
    if truth_kappa is not None:
        krng = np.random.default_rng(77_000_000 + seed)
        for th in tscn.threats:
            th.kappa = float(krng.uniform(*truth_kappa)) if isinstance(truth_kappa, (tuple, list)) else truth_kappa
    J = len(scn.threats)
    active = [j for j in range(J) if j not in hidden]
    bel = {j: (scn.threats[j].m0.copy(), scn.threats[j].P0.copy() * prior_scale ** 2) for j in active}
    if init_bel is not None:
        bel = {j: (np.array(init_bel[j][0], float), np.array(init_bel[j][1], float)) for j in active}
    H0 = sum(entropy_gauss(bel[j][1]) for j in active)

    def pview():
        ps = Scenario(scn.name, scn.start, scn.goal, [scn.threats[j] for j in active], scn.bounds, scn.T_max)
        return ps, [bel[j] for j in active]

    x = scn.start[:2].copy(); psi = float(scn.start[2])
    guide = Guidance(scn.bounds, scn.goal)
    eps_rem = cfg.eps

    def sense(x, t):
        obs = observe(x, t, thetas, tscn, rng)
        obs = [list(o) for o in obs]
        for j in range(J):
            if j in hidden and np.linalg.norm(thetas[j][:2] + scn.threats[j].vel * t - x) > D_POP:
                obs[j][0] = None; obs[j][1] = False; obs[j][2] = False
        if assoc > 0 and len(active) > 1:
            for j in list(active):
                if obs[j][0] is not None and rng.random() < assoc:
                    jj = active[rng.integers(len(active) - 1)]
                    if jj == j:
                        jj = active[-1]
                    obs[j][0], obs[jj][0] = obs[jj][0], obs[j][0]
        return obs

    def assim(obs, x, t):
        for j in active:
            m, P = bel[j]
            bear, alert, lock = obs[j]
            th = scn.threats[j]
            if bear is not None and gate > 0:
                sb = SIG_BL if lock else SIG_B
                dv = m[:2] + th.vel * t - x; rr = dv @ dv
                Hg = np.array([-dv[1] / rr, dv[0] / rr, 0.0])
                if wrap(bear - np.arctan2(dv[1], dv[0])) ** 2 / (Hg @ P @ Hg + sb ** 2) > gate:
                    bear = None
            if bear is not None:
                m, P = update_bearing(m, P, x, t, bear, th, sig_b=SIG_BL if lock else SIG_B)
            m, P = update_alert(m, P, x, t, alert, th, p_fa=P_FA_MODEL)
            m, P = update_alert(m, P, x, t, lock, th, kappa=1.0, sig=SIG_L)
            bel[j] = (m, P)

    def detect(obs, x, t, psi):
        """Initialise hidden threats on their first bearing; returns the initial charge."""
        nonlocal active
        charge = 0.0
        for j in hidden:
            if j in active or obs[j][0] is None:
                continue
            b = obs[j][0]; th = scn.threats[j]
            e = np.array([np.cos(b), np.sin(b)]); n = np.array([-e[1], e[0]])
            m = np.array([x[0] + POP_R0 * e[0], x[1] + POP_R0 * e[1], 6.0])
            Pp = np.zeros((3, 3))
            Pp[:2, :2] = 6.0 ** 2 * np.outer(e, e) + (POP_R0 * SIG_B * 2) ** 2 * np.outer(n, n)
            Pp[2, 2] = 1.5 ** 2
            m[:2] -= th.vel * t
            bel[j] = (m, Pp)
            active = sorted(active + [j])
            # initial charge P(O_{j,k}) of the newly detected threat
            h = np.array([np.cos(psi), np.sin(psi)])
            c = m[:2] + th.vel * t - th.mu * m[2] * h
            a = (x - c) / max(np.linalg.norm(x - c), 1e-9)
            gam = np.array([-a[0], -a[1], th.mu * (a @ h) - 1.0])
            gbar = np.linalg.norm(x - c) - m[2] - th.r
            charge += float(ndtr(-gbar / np.sqrt(gam @ Pp @ gam)))
            a_prev_d[j] = a
        return charge

    obs = sense(x, 0.0)
    LAST_OBS = obs
    a_prev_d = {}
    res_left = reserve * cfg.eps
    c0 = detect(obs, x, 0.0, psi)
    if c0 > 0:
        res_left = 0.0
    eps_rem -= c0
    init_charge = 0.0
    if deduct_init:
        h0 = np.array([np.cos(psi), np.sin(psi)])
        for j in active:
            if j in hidden:
                continue
            th = scn.threats[j]; m, P = bel[j]
            c = m[:2] - th.mu * m[2] * h0
            a = (x - c) / max(np.linalg.norm(x - c), 1e-9)
            gam = np.array([-a[0], -a[1], th.mu * (a @ h0) - 1.0])
            gbar = np.linalg.norm(x - c) - m[2] - th.r
            init_charge += float(ndtr(-gbar / np.sqrt(gam @ P @ gam)))
        eps_rem -= init_charge
    assim(obs, x, 0.0)
    ps, bl = pview()
    a0 = initial_normals(x, psi, bl, ps, 0.0)
    for i, j in enumerate(active):
        a_prev_d[j] = a0[i]
    cert_union = 0.0; cert_chain = 0.0
    violated = False; first_viol = -1; success = False; steps = scn.T_max
    path_len = 0.0; infeasible = 0; tplan = []
    z_list = []; pz = []; nees_sum = 0.0; nees_n = 0; nees_hi = 0; lam_list = []
    violated_s = False; n_seg_only = 0; expo_a = 0; expo_l = 0; min_margin = np.inf
    LOG = dict(x=[x.copy()], psi=[psi], eps_rem=[eps_rem], r1=[], rtot=[], feas=[], M1=[], S1=[], lam=[],
               m=[{j: bel[j][0].copy() for j in active}], P=[{j: bel[j][1].copy() for j in active}],
               plan=[], viol=[], IG=[]) if log else None
    for k in range(scn.T_max):
        ps, bl = pview()
        a_prev = np.array([a_prev_d[j] for j in active])
        t0 = time.perf_counter()
        if policy is not None:
            u, info = policy(x, psi, k, bl, ps, eps_rem - res_left)
        else:
            if cfg.method in ("ccaif", "ccmpc", "pc"):
                zg, extra = cfg.zg, 0.0
            elif cfg.method in ("ce", "cbf", "pcbf"):
                zg, extra = 0.0, cfg.buffer
            else:
                zg, extra = cfg.zg_fixed, 0.0
            guide.compute(guidance_discs(bl, ps, zg, extra, t=k * DT))
            u, info = plan(x, psi, k, bl, ps, cfg, eps_rem - res_left, guide, rng, a_prev=a_prev)
        tplan.append(time.perf_counter() - t0)
        if not info.get("feasible", True):
            infeasible += 1
        spent = info.get("pc_first", info.get("r_first", 0.0)) if cfg.method == "pc" else info.get("r_first", 0.0)
        eps_rem -= spent
        cert_union += info.get("r_first_union", 0.0); cert_chain += info.get("r_first_chain", 0.0)
        if "lam_star" in info:
            lam_list.append(info["lam_star"])
        a_next = info.get("a_next", a_prev)
        psi_old = psi
        psi = wrap(psi + u)
        h = np.array([np.cos(psi), np.sin(psi)])
        x_pred = x + L * h + WIND * DT
        x_new = x + L * h + Q_STD * rng.standard_normal(2)
        t = (k + 1) * DT
        # filter-consistency diagnostics for the charged half-space event of the executed step
        for i, j in enumerate(active):
            th = scn.threats[j]; m, P = bel[j]; a = a_next[i]
            gam = np.array([-a[0], -a[1], th.mu * (a @ h) - 1.0])
            gbar = a @ (x_pred - (m[:2] + th.vel * t) + th.mu * m[2] * h) - m[2] - th.r
            sd = np.sqrt(gam @ P @ gam + Q_STD ** 2)
            gt = margin_true(x_new, psi, t, a, thetas[j], th)
            zz = (gt - gbar) / sd
            if gbar / sd < 6.0:
                z_list.append(float(zz))
            pp = float(ndtr(-gbar / sd))
            if pp > 1e-5:
                pz.append((pp, int(gt <= 0)))
        path_len += np.linalg.norm(x_new - x)
        x_old_ = x.copy()
        x = x_new
        for i, j in enumerate(active):
            a_prev_d[j] = a_next[i]
        v_samp = any(ez_contains(x, psi, thetas[j], tscn.threats[j], t) for j in range(J))
        v_now = v_samp or any(segment_enters(x_old_, x, psi, t - DT, thetas[j], tscn.threats[j])
                              for j in range(J))
        violated_s |= v_samp
        if v_now and not v_samp:
            n_seg_only += 1
        for j in range(J):
            thj = tscn.threats[j]
            pj = thetas[j][:2] + thj.vel * t
            dj = np.linalg.norm(x - pj)
            expo_a += int(dj <= thj.kappa * thetas[j][2]); expo_l += int(dj <= thetas[j][2])
            cj = pj - thj.mu * thetas[j][2] * h
            min_margin = min(min_margin, np.linalg.norm(x - cj) - thetas[j][2] - thj.r)
        if v_now and not violated:
            violated = True; first_viol = k + 1
        obs = sense(x, t)
        LAST_OBS = obs
        ck = detect(obs, x, t, psi)
        if ck > 0:
            res_left = 0.0
        eps_rem -= ck
        assim(obs, x, t)
        for j in active:
            e = thetas[j] - bel[j][0]
            nv = float(e @ np.linalg.solve(bel[j][1], e))
            nees_sum += nv; nees_n += 1; nees_hi += int(nv > 7.815)
        if log:
            LOG["x"].append(x.copy()); LOG["psi"].append(psi); LOG["eps_rem"].append(eps_rem)
            LOG["r1"].append(spent); LOG["rtot"].append(info.get("r_tot", 0.0)); LOG["feas"].append(info.get("feasible", True))
            LOG["M1"].append(info.get("M1")); LOG["S1"].append(info.get("S1")); LOG["lam"].append(info.get("lam_star", np.nan))
            LOG["m"].append({j: bel[j][0].copy() for j in active}); LOG["P"].append({j: bel[j][1].copy() for j in active})
            LOG["plan"].append(info.get("plan_xy")); LOG["viol"].append(v_now); LOG["IG"].append(info.get("IG", 0.0))
            LOG.setdefault("budget", []).append(cfg.omega * max(eps_rem + spent, cfg.eps_floor * cfg.eps, 0.0))
            LOG.setdefault("active", []).append(list(active))
            LOG.setdefault("binding", []).append(info.get("binding", False))
        if np.linalg.norm(x - scn.goal) <= GOAL_R:
            success = True; steps = k + 1
            break
    H1 = sum(entropy_gauss(bel[j][1]) for j in active)
    pos_err = np.mean([np.linalg.norm(bel[j][0][:2] - thetas[j][:2]) for j in active])
    R_err = np.mean([abs(bel[j][0][2] - thetas[j][2]) for j in active])
    res = dict(violated=violated, first_viol=first_viol, success=success, steps=steps,
               time=steps * DT, path=path_len, info_gain=H0 - H1, pos_err=pos_err, R_err=R_err,
               spent=cfg.eps - eps_rem, overdraft=max(0.0, -eps_rem), infeasible=infeasible,
               cert_union=cert_union, cert_chain=cert_chain, tplan=float(np.mean(tplan)), seed=seed,
               z=z_list, pz=pz, nees_sum=nees_sum, nees_n=nees_n, nees_hi=nees_hi,
               lam_med=float(np.median(lam_list)) if lam_list else np.nan,
               pos_err_j=[float(np.linalg.norm(bel[j][0][:2] - thetas[j][:2])) for j in active],
               R_err_j=[float(abs(bel[j][0][2] - thetas[j][2])) for j in active],
               violated_s=violated_s, n_seg_only=n_seg_only, expo_a=expo_a * DT, expo_l=expo_l * DT,
               min_margin=float(min_margin), init_charge=init_charge)
    if keep_bel:
        res["bel"] = {int(j): (bel[j][0].tolist(), bel[j][1].tolist()) for j in active}
        res["theta"] = np.asarray(thetas).tolist()
    if log:
        res["log"] = LOG
        res["thetas"] = thetas
    return res

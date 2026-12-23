"""Precision that soft selection needs for a safe choice at the binding steps of S1 missions (Corollary 1).

The JCC-AIF planner (eta = 4) flies S1 missions; at every step on which its constraint binds, the belief, the
heading set and the remaining budget are frozen and the soft objective G + lambda N is evaluated for a grid of
track-mode bearing noise levels. A policy is safe if its chained horizon risk is within the spending limit.
The required precision is the smallest lambda beyond which the soft minimiser is safe for every larger lambda.

usage: python3 soft_threshold.py OUT.npz [first_seed] [n_missions]
"""
import sys, os, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import ccaif as C

ETA = 4.0
MCC = dict(method="ccaif", eps_floor=0.0, n_term=4, omega=0.25, turnpt=True, eta=ETA, eps=0.05)
SIGS = np.geomspace(0.05, 8.0, 23)                        # deg
LG = np.concatenate([[0.0], np.logspace(-3, 7, 1201)])    # lambda grid


def capture(seeds):
    states, orig = [], C.plan

    def wrap(x, psi, k, beliefs, scn, cfg, eps_rem, guide, rng=None, a_prev=None):
        u, info = orig(x, psi, k, beliefs, scn, cfg, eps_rem, guide, rng, a_prev=a_prev)
        if info.get("binding"):
            states.append(dict(x=np.array(x, float), psi=float(psi), k=int(k), bel=copy.deepcopy(beliefs), scn=scn, cfg=cfg,
                               eps_rem=float(eps_rem), guide=copy.deepcopy(guide),
                               a_prev=None if a_prev is None else np.array(a_prev)))
        return u, info

    C.plan = wrap
    C.SIG_BL = np.deg2rad(1.0)
    try:
        for seed in seeds:
            C.run_episode2(C.scenario_S1(), C.PlanCfg(**MCC), seed)
    finally:
        C.plan = orig
    return states


def threshold(G, N, safe):
    vs = (G[safe][None, :] + LG[:, None] * N[safe][None, :]).min(1)
    vu = (G[~safe][None, :] + LG[:, None] * N[~safe][None, :]).min(1)
    ok = vs < vu
    if not ok[-1]:
        return np.inf
    bad = np.where(~ok)[0]
    return LG[bad[-1] + 1] if len(bad) else 0.0


def evaluate(st):
    cfg, scn, x, psi, k, bel = st["cfg"], st["scn"], st["x"], st["psi"], st["k"], st["bel"]
    C.TURNPT = cfg.turnpt
    X, Y, hx, hy, u, idx = C.rollout(x, psi, cfg.H)
    tvec = (k + 1 + np.arange(cfg.H)) * C.DT
    q_var = C.Q_STD ** 2 * (1 + np.arange(cfg.H))[None, :]
    a_prev = st["a_prev"] if st["a_prev"] is not None else C.initial_normals(x, psi, bel, scn, k * C.DT)
    M, Sd, r, rc, A1 = C.risk_terms(x, psi, a_prev, X, Y, hx, hy, k * C.DT, tvec, bel, scn, q_var)
    prag = st["guide"].interp(X, Y).sum(1) / cfg.ell + cfg.c_turn * ((u / C.TURNS.max()) ** 2).sum(1)
    chain = rc.sum((1, 2)) + C.continuation_risk(X, Y, hx, hy, tvec, bel, scn, cfg.n_term)
    safe = chain <= cfg.omega * max(st["eps_rem"], cfg.eps_floor * cfg.eps, 0.0)
    N = r.sum((1, 2))
    out = np.full(len(SIGS), np.nan)
    if safe.all() or (~safe).all():
        return out
    for i, sg in enumerate(SIGS):
        C.SIG_BL = np.deg2rad(sg)
        G = prag - ETA * C.fisher_info(X, Y, tvec, bel, scn).sum(1)
        out[i] = threshold(G, N, safe)
    return out


if __name__ == "__main__":
    out = sys.argv[1]
    s0 = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    states = capture(range(s0, s0 + n))
    lam = np.array([evaluate(st) for st in states])
    np.savez(out, sigma_deg=SIGS, lam=lam, eta=ETA, seeds=np.arange(s0, s0 + n))
    print(len(states), "binding steps written to", out)

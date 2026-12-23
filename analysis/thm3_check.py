"""Validation of Theorem 3 on the one-step reconnaissance subproblem at belief snapshots of S1 missions (eta=16)."""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[1]; RES = str(ROOT / "results")
import sys, pickle, numpy as np
sys.path.insert(0, str(ROOT / "sim"))
import ccaif as C
from scipy.special import ndtr, ndtri
cfg = C.PlanCfg(method="ccaif", eps=0.05, eta=16.0, eps_floor=0.0, n_term=4, omega=0.25, turnpt=True)
snaps = []
for seed in range(30000, 30030):
    scn = C.scenario_S1()
    r = C.run_episode2(scn, cfg, seed, log=True)
    Lg = r["log"]
    for k in range(0, len(Lg["x"]) - 1, 2):
        m = Lg["m"][k][0]; P = Lg["P"][k][0]
        if np.linalg.norm(Lg["x"][k] - m[:2]) < 16.0:
            snaps.append((seed, k, Lg["x"][k].copy(), float(Lg["psi"][k]), m.copy(), P.copy()))
print("snapshots", len(snaps), flush=True)
th = C.scenario_S1().threats[0]
rows = []
for (seed, k, x, psi, m, P) in snaps:
    t = (k + 1) * C.DT
    for name, du in [("coarse", np.deg2rad(np.array([-30, -15, 0, 15, 30.0]))), ("fine", np.deg2rad(np.arange(-30, 30.01, 1.0)))]:
        ps = psi + du
        X = x[0] + C.L * np.cos(ps); Y = x[1] + C.L * np.sin(ps)
        E = C.fisher_info(X[:, None], Y[:, None], np.array([t]), [(m, P)], C.scenario_S1())[:, 0]
        hx, hy = np.cos(ps), np.sin(ps)
        cx = m[0] - th.mu * m[2] * hx; cy = m[1] - th.mu * m[2] * hy
        dx, dy = X - cx, Y - cy; dist = np.hypot(dx, dy); ax, ay = dx / dist, dy / dist
        gbar = dist - m[2] - th.r
        gam = np.stack([-ax, -ay, th.mu * (ax * hx + ay * hy) - 1.0], -1)
        s = np.sqrt(np.einsum("ni,ij,nj->n", gam, P, gam) + C.Q_STD ** 2)
        for delta in [1e-2, 1e-3, 1e-4]:
            z = float(ndtri(1 - delta)); sig = gbar - z * s
            feas = sig >= 0
            if not feas.any() or feas[int(E.argmax())]:
                continue
            i = int(np.where(feas, E, -np.inf).argmax())
            nb = [j for j in (i - 1, i + 1) if 0 <= j < len(E)]
            ell = max(abs(sig[j] - sig[i]) for j in nb)
            better = any(E[j] > E[i] for j in nb)
            rows.append(dict(seed=seed, k=k, grid=name, delta=delta, z=z, s=s[i], gbar=gbar[i], slack=sig[i], ell=ell,
                             improving_nb=better))
pickle.dump(rows, open(RES + "/thm3_check.pkl", "wb"))
import collections
for g in ["coarse", "fine"]:
    for dl in [1e-2, 1e-3, 1e-4]:
        a = [r for r in rows if r["grid"] == g and r["delta"] == dl]
        if not a: continue
        sl = np.array([r["slack"] for r in a]); el = np.array([r["ell"] for r in a])
        print(g, dl, "n", len(a), "slack med %.3f max %.3f" % (np.median(sl), sl.max()), "ell med %.3f" % np.median(el),
              "slack<=ell %.3f" % np.mean(sl <= el + 1e-9), "nb improving %.3f" % np.mean([r["improving_nb"] for r in a]))

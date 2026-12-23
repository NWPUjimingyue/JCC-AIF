"""Single-core planning-time benchmark (median over decision steps of logged S2 states)."""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[1]; RES = str(ROOT / "results")
import sys, os, pickle, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import ccaif as C
MCC = dict(eps_floor=0.0, n_term=4, omega=0.25, turnpt=True)
runs = pickle.load(open(RES + "/show/fig_s2_20061.pkl", "rb"))
lg = runs["JCC-AIF"]["log"]; s2 = C.scenario_S2()
ks = list(range(0, len(lg["x"]) - 1, 2))
def bench(cfg, scn, nT=4, reps=1):
    g = C.Guidance(scn.bounds, scn.goal); rng = np.random.default_rng(0); ts = []; tg = []
    for k in ks:
        bel = [(lg["m"][k][j % 4] + np.array([0, 3.0 * (j // 4), 0]), lg["P"][k][j % 4]) for j in range(nT)]
        t0 = time.perf_counter()
        zg = cfg.zg if cfg.method in ("ccaif", "ccmpc", "pc") else (0.0 if cfg.method in ("ce", "cbf", "pcbf") else cfg.zg_fixed)
        g.compute(C.guidance_discs(bel, scn, zg, cfg.buffer, t=k * C.DT)); t1 = time.perf_counter()
        C.plan(lg["x"][k], lg["psi"][k], k, bel, scn, cfg, max(lg["eps_rem"][k], 1e-3), g, rng)
        ts.append(time.perf_counter() - t0); tg.append(t1 - t0)
    return 1e3 * float(np.median(ts)), 1e3 * float(np.median(tg))
out = {}
cfgs = {"JCC-AIF": C.PlanCfg(method="ccaif", eta=1.0, **MCC), "CC-MPC": C.PlanCfg(method="ccmpc", **MCC),
        "L-AIF": C.PlanCfg(method="soft", lam_mode="dual", zg_fixed=1.0, omega=0.25, turnpt=True, eta=1.0),
        "PC-CC": C.PlanCfg(method="pc", eps_floor=0.0, n_samples=1000, omega=0.25),
        "Soft-AIF": C.PlanCfg(method="soft", eta=1.0, lam=10, zg_fixed=1.0, turnpt=True),
        "CE-EZ": C.PlanCfg(method="ce", buffer=1.0), "CBF": C.PlanCfg(method="cbf", eta=1.0, buffer=1.0),
        "P-CBF": C.PlanCfg(method="pcbf", eta=1.0, buffer=1.0)}
for nm, cfg in cfgs.items():
    out[nm] = bench(cfg, s2); print(nm, out[nm], flush=True)
grid = {}
for H in [2, 3, 4, 5]:
    for nT in [1, 2, 4, 8]:
        scn = C.Scenario("b", s2.start, s2.goal, [s2.threats[j % 4] for j in range(nT)], s2.bounds, s2.T_max)
        grid[f"{H}_{nT}"] = bench(C.PlanCfg(method="ccaif", eta=1.0, H=H, **MCC), scn, nT)
        print(H, nT, grid[f"{H}_{nT}"], flush=True)
json.dump(dict(methods=out, grid=grid), open(RES + "/bench2.json", "w"))

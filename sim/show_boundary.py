"""Logged S1 missions (eta = 16) for the boundary-seeking analysis."""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[1]; RES = str(ROOT / "results")
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import ccaif as C
MCC = dict(method="ccaif", eps_floor=0.0, n_term=4, omega=0.25, turnpt=True, eta=16.0)

def job(seed):
    s1 = C.scenario_S1()
    r = C.run_episode2(s1, C.PlanCfg(**MCC), seed, log=True)
    lg = r["log"]; th = C.sample_truth(s1, np.random.default_rng(seed))[0]
    X = np.array(lg["x"]); Ps = np.array(lg["psi"])
    T1 = s1.threats[0]
    h = np.stack([np.cos(Ps), np.sin(Ps)], 1)
    c = th[:2][None] - T1.mu * th[2] * h
    gtrue = np.linalg.norm(X - c, axis=1) - th[2] - T1.r
    M1 = np.array([m[0] if m is not None else np.nan for m in lg["M1"]])
    S1 = np.array([s[0] if s is not None else np.nan for s in lg["S1"]])
    sR = np.array([np.sqrt(P[0][2, 2]) for P in lg["P"]]); sp = np.array([np.sqrt(np.linalg.eigvalsh(P[0][:2, :2]).max()) for P in lg["P"]])
    return dict(seed=seed, M1=M1, S1=S1, rtot=np.array(lg["rtot"]), budget=np.array(lg["budget"]), binding=np.array(lg["binding"]),
                lam=np.array(lg["lam"]), gtrue=gtrue, sR=sR, sp=sp, violated=r["violated"], time=r["time"], x=X, theta=th)

if __name__ == "__main__":
    with Pool(1) as p:
        data = p.map(job, range(10000, 10100))
    pickle.dump(data, open(RES + "/show/boundary_logs.pkl", "wb"))
    print("viol", np.mean([d["violated"] for d in data]), "binding steps", sum(d["binding"].sum() for d in data))

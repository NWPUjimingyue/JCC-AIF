"""Logged S1 missions (eta = 16) with the full threat covariance at every step, for the standoff contraction analysis."""
import sys, os, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import ccaif as C
MCC = dict(method="ccaif", eps_floor=0.0, n_term=4, omega=0.25, turnpt=True, eta=16.0)

def job(seed):
    s1 = C.scenario_S1()
    r = C.run_episode2(s1, C.PlanCfg(**MCC), seed, log=True)
    lg = r["log"]; th = C.sample_truth(s1, np.random.default_rng(seed))[0]
    P = np.array([p[0] for p in lg["P"]])
    M1 = np.array([m[0] if m is not None else np.nan for m in lg["M1"]])
    S1 = np.array([s[0] if s is not None else np.nan for s in lg["S1"]])
    return dict(seed=seed, P=P, M1=M1, S1=S1, binding=np.array(lg["binding"]), violated=r["violated"], time=r["time"])

if __name__ == "__main__":
    out = sys.argv[1]; seeds = range(int(sys.argv[2]), int(sys.argv[3]))
    t0 = time.time()
    with Pool(2) as p:
        data = p.map(job, seeds)
    pickle.dump(data, open(out, "wb"))
    print("done", len(data), round(time.time() - t0, 1), "s")

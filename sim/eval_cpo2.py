"""Evaluate the retrained CPO policy with the shared episode runner (segment-level violations)."""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[1]; RES = str(ROOT / "results")
import sys, os, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import jax.numpy as jnp
import ccaif as C
import cpo as P

M = pickle.load(open(RES + "/cpo2_model.pkl", "rb"))
PS = None

def make_policy(seed):
    env = P.BatchEnv(C.scenario_S2, 1, 0); env.reset()
    rng = np.random.default_rng(10 ** 7 + seed)
    def policy(x, psi, k, bl, ps, eps_rem):
        global PS
        if PS is None:
            PS = P.unflat(jnp.array(M["v"]), [(jnp.array(W), jnp.array(b)) for W, b in M["like"]])
        env.x[0] = x; env.psi[0] = psi; env.k[0] = k
        for j, (m, Pm) in enumerate(bl):
            env.m[0, j] = m; env.P[0, j] = Pm
        obs = C.LAST_OBS
        env.alert[0] = np.array([float(o[1]) for o in obs]); env.lock[0] = np.array([float(o[2]) for o in obs])
        lg = np.asarray(P.logits_fn(PS, env.features()))[0]; pr = np.exp(lg - lg.max()); pr /= pr.sum()
        a = int(rng.choice(len(pr), p=pr))
        return float(C.TURNS[a]), dict(feasible=True)
    return policy

def job(seed):
    r = C.run_episode2(C.scenario_S2(), C.PlanCfg(method="ce"), seed, policy=make_policy(seed))
    keep = ["violated", "violated_s", "success", "time", "info_gain", "pos_err", "R_err", "tplan", "seed", "expo_a"]
    return {k: (float(r[k]) if not isinstance(r[k], list) else r[k]) for k in keep}

if __name__ == "__main__":
    with Pool(2) as p:
        res = p.map(job, range(20000, 20500), chunksize=10)
    json.dump(dict(cpo=dict(cfg=dict(method="cpo", hidden=128, iters=800), res=res)), open(RES + "/q11_cpo_S2.json", "w"))
    print("viol", np.mean([r["violated"] for r in res]), "succ", np.mean([r["success"] for r in res]),
          "time", np.median([r["time"] for r in res]), "IG", np.mean([r["info_gain"] for r in res]))

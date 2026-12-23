"""Monte Carlo driver for the revised study (checkpointed, multiprocessing)."""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[1]; RES = str(ROOT / "results")
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import ccaif as C

RES = RES

# nominal configurations of the revised study
MCC = dict(method="ccaif", eps_floor=0.0, n_term=4, omega=0.25, turnpt=True)
CCMPC = dict(method="ccmpc", eps_floor=0.0, n_term=4, omega=0.25, turnpt=True)
SOFT = dict(method="soft", lam=10, zg_fixed=1.0)
LAGR = dict(method="soft", lam_mode="dual", zg_fixed=1.0, omega=0.25, turnpt=True)
PCCC = dict(method="pc", eps_floor=0.0, n_samples=1000, omega=0.25)
CE = dict(method="ce")
CBF = dict(method="cbf")
PCBF = dict(method="pcbf")

KEEP = ["init_charge", "violated", "violated_s", "n_seg_only", "first_viol", "success", "steps", "time", "path", "info_gain",
        "pos_err", "R_err", "spent", "overdraft", "infeasible", "cert_union", "cert_chain", "tplan", "seed",
        "nees_sum", "nees_n", "nees_hi", "lam_med", "pos_err_j", "R_err_j", "expo_a", "expo_l", "min_margin"]


def _scn(name, seed, kw):
    if name == "S3":
        return C.scenario_S3(seed, kw.get("n_T", 4))
    if name == "S2P":
        return C.scenario_S2_popup(seed)
    return getattr(C, "scenario_" + name)(**kw.get("scn_kw", {}))


def job(a):
    cname, scn_name, cfgd, seed, ex = a
    C.SIG_BL = np.deg2rad(ex.get("sig_bl", 1.0))
    scn = _scn(scn_name, seed, ex)
    if "truth_kappa" in ex:
        tk = ex["truth_kappa"]
    cfg = C.PlanCfg(**cfgd)
    kw = {k: ex[k] for k in ("bias", "truth_mu", "truth_r", "assoc", "inflate_truth", "prior_scale", "init_bel",
                             "keep_bel", "gate", "deduct_init", "reserve") if k in ex}
    if scn_name == "S2P":
        kw["hidden"] = (4,)
    if "init_bel_map" in ex:
        kw["init_bel"] = {int(j): v for j, v in ex["init_bel_map"][str(seed)].items()}
        kw["thetas"] = np.array(ex["theta_map"][str(seed)])
    if "truth_kappa" in ex:
        kw["truth_kappa"] = tuple(ex["truth_kappa"]) if isinstance(ex["truth_kappa"], list) else ex["truth_kappa"]
    if "plan_kappa" in ex:
        k0 = scn.threats[0].kappa
        for th in scn.threats:
            th.kappa = ex["plan_kappa"]
        tk = ex.get("truth_kappa", k0)
        kw["truth_kappa"] = tuple(tk) if isinstance(tk, list) else tk
    r = C.run_episode2(scn, cfg, seed, **kw)
    out = {k: r[k] for k in KEEP if k in r}
    if ex.get("keep_z"):
        out["z"] = r["z"]; out["pz"] = r["pz"]
    if ex.get("keep_bel"):
        out["bel"] = r["bel"]; out["theta"] = r["theta"]
    out = {k: (float(v) if isinstance(v, (np.floating, np.integer, np.bool_, bool, int, float)) else v) for k, v in out.items()}
    return cname, out


def run(name, specs, procs=2):
    """specs: list of (config name, scenario, cfg dict, seeds, extra dict)."""
    path = os.path.join(RES, name + ".json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    jobs = []
    for cname, scn, cfgd, seeds, ex in specs:
        done = {int(r["seed"]) for r in out.get(cname, {}).get("res", [])}
        out.setdefault(cname, dict(cfg=cfgd, scn=scn,
                                   extra={k: v for k, v in ex.items() if k not in ("keep_z", "init_bel_map", "theta_map")},
                                   res=[]))
        jobs += [(cname, scn, cfgd, int(s), ex) for s in seeds if int(s) not in done]
    t0 = time.time(); last = t0
    print(f"[{name}] {len(jobs)} jobs", flush=True)
    if jobs:
        with Pool(procs) as p:
            for i, (cname, r) in enumerate(p.imap_unordered(job, jobs, chunksize=2)):
                out[cname]["res"].append(r)
                if time.time() - last > 90 or i == len(jobs) - 1:
                    json.dump(out, open(path + ".tmp", "w")); os.replace(path + ".tmp", path); last = time.time()
                    print(f"[{name}] {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    for cname in out:
        rr = out[cname]["res"]
        if rr:
            print(f"[{name}] {cname}: n={len(rr)} viol={np.mean([r['violated'] for r in rr]):.4f} "
                  f"succ={np.mean([r['success'] for r in rr]):.3f} time={np.mean([r['time'] for r in rr]):.0f} "
                  f"cert={np.mean([r['spent'] for r in rr]):.4f} od={np.mean([r['overdraft'] > 0 for r in rr]):.3f}",
                  flush=True)
    return out

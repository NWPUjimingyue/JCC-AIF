"""High-fidelity closed loop: lock-triggered launches, missile-warning evasion, transit and reconnaissance."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import ccaif as C
import hifi as Hf
from run3 import MCC, CCMPC, SOFT, LAGR, CE, CBF, PCBF, RES

def job(a):
    cname, scn_name, cfgd, seed, ex = a
    scn = getattr(C, "scenario_" + scn_name)()
    r = Hf.run_hifi(scn, C.PlanCfg(**cfgd), seed, **ex)
    r = {k: (float(v) if isinstance(v, (np.floating, np.integer, np.bool_, bool, int, float)) else v) for k, v in r.items()}
    return cname, r

def run(name, specs):
    path = os.path.join(RES, name + ".json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    jobs = []
    for cname, scn, cfgd, seeds, ex in specs:
        done = {int(r["seed"]) for r in out.get(cname, {}).get("res", [])}
        out.setdefault(cname, dict(cfg=cfgd, scn=scn, extra=ex, res=[]))
        jobs += [(cname, scn, cfgd, int(s), ex) for s in seeds if int(s) not in done]
    print(f"[{name}] {len(jobs)} jobs", flush=True); t0 = time.time(); last = t0
    with Pool(2) as p:
        for i, (cname, r) in enumerate(p.imap_unordered(job, jobs, chunksize=2)):
            out[cname]["res"].append(r)
            if time.time() - last > 90 or i == len(jobs) - 1:
                json.dump(out, open(path + ".tmp", "w")); os.replace(path + ".tmp", path); last = time.time()
                print(f"[{name}] {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    for cname, d in out.items():
        rr = d["res"]
        print(cname, len(rr), "entered %.3f launch %.2f hit %.3f succ %.3f time %.0f" % (
            np.mean([r["entered"] for r in rr]), np.mean([r["launches"] for r in rr]), np.mean([r["hits"] > 0 for r in rr]),
            np.mean([r["success"] for r in rr]), np.mean([r["time"] for r in rr])), flush=True)

if __name__ == "__main__":
    LE = dict(doctrine="lock", evade=True)
    s2 = range(70000, 70200); s1 = range(71000, 71200)
    specs = [(nm, "S2", c, s2, LE) for nm, c in [("mcc", dict(MCC, eta=1.0, eps=0.05)), ("ccmpc", dict(CCMPC, eps=0.05)),
                                                   ("soft10", dict(SOFT, eta=1.0)), ("lagr", dict(LAGR, eta=1.0, eps=0.05)),
                                                   ("ce1", dict(CE, buffer=1.0)), ("pcbf1", dict(PCBF, eta=1.0, buffer=1.0)),
                                                   ("cbf1", dict(CBF, eta=1.0, buffer=1.0))]]
    specs += [(f"recon_{nm}", "S1", c, s1, LE) for nm, c in [("mcc", dict(MCC, eta=4.0, eps=0.05)), ("ccmpc", dict(CCMPC, eps=0.05)),
                                                             ("soft10", dict(SOFT, eta=4.0)), ("lagr", dict(LAGR, eta=4.0, eps=0.05))]]
    for tag, q, dr, w in [("m_none", 0.05, 0.0, False), ("m_dr", 0.05, 0.3, True), ("m_q", 0.12, 0.0, True), ("m_big", 0.2, 0.3, True)]:
        specs.append((f"mcc_{tag}", "S2", dict(MCC, eta=1.0, eps=0.05), s2, dict(LE, q_plan=q, dr_plan=dr, wind_est=w)))
    run("q6_hifi", specs)
    print("Q6 DONE", flush=True)

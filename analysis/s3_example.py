from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[1]; RES = str(ROOT / "results")
import sys, pickle
sys.path.insert(0, str(ROOT / "sim"))
import ccaif as C
MCC = dict(eps_floor=0.0, n_term=4, omega=0.25, turnpt=True)
for SEED in [int(a) for a in sys.argv[1:]]:
    scn = C.scenario_S3(SEED, 8)
    runs = {nm: C.run_episode2(scn, cfg, SEED, log=True) for nm, cfg in
            [("JCC-AIF", C.PlanCfg(method="ccaif", eta=1.0, eps=0.05, **MCC)), ("CE-EZ", C.PlanCfg(method="ce", buffer=1.0))]}
    print(SEED, {nm: (r["violated"], r["success"], r["time"], round(r["spent"], 4)) for nm, r in runs.items()}, flush=True)
    pickle.dump(runs, open(f"{RES}/show/s3_ex_{SEED}.pkl", "wb"))

from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[1]; RES = str(ROOT / "results")
import sys, pickle, numpy as np
sys.path.insert(0, str(ROOT / "sim"))
import ccaif as C
out = {}
for eta in [2.0, 4.0, 8.0, 16.0]:
    for nm, cfg in [("soft10", C.PlanCfg(method="soft", lam=10, zg_fixed=1.0, eta=eta)),
                    ("mcc", C.PlanCfg(method="ccaif", eps=0.05, eta=eta, eps_floor=0.0, n_term=4, omega=0.25, turnpt=True))]:
        rows = []
        for seed in range(30000, 30040):
            scn = C.scenario_S1()
            r = C.run_episode2(scn, cfg, seed, log=True)
            X = np.array(r["log"]["x"]); th = r["thetas"][0]
            d = np.linalg.norm(X - th[:2], axis=1); i = int(d.argmin())
            # alerts and locks received: count via kappa*R and R ranges along path (true)
            rows.append(dict(viol=r["violated"], dmin=d[i], side=np.sign(X[i, 1] - th[1]), ymin=X[:, 1].min(), ymax=X[:, 1].max(),
                             frac_alert=np.mean(d <= 2.0 * th[2]), frac_lock=np.mean(d <= th[2]), R=th[2], t=r["time"],
                             x=X))
        out[(nm, eta)] = rows
        a = rows
        print(nm, eta, "viol %.2f" % np.mean([q["viol"] for q in a]), "dmin %.1f" % np.median([q["dmin"] for q in a]),
              "north %.2f" % np.mean([q["side"] > 0 for q in a]), "fracA %.2f" % np.mean([q["frac_alert"] for q in a]),
              "dmin/R %.2f" % np.median([q["dmin"] / q["R"] for q in a]), flush=True)
pickle.dump(out, open(RES + "/eta_mech.pkl", "wb"))

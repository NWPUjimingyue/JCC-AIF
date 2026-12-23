import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
s1 = range(30000, 30150)
M = [("mcc", dict(MCC, eta=4.0, eps=0.05)), ("ccmpc", dict(CCMPC, eps=0.05)), ("soft10", dict(SOFT, eta=4.0))]
specs = []
for nm, c in M:
    specs.append((f"{nm}_nom", "S1", c, s1, {}))
    for inf in [1.25, 1.5, 2.0]:
        specs.append((f"{nm}_inf{inf}", "S1", c, s1, dict(inflate_truth=inf)))
    for b in [0.5, 1.0, 1.5]:
        specs.append((f"{nm}_bias{b}", "S1", c, s1, dict(bias=b)))
    for mu in [0.6, 0.7]:
        specs.append((f"{nm}_mu{mu}", "S1", c, s1, dict(truth_mu=mu)))
    for kp in [1.6, 2.5]:
        specs.append((f"{nm}_kap{kp}", "S1", c, s1, dict(truth_kappa=kp)))
for tag, ex in [("inf2.0", dict(inflate_truth=2.0)), ("bias1.5", dict(bias=1.5)), ("mu0.7", dict(truth_mu=0.7)),
                ("kap1.6", dict(truth_kappa=1.6))]:
    specs.append((f"mccinfl_{tag}", "S1", dict(MCC, eta=4.0, eps=0.05), s1, dict(ex, prior_scale=1.5)))
for sc in [0.5, 2.0]:
    for nm, c in [("mcc", dict(MCC, eta=4.0, eps=0.05)), ("soft10", dict(SOFT, eta=4.0)), ("soft50", dict(SOFT, eta=4.0, lam=50)),
                  ("lagr", dict(LAGR, eta=4.0, eps=0.05)), ("ce2", dict(CE, buffer=2.0))]:
        specs.append((f"{nm}_sc{sc}", "S1", c, s1, dict(scn_kw=dict(sp=2.0 * sc, sR=1.5 * sc))))
for sb in [0.5, 0.2]:
    for nm, c in [("mcc", dict(MCC, eta=4.0, eps=0.05)), ("soft10", dict(SOFT, eta=4.0)), ("soft50", dict(SOFT, eta=4.0, lam=50)),
                  ("softeta", dict(SOFT, eta=4.0, lam_mode="eta")), ("lagr", dict(LAGR, eta=4.0, eps=0.05)), ("ce2", dict(CE, buffer=2.0))]:
        specs.append((f"{nm}_sb{sb}", "S1", c, s1, dict(sig_bl=sb)))
for nm, c in [("soft50", dict(SOFT, eta=4.0, lam=50)), ("softeta", dict(SOFT, eta=4.0, lam_mode="eta")),
              ("lagr", dict(LAGR, eta=4.0, eps=0.05)), ("ce2", dict(CE, buffer=2.0))]:
    specs.append((f"{nm}_nom", "S1", c, s1, {}))
run("q7_robust_S1", specs)
s2 = range(40000, 40150)
M2 = [("mcc", dict(MCC, eta=1.0, eps=0.05)), ("ccmpc", dict(CCMPC, eps=0.05)), ("soft10", dict(SOFT, eta=1.0))]
specs = []
for nm, c in M2:
    for p in [0.1, 0.2]:
        specs.append((f"{nm}_assoc{p}", "S2", c, s2, dict(assoc=p)))
    specs.append((f"{nm}_popup", "S2P", c, s2, {}))
specs.append(("ce1_popup", "S2P", dict(CE, buffer=1.0), s2, {}))
specs.append(("ce2_popup", "S2P", dict(CE, buffer=2.0), s2, {}))
specs.append(("lagr_popup", "S2P", dict(LAGR, eta=1.0, eps=0.05), s2, {}))
run("q7_robust_S2", specs)
print("Q7 DONE", flush=True)

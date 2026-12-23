import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
seeds = range(10000, 10300)
specs = [("ccmpc", "S1", dict(CCMPC, eps=0.05), seeds, dict(keep_bel=True))]
for eta in [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]:
    specs += [(f"mcc_eta{eta}", "S1", dict(MCC, eta=eta, eps=0.05), seeds, dict(keep_bel=True)),
              (f"soft10_eta{eta}", "S1", dict(SOFT, eta=eta), seeds, {}),
              (f"softeta_eta{eta}", "S1", dict(SOFT, eta=eta, lam_mode="eta"), seeds, {}),
              (f"lagr_eta{eta}", "S1", dict(LAGR, eta=eta, eps=0.05), seeds, {})]
for e in [0.01, 0.2]:
    for eta in [1.0, 4.0, 16.0]:
        specs.append((f"mcc_eps{e}_eta{eta}", "S1", dict(MCC, eta=eta, eps=e), seeds, {}))
run("q3_eta_S1", specs)
print("Q3 DONE", flush=True)

"""S2 with random true alert-range ratios kappa_j ~ U[1.6, 2.5]; nominal planning model (2.0) or the lower bound (1.6)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
s2 = range(70000, 70300)
M = [("mcc", dict(MCC, eta=1.0, eps=0.05)), ("ccmpc", dict(CCMPC, eps=0.05)), ("lagr", dict(LAGR, eta=1.0, eps=0.05)),
     ("soft10", dict(SOFT, eta=1.0)), ("soft50", dict(SOFT, eta=1.0, lam=50)), ("ce1", dict(CE, buffer=1.0)),
     ("ce2", dict(CE, buffer=2.0)), ("pcbf1", dict(PCBF, buffer=1.0))]
specs = []
for nm, c in M:
    specs.append((f"{nm}_knom", "S2", c, s2, dict(truth_kappa=[1.6, 2.5])))
    specs.append((f"{nm}_klow", "S2", c, s2, dict(truth_kappa=[1.6, 2.5], plan_kappa=1.6)))
run("q16_kappa_S2", specs)
print("Q16 DONE", flush=True)

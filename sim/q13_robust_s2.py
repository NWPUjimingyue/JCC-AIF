import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
s2 = range(40000, 40150)
M2 = [("mcc", dict(MCC, eta=1.0, eps=0.05)), ("ccmpc", dict(CCMPC, eps=0.05)), ("soft10", dict(SOFT, eta=1.0)),
      ("lagr", dict(LAGR, eta=1.0, eps=0.05)), ("ce2", dict(CE, buffer=2.0))]
specs = []
for nm, c in M2:
    for p in [0.1, 0.2]:
        specs.append((f"{nm}_assoc{p}", "S2", c, s2, dict(assoc=p, gate=6.63)))
for nm, c in M2 + [("ce1", dict(CE, buffer=1.0))]:
    specs.append((f"{nm}_popup", "S2P", c, s2, {}))
run("q7_robust_S2", specs)
print("Q13 DONE", flush=True)

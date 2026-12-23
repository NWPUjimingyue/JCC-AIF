import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
specs = []
for n in [2, 4, 6, 8]:
    seeds = range(50000, 50100)
    for nm, c in [("mcc", dict(MCC, eta=1.0, eps=0.05)), ("soft10", dict(SOFT, eta=1.0)),
                  ("lagr", dict(LAGR, eta=1.0, eps=0.05)), ("ce1", dict(CE, buffer=1.0)), ("ce2", dict(CE, buffer=2.0)), ("soft50", dict(SOFT, eta=1.0, lam=50)),
                  ("pcbf1", dict(PCBF, eta=1.0, buffer=1.0))]:
        specs.append((f"{nm}_n{n}", "S3", c, seeds, dict(n_T=n)))
run("q10_S3", specs)
print("Q10 DONE", flush=True)

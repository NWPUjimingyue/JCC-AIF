"""S2 with heterogeneous (T2, T4 at twice, T1, T3 at half the nominal std) and uniformly doubled prior uncertainty."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
s2 = range(71000, 71200)
M = [("mcc", dict(MCC, eta=1.0, eps=0.05)), ("ccmpc", dict(CCMPC, eps=0.05)), ("lagr", dict(LAGR, eta=1.0, eps=0.05)),
     ("soft10", dict(SOFT, eta=1.0)), ("soft50", dict(SOFT, eta=1.0, lam=50)), ("ce2", dict(CE, buffer=2.0)),
     ("pcbf1", dict(PCBF, buffer=1.0))]
specs = []
for nm, c in M:
    specs.append((f"{nm}_het", "S2H", c, s2, {}))
    specs.append((f"{nm}_x2", "S2", c, s2, dict(scn_kw=dict(sp=4.0, sR=3.0))))
run("q17_het_S2", specs)
print("Q17 DONE", flush=True)

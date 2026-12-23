"""Stronger test of Theorem 1(iv): track-mode bearing noise of 0.1 deg in S1 (eta = 4)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
s1 = range(30000, 30150)
SOFTT = dict(SOFT, turnpt=True)
specs = []
for nm, c in [("mcc", dict(MCC, eta=4.0, eps=0.05)), ("soft10", dict(SOFTT, eta=4.0)), ("soft50", dict(SOFTT, eta=4.0, lam=50)),
              ("softeta", dict(SOFTT, eta=4.0, lam_mode="eta")), ("lagr", dict(LAGR, eta=4.0, eps=0.05)), ("ce2", dict(CE, buffer=2.0))]:
    specs.append((f"{nm}_sb0.1", "S1", c, s1, dict(sig_bl=0.1)))
run("q7_robust_S1", specs)
print("Q22 DONE", flush=True)

import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
s5 = range(20000, 20500)
specs = [("ccmpc", "S2", dict(CCMPC, eps=0.05), range(20000, 21000), {}),
         ("lagr", "S2", dict(LAGR, eta=1.0, eps=0.05), s5, {}),
         ("soft10", "S2", dict(SOFT, eta=1.0), s5, {}),
         ("soft50", "S2", dict(SOFT, eta=1.0, lam=50), s5, {}),
         ("ce1", "S2", dict(CE, buffer=1.0), s5, {}),
         ("ce2", "S2", dict(CE, buffer=2.0), s5, {}),
         ("cbf1", "S2", dict(CBF, eta=1.0, buffer=1.0), s5, {}),
         ("pcbf1", "S2", dict(PCBF, eta=1.0, buffer=1.0), s5, {}),
         ("pc", "S2", dict(PCCC, eps=0.05), range(20000, 20300), {})]
run("q2_main_S2", specs)
print("Q2 DONE", flush=True)

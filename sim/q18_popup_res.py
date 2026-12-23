"""Pop-up threat with a budget reserve released on detection."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
s2 = range(40000, 40150)
specs = [(f"{nm}_popup_res0.5", "S2P", c, s2, dict(reserve=0.5)) for nm, c in
         [("mcc", dict(MCC, eta=1.0, eps=0.05)), ("ccmpc", dict(CCMPC, eps=0.05))]]
run("q7_robust_S2", specs)
print("Q18 DONE", flush=True)

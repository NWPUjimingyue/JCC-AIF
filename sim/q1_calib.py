import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
specs = [(f"mcc_eps{e}", "S2", dict(MCC, eta=1.0, eps=e), range(20000, 21000), dict(keep_z=True))
         for e in [0.05, 0.01, 0.02, 0.1, 0.2]]
run("q1_calib_S2", specs)
print("Q1 DONE", flush=True)

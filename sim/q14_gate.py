import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
s2 = range(40000, 40150)
specs = [("mcc_gate", "S2", dict(MCC, eta=1.0, eps=0.05), s2, dict(gate=6.63)),
         ("mcc_nom", "S2", dict(MCC, eta=1.0, eps=0.05), s2, {})]
run("q14_gate_S2", specs, procs=1)
print("Q14 DONE", flush=True)

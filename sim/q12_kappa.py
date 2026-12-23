import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
s1 = range(30000, 30150)
specs = []
for tk in [1.6, 2.0, 2.5]:
    specs.append((f"mcc_pk1.6_kap{tk}", "S1", dict(MCC, eta=4.0, eps=0.05), s1, dict(plan_kappa=1.6, truth_kappa=tk)))
    specs.append((f"soft10_pk1.6_kap{tk}", "S1", dict(SOFT, eta=4.0), s1, dict(plan_kappa=1.6, truth_kappa=tk)))
run("q12_kappa_S1", specs)
print("Q12 DONE", flush=True)

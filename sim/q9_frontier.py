import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
seeds = range(20000, 20100)
specs = []
for lam in [2, 5, 20, 200]:
    specs.append((f"soft_lam{lam}", "S2", dict(SOFT, eta=1.0, lam=lam), seeds, {}))
for b in [0.0, 0.5, 3.0]:
    specs.append((f"ce_b{b}", "S2", dict(CE, buffer=b), seeds, {}))
for b in [0.5, 2.0, 3.0]:
    specs.append((f"pcbf_b{b}", "S2", dict(PCBF, eta=1.0, buffer=b), seeds, {}))
for b in [0.0, 2.0, 3.0]:
    specs.append((f"cbf_b{b}", "S2", dict(CBF, eta=1.0, buffer=b), seeds, {}))
for e in [0.01, 0.2]:
    specs += [(f"lagr_eps{e}", "S2", dict(LAGR, eta=1.0, eps=e), seeds, {}),
              (f"pc_eps{e}", "S2", dict(PCCC, eps=e), seeds, {})]
run("q9_frontier_S2", specs)
print("Q9 DONE", flush=True)

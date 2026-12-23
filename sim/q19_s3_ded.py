"""Random threat fields with the initial charge deducted from the ledger (consistent with Theorem 2)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
specs = []
for n in [2, 4, 6, 8]:
    seeds = range(50000, 50100) if n < 8 else range(50000, 50300)
    specs.append((f"mcc_n{n}", "S3", dict(MCC, eta=1.0, eps=0.05), seeds, dict(n_T=n, deduct_init=True)))
    specs.append((f"lagr_n{n}", "S3", dict(LAGR, eta=1.0, eps=0.05), seeds, dict(n_T=n, deduct_init=True)))
# additional fields for the fixed-parameter planners at n_T = 8 (seeds 50000-50099 are in q10_S3)
for nm, c in [("ce2", dict(CE, buffer=2.0)), ("soft50", dict(SOFT, eta=1.0, lam=50))]:
    specs.append((f"{nm}_n8", "S3", c, range(50100, 50300), dict(n_T=8)))
run("q19_S3ded", specs)
print("Q19 DONE", flush=True)

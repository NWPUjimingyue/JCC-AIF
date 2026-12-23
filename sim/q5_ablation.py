import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
seeds = range(20000, 20250)
B = dict(MCC, eta=1.0, eps=0.05)
specs = [("union", "S2", dict(B, ledger="union"), seeds, {}),
         ("nocont", "S2", dict(B, contingency=False), seeds, {}),
         ("noterm", "S2", dict(B, n_term=0), seeds, {}),
         ("noturnpt", "S2", dict(B, turnpt=False), seeds, {}),
         ("w1", "S2", dict(B, omega=1.0), seeds, {}),
         ("H2", "S2", dict(B, H=2), seeds, {}),
         ("zg2", "S2", dict(B, zg=2.0), seeds, {}),
         ("floor", "S2", dict(B, eps_floor=0.05, n_term=0, omega=0.5), seeds, {})]
for e in [0.01, 0.02]:
    specs += [(f"union_eps{e}", "S2", dict(B, ledger="union", eps=e), seeds, {}),
              (f"nocont_eps{e}", "S2", dict(B, contingency=False, eps=e), seeds, {})]
run("q5_ablation_S2", specs)
print("Q5 DONE", flush=True)

"""Soft-AIF with turn-point events in the expected number of violating steps."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
import json
S2SEEDS = range(20000, 20500)
specs = [("soft10_tp", "S2", dict(SOFT, eta=1.0, turnpt=True), S2SEEDS, {}),
         ("soft50_tp", "S2", dict(SOFT, eta=1.0, lam=50, turnpt=True), S2SEEDS, {})]
for eta in [4.0, 16.0]:
    specs.append((f"soft10_tp_eta{eta}", "S1", dict(SOFT, eta=eta, turnpt=True), range(10000, 10300), {}))
run("q20_soft_tp", specs)
print("Q20 DONE", flush=True)

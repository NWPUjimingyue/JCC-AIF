"""Best-tuned baselines (Soft-AIF lambda=50, CE-CZ 2 km) in the engineering closed loop (S2, 200 missions each)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q6_hifi import run, SOFT, CE

if __name__ == "__main__":
    LE = dict(doctrine="lock", evade=True)
    s2 = range(70000, 70200)
    specs = [("soft50", "S2", dict(SOFT, eta=1.0, lam=50), s2, LE),
             ("ce2", "S2", dict(CE, buffer=2.0), s2, LE)]
    run("q6_hifi", specs)
    print("Q23 DONE", flush=True)

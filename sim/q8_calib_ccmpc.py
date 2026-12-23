import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
specs = [(f"ccmpc_eps{e}", "S2", dict(CCMPC, eps=e), range(20000, 20500), {}) for e in [0.01, 0.02]]
specs += [(f"ccmpc_eps{e}", "S2", dict(CCMPC, eps=e), range(20000, 20300), {}) for e in [0.1, 0.2]]
run("q8_calib_ccmpc_S2", specs)
print("Q8 DONE", flush=True)

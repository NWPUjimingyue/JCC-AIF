import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
"""Value of information: the belief of a reconnaissance mission is handed over to a follow-on transit."""
import json
from run3 import *
src = json.load(open(os.path.join(RES, "q3_eta_S1.json")))
specs = []
for tag in ["ccmpc"] + [f"mcc_eta{e}" for e in [0.0, 1.0, 4.0, 16.0]]:
    rr = src[tag]["res"]
    bm = {str(int(r["seed"])): r["bel"] for r in rr}
    tm = {str(int(r["seed"])): r["theta"] for r in rr}
    seeds = sorted(int(s) for s in bm)
    for e in [0.002]:
        specs.append((f"fo_{tag}_eps{e}", "S1", dict(CCMPC, eps=e), seeds, dict(init_bel_map=bm, theta_map=tm)))
# follow-on from the prior (no reconnaissance) with the same truths
rr = src["ccmpc"]["res"]
tm = {str(int(r["seed"])): r["theta"] for r in rr}
pm = {str(int(r["seed"])): {"0": [[25.0, 2.0, 6.5], [[4.0, 0, 0], [0, 4.0, 0], [0, 0, 2.25]]]} for r in rr}
seeds = sorted(int(s) for s in tm)
for e in [0.002]:
    specs.append((f"fo_prior_eps{e}", "S1", dict(CCMPC, eps=e), seeds, dict(init_bel_map=pm, theta_map=tm)))
run("q4b_voi_S1", specs, procs=1)
print("Q4B DONE", flush=True)

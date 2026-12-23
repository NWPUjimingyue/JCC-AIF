"""Value of information in S2: reconnaissance with eta, then a follow-on CC-MPC transit with the handed-over belief."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
seeds = range(60000, 60200)
specs = [(f"rec_eta{e}", "S2", dict(MCC, eta=e, eps=0.05), seeds, dict(keep_bel=True)) for e in [1.0, 4.0, 16.0]]
out = run("q4c_voi_S2", specs, procs=1)
specs = []
for e in [1.0, 4.0, 16.0]:
    rr = out[f"rec_eta{e}"]["res"]
    bm = {str(int(r["seed"])): r["bel"] for r in rr}; tm = {str(int(r["seed"])): r["theta"] for r in rr}
    specs.append((f"fo_eta{e}", "S2", dict(CCMPC, eps=0.05), sorted(int(s) for s in bm), dict(init_bel_map=bm, theta_map=tm)))
s2 = C.scenario_S2()
pm = {str(int(r["seed"])): {str(j): [th.m0.tolist(), th.P0.tolist()] for j, th in enumerate(s2.threats)} for r in out["rec_eta1.0"]["res"]}
specs.append(("fo_prior", "S2", dict(CCMPC, eps=0.05), sorted(int(s) for s in tm), dict(init_bel_map=pm, theta_map=tm)))
run("q4c_voi_S2", specs, procs=1)
print("Q4C DONE", flush=True)

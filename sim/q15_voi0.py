"""Hand-over control: reconnaissance transit with eta=0 (CC-MPC) before the follow-on CC-MPC transit."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
seeds = range(60000, 60200)
out = run("q4c_voi_S2", [("rec_eta0.0", "S2", dict(MCC, eta=0.0, eps=0.05), seeds, dict(keep_bel=True))])
rr = out["rec_eta0.0"]["res"]
bm = {str(int(r["seed"])): r["bel"] for r in rr}; tm = {str(int(r["seed"])): r["theta"] for r in rr}
run("q4c_voi_S2", [("fo_eta0.0", "S2", dict(CCMPC, eps=0.05), sorted(int(s) for s in bm), dict(init_bel_map=bm, theta_map=tm))])
print("Q15 DONE", flush=True)

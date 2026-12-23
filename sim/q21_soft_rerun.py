"""Rerun every fixed-precision Soft-AIF configuration with the segment-aware expected number of violating steps
(turn-point and end-point bounds), consistent with Eq. (15). Results replace the end-point versions in place;
the end-point versions are kept in backup_soft_endpoint/."""
import sys, os, json, shutil; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run3 import *
import q6_hifi as Q6
BK = os.path.join(RES, "backup_soft_endpoint")
FILES = ["q2_main_S2", "q3_eta_S1", "q9_frontier_S2", "q7_robust_S1", "q12_kappa_S1", "q7_robust_S2", "q16_kappa_S2",
         "q17_het_S2", "q10_S3", "q19_S3ded"]
for fn in FILES:
    path = os.path.join(RES, fn + ".json")
    d = json.load(open(path))
    if not os.path.exists(os.path.join(BK, fn + ".json")):
        shutil.copy(path, os.path.join(BK, fn + ".json"))
    specs = []
    for k, v in d.items():
        c = v.get("cfg", {})
        if c.get("method") == "soft" and c.get("lam_mode", "fixed") != "dual":
            seeds = sorted(int(r["seed"]) for r in v["res"])
            if c.get("turnpt"):
                continue
            c2 = dict(c, turnpt=True); v["cfg"] = c2; v["res"] = []; v["seeds"] = seeds
            specs.append((k, v["scn"], c2, seeds, v.get("extra", {})))
    json.dump(d, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    if specs:
        run(fn, specs)
# high-fidelity loop
path = os.path.join(RES, "q6_hifi.json"); d = json.load(open(path))
if not os.path.exists(os.path.join(BK, "q6_hifi.json")):
    shutil.copy(path, os.path.join(BK, "q6_hifi.json"))
specs = []
for k in ["soft10", "recon_soft10"]:
    v = d[k]
    if v["cfg"].get("turnpt"): continue
    seeds = sorted(int(r["seed"]) for r in v["res"]); c2 = dict(v["cfg"], turnpt=True)
    v["cfg"] = c2; v["res"] = []; specs.append((k, v["scn"], c2, seeds, v["extra"]))
json.dump(d, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
if specs:
    Q6.run("q6_hifi", specs)
print("Q21 DONE", flush=True)

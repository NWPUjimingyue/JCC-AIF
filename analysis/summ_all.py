from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[1]; RES = str(ROOT / "results")
import json, numpy as np
from scipy.stats import beta, binom
R = RES + "/"
def S(fn, k, eps=0.05):
    d = json.load(open(R + fn)); rr = d[k]["res"]; n = len(rr); kk = int(sum(r["violated"] for r in rr))
    t = [r["time"] for r in rr]
    return f"{fn[:14]:14s} {k:22s} n={n:3d} v={kk:3d} {100*kk/n:5.1f}% ub={100*beta.ppf(0.95,kk+1,n-kk):5.1f} p={binom.cdf(kk,n,eps):.2g} med={np.median(t):.0f} C={np.mean([r['spent'] for r in rr]):.3f} fracC>e={np.mean([r['spent']>eps for r in rr]):.2f} seg={int(sum(r['violated'] and not r.get('violated_s',True) for r in rr))} IG={np.mean([r['info_gain'] for r in rr]):.2f}"
for fn, ks in [("q2_main_S2.json", ["soft10", "soft50", "ce1", "pcbf1", "lagr"]),
               ("q3_eta_S1.json", [f"soft10_eta{e}" for e in ["0.0", "1.0", "2.0", "4.0", "8.0", "16.0"]] + [f"softeta_eta{e}" for e in ["4.0", "16.0"]] + [f"mcc_eta{e}" for e in ["4.0","16.0"]]),
               ("q7_robust_S1.json", ["soft10_nom", "soft10_inf2.0", "soft10_bias1.5", "soft10_kap1.6", "soft10_sc0.5", "soft10_sc2.0", "soft50_sc0.5", "soft50_sc2.0",
                                      "soft10_sb0.5", "soft10_sb0.2", "soft50_sb0.2", "softeta_sb0.2", "mcc_sb0.2", "lagr_sb0.2", "ce2_sb0.2", "mcc_sc2.0", "mcc_sc0.5"]),
               ("q17_het_S2.json", ["soft10_het", "soft10_x2", "soft50_het", "soft50_x2"]),
               ("q10_S3.json", [f"soft10_n{n}" for n in [2,4,6,8]] + ["soft50_n8"]), ("q19_S3ded.json", ["soft50_n8"])]:
    for k in ks:
        try: print(S(fn, k))
        except Exception as e: print(fn, k, "ERR", e)
try:
    for k in ["mcc_sb0.1", "soft10_sb0.1", "soft50_sb0.1", "softeta_sb0.1", "lagr_sb0.1", "ce2_sb0.1"]: print(S("q7_robust_S1.json", k))
except Exception as e: print("sb0.1 pending", e)
d = json.load(open(R + "q6_hifi.json"))
for k in ["soft10", "recon_soft10", "mcc", "lagr"]:
    rr = d[k]["res"]; print("hifi", k, len(rr), "entered", int(sum(r["entered"] for r in rr)), "launch", int(sum(r["launches"] > 0 for r in rr)), "hits", int(sum(r["hits"] > 0 for r in rr)), "med %.0f" % np.median([r["time"] for r in rr]))

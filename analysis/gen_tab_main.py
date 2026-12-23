from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[1]; RES = str(ROOT / "results")
import json, os, numpy as np
from scipy.stats import beta, binom, wilcoxon, binomtest
R = RES + "/"
def ld(n): return json.load(open(R + n)) if os.path.exists(R + n) else {}
q1, q2, q11 = ld("q1_calib_S2.json"), ld("q2_main_S2.json"), ld("q11_cpo_S2.json")
bench = ld("bench2.json").get("methods", {})
J = {int(r["seed"]): r for r in q1["mcc_eps0.05"]["res"]}
rows = [("JCC-AIF", r"$\epsilon=0.05$", q1["mcc_eps0.05"]["res"]), ("CC-MPC", r"$\epsilon=0.05$", q2["ccmpc"]["res"]),
        ("L-AIF", r"$\epsilon=0.05$", q2["lagr"]["res"]), ("PC-CC", r"$\epsilon=0.05$", q2["pc"]["res"]),
        ("Soft-AIF", r"$\lambda=10$", q2["soft10"]["res"]), ("Soft-AIF", r"$\lambda=50$", q2["soft50"]["res"]),
        ("P-CBF", r"$d_{\mathrm b}=1$~km", q2["pcbf1"]["res"]), ("CBF", r"$d_{\mathrm b}=1$~km", q2["cbf1"]["res"]),
        ("CE-CZ", r"$d_{\mathrm b}=1$~km", q2["ce1"]["res"]), ("CE-CZ", r"$d_{\mathrm b}=2$~km", q2["ce2"]["res"])]
if "cpo" in q11: rows.append(("CPO", r"limit $0.05$", q11["cpo"]["res"]))
pm = []
out = []
for nm, setting, rr in rows:
    n = len(rr); k = int(sum(r["violated"] for r in rr)); ub = beta.ppf(0.95, k + 1, n - k); pe = binom.cdf(k, n, 0.05)
    t = np.array([r["time"] for r in rr])
    if nm == "JCC-AIF" and setting.startswith(r"$\epsilon"):
        pmc = np.nan; pw = np.nan; dt = np.nan
    else:
        pr = [(J[int(r["seed"])], r) for r in rr if int(r["seed"]) in J]
        b = sum((not a["violated"]) and c["violated"] for a, c in pr); cnum = sum(a["violated"] and (not c["violated"]) for a, c in pr)
        pmc = binomtest(min(b, cnum), b + cnum, 0.5).pvalue if b + cnum > 0 else 1.0
        dtt = np.array([a["time"] - c["time"] for a, c in pr]); dt = np.median(dtt)
        pw = wilcoxon(dtt).pvalue if np.any(dtt != 0) else 1.0
    pm.append(pmc)
    ig = np.mean([r["info_gain"] for r in rr]); re_ = np.mean([r["R_err"] for r in rr]); pe_ = np.mean([r["pos_err"] for r in rr])
    tp = bench.get({"CE-CZ": "CE-EZ"}.get(nm, nm), [np.nan])[0] if nm != "CPO" else 1e3 * np.mean([r["tplan"] for r in rr])   # bench2.json keeps the key "CE-EZ"
    out.append(dict(nm=nm, setting=setting, n=n, k=k, v=100 * k / n, ub=100 * ub, pe=pe, med=np.median(t), q1=np.percentile(t, 25), q3=np.percentile(t, 75),
                    ig=ig, re=re_, pos=pe_, tp=tp, pmc=pmc, pw=pw, dt=dt, succ=np.mean([r["success"] for r in rr])))
# Holm over baselines (exclude JCC row)
idx = [i for i, o in enumerate(out) if not np.isnan(o["pmc"])]
ps = np.array([out[i]["pmc"] for i in idx]); order = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0
for r_, i in enumerate(order):
    run = max(run, min(1.0, (m - r_) * ps[i])); adj[i] = run
for a, i in zip(adj, idx): out[i]["pholm"] = a
def fp(p):
    if np.isnan(p): return "--"
    if p < 1e-4: return r"$<10^{-4}$"
    if p < 1e-3:
        m, e = ("%.0e" % p).split("e"); return r"$%s\times10^{%d}$" % (m, int(e))
    return "%.3f" % p
lines = []
for o in out:
    lines.append(f"{o['nm']} & {o['setting']} & {o['k']}/{o['n']} & {o['v']:.1f} & {o['ub']:.1f} & {fp(o['pe'])} & {fp(o.get('pholm', np.nan))} & "
                 f"{o['med']:.0f} [{o['q1']:.0f}, {o['q3']:.0f}] & {o['ig']:.1f} & {o['re']:.2f} & {o['tp']:.1f}\\\\")
open(R + "tab_main_rows.tex", "w").write("\n".join(lines))
for o in out: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()})

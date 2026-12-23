"""High-fidelity closed-loop engineering simulation.

The CC-AIF planner (and the baselines) keep their kinematic planning model, while the 'plant' is a
nonlinear fixed-wing UAV in a coordinated turn with a heading-hold autopilot (bank-angle and roll-rate
limits), Dryden turbulence plus a mean wind, GNSS noise, biased ESM bearings and false RWR alerts.
Each threat launches a proportional-navigation interceptor whenever the UAV is inside its true BEZ,
and interceptions are evaluated by integrating the engagement.
Units: km, s, rad.
"""
import time
import numpy as np
from scipy.special import ndtr, ndtri
import ccaif as C

G = 9.81e-3                     # km/s^2
DT_SIM = 0.1                    # s, plant integration step
PHI_MAX = np.deg2rad(35.0)      # bank limit
P_MAX = np.deg2rad(20.0)        # roll-rate limit (rad/s)
TAU_PHI = 0.8                   # s, bank response
K_PSI = 0.35                    # 1/s, heading-hold gain
WIND_MEAN = 0.005               # km/s (5 m/s)
SIG_TURB = 0.0015               # km/s (1.5 m/s)
L_TURB = 0.533                  # km
GNSS_STD = 0.005                # km (5 m)
ESM_BIAS = np.deg2rad(1.0)      # rad, unmodelled direction-finding bias
P_FA = 0.01                     # RWR false-alarm probability per decision step
N_PN = 4.0                      # navigation constant
A_MAX = 20 * G                  # interceptor lateral acceleration limit
DT_MIS = 0.05                   # s, engagement integration step
RELOAD = 30.0                   # s, minimum time between launches of one threat


class Interceptor:
    def __init__(self, p, x_t, v):
        self.p = p.copy(); self.v = v
        los = x_t - p
        self.gam = np.arctan2(los[1], los[0])
        self.s = 0.0; self.alive = True; self.hit = False; self.track = [p.copy()]
        self.prev_los = np.arctan2(los[1], los[0]); self.miss = np.inf

    def step(self, x_t, v_t, R, r_cap, dt):
        rel = x_t - self.p
        d = np.linalg.norm(rel)
        self.miss = min(self.miss, d)
        if d <= r_cap:
            self.alive = False; self.hit = True; return
        lam = np.arctan2(rel[1], rel[0])
        vrel = v_t - self.v * np.array([np.cos(self.gam), np.sin(self.gam)])
        lam_dot = (rel[0] * vrel[1] - rel[1] * vrel[0]) / max(d * d, 1e-9)
        vc = -(rel @ vrel) / max(d, 1e-9)
        a = np.clip(N_PN * max(vc, 0.0) * lam_dot, -A_MAX, A_MAX)
        self.gam += a / self.v * dt
        self.p = self.p + self.v * dt * np.array([np.cos(self.gam), np.sin(self.gam)])
        self.s += self.v * dt
        self.track.append(self.p.copy())
        if self.s >= R:
            self.alive = False


def run_hifi(scn, cfg, seed, log=False, thetas=None, robust=True, doctrine="bez", evade=False,
             q_plan=0.12, dr_plan=0.3, wind_est=True):
    rng = np.random.default_rng(seed)
    if thetas is None:
        thetas = C.sample_truth(scn, rng)
    beliefs = [(th.m0.copy(), th.P0.copy()) for th in scn.threats]
    x = scn.start[:2].copy(); psi = float(scn.start[2]); phi = 0.0; V = C.V
    wdir = rng.uniform(0, 2 * np.pi); wmean = WIND_MEAN * np.array([np.cos(wdir), np.sin(wdir)])
    # planner-side model-mismatch handling: wind estimate in the rollouts, inflated process noise and capture radius
    import copy
    pscn = copy.deepcopy(scn)
    C.WIND = (wmean + 0.001 * rng.standard_normal(2)) if (robust and wind_est) else np.zeros(2)
    q_saved = C.Q_STD
    C.P_FA_MODEL = P_FA
    if robust:
        C.Q_STD = q_plan
        for th in pscn.threats:
            th.r = th.r + dr_plan
    turb = np.zeros(2)
    guide = C.Guidance(scn.bounds, scn.goal)
    eps_rem = cfg.eps
    x_meas = x + GNSS_STD * rng.standard_normal(2)

    def sense(xm, xt, t):
        obs = C.observe(xt, t, thetas, scn, rng)
        out = []
        for j, (b, a, l) in enumerate(obs):
            if b is not None:
                b = b + ESM_BIAS
            if (not a) and rng.random() < P_FA:
                a = True
            out.append((b, a, l))
        return out

    beliefs = C.assimilate(beliefs, x_meas, 0.0, sense(x_meas, x, 0.0), scn)
    a_prev = C.initial_normals(x_meas, psi, beliefs, pscn, 0.0)
    psi_cmd = psi
    missiles = []; last_launch = np.full(len(scn.threats), -1e9)
    n_launch = 0; n_hit = 0; entered = False; miss_d = []
    locked = np.zeros(len(scn.threats), bool); evade_until = -1.0; evade_from = None
    n_launch_out = 0
    t = 0.0; k = 0; success = False
    L = dict(t=[], x=[], psi=[], psi_cmd=[], phi=[], wind=[], inside=[], mis=[]) if log else None
    tplan = []
    T_end = scn.T_max * C.DT
    next_dec = 0.0
    while t < T_end:
        if t >= next_dec - 1e-9:
            # decision step with measured state
            t0 = time.perf_counter()
            if cfg.method in ("ccaif", "ccmpc", "pc"):
                zg = cfg.zg
                extra = 0.0
            elif cfg.method in ("ce", "cbf", "pcbf"):
                zg, extra = 0.0, cfg.buffer
            else:
                zg, extra = cfg.zg_fixed, 0.0
            guide.compute(C.guidance_discs(beliefs, pscn, zg, extra, t=t))
            u, info = C.plan(x_meas, psi, k, beliefs, pscn, cfg, eps_rem, guide, rng, a_prev=a_prev)
            tplan.append(time.perf_counter() - t0)
            eps_rem -= info.get("pc_first", info.get("r_first", 0.0)) if cfg.method == "pc" else info.get("r_first", 0.0)
            if "a_next" in info:
                a_prev = info["a_next"]
            psi_cmd = C.wrap(psi + u)
            if log:
                L.setdefault("bel", []).append((t, [b[0].copy() for b in beliefs], [b[1].copy() for b in beliefs], info.get("M1"), info.get("S1"), info.get("r_tot"), eps_rem))
            next_dec += C.DT
            k += 1
        # autopilot + airframe (missile-warning evasion overrides the planner command)
        live = [m for m in missiles if m["m"].alive and t - m["t0"] >= 1.0]
        if evade and live:
            mm = min(live, key=lambda m: np.linalg.norm(m["m"].p - x))
            dv = x - mm["m"].p
            e = C.wrap(np.arctan2(dv[1], dv[0]) - psi)
        else:
            e = C.wrap(psi_cmd - psi)
        phi_cmd = np.clip(np.arctan(V * K_PSI * e / G), -PHI_MAX, PHI_MAX)
        phi += np.clip((phi_cmd - phi) / TAU_PHI, -P_MAX, P_MAX) * DT_SIM
        psi = C.wrap(psi + G * np.tan(phi) / V * DT_SIM)
        # Dryden-type turbulence (first-order shaping filter per axis)
        turb += (-V / L_TURB) * turb * DT_SIM + SIG_TURB * np.sqrt(2 * V / L_TURB * DT_SIM) * rng.standard_normal(2)
        wind = wmean + turb
        vg = V * np.array([np.cos(psi), np.sin(psi)]) + wind
        x = x + vg * DT_SIM
        t += DT_SIM
        # threat doctrine: 'bez' launches inside the true BEZ; 'lock' launches on a fire-control lock
        ins = False
        tick = abs(t / 1.0 - round(t / 1.0)) < DT_SIM / 2
        for j, th in enumerate(scn.threats):
            inside_j = C.ez_contains(x, psi, thetas[j], th, t)
            ins |= inside_j
            ready = t - last_launch[j] >= RELOAD and not any(m["j"] == j and m["m"].alive for m in missiles)
            pj = thetas[j][:2] + th.vel * t
            if doctrine == "bez":
                fire = inside_j
            else:
                d = np.linalg.norm(x - pj)
                if tick:
                    locked[j] = rng.random() < ndtr((thetas[j][2] - d) / C.SIG_L)
                fire = locked[j] and d <= thetas[j][2]
            if fire and ready:
                missiles.append(dict(j=j, m=Interceptor(pj, x, V / th.mu), t0=t, inside=inside_j))
                last_launch[j] = t; n_launch += 1; n_launch_out += int(not inside_j)
        entered |= ins
        for m in missiles:
            if m["m"].alive:
                th = scn.threats[m["j"]]
                for _ in range(int(round(DT_SIM / DT_MIS))):
                    m["m"].step(x, vg, thetas[m["j"]][2], th.r, DT_MIS)
                    if not m["m"].alive:
                        break
                if not m["m"].alive:
                    miss_d.append(m["m"].miss)
                    if m["m"].hit:
                        n_hit += 1
        if log and int(round(t / DT_SIM)) % 10 == 0:
            L["t"].append(t); L["x"].append(x.copy()); L["psi"].append(psi); L["psi_cmd"].append(psi_cmd)
            L["phi"].append(phi); L["wind"].append(wind.copy()); L["inside"].append(ins)
        if abs(t - (next_dec)) < DT_SIM / 2 or t >= next_dec - 1e-9:
            x_meas = x + GNSS_STD * rng.standard_normal(2)
            beliefs = C.assimilate(beliefs, x_meas, t, sense(x_meas, x, t), scn)
        if np.linalg.norm(x - scn.goal) <= C.GOAL_R:
            success = True
            break
    C.Q_STD = q_saved; C.WIND = np.zeros(2); C.P_FA_MODEL = 0.0
    res = dict(seed=seed, entered=bool(entered), launches=n_launch, hits=n_hit, success=success, time=t,
               launches_out=n_launch_out, overdraft=max(0.0, -eps_rem),
               spent=cfg.eps - eps_rem, tplan=float(np.mean(tplan)), miss=float(np.min(miss_d)) if miss_d else np.nan,
               pos_err=float(np.mean([np.linalg.norm(beliefs[j][0][:2] - thetas[j][:2]) for j in range(len(scn.threats))])),
               R_err=float(np.mean([abs(beliefs[j][0][2] - thetas[j][2]) for j in range(len(scn.threats))])))
    if log:
        L["missiles"] = [dict(j=m["j"], track=np.array(m["m"].track), hit=m["m"].hit, t0=m["t0"]) for m in missiles]
        L["thetas"] = thetas; L["wmean"] = wmean
        res["log"] = L
    return res


if __name__ == "__main__":
    scn = C.scenario_S2()
    for meth, cfg in [("ccaif", C.PlanCfg(method="ccaif", eta=1.0)), ("ce", C.PlanCfg(method="ce", buffer=1.0)),
                      ("cbf", C.PlanCfg(method="cbf", eta=1.0, buffer=1.0))]:
        t0 = time.time()
        rr = [run_hifi(scn, cfg, s) for s in range(20000, 20004)]
        print(meth, round(time.time() - t0, 1), [(r["entered"], r["launches"], r["hits"], round(r["time"]), r["success"]) for r in rr])

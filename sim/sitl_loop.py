"""Software-in-the-loop study: the planners command the ArduPilot ArduPlane flight stack (SITL, built-in
fixed-wing model with its EKF3 navigation, L1 lateral guidance and TECS energy control) over MAVLink.

Geometric scaling: the SITL airframe cruises at an indicated 25 m/s; one planning kilometre corresponds to
S km of flight, where S is calibrated from the true ground speed in still air after take-off, and the decision
period stays 10 s. All planner-side quantities (threat positions,
reaches, buffers, process noise) keep their values in planning units; the speed ratio, the turn dynamics
(roll limit 12 deg at 25 m/s gives about the turn rate of a 35 deg bank at 100 m/s) and the wind ratio are
matched. BEZ entry is evaluated on the true SITL trajectory at 10 Hz; the planners see the EKF estimate.
Units of the planner: km, s, rad.
"""
import os, sys, time, json, math, copy, subprocess, signal, tempfile
import numpy as np
from pymavlink import mavutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ccaif as C

AP = os.environ.get("ARDUPILOT_HOME", os.path.expanduser("~/ardupilot"))
BIN = AP + "/build/sitl/bin/arduplane"
PARM = AP + "/Tools/autotest/models/plane.parm"
HOME = "-35.363261,149.165230,584,353"     # ArduPilot SITL default site
V_REAL = 25.0                               # m/s, cruise airspeed of the SITL airframe
S = (V_REAL / 1000.0) / C.V                 # nominal real km per planning km (calibrated in flight)
R_E = 6378137.0
ESM_BIAS = np.deg2rad(1.0)
P_FA = 0.01
WIND_SPD = 1.5                              # m/s, mean wind (wind ratio 0.06)
WIND_TURB = 0.5                             # m/s, SITL turbulence
AHEAD = 3.0                                 # planning km ahead of the UAV for the guided target


class Sitl:
    def __init__(self, inst=0, speedup=15, wd=None):
        self.inst = inst
        self.wd = wd or os.path.join(tempfile.gettempdir(), f"sitl_run{inst}")
        os.makedirs(self.wd, exist_ok=True)
        for f in ("eeprom.bin",):
            p = os.path.join(self.wd, f)
            if os.path.exists(p):
                os.remove(p)
        self.proc = subprocess.Popen([BIN, "--model", "plane", "--speedup", str(speedup), "--defaults", PARM,
                                      "--home", HOME, "-I", str(inst)], cwd=self.wd,
                                     stdout=open(os.path.join(self.wd, "sitl.out"), "w"), stderr=subprocess.STDOUT)
        time.sleep(2.0)
        self.m = None
        for _ in range(30):
            try:
                self.m = mavutil.mavlink_connection(f"tcp:127.0.0.1:{5760 + 10 * inst}", source_system=255)
                break
            except Exception:
                time.sleep(1.0)
        self.m.wait_heartbeat(timeout=60)
        self.st = {}

    def close(self):
        try:
            self.m.close()
        except Exception:
            pass
        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()

    # ---------------------------------------------------------------- MAVLink helpers
    def set_param(self, name, value, tries=5):
        for _ in range(tries):
            self.m.mav.param_set_send(self.m.target_system, self.m.target_component, name.encode(), float(value),
                                      mavutil.mavlink.MAV_PARAM_TYPE_REAL32)
            t0 = time.time()
            while time.time() - t0 < 3.0:
                msg = self.m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
                if msg is not None and msg.param_id == name:
                    if abs(msg.param_value - value) < 1e-3 * max(1.0, abs(value)):
                        return True
        raise RuntimeError(f"param {name} not set")

    def msg_rate(self, msgid, hz):
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0, msgid, 1e6 / hz, 0, 0, 0, 0, 0)

    def mode(self, name):
        mid = self.m.mode_mapping()[name]
        for _ in range(20):
            self.m.set_mode(mid)
            t0 = time.time()
            while time.time() - t0 < 1.0:
                hb = self.m.recv_match(type="HEARTBEAT", blocking=True, timeout=0.3)
                if hb is not None and hb.custom_mode == mid:
                    return
        raise RuntimeError("mode " + name)

    def arm(self):
        for _ in range(30):
            self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                         mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 21196, 0, 0, 0, 0, 0)
            t0 = time.time()
            while time.time() - t0 < 1.0:
                hb = self.m.recv_match(type="HEARTBEAT", blocking=True, timeout=0.3)
                if hb is not None and hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
                    return
        raise RuntimeError("arm")

    def goto(self, lat, lon, alt):
        self.m.mav.mission_item_int_send(self.m.target_system, self.m.target_component, 0,
                                         mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
                                         mavutil.mavlink.MAV_CMD_NAV_WAYPOINT, 2, 0, 0, 0, 0, 0,
                                         int(lat * 1e7), int(lon * 1e7), float(alt))

    def poll(self, block=False, timeout=0.2):
        """Read all pending messages; returns True when a new truth sample arrived."""
        new_truth = False
        while True:
            msg = self.m.recv_match(blocking=block, timeout=timeout if block else None)
            block = False
            if msg is None:
                break
            tp = msg.get_type()
            if tp == "GLOBAL_POSITION_INT":
                self.st.update(t=msg.time_boot_ms / 1000.0, lat=msg.lat / 1e7, lon=msg.lon / 1e7,
                               alt=msg.relative_alt / 1000.0, vn=msg.vx / 100.0, ve=msg.vy / 100.0)
            elif tp == "SIMSTATE":
                self.st.update(tlat=msg.lat / 1e7, tlon=msg.lng / 1e7, tyaw=msg.yaw)
                new_truth = True
            elif tp == "ATTITUDE":
                self.st.update(roll=msg.roll, yaw=msg.yaw)
            elif tp == "VFR_HUD":
                self.st.update(aspd=msg.airspeed, gspd=msg.groundspeed)
            elif tp == "SYSTEM_TIME":
                self.st.update(tb=msg.time_boot_ms / 1000.0)
        return new_truth

    def wait_time(self, dt):
        t0 = self.st.get("t", 0.0)
        while self.st.get("t", 0.0) < t0 + dt:
            self.poll(block=True)

    def setup(self):
        for mid, hz in [(33, 10), (164, 10), (30, 10), (74, 4), (2, 1)]:   # GPI, SIMSTATE, ATTITUDE, VFR_HUD, SYSTEM_TIME
            self.msg_rate(mid, hz)
        for k, v in [("ARMING_CHECK", 0), ("THR_FAILSAFE", 0), ("FS_LONG_ACTN", 0), ("FS_SHORT_ACTN", 3),
                     ("FS_GCS_ENABL", 0), ("AIRSPEED_CRUISE", V_REAL), ("ROLL_LIMIT_DEG", 12), ("TKOFF_ALT", 120),
                     ("SIM_WIND_SPD", 0.0), ("SIM_WIND_TURB", 0.0)]:
            self.set_param(k, v)
        while "t" not in self.st:
            self.poll(block=True)

    def takeoff(self):
        # wait for the EKF to accept GPS, then take off in TAKEOFF mode and switch to GUIDED
        t_end = time.time() + 120
        while time.time() < t_end:
            self.poll(block=True)
            if self.st.get("lat", 0) != 0 and self.st.get("t", 0) > 25:
                break
        self.mode("TAKEOFF"); self.arm()
        while self.st.get("alt", 0.0) < 100.0:
            self.poll(block=True)
        self.mode("GUIDED")
        self.fly_heading(math.radians(353.0), dist_m=4000.0)
        self.wait_time(20.0)
        # calibrate the scale from the true ground speed in straight, level flight in still air
        lat0, lon0, t0 = self.st["tlat"], self.st["tlon"], self.st["t"]
        self.wait_time(40.0)
        dn = math.radians(self.st["tlat"] - lat0) * R_E
        de = math.radians(self.st["tlon"] - lon0) * R_E * math.cos(math.radians(lat0))
        self.gs = math.hypot(dn, de) / (self.st["t"] - t0)
        self.S = (self.gs / 1000.0) / C.V

    def fly_heading(self, course_ned, dist_m=1000.0, alt=120.0):
        """Guided target dist_m ahead along a NED course (rad, clockwise from north)."""
        lat, lon = self.st["lat"], self.st["lon"]
        dn, de = dist_m * math.cos(course_ned), dist_m * math.sin(course_ned)
        self.goto(lat + math.degrees(dn / R_E), lon + math.degrees(de / (R_E * math.cos(math.radians(lat)))), alt)


def run_mission(sitl, scn, cfg, seed, robust=True, log=False, q_plan=0.12, dr_plan=0.3):
    rng = np.random.default_rng(seed)
    thetas = C.sample_truth(scn, rng)
    beliefs = [(th.m0.copy(), th.P0.copy()) for th in scn.threats]
    wdir = rng.uniform(0, 360.0)
    sitl.poll()
    sitl.fly_heading(math.atan2(sitl.st["ve"], sitl.st["vn"]), dist_m=5000.0)
    sitl.set_param("SIM_WIND_DIR", wdir); sitl.set_param("SIM_WIND_SPD", WIND_SPD); sitl.set_param("SIM_WIND_TURB", WIND_TURB)
    sitl.wait_time(15.0)
    st = sitl.st
    lat0, lon0 = st["lat"], st["lon"]
    c0 = math.atan2(st["vn"], st["ve"])          # course, math convention (from east, counter-clockwise)
    cosl = math.cos(math.radians(lat0))
    rot = np.array([[math.cos(-c0), -math.sin(-c0)], [math.sin(-c0), math.cos(-c0)]])
    roti = rot.T

    def to_plan(lat, lon):
        e = math.radians(lon - lon0) * R_E * cosl / 1000.0
        n = math.radians(lat - lat0) * R_E / 1000.0
        return rot @ np.array([e, n]) / sitl.S

    def course_plan():
        return C.wrap(math.atan2(st["vn"], st["ve"]) - c0)

    def send_cmd(xp, psi_cmd):
        tgt = xp + AHEAD * np.array([math.cos(psi_cmd), math.sin(psi_cmd)])
        en = roti @ tgt * sitl.S * 1000.0
        sitl.goto(lat0 + math.degrees(en[1] / R_E), lon0 + math.degrees(en[0] / (R_E * cosl)), 120.0)

    # planner-side handling of model mismatch (as in the engineering loop of the paper)
    pscn = copy.deepcopy(scn)
    wv = WIND_SPD / 1000.0 / sitl.S * np.array([math.cos(math.radians(90.0 - wdir) + math.pi), math.sin(math.radians(90.0 - wdir) + math.pi)])
    q_saved = C.Q_STD
    C.WIND = (wv @ rot.T if robust else np.zeros(2)) if robust else np.zeros(2)
    C.P_FA_MODEL = P_FA
    if robust:
        C.Q_STD = q_plan
        for th in pscn.threats:
            th.r = th.r + dr_plan
    guide = C.Guidance(scn.bounds, scn.goal)
    eps_rem = cfg.eps

    def sense(xt, t):
        out = []
        for j, (b, a, l) in enumerate(C.observe(xt, t, thetas, scn, rng)):
            if b is not None:
                b = b + ESM_BIAS
            if (not a) and rng.random() < P_FA:
                a = True
            out.append((b, a, l))
        return out

    t_start = st["t"]
    x_true = to_plan(st.get("tlat", st["lat"]), st.get("tlon", st["lon"]))
    x_meas = to_plan(st["lat"], st["lon"])
    psi = course_plan()
    beliefs = C.assimilate(beliefs, x_meas, 0.0, sense(x_true, 0.0), scn)
    a_prev = C.initial_normals(x_meas, psi, beliefs, pscn, 0.0)
    k = 0; next_dec = 0.0; success = False; entered = False; n_inside = 0; min_margin = np.inf
    tplan, lat_dec = [], []
    L = dict(t=[], x=[], xm=[], psi=[], psi_cmd=[], roll=[], aspd=[], inside=[], bel=[]) if log else None
    psi_cmd = psi
    T_end = scn.T_max * C.DT
    while True:
        new = sitl.poll(block=True)
        t = st["t"] - t_start
        if new:
            x_true = to_plan(st["tlat"], st["tlon"])
            psi = course_plan()
            h = np.array([math.cos(psi), math.sin(psi)])
            mg = min(np.linalg.norm(x_true - (thetas[j][:2] + th.vel * t - th.mu * thetas[j][2] * h)) - thetas[j][2] - th.r
                     for j, th in enumerate(scn.threats))
            ins = mg <= 0.0
            entered |= ins; n_inside += int(ins); min_margin = min(min_margin, mg)
            if log:
                L["t"].append(t); L["x"].append(x_true.copy()); L["xm"].append(to_plan(st["lat"], st["lon"]))
                L["psi"].append(psi); L["psi_cmd"].append(psi_cmd); L["roll"].append(st.get("roll", 0.0))
                L["aspd"].append(st.get("aspd", np.nan)); L["inside"].append(ins)
            if np.linalg.norm(x_true - scn.goal) <= C.GOAL_R:
                success = True
                break
            if t >= T_end or st.get("alt", 100.0) < 20.0:
                break
        if t >= next_dec:
            x_meas = to_plan(st["lat"], st["lon"])
            psi = course_plan()
            if k > 0:
                beliefs = C.assimilate(beliefs, x_meas, t, sense(x_true, t), scn)
            t0 = time.perf_counter(); tsim0 = st["t"]
            if cfg.method in ("ccaif", "ccmpc", "pc"):
                zg, extra = cfg.zg, 0.0
            elif cfg.method in ("ce", "cbf", "pcbf"):
                zg, extra = 0.0, cfg.buffer
            else:
                zg, extra = cfg.zg_fixed, 0.0
            guide.compute(C.guidance_discs(beliefs, pscn, zg, extra, t=t))
            u, info = C.plan(x_meas, psi, k, beliefs, pscn, cfg, eps_rem, guide, rng, a_prev=a_prev)
            tplan.append(time.perf_counter() - t0)
            eps_rem -= info.get("r_first", 0.0)
            if "a_next" in info:
                a_prev = info["a_next"]
            psi_cmd = C.wrap(psi + u)
            sitl.poll()
            send_cmd(to_plan(st["lat"], st["lon"]), psi_cmd)
            lat_dec.append(st["t"] - tsim0)
            if log:
                L["bel"].append((t, [b[0].copy() for b in beliefs], [b[1].copy() for b in beliefs], eps_rem))
            next_dec += C.DT; k += 1
    C.Q_STD = q_saved; C.WIND = np.zeros(2); C.P_FA_MODEL = 0.0
    res = dict(seed=int(seed), entered=bool(entered), inside_samples=int(n_inside), min_margin=float(min_margin), success=bool(success), time=float(t),
               overdraft=float(max(0.0, -eps_rem)), spent=float(cfg.eps - eps_rem), tplan=float(np.mean(tplan)),
               latency=float(np.median(lat_dec)), wind_dir=float(wdir), scale=float(sitl.S), gs_cal=float(sitl.gs),
               pos_err=float(np.mean([np.linalg.norm(beliefs[j][0][:2] - thetas[j][:2]) for j in range(len(scn.threats))])),
               R_err=float(np.mean([abs(beliefs[j][0][2] - thetas[j][2]) for j in range(len(scn.threats))])))
    if log:
        for kk in ("x", "xm"):
            L[kk] = np.array(L[kk])
        L["thetas"] = thetas
        res["log"] = L
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", type=int, default=0)
    ap.add_argument("--speedup", type=int, default=15)
    ap.add_argument("--jobs", type=str, required=True)     # json list of [name, cfg dict, seed]
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--log", type=str, default="")         # comma-separated name:seed pairs to log in full
    a = ap.parse_args()
    import pickle
    jobs = json.load(open(a.jobs))
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    done = {(n, r["seed"]) for n, d in out.items() for r in d}
    logset = set(a.log.split(",")) if a.log else set()
    scn = C.scenario_S2()
    sitl = Sitl(a.inst, a.speedup)
    try:
        sitl.setup(); sitl.takeoff()
        for name, cfgd, seed in jobs:
            if (name, seed) in done:
                continue
            want_log = f"{name}:{seed}" in logset
            t0 = time.time()
            r = run_mission(sitl, scn, C.PlanCfg(**cfgd), seed, log=want_log)
            if want_log:
                pickle.dump(r, open(os.path.join(os.path.dirname(a.out), f"sitl_show_{name}_{seed}.pkl"), "wb"))
                r = {kk: v for kk, v in r.items() if kk != "log"}
            out.setdefault(name, []).append(r)
            json.dump(out, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out)
            print(f"[{a.inst}] {name} {seed} entered={r['entered']} succ={r['success']} T={r['time']:.0f} "
                  f"spent={r['spent']:.3f} wall={time.time() - t0:.0f}s lat={r['latency']:.2f}", flush=True)
    finally:
        sitl.close()

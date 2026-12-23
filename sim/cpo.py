"""Constrained Policy Optimization (Achiam et al., 2017) baseline for scenario S2.

Batched numpy environment (same kinematics, sensors and Gaussian belief filters as ccaif.py)
and a JAX implementation of CPO with a categorical policy over the five turn primitives.
The cost signal is the indicator of the first entry into any true engagement zone, so that the
CMDP constraint J_C <= d is exactly the chance constraint P(violation) <= d in expectation over
the training distribution of threat parameters.
"""
import os, sys, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
from scipy.special import ndtr, log_ndtr
import ccaif as C

jax.config.update("jax_enable_x64", False)


# ----------------------------------------------------------------------------------------------
# Batched environment
# ----------------------------------------------------------------------------------------------
class BatchEnv:
    def __init__(self, scn_fn, n, seed):
        self.scn = scn_fn()
        self.n = n
        self.rng = np.random.default_rng(seed)
        th = self.scn.threats
        self.J = len(th)
        self.mu = np.array([t.mu for t in th]); self.r = np.array([t.r for t in th])
        self.kap = np.array([t.kappa for t in th]); self.vel = np.array([t.vel for t in th])
        self.m0 = np.array([t.m0 for t in th]); self.P0 = np.array([t.P0 for t in th])
        self.obs_dim = 5 + 8 * self.J

    def reset_idx(self, idx):
        k = len(idx)
        L = np.linalg.cholesky(self.P0)
        z = self.rng.standard_normal((k, self.J, 3))
        th = self.m0[None] + np.einsum('jab,kjb->kja', L, z)
        th[..., 2] = np.maximum(th[..., 2], 1.0)
        self.theta[idx] = th
        self.m[idx] = self.m0[None]; self.P[idx] = self.P0[None]
        self.x[idx] = self.scn.start[:2]; self.psi[idx] = self.scn.start[2]
        self.k[idx] = 0; self.viol[idx] = False
        self._observe(idx)

    def reset(self):
        n, J = self.n, self.J
        self.theta = np.zeros((n, J, 3)); self.m = np.zeros((n, J, 3)); self.P = np.zeros((n, J, 3, 3))
        self.x = np.zeros((n, 2)); self.psi = np.zeros(n); self.k = np.zeros(n, int); self.viol = np.zeros(n, bool)
        self.alert = np.zeros((n, J)); self.lock = np.zeros((n, J))
        self.reset_idx(np.arange(n))
        return self.features()

    def _probit(self, idx, a, kappa, sig):
        m = self.m[idx]; P = self.P[idx]; t = (self.k[idx] * C.DT)[:, None, None]
        p = m[..., :2] + self.vel[None] * t
        dvec = p - self.x[idx][:, None]
        d = np.linalg.norm(dvec, axis=-1) + 1e-9
        e = dvec / d[..., None]
        b = np.concatenate([-e, np.broadcast_to(kappa, d.shape)[..., None]], -1)
        mu_u = kappa * m[..., 2] - d
        Pb = np.einsum('kjab,kjb->kja', P, b)
        tau = np.sqrt(sig ** 2 + np.einsum('kja,kja->kj', b, Pb))
        y = np.where(a, 1.0, -1.0)
        z = y * mu_u / tau
        ratio = np.exp(-0.5 * z * z - 0.5 * np.log(2 * np.pi) - log_ndtr(z))
        self.m[idx] = m + (y * ratio / tau)[..., None] * Pb
        Pn = P - np.einsum('kja,kjb->kjab', Pb, Pb) * (ratio * (z + ratio) / tau ** 2)[..., None, None]
        Pn = 0.5 * (Pn + np.swapaxes(Pn, -1, -2)) + 1e-8 * np.eye(3)
        self.P[idx] = Pn

    def _bearing(self, idx, zb, has, sigb):
        m = self.m[idx]; P = self.P[idx]; t = (self.k[idx] * C.DT)[:, None, None]
        p = m[..., :2] + self.vel[None] * t
        dv = p - self.x[idx][:, None]
        rr = (dv ** 2).sum(-1)
        H = np.stack([-dv[..., 1] / rr, dv[..., 0] / rr, np.zeros_like(rr)], -1)
        S = np.einsum('kja,kjab,kjb->kj', H, P, H) + sigb ** 2
        K = np.einsum('kjab,kjb->kja', P, H) / S[..., None]
        innov = C.wrap(zb - np.arctan2(dv[..., 1], dv[..., 0]))
        w = has.astype(float)
        self.m[idx] = m + (w * innov)[..., None] * K
        KH = np.einsum('kja,kjb->kjab', K, H)
        Pn = P - w[..., None, None] * np.einsum('kjab,kjbc->kjac', KH, P)
        self.P[idx] = 0.5 * (Pn + np.swapaxes(Pn, -1, -2)) + 1e-8 * np.eye(3)

    def _observe(self, idx):
        t = (self.k[idx] * C.DT)[:, None, None]
        p = self.theta[idx][..., :2] + self.vel[None] * t
        dv = p - self.x[idx][:, None]
        d = np.linalg.norm(dv, axis=-1)
        R = self.theta[idx][..., 2]
        rng = self.rng
        lock = rng.random(d.shape) < ndtr((R - d) / C.SIG_L)
        alert = rng.random(d.shape) < ndtr((self.kap[None] * R - d) / C.SIG_A)
        emit = (rng.random(d.shape) < C.P_EMIT) & (d <= C.D_ESM)
        has = emit | lock
        sigb = np.where(lock, C.SIG_BL, C.SIG_B)
        zb = np.arctan2(dv[..., 1], dv[..., 0]) + sigb * rng.standard_normal(d.shape)
        self._bearing(idx, zb, has, sigb)
        self._probit(idx, alert, self.kap[None], C.SIG_A)
        self._probit(idx, lock, 1.0, C.SIG_L)
        self.alert[idx] = alert; self.lock[idx] = lock

    def features(self):
        c, s = np.cos(self.psi), np.sin(self.psi)
        Rm = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2)  # world->body
        g = self.scn.goal[None] - self.x
        gb = np.einsum('nab,nb->na', Rm, g)
        dg = np.linalg.norm(g, axis=-1, keepdims=True)
        t = (self.k * C.DT)[:, None, None]
        p = self.m[..., :2] + self.vel[None] * t
        rel = p - self.x[:, None]
        relb = np.einsum('nab,njb->nja', Rm, rel)
        dist = np.linalg.norm(rel, axis=-1, keepdims=True)
        sdR = np.sqrt(self.P[..., 2, 2])[..., None]
        sdp = np.sqrt(self.P[..., 0, 0] + self.P[..., 1, 1])[..., None]
        thr = np.concatenate([relb / 30.0, dist / 30.0, self.m[..., 2:3] / 10.0, sdR / 2.0, sdp / 3.0,
                              self.alert[..., None], self.lock[..., None]], -1)
        f = np.concatenate([np.stack([c, s], -1), gb / 60.0, dg / 60.0, thr.reshape(self.n, -1)], -1)
        return f.astype(np.float32)

    def step(self, a):
        dprev = np.linalg.norm(self.scn.goal[None] - self.x, axis=-1)
        self.psi = C.wrap(self.psi + C.TURNS[a])
        h = np.stack([np.cos(self.psi), np.sin(self.psi)], -1)
        x_old = self.x.copy()
        self.x = self.x + C.L * h + C.Q_STD * self.rng.standard_normal((self.n, 2))
        t0 = (self.k * C.DT)[:, None, None]
        self.k += 1
        # segment check: straight flight from x_old to x with the new heading, threat moving linearly
        p0 = self.theta[..., :2] + self.vel[None] * t0
        c0 = p0 - (self.mu[None] * self.theta[..., 2])[..., None] * h[:, None]
        d0 = x_old[:, None] - c0
        dd = (self.x - x_old)[:, None] - self.vel[None] * C.DT
        sst = np.clip(-(d0 * dd).sum(-1) / np.maximum((dd * dd).sum(-1), 1e-12), 0.0, 1.0)
        dmin = np.linalg.norm(d0 + sst[..., None] * dd, axis=-1)
        inside = (dmin <= self.theta[..., 2] + self.r[None]).any(-1)
        cost = (inside & ~self.viol).astype(float)
        self.viol |= inside
        dnew = np.linalg.norm(self.scn.goal[None] - self.x, axis=-1)
        reached = dnew <= C.GOAL_R
        rew = (dprev - dnew) - 0.05 + 10.0 * reached
        out_b = (np.abs(self.x[:, 1]) > 34) | (self.x[:, 0] < -8) | (self.x[:, 0] > 70)
        timeout = self.k >= self.scn.T_max
        done = reached | timeout | out_b
        info = dict(reached=reached.copy(), timeout=timeout.copy(), viol=self.viol.copy(), k=self.k.copy())
        self._observe(np.arange(self.n))
        return rew, cost, done, info


# ----------------------------------------------------------------------------------------------
# Networks
# ----------------------------------------------------------------------------------------------
def init_mlp(key, sizes, scale_last=0.01):
    ps = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k1 = jax.random.split(key)
        sc = scale_last if i == len(sizes) - 2 else np.sqrt(2.0 / a)
        ps.append((jax.random.normal(k1, (a, b)) * sc, jnp.zeros(b)))
    return ps


def mlp(ps, x):
    for W, b in ps[:-1]:
        x = jnp.tanh(x @ W + b)
    W, b = ps[-1]
    return x @ W + b


def flat(ps):
    return jnp.concatenate([jnp.concatenate([W.ravel(), b.ravel()]) for W, b in ps])


def unflat(v, like):
    out, i = [], 0
    for W, b in like:
        nw, nb = W.size, b.size
        out.append((v[i:i + nw].reshape(W.shape), v[i + nw:i + nw + nb]))
        i += nw + nb
    return out


@jax.jit
def logits_fn(ps, obs):
    return mlp(ps, obs)


def make_fns(like):
    def logp_all(v, obs):
        return jax.nn.log_softmax(mlp(unflat(v, like), obs))

    @jax.jit
    def surr(v, obs, act, adv, logp_old):
        lp = jnp.take_along_axis(logp_all(v, obs), act[:, None], 1)[:, 0]
        return jnp.mean(jnp.exp(lp - logp_old) * adv)

    @jax.jit
    def kl(v, obs, logp_old_all):
        lp = logp_all(v, obs)
        return jnp.mean(jnp.sum(jnp.exp(logp_old_all) * (logp_old_all - lp), -1))

    grad_surr = jax.jit(jax.grad(surr))

    @jax.jit
    def fvp(v, obs, logp_old_all, vec):
        g = lambda w: jax.grad(kl)(w, obs, logp_old_all)
        return jax.jvp(g, (v,), (vec,))[1] + 1e-2 * vec

    return logp_all, surr, kl, grad_surr, fvp


def cg(Av, b, iters=12):
    x = jnp.zeros_like(b); r = b; p = b; rr = r @ r
    for _ in range(iters):
        Ap = Av(p); a = rr / (p @ Ap + 1e-10)
        x = x + a * p; r = r - a * Ap; rn = r @ r
        p = r + (rn / (rr + 1e-12)) * p; rr = rn
    return x


def value_fit(vps, obs, targ, iters=60, lr=3e-3):
    def loss(ps):
        return jnp.mean((mlp(ps, obs)[:, 0] - targ) ** 2)
    g = jax.jit(jax.value_and_grad(loss))
    m = [(jnp.zeros_like(W), jnp.zeros_like(b)) for W, b in vps]
    s = [(jnp.zeros_like(W), jnp.zeros_like(b)) for W, b in vps]
    for t in range(1, iters + 1):
        l, gr = g(vps)
        new = []
        for (W, b), (gW, gb), i in zip(vps, gr, range(len(vps))):
            mW, mb = m[i]; sW, sb = s[i]
            mW = 0.9 * mW + 0.1 * gW; mb = 0.9 * mb + 0.1 * gb
            sW = 0.999 * sW + 0.001 * gW ** 2; sb = 0.999 * sb + 0.001 * gb ** 2
            m[i] = (mW, mb); s[i] = (sW, sb)
            c1 = 1 - 0.9 ** t; c2 = 1 - 0.999 ** t
            new.append((W - lr * (mW / c1) / (jnp.sqrt(sW / c2) + 1e-8), b - lr * (mb / c1) / (jnp.sqrt(sb / c2) + 1e-8)))
        vps = new
    return vps


def gae(rews, vals, dones, last_val, gamma=0.995, lam=0.95):
    T = len(rews)
    adv = np.zeros_like(rews); lastgae = 0
    for t in reversed(range(T)):
        nv = last_val if t == T - 1 else vals[t + 1]
        nonterm = 1.0 - dones[t]
        delta = rews[t] + gamma * nv * nonterm - vals[t]
        lastgae = delta + gamma * lam * nonterm * lastgae
        adv[t] = lastgae
    return adv, adv + vals


# ----------------------------------------------------------------------------------------------
# CPO training
# ----------------------------------------------------------------------------------------------
def train(iters=120, n_env=32, T=200, d_limit=0.05, delta=0.01, seed=0, log_path=None, hidden=64):
    env = BatchEnv(C.scenario_S2, n_env, seed)
    key = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(key, 3)
    pol = init_mlp(k1, [env.obs_dim, hidden, hidden, len(C.TURNS)])
    vr = init_mlp(k2, [env.obs_dim, hidden, hidden, 1], 1.0)
    vc = init_mlp(k3, [env.obs_dim, hidden, hidden, 1], 1.0)
    like = pol
    logp_all, surr, kl, grad_surr, fvp = make_fns(like)
    v = flat(pol)
    obs = env.reset()
    ep_ret = np.zeros(n_env); ep_cost = np.zeros(n_env)
    hist = []
    rng = np.random.default_rng(seed + 1)
    for it in range(iters):
        t0 = time.time()
        O, A, Rw, Cs, D, LPall = [], [], [], [], [], []
        fin_ret, fin_cost, fin_reach, fin_len = [], [], [], []
        for t in range(T):
            lg = np.asarray(logits_fn(unflat(v, like), obs))
            lp = lg - np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1, keepdims=True)) - lg.max(1, keepdims=True)
            pr = np.exp(lp)
            a = (pr.cumsum(1) > rng.random((n_env, 1))).argmax(1)
            rew, cost, done, info = env.step(a)
            O.append(obs); A.append(a); Rw.append(rew); Cs.append(cost); D.append(done.astype(float)); LPall.append(lp)
            ep_ret += rew; ep_cost += cost
            if done.any():
                idx = np.where(done)[0]
                fin_ret += list(ep_ret[idx]); fin_cost += list(ep_cost[idx]); fin_reach += list(info["reached"][idx])
                fin_len += list(info["k"][idx])
                ep_ret[idx] = 0; ep_cost[idx] = 0
                env.reset_idx(idx)
            obs = env.features()
        O = np.array(O); A = np.array(A); Rw = np.array(Rw); Cs = np.array(Cs); D = np.array(D); LPall = np.array(LPall)
        Ofl = O.reshape(-1, env.obs_dim)
        Vr = np.asarray(mlp(vr, Ofl)[:, 0]).reshape(T, n_env); Vc = np.asarray(mlp(vc, Ofl)[:, 0]).reshape(T, n_env)
        lvr = np.asarray(mlp(vr, obs)[:, 0]); lvc = np.asarray(mlp(vc, obs)[:, 0])
        adv_r, ret_r = gae(Rw, Vr, D, lvr)
        adv_c, ret_c = gae(Cs, Vc, D, lvc, gamma=1.0, lam=0.95)
        Afl = A.reshape(-1); LPfl = LPall.reshape(-1, len(C.TURNS))
        lp_old = LPfl[np.arange(len(Afl)), Afl]
        ar = adv_r.reshape(-1); ar = (ar - ar.mean()) / (ar.std() + 1e-8)
        ac = adv_c.reshape(-1); ac = ac - ac.mean()
        Oj = jnp.array(Ofl); Aj = jnp.array(Afl); LPj = jnp.array(LPfl); lpo = jnp.array(lp_old)
        g = grad_surr(v, Oj, Aj, jnp.array(ar), lpo)
        b = grad_surr(v, Oj, Aj, jnp.array(ac), lpo)
        Fv = lambda vec: fvp(v, Oj, LPj, vec)
        Jc = np.mean(fin_cost) if fin_cost else float(np.mean(Cs) * 80)
        c = Jc - d_limit
        x = cg(Fv, g); q = float(g @ x)
        EPS = 1e-8
        if float(jnp.linalg.norm(b)) < 1e-8:
            case = 4
            lam, nu = np.sqrt(q / (2 * delta)), 0.0
            y = jnp.zeros_like(x)
        else:
            y = cg(Fv, b); r = float(g @ y); s = float(b @ y)
            A_ = q - r ** 2 / (s + EPS); B_ = 2 * delta - c ** 2 / (s + EPS)
            if c < 0 and B_ < 0:
                case = 3
            elif c < 0 and B_ >= 0:
                case = 2
            elif c >= 0 and B_ >= 0:
                case = 1
            else:
                case = 0
            if case == 3:
                lam, nu = np.sqrt(q / (2 * delta)), 0.0
            elif case in (1, 2):
                LA, LB = [0.0, r / c], [r / c, np.inf]
                if c >= 0:
                    LA, LB = LB, LA
                proj = lambda z, Lr: max(Lr[0], min(Lr[1], z))
                lam_a = proj(np.sqrt(max(A_, EPS) / max(B_, EPS)), LA)
                lam_b = proj(np.sqrt(q / (2 * delta)), LB)
                fa = -0.5 * (A_ / (lam_a + EPS) + B_ * lam_a) - r * c / (s + EPS)
                fb = -0.5 * (q / (lam_b + EPS) + 2 * delta * lam_b)
                lam = lam_a if fa >= fb else lam_b
                nu = max(0.0, lam * c - r) / (s + EPS)
            else:
                lam, nu = 0.0, np.sqrt(2 * delta / (s + EPS))
        if case > 0:
            step = (x - nu * y) / (lam + EPS)
        else:
            step = -nu * y
        # backtracking line search on KL and constraint
        base_r = float(surr(v, Oj, Aj, jnp.array(ar), lpo))
        for frac in 0.8 ** np.arange(10):
            vn = v + frac * step
            klv = float(kl(vn, Oj, LPj))
            dc = float(surr(vn, Oj, Aj, jnp.array(ac), lpo)) - float(surr(v, Oj, Aj, jnp.array(ac), lpo))
            if klv <= 1.5 * delta and (c + dc <= max(0.0, c) + 1e-3):
                v = vn
                break
        vr = value_fit(vr, Oj, jnp.array(ret_r.reshape(-1)))
        vc = value_fit(vc, Oj, jnp.array(ret_c.reshape(-1)))
        rec = dict(it=it, ret=float(np.mean(fin_ret)) if fin_ret else np.nan, Jc=Jc,
                   reach=float(np.mean(fin_reach)) if fin_reach else np.nan,
                   len=float(np.mean(fin_len)) if fin_len else np.nan, n_ep=len(fin_ret), dt=time.time() - t0)
        hist.append(rec)
        print(rec, flush=True)
        if log_path:
            with open(log_path, "wb") as f:
                pickle.dump(dict(v=np.asarray(v), like=[(np.asarray(W), np.asarray(b)) for W, b in like], hist=hist), f)
    return v, like, hist


def evaluate(v, like, n=120, seed0=20000, stochastic=True):
    """Evaluate the trained policy greedily on the same seeds as the planners."""
    res = []
    ps = unflat(jnp.array(v), [(jnp.array(W), jnp.array(b)) for W, b in like])
    for i in range(n):
        env = BatchEnv(C.scenario_S2, 1, seed0 + i)
        obs = env.reset()
        rng = np.random.default_rng(seed0 + i)
        env.theta[0] = C.sample_truth(env.scn, rng)
        env.m[0] = env.m0; env.P[0] = env.P0
        env.x[0] = env.scn.start[:2]; env.psi[0] = env.scn.start[2]; env.k[0] = 0; env.viol[0] = False
        env._observe(np.arange(1)); obs = env.features()
        reached = False; k = 0; viol = False
        t0 = time.perf_counter()
        H0 = sum(C.entropy_gauss(P) for P in env.P[0])
        for k in range(env.scn.T_max):
            lg_ = np.asarray(logits_fn(ps, obs))[0]; pr_ = np.exp(lg_ - lg_.max()); pr_ /= pr_.sum()
            a = int(rng.choice(len(pr_), p=pr_)) if stochastic else int(np.argmax(lg_))
            rew, cost, done, info = env.step(np.array([a]))
            obs = env.features()
            if info["reached"][0]:
                reached = True; break
            if done[0]:
                break
        dt = (time.perf_counter() - t0) / (k + 1)
        H1 = sum(C.entropy_gauss(P) for P in env.P[0])
        pe = np.mean(np.linalg.norm(env.m[0][:, :2] - env.theta[0][:, :2], axis=-1))
        re = np.mean(np.abs(env.m[0][:, 2] - env.theta[0][:, 2]))
        res.append(dict(violated=float(env.viol[0]), success=float(reached), steps=float(k + 1),
                        time=float((k + 1) * C.DT), info_gain=float(H0 - H1), pos_err=float(pe), R_err=float(re),
                        tplan=float(dt), seed=float(seed0 + i)))
    return res


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    os.makedirs(out, exist_ok=True)
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    v, like, hist = train(iters=iters, log_path=os.path.join(out, "cpo_model.pkl"))
    res = evaluate(np.asarray(v), [(np.asarray(W), np.asarray(b)) for W, b in like])
    import json
    with open(os.path.join(out, "cpo_eval.json"), "w") as f:
        json.dump(dict(hist=hist, res=res), f)
    print("viol", np.mean([r["violated"] for r in res]), "succ", np.mean([r["success"] for r in res]),
          "time", np.mean([r["time"] for r in res if r["success"]]) if any(r["success"] for r in res) else None)

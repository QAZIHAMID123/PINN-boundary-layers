# ===========================================================================
#  pinn_ablate.py -- pinn_hq.py with switches, for the ablation studies of
#  Sections 4-6 (soft vs hard far field, soft vs hard Robin wall, the
#  admissibility residual, QR vs normal equations).  With the default
#  OPTS it is identical to pinn_hq.py.
# ===========================================================================
# ===========================================================================
#  High-accuracy PINN for all three Newtonian similarity boundary layers.
#
#  TWO IDEAS, ONE PRINCIPLE
#
#  (1) DEFECT SUBTRACTION makes every boundary condition algebra, so the
#      loss has a single term and no weights at all. Given any raw network
#      output, measure how badly it violates a linear condition and
#      subtract exactly that much, using a corrector that is inert at the
#      other conditions:
#
#        far field   D  = g_inf - ftilde'(E)
#                    f  = ftilde + D * a(eta),   a(0)=a'(0)=0, a'(E)=1
#
#        Robin wall  Rb = thtilde'(0) + Bi[1 - thtilde(0)]
#                    th = thtilde - Rb * c(eta), c(0)=0, c'(0)=1, c(E)=0
#
#      Mixed convection uses BOTH: Robin at the wall, far field at E.
#
#  (2) LEVENBERG-MARQUARDT replaces L-BFGS. The loss is a sum of squares,
#      which is the structure L-BFGS discards. The damped least-squares
#      step is solved by QR on the stacked system [J ; sqrt(lam) I] --
#      never by the normal equations, whose condition number is cond(J)^2.
# ===========================================================================
import time

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, jacfwd, jacrev, vmap

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)


# ---------------------------------------------------------------------------
CFG = {
    "forced": dict(E=10.0, Pr=1.0, g_inf=1.0, kcorr=2, Bi=None, Ri=None, cstretch=2.5,
                   name="Forced convection (Blasius), Pr=1"),
    "natural": dict(E=12.0, Pr=1.0, g_inf=0.0, kcorr=6, Bi=None, Ri=None, cstretch=1.5,
                    name="Natural convection (Ostrach), Pr=1"),
    "mixed": dict(E=14.0, Pr=0.72, g_inf=1.0, kcorr=2, Bi=0.1, Ri=0.1, cstretch=2.5,
                  name="Mixed convection (Makinde), Pr=0.72, Ri=0.1, Bi=0.1"),
}


def uin(key, eta):
    """Network input: a WALL-STRETCHED coordinate, u = 2 eta/(eta+c) - 1.

    A plain linear map crowds the whole near-wall structure into a small
    part of [-1,1] once the domain is long (free convection, E=12: the
    layer occupies a third of the domain and the network resolves it
    poorly). Stretching costs nothing -- the boundary conditions are
    carried by the shape functions and the defect correctors, not by the
    input map, so any smooth monotone map is admissible.
    """
    c = CFG[key]["cstretch"]
    return 2.0 * eta / (eta + c) - 1.0


def mult_of(key, eta, E):
    """Multiplier carrying the wall conditions: mult(0)=mult'(0)=0.

    For forced and mixed convection f grows linearly at the far edge, so a
    plain eta^2 multiplier keeps the network O(1). In FREE convection f
    SATURATES, so an eta^2 multiplier would force the network to decay like
    1/eta^2 -- badly conditioned, and measurably so (Adam stalls at 3e-2).
    A saturating multiplier keeps the required network function flat.
    """
    if key == "natural":
        return eta ** 2 / (1.0 + eta ** 2 / 9.0)
    return eta ** 2 / E


def base_of(key, eta, E):
    """A sane prior. Even a fully hard-constrained ansatz needs one: without
    it Adam finds nonphysical basins (measured, on forced convection)."""
    if key == "natural":
        return 0.30 * mult_of(key, eta, E)               # f''(0) starts at 0.60
    return eta ** 2 / E - eta ** 3 / (3.0 * E ** 2)      # base'(E) = 1


# Physical admissibility, NOT a boundary condition.
#
# With f'(inf)=0 (free convection) a single-point far-field constraint admits
# a spurious branch: the network lets f' dip NEGATIVE through the outer layer
# and return to zero only at eta=E. It satisfies every boundary condition
# exactly and the ODE to ~1e-8, and it is wrong in f''(0) by half a percent.
# Measured: f'(6) = -0.079 against a true +0.0011, and f(E) = -0.021 against
# a true +0.523.
#
# The buoyant layer never runs backwards, so f' >= 0 is exact for these
# problems. Unlike a boundary-condition penalty -- which is nonzero at the
# true solution and therefore biases it at any finite weight -- this term
# vanishes identically at the true solution, so its weight cannot shift the
# answer. It only removes a branch.
W_GUARD = 30.0

OPTS = dict(far_penalty=None,    # None = defect subtraction; w = soft penalty weight
            robin_penalty=None,  # None = defect subtraction; w = soft penalty weight
            guard=True,          # admissibility residual on/off
            solver="qr",         # "qr" (stacked system) or "normal" (J^T J + lam I)
            zero_last=False)     # start exactly on the prior (last layer of N_f zero)


def guard(f1):
    if not OPTS["guard"]:
        return 0.0 * f1
    return np.sqrt(W_GUARD) * torch.clamp(-f1, min=0.0)


def rhs_f(key, c, f, f1, f2, th):
    if key == "forced":
        return -0.5 * f * f2
    if key == "natural":
        return -3.0 * f * f2 + 2.0 * f1 ** 2 - th
    return -0.5 * f * f2 - c["Ri"] * th


def rhs_t(key, c, f, th, t1):
    if key == "natural":
        return -3.0 * c["Pr"] * f * t1
    return -0.5 * c["Pr"] * f * t1


class MLP(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        L, d = [], 1
        for _ in range(depth):
            L += [nn.Linear(d, width), nn.Tanh()]
            d = width
        L += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*L)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def d(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


# ---------------------------------------------------------------------------
# batched autograd path (used by Adam and for evaluation)
# ---------------------------------------------------------------------------
class Model:
    def __init__(self, key, width=16, depth=3, seed=0):
        self.key = key
        self.c = CFG[key]
        self.E = self.c["E"]
        torch.manual_seed(seed)
        self.nf = MLP(width, depth)
        self.nt = MLP(width, depth)

    # --- momentum -------------------------------------------------------
    def ftilde(self, eta):
        z = eta / self.E
        return (base_of(self.key, eta, self.E)
                + mult_of(self.key, eta, self.E) * self.nf(uin(self.key, eta)))

    def corrector(self, eta):
        k = self.c["kcorr"]
        z = eta / self.E
        return self.E * z ** (k + 1) / (k + 1)          # a'(E)=1, a(0)=a'(0)=0

    def defect(self):
        e = torch.full((1, 1), self.E, requires_grad=True)
        return self.c["g_inf"] - d(self.ftilde(e), e)

    def f_of(self, eta, D=None):
        if OPTS["far_penalty"] is not None:
            return self.ftilde(eta)
        if D is None:
            D = self.defect()
        return self.ftilde(eta) + D * self.corrector(eta)

    # --- energy ---------------------------------------------------------
    def thtilde(self, eta):
        z = eta / self.E
        raw = self.nt(uin(self.key, eta))
        if self.c["Bi"] is None:
            return (1.0 - z) ** 2 * (1.0 + z * raw)      # theta(0)=1 hard
        return (1.0 - z) ** 2 * raw                      # theta(0) FREE

    def robin_defect(self):
        z0 = torch.zeros(1, 1, requires_grad=True)
        t0 = self.thtilde(z0)
        return d(t0, z0) + self.c["Bi"] * (1.0 - t0)

    def theta_of(self, eta, Rb=None):
        if self.c["Bi"] is None or OPTS["robin_penalty"] is not None:
            return self.thtilde(eta)
        if Rb is None:
            Rb = self.robin_defect()
        z = eta / self.E
        return self.thtilde(eta) - Rb * eta * (1.0 - z) ** 2

    def resid(self, eta):
        D = self.defect()
        Rb = None if self.c["Bi"] is None else self.robin_defect()
        f = self.f_of(eta, D)
        f1 = d(f, eta); f2 = d(f1, eta); f3 = d(f2, eta)
        th = self.theta_of(eta, Rb)
        t1 = d(th, eta); t2 = d(t1, eta)
        r = torch.cat([f3 - rhs_f(self.key, self.c, f, f1, f2, th),
                       t2 - rhs_t(self.key, self.c, f, th, t1),
                       guard(f1)], 1).reshape(-1)
        n3 = r.numel()
        extra = []
        if OPTS["far_penalty"] is not None:
            e = torch.full((1, 1), self.E, requires_grad=True)
            bc = d(self.ftilde(e), e) - self.c["g_inf"]
            extra.append(np.sqrt(n3 * OPTS["far_penalty"]) * bc.reshape(-1))
        if OPTS["robin_penalty"] is not None and self.c["Bi"] is not None:
            extra.append(np.sqrt(n3 * OPTS["robin_penalty"]) * self.robin_defect().reshape(-1))
        return torch.cat([r] + extra) if extra else r

    def wall_far(self):
        z = torch.zeros(1, 1, requires_grad=True)
        f = self.f_of(z); f1 = d(f, z); f2 = d(f1, z)
        th = self.theta_of(z); t1 = d(th, z)
        e = torch.full((1, 1), self.E, requires_grad=True)
        fi1 = d(self.f_of(e), e); thi = self.theta_of(e)
        v = lambda t: float(t.detach())
        out = dict(f0=v(f), fp0=v(f1), fpp0=v(f2), th0=v(th), thp0=v(t1),
                   fp_inf=v(fi1) - self.c["g_inf"], th_inf=v(thi))
        if self.c["Bi"] is not None:
            out["robin"] = v(t1 + self.c["Bi"] * (1.0 - th))
        return out

    def profile(self, eta_np):
        e = torch.tensor(eta_np, dtype=torch.float64).reshape(-1, 1)
        e.requires_grad_(True)
        f = self.f_of(e); f1 = d(f, e); f2 = d(f1, e)
        th = self.theta_of(e); t1 = d(th, e)
        g = lambda t: t.detach().numpy().ravel()
        return g(f), g(f1), g(f2), g(th), g(t1)


# ---------------------------------------------------------------------------
# functional path (Jacobian for LM)
# ---------------------------------------------------------------------------
def build_functional(m):
    key, c, E = m.key, m.c, m.E
    nf, nt = m.nf, m.nt
    k = c["kcorr"]
    e_end = torch.tensor(E)
    e_zero = torch.tensor(0.0)

    def ftil(pf, e):
        z = e / E
        n = functional_call(nf, pf, (uin(key, e).reshape(1, 1),)).reshape(())
        return base_of(key, e, E) + mult_of(key, e, E) * n

    dftil = jacfwd(ftil, argnums=1)

    def fs(pf, e):
        if OPTS["far_penalty"] is not None:
            return ftil(pf, e)
        D = c["g_inf"] - dftil(pf, e_end)
        z = e / E
        return ftil(pf, e) + D * E * z ** (k + 1) / (k + 1)

    def ttil(pt, e):
        z = e / E
        raw = functional_call(nt, pt, (uin(key, e).reshape(1, 1),)).reshape(())
        if c["Bi"] is None:
            return (1 - z) ** 2 * (1 + z * raw)
        return (1 - z) ** 2 * raw

    dttil = jacfwd(ttil, argnums=1)

    def ts(pt, e):
        if c["Bi"] is None or OPTS["robin_penalty"] is not None:
            return ttil(pt, e)
        Rb = dttil(pt, e_zero) + c["Bi"] * (1.0 - ttil(pt, e_zero))
        z = e / E
        return ttil(pt, e) - Rb * e * (1 - z) ** 2

    fs1 = jacfwd(fs, argnums=1)
    fs2 = jacfwd(fs1, argnums=1)
    fs3 = jacfwd(fs2, argnums=1)
    ts1 = jacfwd(ts, argnums=1)
    ts2 = jacfwd(ts1, argnums=1)

    def res_one(pf, pt, e):
        f, f1, f2 = fs(pf, e), fs1(pf, e), fs2(pf, e)
        th, t1 = ts(pt, e), ts1(pt, e)
        return torch.stack([fs3(pf, e) - rhs_f(key, c, f, f1, f2, th),
                            ts2(pt, e) - rhs_t(key, c, f, th, t1),
                            guard(f1)])

    def pen(pf, pt):
        out = []
        if OPTS["far_penalty"] is not None:
            out.append(np.sqrt(OPTS["far_penalty"]) * (dftil(pf, e_end) - c["g_inf"]))
        if OPTS["robin_penalty"] is not None and c["Bi"] is not None:
            out.append(np.sqrt(OPTS["robin_penalty"]) *
                       (dttil(pt, e_zero) + c["Bi"] * (1.0 - ttil(pt, e_zero))))
        return torch.stack(out) if out else torch.zeros(0)

    rv = vmap(res_one, in_dims=(None, None, 0))
    jv = vmap(jacrev(res_one, argnums=(0, 1)), in_dims=(None, None, 0))
    jp = jacrev(pen, argnums=(0, 1))

    def res_all(pf, pt, e):
        r = rv(pf, pt, e).reshape(-1)
        p = pen(pf, pt)
        if p.numel() == 0:
            return r
        return torch.cat([r, np.sqrt(r.numel()) * p])

    def jac_all(pf, pt, e):
        n = e.shape[0]
        J = flat_jac(jv(pf, pt, e), n)
        p = pen(pf, pt)
        if p.numel() == 0:
            return J
        jf, jt = jp(pf, pt)
        cols = [jf[k].reshape(p.numel(), -1) for k in sorted(jf)] + \
               [jt[k].reshape(p.numel(), -1) for k in sorted(jt)]
        return torch.cat([J, np.sqrt(3 * n) * torch.cat(cols, 1)], 0)

    return res_all, jac_all


def flat_jac(jacs, n):
    cols = []
    for jd in jacs:
        for kk in sorted(jd.keys()):
            cols.append(jd[kk].reshape(3 * n, -1))
    return torch.cat(cols, 1)


def get_params(m):
    return ({kk: v.detach().clone() for kk, v in m.nf.named_parameters()},
            {kk: v.detach().clone() for kk, v in m.nt.named_parameters()})


def to_flat(pf, pt):
    return torch.cat([pf[k].reshape(-1) for k in sorted(pf)] +
                     [pt[k].reshape(-1) for k in sorted(pt)])


def from_flat(v, pf, pt):
    of, ot, i = {}, {}, 0
    for k in sorted(pf):
        n = pf[k].numel(); of[k] = v[i:i + n].view_as(pf[k]); i += n
    for k in sorted(pt):
        n = pt[k].numel(); ot[k] = v[i:i + n].view_as(pt[k]); i += n
    return of, ot


def load(m, pf, pt):
    with torch.no_grad():
        for k, v in m.nf.named_parameters():
            v.copy_(pf[k])
        for k, v in m.nt.named_parameters():
            v.copy_(pt[k])


def grid(n, E):
    kk = np.arange(n)
    x = 0.5 * (1.0 - np.cos(np.pi * (kk + 0.5) / n))
    return torch.tensor(x * E)


def lm_solve(J, r, lam):
    if OPTS["solver"] == "normal":
        cn = J.norm(dim=0).clamp(min=1e-300)
        Js = J / cn
        A = Js.T @ Js + lam * torch.eye(Js.shape[1])
        return torch.linalg.solve(A, -(Js.T @ r)).reshape(-1) / cn
    cn = J.norm(dim=0).clamp(min=1e-300)
    Js = J / cn
    m = Js.shape[1]
    A = torch.cat([Js, float(np.sqrt(lam)) * torch.eye(m)], 0)
    b = torch.cat([-r, torch.zeros(m)]).reshape(-1, 1)
    Q, R = torch.linalg.qr(A, mode="reduced")
    return (torch.linalg.solve_triangular(R, Q.T @ b, upper=True)
            .reshape(-1) / cn)


# ---------------------------------------------------------------------------
def train(key, seed=1234, width=16, depth=3, adam_epochs=1500,
          lm_iters=220, n_lm=1200, verbose=True, mse_target=1e-12):
    m = Model(key, width, depth, seed)
    if OPTS.get("zero_last"):
        with torch.no_grad():
            m.nf.net[-1].weight.zero_(); m.nf.net[-1].bias.zero_()
    ps = list(m.nf.parameters()) + list(m.nt.parameters())
    P = sum(p.numel() for p in ps)

    eta_a = grid(600, m.E).reshape(-1, 1).requires_grad_(True)
    opt = torch.optim.Adam(ps, lr=5e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adam_epochs, 1e-5)
    t0 = time.time()
    hist_adam = []
    for ep in range(adam_epochs):
        opt.zero_grad()
        rr = m.resid(eta_a)
        L = (rr ** 2).sum() / (3 * eta_a.shape[0])
        L.backward(); opt.step(); sch.step()
        if ep % 25 == 0:
            hist_adam.append(float(L.detach()))
    adam_mse = float(L.detach())
    t_adam = time.time() - t0
    if verbose:
        print(f"    params={P}  adam mse={adam_mse:.3e} ({t_adam:.0f}s)")

    res_v, jac_v = build_functional(m)
    e_lm = grid(n_lm, m.E)
    pf, pt = get_params(m)
    cost = float((res_v(pf, pt, e_lm) ** 2).sum() / (3 * n_lm))
    lam, t1 = 1e-2, time.time()
    hist_lm = [cost]
    for it in range(lm_iters):
        r = res_v(pf, pt, e_lm)
        J = jac_v(pf, pt, e_lm)
        w0 = to_flat(pf, pt)
        ok = False
        for _ in range(16):
            try:
                delta = lm_solve(J, r, lam)
            except Exception:
                lam *= 10.0; continue
            a, b = from_flat(w0 + delta, pf, pt)
            new = float((res_v(a, b, e_lm) ** 2).sum() / (3 * n_lm))
            if np.isfinite(new) and new < cost:
                pf, pt, cost = a, b, new
                lam = max(lam / 8.0, 1e-16); ok = True; break
            lam *= 10.0
        hist_lm.append(cost)
        if verbose and it % 50 == 0:
            print(f"    lm {it:3d}  mse={cost:.3e}")
        if not ok or cost < mse_target:
            break
    load(m, pf, pt)
    w = m.wall_far()
    w.update(seed=seed, mse=cost, adam_mse=adam_mse, params=P,
             time=t_adam + (time.time() - t1),
             hist_adam=hist_adam, hist_lm=hist_lm,
             method="PINN (hard BC + Gauss-Newton)")
    if verbose:
        print(f"    lm done mse={cost:.2e} ({time.time()-t1:.0f}s)  "
              f"f''(0)={w['fpp0']:.10f}")
    return w, m

# ===========================================================================
#  pinn_maxwell_scaled.py -- pinn_maxwell.py with two options added (Nov 2026)
#
#    s          decay rate of the prior: f_prior = (1 - e^{-s eta})/s,
#               thermal prior exp(-Pr (eta/s + (e^{-s eta} - 1)/s^2)),
#               multipliers (1 - e^{-s eta})^2 and (1 - e^{-s eta}).
#               s = 1 is exactly the Crane-prior network of pinn_maxwell.py.
#               s = sqrt(1 + beta) keeps 1 - beta f^2 >= 1/(1+beta) > 0 on the
#               prior for every beta (paper, Section "The network beyond beta=1").
#    zero_last  zero the last layer of the momentum network, so training
#               starts exactly on the prior (needed for beta >= 3).
#
#  With s = 1 and zero_last = False this file reproduces pinn_maxwell.py.
# ===========================================================================
# ===========================================================================
#  High-accuracy PINN for the Maxwell (UCM) stretching-sheet boundary layer.
#
#      (1 - b f^2) f''' + f f'' - (f')^2 + 2 b f f' f'' = 0
#      theta'' + Pr f theta' = 0
#      f(0)=0,  f'(0)=1,  theta(0)=1,  f'(inf)=0,  theta(inf)=0
#
#  This is a SEPARATE module from pinn_hq.py rather than another branch in
#  it, because two things about the problem are structurally different and
#  branching would have obscured both.
#
#  (1) The sheet drives the flow, so f'(0) = 1 rather than 0.  The wall
#      conditions are carried by Crane's exact beta = 0 solution
#      f = 1 - e^-eta used as the prior, so the network supplies only the
#      ELASTIC CORRECTION and vanishes identically when beta = 0.
#
#  (2) The layer decays exponentially rather than algebraically, and the
#      domain has to be long (E = 20) before truncation stops being the
#      accuracy-limiting error.  A polynomial (1-z)^2 thermal ansatz on a
#      domain that long is badly conditioned -- it asks the network to
#      produce 1 + zN = 1.8e-4 at the midpoint -- so the temperature also
#      carries an exponential prior.
#
#  Everything else is the machinery of pinn_hq.py unchanged: defect
#  subtraction for the far field, an admissibility residual that vanishes at
#  the true solution, and a Levenberg-Marquardt polish whose damped step
#  comes from a QR factorisation of [J ; sqrt(lam) I].
# ===========================================================================
import time

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, jacfwd, jacrev, vmap

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)

E_DEFAULT = 20.0
CSTRETCH = 2.5
W_GUARD = 30.0


def cfg(Pr=1.0, beta=0.4, E=E_DEFAULT, s=1.0):
    return dict(Pr=Pr, beta=beta, E=E, adecay=Pr, s=s,
                name="Maxwell/UCM stretching sheet, Pr=%g, beta=%g" % (Pr, beta))


# ---------------------------------------------------------------------------
# shape functions
# ---------------------------------------------------------------------------
def uin(eta):
    """Wall-stretched network input, u = 2 eta/(eta+c) - 1."""
    return 2.0 * eta / (eta + CSTRETCH) - 1.0


def crane(eta):
    """Crane's exact beta = 0 stream function."""
    return 1.0 - torch.exp(-eta)


def mult_f(eta):
    """Momentum multiplier: vanishes to second order at the wall so that
    f(0)=0 and f'(0)=1 come from the Crane prior alone, and saturates at 1
    far out because f(inf) DEPENDS ON BETA and the correction must not be
    forced to decay."""
    return (1.0 - torch.exp(-eta)) ** 2


def mult_t(eta):
    """Temperature multiplier: vanishes at the wall, saturates far out."""
    return 1.0 - torch.exp(-eta)


def tprior(eta, Pr):
    r"""Thermal prior, exact in structure at beta = 0.

    From theta'' + Pr f theta' = 0 the temperature gradient is
    theta'(eta) = theta'(0) exp(-Pr \int_0^eta f).  With Crane's f the
    integral is elementary, \int_0^eta (1 - e^-s) ds = eta + e^-eta - 1, so

        P(eta) = exp(-Pr (eta + e^-eta - 1)),   P(0) = 1

    reproduces both the exponential far-field decay AND the near-wall
    slow-down where f is still small.  Dividing the true solution by it
    leaves a bounded O(1) function -- theta/P tends to -theta'(0)/Pr -- so
    the network is asked for something flat instead of something that spans
    nine decades.  A plain exp(-Pr eta) prior gets the tail right and the
    wall wrong; a polynomial (1-z)^2 gets neither on a domain this long.
    """
    return torch.exp(-Pr * (eta + torch.exp(-eta) - 1.0))


def corr_f(eta, E, k=2):
    """Far-field corrector: a(0)=a'(0)=a''(0)=0, a'(E)=1.  The second
    derivative vanishing at the wall is what keeps f''(0) -- the quantity
    being measured -- untouched by the correction."""
    z = eta / E
    return E * z ** (k + 1) / (k + 1)


def corr_t(eta, E):
    """Thermal corrector: c(0)=c'(0)=c''(0)=0, c(E)=1, so theta(0)=1 and
    theta'(0) both survive it."""
    return (eta / E) ** 3


def guard(f1):
    """Physical admissibility, not a boundary condition.  The sheet drags
    fluid in one direction only, so f' >= 0 holds exactly; this residual is
    therefore zero at the true solution and cannot bias it at any weight."""
    return np.sqrt(W_GUARD) * torch.clamp(-f1, min=0.0)


def rhs_f(c, f, f1, f2):
    """f''' solved for explicitly.  Legitimate because 1 - beta f^2 stays
    positive on the physical solution: its minimum is 1 - beta f_inf^2, and
    f_inf falls faster than 1/sqrt(beta), so this holds for beta < 1 and
    well beyond (checked to beta = 6)."""
    b = c["beta"]
    return (f1 ** 2 - f * f2 - 2.0 * b * f * f1 * f2) / (1.0 - b * f * f)


def rhs_t(c, f, t1):
    return -c["Pr"] * f * t1


# ---------------------------------------------------------------------------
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
# batched autograd path (Adam + evaluation)
# ---------------------------------------------------------------------------
class Model:
    def __init__(self, c, width=16, depth=3, seed=0):
        self.c = c
        self.E = c["E"]
        torch.manual_seed(seed)
        self.nf = MLP(width, depth)
        self.nt = MLP(width, depth)

    def ftilde(self, eta):
        s = self.c['s']
        q = 1.0 - torch.exp(-s * eta)
        return q / s + q ** 2 * self.nf(uin(eta))

    def defect(self):
        e = torch.full((1, 1), self.E, requires_grad=True)
        return 0.0 - d(self.ftilde(e), e)

    def f_of(self, eta, D=None):
        if D is None:
            D = self.defect()
        return self.ftilde(eta) + D * corr_f(eta, self.E)

    def thtilde(self, eta):
        Pr = self.c["Pr"]
        s = self.c['s']
        P = torch.exp(-Pr * (eta / s + (torch.exp(-s * eta) - 1.0) / s ** 2))
        return P * (1.0 + (1.0 - torch.exp(-s * eta)) * self.nt(uin(eta)))

    def t_defect(self):
        e = torch.full((1, 1), self.E, requires_grad=False)
        return self.thtilde(e)

    def theta_of(self, eta, R=None):
        if R is None:
            R = self.t_defect()
        return self.thtilde(eta) - R * corr_t(eta, self.E)

    def resid(self, eta):
        D = self.defect()
        R = self.t_defect()
        f = self.f_of(eta, D)
        f1 = d(f, eta); f2 = d(f1, eta); f3 = d(f2, eta)
        th = self.theta_of(eta, R)
        t1 = d(th, eta); t2 = d(t1, eta)
        return torch.cat([f3 - rhs_f(self.c, f, f1, f2),
                          t2 - rhs_t(self.c, f, t1),
                          guard(f1)], 1).reshape(-1)

    def wall_far(self):
        z = torch.zeros(1, 1, requires_grad=True)
        f = self.f_of(z); f1 = d(f, z); f2 = d(f1, z)
        th = self.theta_of(z); t1 = d(th, z)
        e = torch.full((1, 1), self.E, requires_grad=True)
        fi = self.f_of(e); fi1 = d(fi, e)
        thi = self.theta_of(e)
        v = lambda t: float(t.detach())
        return dict(f0=v(f), fp0=v(f1) - 1.0, fpp0=v(f2), th0=v(th) - 1.0,
                    thp0=v(t1), f_inf=v(fi), fp_inf=v(fi1), th_inf=v(thi))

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
    c, E = m.c, m.E
    nf, nt = m.nf, m.nt
    a = c["adecay"]
    e_end = torch.tensor(E)

    def ftil(pf, e):
        n = functional_call(nf, pf, (uin(e).reshape(1, 1),)).reshape(())
        q = 1.0 - torch.exp(-c['s'] * e)
        return q / c['s'] + q ** 2 * n

    dftil = jacfwd(ftil, argnums=1)

    def fs(pf, e):
        D = 0.0 - dftil(pf, e_end)
        z = e / E
        return ftil(pf, e) + D * E * z ** 3 / 3.0

    def ttil(pt, e):
        n = functional_call(nt, pt, (uin(e).reshape(1, 1),)).reshape(())
        sc = c['s']
        P = torch.exp(-c["Pr"] * (e / sc + (torch.exp(-sc * e) - 1.0) / sc ** 2))
        return P * (1.0 + (1.0 - torch.exp(-sc * e)) * n)

    def ts(pt, e):
        R = ttil(pt, e_end)
        return ttil(pt, e) - R * (e / E) ** 3

    fs1 = jacfwd(fs, argnums=1)
    fs2 = jacfwd(fs1, argnums=1)
    fs3 = jacfwd(fs2, argnums=1)
    ts1 = jacfwd(ts, argnums=1)
    ts2 = jacfwd(ts1, argnums=1)

    def res_one(pf, pt, e):
        f, f1, f2 = fs(pf, e), fs1(pf, e), fs2(pf, e)
        t1 = ts1(pt, e)
        return torch.stack([fs3(pf, e) - rhs_f(c, f, f1, f2),
                            ts2(pt, e) - rhs_t(c, f, t1),
                            guard(f1)])

    return (vmap(res_one, in_dims=(None, None, 0)),
            vmap(jacrev(res_one, argnums=(0, 1)), in_dims=(None, None, 0)))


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
    """Chebyshev points mapped to [0,E], then WALL-CLUSTERED by the same
    stretch used for the network input, so collocation density follows the
    exponential structure instead of fighting it."""
    kk = np.arange(n)
    x = 0.5 * (1.0 - np.cos(np.pi * (kk + 0.5) / n))
    e = x * E
    return torch.tensor(e)


def lm_solve(J, r, lam):
    cn = J.norm(dim=0).clamp(min=1e-300)
    Js = J / cn
    m = Js.shape[1]
    A = torch.cat([Js, float(np.sqrt(lam)) * torch.eye(m)], 0)
    b = torch.cat([-r, torch.zeros(m)]).reshape(-1, 1)
    Q, R = torch.linalg.qr(A, mode="reduced")
    return (torch.linalg.solve_triangular(R, Q.T @ b, upper=True)
            .reshape(-1) / cn)


# ---------------------------------------------------------------------------
def train(Pr=1.0, beta=0.4, E=E_DEFAULT, seed=1234, width=16, depth=3, s=1.0, zero_last=False,
          adam_epochs=1500, lm_iters=220, n_lm=1200, verbose=True,
          mse_target=1e-13):
    c = cfg(Pr, beta, E, s)
    m = Model(c, width, depth, seed)
    if zero_last:                      # start exactly on the prior
        with torch.no_grad():
            m.nf.net[-1].weight.zero_(); m.nf.net[-1].bias.zero_()
    ps = list(m.nf.parameters()) + list(m.nt.parameters())
    P = sum(p.numel() for p in ps)

    eta_a = grid(600, E).reshape(-1, 1).requires_grad_(True)
    opt = torch.optim.Adam(ps, lr=5e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adam_epochs, 1e-5)
    t0 = time.time()
    hist_adam = []
    for ep in range(adam_epochs):
        opt.zero_grad()
        L = (m.resid(eta_a) ** 2).mean()
        L.backward(); opt.step(); sch.step()
        if ep % 25 == 0:
            hist_adam.append(float(L.detach()))
        if verbose and ep % 300 == 0:
            print('    adam %4d mse=%.3e' % (ep, float(L.detach())), flush=True)
    adam_mse = float(L.detach())
    t_adam = time.time() - t0
    if verbose:
        print("    params=%d  adam mse=%.3e (%.0fs)" % (P, adam_mse, t_adam))

    res_v, jac_v = build_functional(m)
    e_lm = grid(n_lm, E)
    pf, pt = get_params(m)
    cost = float((res_v(pf, pt, e_lm).reshape(-1) ** 2).mean())
    lam, t1 = 1e-2, time.time()
    hist_lm = [cost]
    for it in range(lm_iters):
        r = res_v(pf, pt, e_lm).reshape(-1)
        J = flat_jac(jac_v(pf, pt, e_lm), n_lm)
        w0 = to_flat(pf, pt)
        ok = False
        for _ in range(16):
            try:
                delta = lm_solve(J, r, lam)
            except Exception:
                lam *= 10.0; continue
            aa, bb = from_flat(w0 + delta, pf, pt)
            new = float((res_v(aa, bb, e_lm).reshape(-1) ** 2).mean())
            if np.isfinite(new) and new < cost:
                pf, pt, cost = aa, bb, new
                lam = max(lam / 8.0, 1e-16); ok = True; break
            lam *= 10.0
        hist_lm.append(cost)
        if verbose and it % 50 == 0:
            print("    lm %3d  mse=%.3e" % (it, cost), flush=True)
        if not ok or cost < mse_target:
            break
    load(m, pf, pt)
    w = m.wall_far()
    w.update(seed=seed, beta=beta, Pr=Pr, E=E, mse=cost, adam_mse=adam_mse,
             params=P, time=t_adam + (time.time() - t1),
             hist_adam=hist_adam, hist_lm=hist_lm,
             method="PINN (hard BC + Gauss-Newton)")
    if verbose:
        print("    lm done mse=%.2e (%.0fs)  f''(0)=%.10f  -theta'(0)=%.10f"
              % (cost, time.time() - t1, w["fpp0"], -w["thp0"]))
    return w, m

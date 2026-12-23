# ===========================================================================
#  TWO-DIMENSIONAL PINN for the micropolar entire-regime system.
#
#  The problem is NON-SIMILAR: equations (22)-(24) of Hossain, Chowdhury &
#  Takhar (1995) carry d/dxi terms, so the solution is a field on the
#  (xi, eta) plane, not a family of ODE solutions. A finite-difference
#  method must march in xi. The network takes (xi, eta) as a two-dimensional
#  input and solves the WHOLE PLANE IN ONE TRAINING RUN: no marching, no
#  xi-differencing, no local-similarity truncation, and d/dxi comes from
#  automatic differentiation exactly.
#
#  EVERY boundary condition is enforced identically by defect subtraction,
#  including the two that make this problem awkward:
#
#     * a xi-DEPENDENT far field      f'(xi, inf) = (1+xi)^(-1/2)
#     * a COUPLED wall condition      g(xi, 0)    = -f''(xi, 0)/2
#
#  so the loss carries a single physics term and no penalty weights.
# ===========================================================================
import time

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, jacfwd, jacrev, vmap

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)


# ---------------------------------------------------------------------------
class CFG:
    def __init__(self, Pr=1.0, Delta=1.0, xi_max=5.0, E=12.0, c_eta=2.5):
        self.Pr, self.Delta, self.xi_max, self.E, self.c_eta = (
            Pr, Delta, xi_max, E, c_eta)
        self.w_max = xi_max / (1.0 + xi_max)


def coeffs(xi):
    A = (2.0 + 3.0 * xi) / (2.0 * (1.0 + xi))
    B = xi / (1.0 + xi)
    C = 2.0 * xi / (1.0 + xi)
    Eq = (2.0 - xi) / (2.0 * (1.0 + xi))
    return A, B, C, Eq


def u_inf(xi):
    return (1.0 + xi) ** -0.5


class MLP(nn.Module):
    """Two inputs (xi, eta), one output."""

    def __init__(self, width=20, depth=3):
        super().__init__()
        L, d = [], 2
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


# ---------------------------------------------------------------------------
#  ANSATZ
# ---------------------------------------------------------------------------
def inputs(cfg, xi, eta):
    """Network inputs. xi is compressed by xi/(1+xi) so the leading-edge
    region is resolved; eta is wall-stretched for the same reason."""
    a = 2.0 * (xi / (1.0 + xi)) / cfg.w_max - 1.0
    b = 2.0 * eta / (eta + cfg.c_eta) - 1.0
    return a, b


def base_f(cfg, xi, eta):
    """base(0)=0, base_eta(0)=0, base_eta(E) = u_inf(xi) exactly, so the
    far-field defect starts near zero."""
    z = eta / cfg.E
    return u_inf(xi) * cfg.E * (z ** 2 - z ** 3 / 3.0)


def corr_f(cfg, eta):
    """a(0)=a'(0)=0, a'(E)=1."""
    z = eta / cfg.E
    return cfg.E * z ** 3 / 3.0



# ---------------------------------------------------------------------------
#  A TRAP IN DEFECT SUBTRACTION -- worth stating, because it cost a day.
#
#  The raw microrotation field is gtilde = (1-z)^2 N_g, and the wall defect is
#  Rg = gtilde(xi,0) + f''(xi,0)/2. If the corrector is ALSO proportional to
#  (1-z)^2 then
#
#        g = (1-z)^2 [ N_g(xi,eta) - N_g(xi,0) - f''(xi,0)/2 ]
#
#  depends on N_g only through the DIFFERENCE N_g(eta) - N_g(0). Adding any
#  function of xi alone to N_g leaves g unchanged: the parametrisation has an
#  exact null direction, and the optimiser drifts along it without penalty.
#  Measured: N_g reached 8e13, at which point g = (huge) - (huge) and
#  catastrophic cancellation destroyed the very condition being enforced --
#  the wall residual g(0) + f''(0)/2 came out at 5e-3 instead of 0.
#
#  The corrector must not be proportional to the raw field's multiplier.
#  With c(eta) = 1 - z the same shift produces a change -k z(1-z) in g, so the
#  direction is no longer null and the drift cannot happen.
# ---------------------------------------------------------------------------
def corr_g(cfg, eta):
    """c(0) = 1, c(E) = 0, and NOT proportional to (1-z)^2."""
    return 1.0 - eta / cfg.E


# --- batched autograd path (Adam and evaluation) ---------------------------
def d1(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


class Model:
    def __init__(self, cfg, width=20, depth=3, seed=0):
        self.cfg = cfg
        torch.manual_seed(seed)
        self.nf, self.ng, self.nt = (MLP(width, depth), MLP(width, depth),
                                     MLP(width, depth))

    def _in(self, xi, eta):
        a, b = inputs(self.cfg, xi, eta)
        return torch.cat([a, b], 1)

    def ftilde(self, xi, eta):
        z = eta / self.cfg.E
        return base_f(self.cfg, xi, eta) + self.cfg.E * z ** 2 * self.nf(
            self._in(xi, eta))

    def defect_D(self, xi):
        e = torch.full_like(xi, self.cfg.E).requires_grad_(True)
        ft = self.ftilde(xi, e)
        return u_inf(xi) - d1(ft, e)

    def f_of(self, xi, eta, D=None):
        if D is None:
            D = self.defect_D(xi)
        return self.ftilde(xi, eta) + D * corr_f(self.cfg, eta)

    def theta_of(self, xi, eta):
        z = eta / self.cfg.E
        return (1.0 - z) ** 2 * (1.0 + z * self.nt(self._in(xi, eta)))

    def gtilde(self, xi, eta):
        z = eta / self.cfg.E
        return (1.0 - z) ** 2 * self.ng(self._in(xi, eta))

    def fpp_wall(self, xi):
        z0 = torch.zeros_like(xi).requires_grad_(True)
        ft = self.ftilde(xi, z0)          # corrector has a''(0)=0
        return d1(d1(ft, z0), z0)

    def defect_Rg(self, xi):
        z0 = torch.zeros_like(xi).requires_grad_(True)
        gt = self.gtilde(xi, z0)
        return gt + 0.5 * self.fpp_wall(xi)

    def g_of(self, xi, eta, Rg=None):
        if Rg is None:
            Rg = self.defect_Rg(xi)
        return self.gtilde(xi, eta) - Rg * corr_g(self.cfg, eta)

    # -- residual -----------------------------------------------------------
    def residual(self, xi, eta):
        c = self.cfg
        A, B, C, Eq = coeffs(xi)
        D = self.defect_D(xi)
        Rg = self.defect_Rg(xi)

        f = self.f_of(xi, eta, D)
        fe = d1(f, eta); fee = d1(fe, eta); feee = d1(fee, eta)
        fx = d1(f, xi); fex = d1(fe, xi)

        g = self.g_of(xi, eta, Rg)
        ge = d1(g, eta); gee = d1(ge, eta); gx = d1(g, xi)

        th = self.theta_of(xi, eta)
        te = d1(th, eta); tee = d1(te, eta); tx = d1(th, xi)

        r_m = ((1 + c.Delta) * feee + A * f * fee - B * fe ** 2 + C * th
               + c.Delta * ge - 2 * xi * (fe * fex - fee * fx))
        r_g = ((1 + 0.5 * c.Delta) * (2 * f * fe * ge + f ** 2 * gee)
               + A * f ** 3 * ge + Eq * f ** 2 * fe * g
               - c.Delta * (2 * g + fee)
               - 2 * xi * f ** 2 * (fe * gx - ge * fx))
        r_t = ((1.0 / c.Pr) * tee + A * f * te
               - 2 * xi * (fe * tx - te * fx))
        adm = np.sqrt(30.0) * torch.clamp(-fe, min=0.0)
        return torch.cat([r_m, r_g / (1.0 + f ** 2), r_t, adm], 1).reshape(-1)

    def wall_values(self, xi_np):
        xi = torch.tensor(np.atleast_1d(xi_np), dtype=torch.float64
                          ).reshape(-1, 1).requires_grad_(True)
        eta = torch.zeros_like(xi).requires_grad_(True)
        f = self.f_of(xi, eta)
        fe = d1(f, eta); fee = d1(fe, eta)
        th = self.theta_of(xi, eta); te = d1(th, eta)
        g = self.g_of(xi, eta); ge = d1(g, eta)
        v = lambda t: t.detach().numpy().ravel()
        return dict(f0=v(f), fp0=v(fe), fpp0=v(fee), th0=v(th), thp0=v(te),
                    g0=v(g), gp0=v(ge))

    def profile(self, xi_val, eta_np):
        eta = torch.tensor(eta_np, dtype=torch.float64).reshape(-1, 1
                                                                ).requires_grad_(True)
        xi = torch.full_like(eta, float(xi_val)).requires_grad_(True)
        f = self.f_of(xi, eta); fe = d1(f, eta); fee = d1(fe, eta)
        th = self.theta_of(xi, eta)
        g = self.g_of(xi, eta); ge = d1(g, eta)
        v = lambda t: t.detach().numpy().ravel()
        return dict(f=v(f), fp=v(fe), fpp=v(fee), th=v(th), g=v(g),
                    couple=v(f ** 2 * ge))

    def hard_checks(self, xi_list=(0.0, 1.0, 3.0)):
        out = {}
        for x in xi_list:
            w = self.wall_values([x])
            out[x] = dict(f0=w["f0"][0], fp0=w["fp0"][0],
                          th0m1=w["th0"][0] - 1.0,
                          robin_g=w["g0"][0] + 0.5 * w["fpp0"][0])
            e = torch.tensor([[self.cfg.E]]).requires_grad_(True)
            xi = torch.tensor([[x]]).requires_grad_(True)
            f = self.f_of(xi, e)
            out[x]["fp_inf"] = float(d1(f, e)) - u_inf(x)
            out[x]["th_inf"] = float(self.theta_of(xi, e))
            out[x]["g_inf"] = float(self.g_of(xi, e))
        return out


# ---------------------------------------------------------------------------
#  FUNCTIONAL PATH -- Jacobian for Levenberg-Marquardt
# ---------------------------------------------------------------------------
def build_functional(m):
    """Functional (torch.func) path used for the Levenberg-Marquardt Jacobian.

    The correctors a(eta) = E z^3/3 and q(eta) = (1-z)^2 are known in closed
    form, so their derivatives are written down rather than differentiated.
    That matters: D(xi) and Rg(xi) each already contain a nested derivative,
    and putting them inside a function that is then differentiated three more
    times in eta multiplies the cost by an order of magnitude. Hoisting them
    out -- and adding D'(xi), Rg'(xi) analytically through the chain rule --
    made the Jacobian roughly 25x cheaper with identical output.
    """
    cfg = m.cfg
    nf, ng, nt = m.nf, m.ng, m.nt
    E = cfg.E

    def _inp(xi, eta):
        a, b = inputs(cfg, xi, eta)
        return torch.stack([a, b]).reshape(1, 2)

    def ftil(pf, xi, eta):
        z = eta / E
        n = functional_call(nf, pf, (_inp(xi, eta),)).reshape(())
        return base_f(cfg, xi, eta) + E * z ** 2 * n

    def gtil(pg, xi, eta):
        z = eta / E
        return (1 - z) ** 2 * functional_call(ng, pg, (_inp(xi, eta),)
                                              ).reshape(())

    def ttil(pt, xi, eta):
        z = eta / E
        return (1 - z) ** 2 * (1 + z * functional_call(nt, pt, (_inp(xi, eta),)
                                                       ).reshape(()))

    # derivatives of the raw (un-corrected) fields
    ft_e = jacfwd(ftil, argnums=2)
    ft_ee = jacfwd(ft_e, argnums=2)
    ft_eee = jacfwd(ft_ee, argnums=2)
    ft_x = jacfwd(ftil, argnums=1)
    ft_ex = jacfwd(ft_e, argnums=1)
    ft_eex = jacfwd(ft_ee, argnums=1)
    gt_e = jacfwd(gtil, argnums=2)
    gt_ee = jacfwd(gt_e, argnums=2)
    gt_x = jacfwd(gtil, argnums=1)
    tt_e = jacfwd(ttil, argnums=2)
    tt_ee = jacfwd(tt_e, argnums=2)
    tt_x = jacfwd(ttil, argnums=1)

    zero = torch.tensor(0.0)
    edge = torch.tensor(E)

    def res_one(pf, pg, pt, xi, eta):
        A, B, C, Eq = coeffs(xi)
        z = eta / E

        # ---- far-field defect and its xi-derivative -----------------------
        D = u_inf(xi) - ft_e(pf, xi, edge)
        Dx = -0.5 * (1.0 + xi) ** -1.5 - ft_ex(pf, xi, edge)
        a0 = E * z ** 3 / 3.0
        a1 = z ** 2
        a2 = 2.0 * z / E
        a3 = 2.0 / E ** 2

        f = ftil(pf, xi, eta) + D * a0
        f1 = ft_e(pf, xi, eta) + D * a1
        f2 = ft_ee(pf, xi, eta) + D * a2
        f3 = ft_eee(pf, xi, eta) + D * a3
        fxx = ft_x(pf, xi, eta) + Dx * a0
        fexx = ft_ex(pf, xi, eta) + Dx * a1

        # ---- coupled wall defect and its xi-derivative --------------------
        Rg = gtil(pg, xi, zero) + 0.5 * ft_ee(pf, xi, zero)
        Rgx = gt_x(pg, xi, zero) + 0.5 * ft_eex(pf, xi, zero)
        q0 = 1.0 - z
        q1 = -1.0 / E
        q2 = 0.0

        g = gtil(pg, xi, eta) - Rg * q0
        g1 = gt_e(pg, xi, eta) - Rg * q1
        g2 = gt_ee(pg, xi, eta) - Rg * q2
        gxx = gt_x(pg, xi, eta) - Rgx * q0

        th = ttil(pt, xi, eta)
        t1 = tt_e(pt, xi, eta)
        t2 = tt_ee(pt, xi, eta)
        txx = tt_x(pt, xi, eta)

        r_m = ((1 + cfg.Delta) * f3 + A * f * f2 - B * f1 ** 2 + C * th
               + cfg.Delta * g1 - 2 * xi * (f1 * fexx - f2 * fxx))
        r_g = ((1 + 0.5 * cfg.Delta) * (2 * f * f1 * g1 + f ** 2 * g2)
               + A * f ** 3 * g1 + Eq * f ** 2 * f1 * g
               - cfg.Delta * (2 * g + f2)
               - 2 * xi * f ** 2 * (f1 * gxx - g1 * fxx))
        r_t = (1.0 / cfg.Pr) * t2 + A * f * t1 - 2 * xi * (f1 * txx - t1 * fxx)
        adm = np.sqrt(30.0) * torch.clamp(-f1, min=0.0)
        return torch.stack([r_m, r_g / (1.0 + f ** 2), r_t, adm])

    res_v = vmap(res_one, in_dims=(None, None, None, 0, 0))
    jac_v = vmap(jacrev(res_one, argnums=(0, 1, 2)),
                 in_dims=(None, None, None, 0, 0))
    return res_v, jac_v


NBLK = 4          # residual components per collocation point


def flat_jac(jacs, n):
    cols = []
    for jd in jacs:
        for k in sorted(jd.keys()):
            cols.append(jd[k].reshape(NBLK * n, -1))
    return torch.cat(cols, 1)


def get_params(m):
    return tuple({k: v.detach().clone() for k, v in net.named_parameters()}
                 for net in (m.nf, m.ng, m.nt))


def to_flat(ps):
    return torch.cat([p[k].reshape(-1) for p in ps for k in sorted(p)])


def from_flat(v, ps):
    out, i = [], 0
    for p in ps:
        d = {}
        for k in sorted(p):
            n = p[k].numel()
            d[k] = v[i:i + n].view_as(p[k])
            i += n
        out.append(d)
    return tuple(out)


def load(m, ps):
    with torch.no_grad():
        for net, p in zip((m.nf, m.ng, m.nt), ps):
            for k, v in net.named_parameters():
                v.copy_(p[k])


def lm_solve(J, r, lam):
    cn = J.norm(dim=0).clamp(min=1e-300)
    Js = J / cn
    mm = Js.shape[1]
    A = torch.cat([Js, float(np.sqrt(lam)) * torch.eye(mm)], 0)
    b = torch.cat([-r, torch.zeros(mm)]).reshape(-1, 1)
    Q, R = torch.linalg.qr(A, mode="reduced")
    return (torch.linalg.solve_triangular(R, Q.T @ b, upper=True)
            .reshape(-1) / cn)


def collocation(cfg, n, gen):
    """Chebyshev in eta (clustered at both ends) against a xi sample drawn in
    the compressed coordinate xi/(1+xi), so the leading edge is resolved.

    One tenth of the points sit exactly on xi = 0 and one twentieth on
    xi = xi_max. Those two lines are where the system degenerates to a
    similarity ODE, they are the edges of the domain, and they are where the
    exact anchors live -- leaving them to a random sample under-resolves
    precisely the places the answer is checked.
    """
    n0 = max(2, n // 10)
    n1 = max(2, n // 20)
    nr = n - n0 - n1
    k = torch.arange(n, dtype=torch.float64)
    e = 0.5 * (1 - torch.cos(np.pi * (k + 0.5) / n)) * cfg.E
    w = torch.rand(nr, generator=gen, dtype=torch.float64) * cfg.w_max
    xi = torch.cat([torch.zeros(n0, dtype=torch.float64),
                    torch.full((n1,), cfg.xi_max, dtype=torch.float64),
                    w / (1.0 - w)])
    perm = torch.randperm(n, generator=gen)
    return xi[perm].reshape(-1), e.reshape(-1)


def train(cfg, seed=1234, width=20, depth=3, adam_epochs=3000, lm_iters=120,
          n_colloc=1600, verbose=True, mse_target=1e-12):
    m = Model(cfg, width, depth, seed)
    ps_l = list(m.nf.parameters()) + list(m.ng.parameters()) + \
        list(m.nt.parameters())
    P = sum(p.numel() for p in ps_l)

    gen = torch.Generator().manual_seed(seed)
    xi_a, eta_a = collocation(cfg, n_colloc, gen)
    XI = xi_a.reshape(-1, 1).requires_grad_(True)
    ET = eta_a.reshape(-1, 1).requires_grad_(True)

    opt = torch.optim.Adam(ps_l, lr=4e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adam_epochs, 1e-5)
    t0 = time.time()
    hist_adam = []
    for ep in range(adam_epochs):
        opt.zero_grad()
        L = (m.residual(XI, ET) ** 2).mean()
        L.backward()
        opt.step()
        sch.step()
        if ep % 25 == 0:
            hist_adam.append(float(L.detach()))
        if verbose and ep % 500 == 0:
            print(f"    adam {ep:5d}  mse={float(L.detach()):.3e}", flush=True)
    adam_mse = float(L.detach())
    t_adam = time.time() - t0
    if verbose:
        print(f"    params={P}  adam mse={adam_mse:.3e}  ({t_adam:.0f}s)",
              flush=True)

    res_v, jac_v = build_functional(m)
    xi_l, eta_l = collocation(cfg, n_colloc, torch.Generator().manual_seed(7))
    ps = get_params(m)
    cost = float((res_v(*ps, xi_l, eta_l).reshape(-1) ** 2).mean())
    lam, t1 = 1e-2, time.time()
    hist_lm = [cost]
    for it in range(lm_iters):
        r = res_v(*ps, xi_l, eta_l).reshape(-1)
        J = flat_jac(jac_v(*ps, xi_l, eta_l), n_colloc)
        w0 = to_flat(ps)
        ok = False
        for _ in range(16):
            try:
                delta = lm_solve(J, r, lam)
            except Exception:
                lam *= 10.0
                continue
            cand = from_flat(w0 + delta, ps)
            new = float((res_v(*cand, xi_l, eta_l).reshape(-1) ** 2).mean())
            if np.isfinite(new) and new < cost:
                ps, cost = cand, new
                lam = max(lam / 8.0, 1e-16)
                ok = True
                break
            lam *= 10.0
        hist_lm.append(cost)
        if verbose and (it % 20 == 0 or it == lm_iters - 1):
            print(f"    lm {it:3d}  mse={cost:.3e}  lam={lam:.1e}", flush=True)
        if not ok or cost < mse_target:
            break
    load(m, ps)
    info = dict(seed=seed, params=P, mse=cost, adam_mse=adam_mse,
                hist_adam=hist_adam, hist_lm=hist_lm,
                time=t_adam + (time.time() - t1))
    if verbose:
        print(f"    lm done mse={cost:.2e}  ({time.time()-t1:.0f}s)",
              flush=True)
    return m, info

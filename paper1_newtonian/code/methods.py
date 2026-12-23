# ===========================================================================
#  Four INDEPENDENT classical solvers for the three Newtonian similarity
#  boundary layers, written against one problem specification.
#
#     solve_bvp   adaptive Lobatto collocation      (scipy)
#     shooting    DOP853 initial-value + root find  (scipy)
#     keller      Keller-box finite difference      (2nd order, Newton)
#     fem         P2 Galerkin finite element        (2nd/3rd order, Newton)
#
#  All four discretise the SAME equations in different ways, so agreement
#  between them is real evidence and disagreement localises a bug.
# ===========================================================================
import time

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq, root
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

BLASIUS_EXACT = 0.332057336215196


# ---------------------------------------------------------------------------
# PROBLEM SPECIFICATIONS
#   state: f, g=f', F=f'', th, p=th'
#   Rf = f''' ,  Rt = theta''
# ---------------------------------------------------------------------------
class Spec:
    def __init__(self, key, name, Pr, E, g_inf, Rf, dRf, Rt, dRt,
                 robin_Bi=None, Ri=None, ref=None, g_wall=0.0, guess=None,
                 scan_a=None, scan_b=None, beta=None):
        self.key, self.name, self.Pr, self.E = key, name, Pr, E
        self.g_inf = g_inf              # f'(E):  1 forced/mixed, 0 natural
        self.g_wall = g_wall            # f'(0):  0 plate, 1 stretching sheet
        self.Rf, self.dRf = Rf, dRf     # dRf = (d/df, d/dg, d/dF, d/dth)
        self.Rt, self.dRt = Rt, dRt     # dRt = (d/df, d/dth, d/dp)
        self.Bi = robin_Bi              # None => theta(0)=1 ; else Robin
        self.Ri = Ri
        self.beta = beta                # Deborah number, Maxwell only
        self.ref = ref or {}
        # Shooting needs a bracket for (f''(0), theta'(0)); the plate problems
        # have f''(0) > 0, the stretching sheet has f''(0) < 0, so the scan
        # window cannot be hard-coded.
        self.scan_a = scan_a if scan_a is not None else (0.05, 1.6, 12)
        self.scan_b = scan_b if scan_b is not None else (
            (-2.0, -0.02, 7) if robin_Bi is None else (0.02, 0.95, 7))
        self._guess = guess

    def guess(self, x):
        """Initial profiles (f, g, F, th, p) on the grid x."""
        if self._guess is not None:
            return self._guess(x)
        s = np.exp(-x)
        if self.g_inf == 1.0:
            f, g, F = x - 1 + s, 1 - s, s
        else:
            f, g, F = 0.5 * (1 - s), x * s, s * (1 - x)
        return f, g, F, s.copy(), -s.copy()


def make_specs():
    def forced(Pr):
        return Spec(
            "forced", f"Forced convection (Blasius), Pr={Pr:g}", Pr, 10.0, 1.0,
            Rf=lambda f, g, F, th: -0.5 * f * F,
            dRf=lambda f, g, F, th: (-0.5 * F, 0.0 * g, -0.5 * f, 0.0 * f),
            Rt=lambda f, th, p, Pr=Pr: -0.5 * Pr * f * p,
            dRt=lambda f, th, p, Pr=Pr: (-0.5 * Pr * p, 0.0 * f, -0.5 * Pr * f),
            ref=dict(fpp0=BLASIUS_EXACT, source="Howarth (1938) / Toepfer, exact"))

    def natural(Pr):
        return Spec(
            "natural", f"Natural convection (Ostrach), Pr={Pr:g}", Pr, 12.0, 0.0,
            Rf=lambda f, g, F, th: -3.0 * f * F + 2.0 * g ** 2 - th,
            dRf=lambda f, g, F, th: (-3.0 * F, 4.0 * g, -3.0 * f,
                                     -1.0 + 0.0 * f),
            Rt=lambda f, th, p, Pr=Pr: -3.0 * Pr * f * p,
            dRt=lambda f, th, p, Pr=Pr: (-3.0 * Pr * p, 0.0 * f, -3.0 * Pr * f),
            ref=dict(fpp0=0.6421, thp0=-0.5671, source="Ostrach (1953) Table I"))

    def mixed(Pr, Ri, Bi):
        return Spec(
            "mixed",
            f"Mixed convection (Makinde), Pr={Pr:g}, Ri={Ri:g}, Bi={Bi:g}",
            Pr, 14.0, 1.0,
            Rf=lambda f, g, F, th, Ri=Ri: -0.5 * f * F - Ri * th,
            dRf=lambda f, g, F, th, Ri=Ri: (-0.5 * F, 0.0 * g, -0.5 * f,
                                            -Ri + 0.0 * f),
            Rt=lambda f, th, p, Pr=Pr: -0.5 * Pr * f * p,
            dRt=lambda f, th, p, Pr=Pr: (-0.5 * Pr * p, 0.0 * f, -0.5 * Pr * f),
            robin_Bi=Bi, Ri=Ri,
            ref=dict(fpp0=0.3688, thp0=-0.0751, th0=0.24923,
                     source="Makinde (2010)"))

    def maxwell(Pr, beta, E=25.0):
        r"""Upper-convected Maxwell fluid over a linearly stretching sheet.

              (1 - b f^2) f''' + f f'' - (f')^2 + 2 b f f' f'' = 0
              theta'' + Pr f theta' = 0
              f(0)=0, f'(0)=1, theta(0)=1, f'(inf)=0, theta(inf)=0

        Solved for f''' explicitly, which is legitimate because the
        coefficient (1 - b f^2) stays positive on the true solution: its
        minimum is 1 - b f_inf^2, and f_inf falls faster than 1/sqrt(b), so
        the system is regular for beta < 1 and well beyond it (checked to
        beta = 6).  Only a poor starting guess crosses the singular surface.

        Structurally unlike the three plate problems: the motion is driven by
        the SURFACE, so f'(0) = 1 and f'(inf) = 0, and the coupling is one
        way -- the momentum equation does not see theta.
        """
        def Rf(f, g, F, th, b=beta):
            D = 1.0 - b * f * f
            return (g * g - f * F - 2.0 * b * f * g * F) / D

        def dRf(f, g, F, th, b=beta):
            D = 1.0 - b * f * f
            Nn = g * g - f * F - 2.0 * b * f * g * F
            d_f = (-F - 2.0 * b * g * F) / D + 2.0 * b * f * Nn / (D * D)
            d_g = (2.0 * g - 2.0 * b * f * F) / D
            d_F = (-f - 2.0 * b * f * g) / D
            return (d_f, d_g, d_F, 0.0 * f)

        def guess(x):
            s = np.exp(-x)
            return (1.0 - s, s, -s, s.copy(), -s.copy())

        return Spec(
            "maxwell",
            "Maxwell/UCM stretching sheet, Pr=%g, beta=%g" % (Pr, beta),
            Pr, E, 0.0,
            Rf=Rf, dRf=dRf,
            Rt=lambda f, th, p, Pr=Pr: -Pr * f * p,
            dRt=lambda f, th, p, Pr=Pr: (-Pr * p, 0.0 * f, -Pr * f),
            g_wall=1.0, guess=guess, beta=beta,
            scan_a=(-1.8, -0.5, 14), scan_b=(-1.4, -0.05, 9),
            ref=dict(source="Crane (1970), exact at beta=0"))

    return dict(forced=forced(1.0), natural=natural(1.0),
                mixed=mixed(0.72, 0.1, 0.1), maxwell=maxwell(1.0, 0.4))


# ---------------------------------------------------------------------------
# 1. COLLOCATION  (scipy.solve_bvp, adaptive Lobatto)
# ---------------------------------------------------------------------------
def run_bvp(sp, tol=1e-11, n0=800):
    t0 = time.time()

    def ode(x, y):
        f, g, F, th, p = y
        return np.vstack([g, F, sp.Rf(f, g, F, th), p, sp.Rt(f, th, p)])

    def bc(a, b):
        wall_t = (a[3] - 1.0 if sp.Bi is None
                  else a[4] + sp.Bi * (1.0 - a[3]))
        return np.array([a[0], a[1] - sp.g_wall, wall_t,
                         b[1] - sp.g_inf, b[3]])

    x = np.linspace(0.0, sp.E, n0)
    y = np.vstack(sp.guess(x))
    sol = solve_bvp(ode, bc, x, y, tol=tol, max_nodes=600000, verbose=0)
    if sol.status != 0:
        raise RuntimeError("bvp: " + sol.message)
    w = sol.sol(0.0)
    return dict(method="Collocation (solve_bvp)", fpp0=float(w[2]),
                thp0=float(w[4]), th0=float(w[3]),
                dof=int(5 * sol.x.size), time=time.time() - t0, sol=sol.sol)


# ---------------------------------------------------------------------------
# 2. SHOOTING  (DOP853 initial-value problem + root find on the far field)
# ---------------------------------------------------------------------------
def run_shooting(sp, rtol=1e-12, atol=1e-14):
    t0 = time.time()

    def rhs(x, y):
        f, g, F, th, p = y
        return [g, F, sp.Rf(f, g, F, th), p, sp.Rt(f, th, p)]

    # A wrong initial guess makes these systems blow up before reaching E.
    # Without a guard the integrator grinds to a halt on stiff garbage, so
    # stop the moment the solution leaves a physically sane box.
    def blowup(x, y):
        return 1e3 - np.max(np.abs(y))

    blowup.terminal = True

    # The Maxwell system carries a coefficient (1 - beta f^2) that vanishes
    # at f = 1/sqrt(beta).  The TRUE solution never reaches it -- f_inf falls
    # faster than 1/sqrt(beta), so it stays clear even for beta > 1 -- but a
    # trial trajectory from a bad initial guess does, and the integrator then
    # chases a genuine singularity instead of failing cleanly.  Stop it at the
    # true surface only: a tighter guard (e.g. 95 per cent of 1/sqrt(beta))
    # cuts off valid trajectories at large beta.
    events = [blowup]
    if getattr(sp, "beta", None):
        def singular(x, y, b=sp.beta):
            return 1.0 - b * y[0] ** 2 - 1e-9

        singular.terminal = True
        events.append(singular)

    def integrate(a, b, rt=rtol, at=atol):
        """a = f''(0);  b = theta'(0) (Dirichlet wall) or theta(0) (Robin)."""
        if sp.Bi is None:
            y0 = [0.0, sp.g_wall, a, 1.0, b]
        else:
            y0 = [0.0, sp.g_wall, a, b, -sp.Bi * (1.0 - b)]
        return solve_ivp(rhs, (0.0, sp.E), y0, method="DOP853",
                         rtol=rt, atol=at, dense_output=True,
                         events=events)

    def miss(v, rt=rtol, at=atol):
        try:
            s = integrate(v[0], v[1], rt, at)
        except Exception:
            return [1e6, 1e6]
        if s.status != 0 or s.t[-1] < sp.E - 1e-9:
            return [1e6, 1e6]          # blew up before reaching the far edge
        yb = s.y[:, -1]
        return [yb[1] - sp.g_inf, yb[3]]

    # cheap coarse scan (loose tolerance) for a starting point, then Newton
    best, bv = None, 1e30
    for a in np.linspace(*sp.scan_a):
        for b in np.linspace(*sp.scan_b):
            m = miss([a, b], 1e-7, 1e-9)
            nrm = abs(m[0]) + abs(m[1])
            if np.isfinite(nrm) and nrm < bv:
                bv, best = nrm, [a, b]
    if best is None or bv > 1e2:
        w = run_bvp(sp)["sol"](0.0)
        best = [float(w[2]), float(w[4] if sp.Bi is None else w[3])]
    r = root(miss, best, method="hybr", tol=1e-13)
    if abs(miss(r.x)[0]) + abs(miss(r.x)[1]) > 1e-8:
        w = run_bvp(sp)["sol"](0.0)
        r = root(miss, [float(w[2]), float(w[4] if sp.Bi is None else w[3])],
                 method="hybr", tol=1e-13)
    # --- admissibility -----------------------------------------------------
    # A root of the shooting system is not automatically the solution.  The
    # far-field condition f'(E) = g_inf is imposed at ONE POINT, and that
    # admits trajectories in which f' leaves the physical range in between
    # and returns to the right value exactly at the truncation length.  Such
    # a root satisfies every imposed condition to machine precision and is
    # still wrong.  It is rejected here by the same criterion used for the
    # network -- f' must not go negative -- and the offending root is kept
    # in the return value rather than silently discarded, because the fact
    # that a classical solver can land on it is itself worth reporting.
    def min_fp(v):
        ss = integrate(v[0], v[1])
        if ss.status != 0 or ss.t[-1] < sp.E - 1e-9:
            return -np.inf, ss
        e = np.linspace(0.0, sp.E, 4001)
        return float(ss.sol(e)[1].min()), ss

    mn, s = min_fp(r.x)
    rejected = None
    if mn < -1e-9:
        rejected = dict(fpp0=float(r.x[0]), thp0_or_th0=float(r.x[1]),
                        min_fp=mn)
        w = run_bvp(sp)["sol"](0.0)
        r = root(miss, [float(w[2]), float(w[4] if sp.Bi is None else w[3])],
                 method="hybr", tol=1e-13)
        mn, s = min_fp(r.x)

    y0 = s.y[:, 0]
    return dict(method="Shooting (DOP853)", fpp0=float(r.x[0]),
                thp0=float(y0[4]), th0=float(y0[3]), min_fp=mn,
                rejected_branch=rejected,
                dof=int(s.t.size * 5), time=time.time() - t0,
                sol=lambda e: s.sol(e))


# ---------------------------------------------------------------------------
# 3. FINITE DIFFERENCE  (Keller box: midpoint-centred, 2nd order, Newton)
#
#    unknowns per node: f, g, F, th, p
#    interior equations, each centred on the cell midpoint:
#       (f_{i+1}-f_i)/h = (g_{i+1}+g_i)/2
#       (g_{i+1}-g_i)/h = (F_{i+1}+F_i)/2
#       (F_{i+1}-F_i)/h = Rf(mid)
#       (th_{i+1}-th_i)/h = (p_{i+1}+p_i)/2
#       (p_{i+1}-p_i)/h = Rt(mid)
# ---------------------------------------------------------------------------
def run_keller(sp, N=4000, tol=1e-13, itmax=60):
    t0 = time.time()
    h = sp.E / N
    x = np.linspace(0.0, sp.E, N + 1)
    n = N + 1

    # initial guess
    f, g, F, th, p = sp.guess(x)
    Y = np.stack([f, g, F, th, p], 1).ravel()

    def idx(i, k):
        return 5 * i + k

    for _ in range(itmax):
        f, g, F, th, p = (Y[0::5], Y[1::5], Y[2::5], Y[3::5], Y[4::5])
        fm, gm = 0.5 * (f[1:] + f[:-1]), 0.5 * (g[1:] + g[:-1])
        Fm, tm = 0.5 * (F[1:] + F[:-1]), 0.5 * (th[1:] + th[:-1])
        pm = 0.5 * (p[1:] + p[:-1])

        R = np.zeros(5 * n)
        # 5 boundary conditions
        R[0] = f[0]
        R[1] = g[0] - sp.g_wall
        R[2] = (th[0] - 1.0 if sp.Bi is None
                else p[0] + sp.Bi * (1.0 - th[0]))
        R[3] = g[-1] - sp.g_inf
        R[4] = th[-1]
        # 5N interior equations
        R[5:5 + N] = (f[1:] - f[:-1]) / h - gm
        R[5 + N:5 + 2 * N] = (g[1:] - g[:-1]) / h - Fm
        R[5 + 2 * N:5 + 3 * N] = (F[1:] - F[:-1]) / h - sp.Rf(fm, gm, Fm, tm)
        R[5 + 3 * N:5 + 4 * N] = (th[1:] - th[:-1]) / h - pm
        R[5 + 4 * N:5 + 5 * N] = (p[1:] - p[:-1]) / h - sp.Rt(fm, tm, pm)

        if np.max(np.abs(R)) < tol:
            break

        # --- vectorised COO assembly of the Newton Jacobian ---------------
        one = np.ones(N)
        af, ag, aF, at = [q * one for q in sp.dRf(fm, gm, Fm, tm)]
        bf, bt, bp = [q * one for q in sp.dRt(fm, tm, pm)]
        i = np.arange(N)
        c0, c1 = 5 * i, 5 * (i + 1)
        rows, cols, vals = [], [], []

        def add(r, c, v):
            rows.append(np.asarray(r)); cols.append(np.asarray(c))
            vals.append(np.asarray(v) * np.ones_like(np.asarray(c), float))

        add([0], [idx(0, 0)], [1.0])
        add([1], [idx(0, 1)], [1.0])
        if sp.Bi is None:
            add([2], [idx(0, 3)], [1.0])
        else:
            add([2, 2], [idx(0, 4), idx(0, 3)], [1.0, -sp.Bi])
        add([3], [idx(n - 1, 1)], [1.0])
        add([4], [idx(n - 1, 3)], [1.0])

        rA = 5 + i
        add(rA, c0 + 0, -1.0 / h); add(rA, c1 + 0, 1.0 / h)
        add(rA, c0 + 1, -0.5);     add(rA, c1 + 1, -0.5)
        rB = 5 + N + i
        add(rB, c0 + 1, -1.0 / h); add(rB, c1 + 1, 1.0 / h)
        add(rB, c0 + 2, -0.5);     add(rB, c1 + 2, -0.5)
        rC = 5 + 2 * N + i
        add(rC, c0 + 2, -1.0 / h - 0.5 * aF); add(rC, c1 + 2, 1.0 / h - 0.5 * aF)
        add(rC, c0 + 0, -0.5 * af);           add(rC, c1 + 0, -0.5 * af)
        add(rC, c0 + 1, -0.5 * ag);           add(rC, c1 + 1, -0.5 * ag)
        add(rC, c0 + 3, -0.5 * at);           add(rC, c1 + 3, -0.5 * at)
        rD = 5 + 3 * N + i
        add(rD, c0 + 3, -1.0 / h); add(rD, c1 + 3, 1.0 / h)
        add(rD, c0 + 4, -0.5);     add(rD, c1 + 4, -0.5)
        rE = 5 + 4 * N + i
        add(rE, c0 + 4, -1.0 / h - 0.5 * bp); add(rE, c1 + 4, 1.0 / h - 0.5 * bp)
        add(rE, c0 + 0, -0.5 * bf);           add(rE, c1 + 0, -0.5 * bf)
        add(rE, c0 + 3, -0.5 * bt);           add(rE, c1 + 3, -0.5 * bt)

        J = coo_matrix((np.concatenate(vals),
                        (np.concatenate(rows), np.concatenate(cols))),
                       shape=(5 * n, 5 * n)).tocsr()
        Y = Y - spsolve(J, R)

    f, g, F, th, p = (Y[0::5], Y[1::5], Y[2::5], Y[3::5], Y[4::5])
    return dict(method=f"Finite difference (Keller box, N={N})",
                fpp0=float(F[0]), thp0=float(p[0]), th0=float(th[0]),
                dof=int(5 * n), time=time.time() - t0, N=N,
                grid=(x, f, g, F, th, p))


# ---------------------------------------------------------------------------
# 4. FINITE ELEMENT  (P2 Galerkin on the second-order pair)
#
#   The third-order momentum equation is reduced by taking g = f' as the
#   unknown and recovering f = \int_0^eta g exactly from the P2 interpolant,
#   so both equations are second order and admit a standard weak form:
#
#       \int g' v' + \int (aF g' + ag g + at th + S_f) v = 0
#       \int th' w' + \int (bp th' + bt th + S_t) w  - Bi(1-th(0)) w(0) = 0
#
#   where aF, ag, at, bp, bt are the derivatives of the right-hand sides
#   (Newton in g and theta, with f lagged one iteration -- f couples every
#   node to every upstream node, so keeping it implicit would destroy the
#   sparsity for no gain in the converged answer).
#
#   A convective (Robin) wall enters as a NATURAL boundary condition: it
#   appears in the boundary term of the weak form and is never imposed on
#   the trial space. That is the classical way to treat it, and it is a
#   useful contrast with the hard-constraint construction used in the PINN.
# ---------------------------------------------------------------------------
_GP = np.array([-0.8611363115940526, -0.3399810435848563,
                0.3399810435848563, 0.8611363115940526])
_GW = np.array([0.3478548451374538, 0.6521451548625461,
                0.6521451548625461, 0.3478548451374538])


def _p2(xi):
    N = np.stack([xi * (xi - 1) / 2, 1 - xi ** 2, xi * (xi + 1) / 2])
    dN = np.stack([(2 * xi - 1) / 2, -2 * xi, (2 * xi + 1) / 2])
    return N, dN


def run_fem(sp, Ne=800, itmax=400, tol=1e-13):
    t0 = time.time()
    he = sp.E / Ne
    nn = 2 * Ne + 1                      # P2 nodes
    x = np.linspace(0.0, sp.E, nn)
    conn = np.stack([2 * np.arange(Ne), 2 * np.arange(Ne) + 1,
                     2 * np.arange(Ne) + 2], 1)

    _gf, g, _gF, th, _gp = sp.guess(x)
    g = g.copy(); th = th.copy()
    N_q, dN_q = _p2(_GP)                 # (3, nq)
    prev1 = prev2 = None

    def f_from_g(gv):
        """f = int_0^eta g, exact for the quadratic interpolant."""
        g1, g2, g3 = gv[conn[:, 0]], gv[conn[:, 1]], gv[conn[:, 2]]
        c0, c1, c2 = g2, (g3 - g1) / 2, (g1 - 2 * g2 + g3) / 2
        # element increment and value at each quadrature point
        inc = (he / 2) * (2 * c0 + 2 * c2 / 3)
        fL = np.concatenate([[0.0], np.cumsum(inc)])[:-1]
        G = (c0[:, None] * (_GP + 1)
             + c1[:, None] * (_GP ** 2 - 1) / 2
             + c2[:, None] * (_GP ** 3 + 1) / 3)
        return fL[:, None] + (he / 2) * G, fL, inc

    for _ in range(itmax):
        fq, fL, inc = f_from_g(g)
        ge = g[conn]                     # (Ne,3)
        te = th[conn]
        gq = ge @ N_q                    # (Ne,nq)
        dgq = (2 / he) * (ge @ dN_q)
        tq = te @ N_q
        dtq = (2 / he) * (te @ dN_q)

        af, ag, aF, at = sp.dRf(fq, gq, dgq, tq)
        bf, bt, bp = sp.dRt(fq, tq, dtq)
        af, ag, aF, at = [q * np.ones_like(gq) for q in (af, ag, aF, at)]
        bf, bt, bp = [q * np.ones_like(gq) for q in (bf, bt, bp)]
        Sf = sp.Rf(fq, gq, dgq, tq) - aF * dgq - ag * gq - at * tq
        St = sp.Rt(fq, tq, dtq) - bp * dtq - bt * tq

        rows, cols, vals = [], [], []
        b = np.zeros(2 * nn)
        w = _GW * (he / 2)

        def blk(rows_i, cols_i, M):
            rows.append(rows_i.ravel()); cols.append(cols_i.ravel())
            vals.append(M.ravel())

        for a_ in range(3):
            for b_ in range(3):
                # momentum row (block 0), momentum column (block 0)
                Kg = (((2 / he) ** 2) * dN_q[a_] * dN_q[b_] * w).sum() \
                    + ((N_q[a_] * (aF * (2 / he) * dN_q[b_]
                                   + ag * N_q[b_])) * w).sum(1)
                blk(conn[:, a_], conn[:, b_], Kg * np.ones(Ne))
                # momentum row, temperature column
                Kt = ((N_q[a_] * at * N_q[b_]) * w).sum(1)
                blk(conn[:, a_], nn + conn[:, b_], Kt)
                # energy row (block 1), temperature column
                Ke = (((2 / he) ** 2) * dN_q[a_] * dN_q[b_] * w).sum() \
                    + ((N_q[a_] * (bp * (2 / he) * dN_q[b_]
                                   + bt * N_q[b_])) * w).sum(1)
                blk(nn + conn[:, a_], nn + conn[:, b_], Ke * np.ones(Ne))
            np.add.at(b, conn[:, a_], -((N_q[a_] * Sf) * w).sum(1))
            np.add.at(b, nn + conn[:, a_], -((N_q[a_] * St) * w).sum(1))

        A = coo_matrix((np.concatenate(vals),
                        (np.concatenate(rows), np.concatenate(cols))),
                       shape=(2 * nn, 2 * nn)).tolil()

        # Robin wall enters as a natural BC:  -Bi*theta(0)*w(0) on the left
        if sp.Bi is not None:
            A[nn + 0, nn + 0] += sp.Bi
            b[nn + 0] += sp.Bi

        def dirichlet(r, val):
            A.rows[r] = [r]; A.data[r] = [1.0]; b[r] = val

        dirichlet(0, sp.g_wall)                 # g(0) = f'(0)
        dirichlet(nn - 1, sp.g_inf)             # g(E) = g_inf
        if sp.Bi is None:
            dirichlet(nn + 0, 1.0)              # theta(0) = 1
        dirichlet(2 * nn - 1, 0.0)              # theta(E) = 0

        sol = spsolve(A.tocsr(), b)
        gn, tn = sol[:nn], sol[nn:]
        dg = max(np.max(np.abs(gn - g)), np.max(np.abs(tn - th)))

        # The f-coupling is lagged, so this is a Picard iteration; on the
        # natural-convection system it contracts at about 0.95 and plain
        # iteration stalls thousands of steps short. Aitken vector
        # extrapolation estimates that contraction factor from the last two
        # increments and jumps to the limit.
        cur = np.concatenate([gn, tn])
        if prev2 is not None:
            d1, d2 = prev1 - prev2, cur - prev1
            den = float(d1 @ d1)
            if den > 0.0:
                mu = float(d2 @ d1) / den
                if 0.0 < mu < 0.999:
                    cur = cur + (mu / (1.0 - mu)) * d2
        prev2, prev1 = prev1, cur.copy()
        g, th = cur[:nn], cur[nn:]
        if dg < tol:
            break

    # wall gradients from the first element's quadratic (exact for P2)
    g0, g1, g2 = g[0], g[1], g[2]
    fpp0 = (-3 * g0 + 4 * g1 - g2) / he
    t0_, t1_, t2_ = th[0], th[1], th[2]
    thp0 = (-3 * t0_ + 4 * t1_ - t2_) / he
    return dict(method=f"Finite element (P2 Galerkin, Ne={Ne})",
                fpp0=float(fpp0), thp0=float(thp0), th0=float(th[0]),
                dof=int(2 * nn), time=time.time() - t0, Ne=Ne,
                grid=(x, g, th))


# ---------------------------------------------------------------------------
# EXACT ANCHORS FOR THE MAXWELL LIMIT (beta = 0)
#
#   Crane (1970):  f = 1 - exp(-eta)  solves the beta = 0 momentum equation
#   exactly, so f''(0) = -1 with no numerical content in it at all.
#
#   With that f the energy equation integrates in closed form.  From
#   theta'' + Pr f theta' = 0,
#       theta'(eta) = theta'(0) exp(-Pr (eta + e^-eta - 1)),
#   and imposing theta(0) = 1, theta(inf) = 0 gives, after the substitution
#   t = e^-eta,
#       -theta'(0) = Pr^Pr e^-Pr / gamma(Pr, Pr)
#   with gamma the LOWER incomplete gamma function.  This is exact at every
#   Prandtl number and is the only closed-form thermal anchor anywhere in
#   this work -- elsewhere the reference is itself a numerical solution.
# ---------------------------------------------------------------------------
CRANE_FPP0 = -1.0


def crane_thp0(Pr):
    """Exact -theta'(0) for the Crane layer at Prandtl number Pr."""
    from scipy.special import gammainc
    from scipy.special import gamma as _gamma
    # scipy's gammainc is the REGULARISED lower incomplete gamma P(a, x),
    # so the unregularised lower gamma is P(a, x) * Gamma(a).
    lower = gammainc(Pr, Pr) * _gamma(Pr)
    return float(Pr ** Pr * np.exp(-Pr) / lower)

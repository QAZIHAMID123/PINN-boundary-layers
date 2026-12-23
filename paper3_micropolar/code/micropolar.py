# ===========================================================================
#  Mixed convection of a micropolar fluid along a vertical plate.
#
#  Hossain, Chowdhury & Takhar (1995), J. Theo. Appl. Fluid Mech. 1(1) 64-77,
#  "entire regime" system, their equations (22)-(26).
#
#  State (7 unknowns per node):  f, u=f', v=f'', g, p=g', th, t=th'
#
#      f'  = u
#      u'  = v
#      (1+D) v' + A f v - B u^2 + C th + D p = 2 xi ( u u_xi - v f_xi )
#      g'  = p
#      (1+D/2)( 2 f u p + f^2 p' ) + A f^3 p + E f^2 u g - D(2g + v)
#                                            = 2 xi f^2 ( u g_xi - p f_xi )
#      th' = t
#      (1/Pr) t' + A f t                     = 2 xi ( u th_xi - t f_xi )
#
#  with   A = (2+3xi)/(2(1+xi))   B = xi/(1+xi)
#         C = 2xi/(1+xi)          E = (2-xi)/(2(1+xi))
#         D = Delta = kappa/mu    (vortex viscosity parameter)
#
#  BOUNDARY CONDITIONS, their (25):
#      f(0)=0, u(0)=0, th(0)=1, g(0) = -v(0)/2      <- COUPLED to the wall shear
#      u(inf) = (1+xi)^(-1/2),  th(inf)=0, g(inf)=0 <- xi-DEPENDENT far field
#
#  -----------------------------------------------------------------------
#  NOTE ON EQUATION (24).  As printed the energy equation carries
#  (2+3xi)/[4(1+xi)]. That is inconsistent with the paper's own eq. (12) at
#  xi=0, it breaks the Pr=1 Reynolds analogy, and its xi->infinity limit
#  misses Ostrach by 11%. With (2+3xi)/[2(1+xi)] -- i.e. the same coefficient
#  A as the momentum equation -- all three checks pass to 12 digits. We use
#  the corrected form and document the check in exact_limits().
#  -----------------------------------------------------------------------
# ===========================================================================
import time

import numpy as np
import torch
from scipy.integrate import solve_bvp
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from torch.func import jacrev, vmap

torch.set_default_dtype(torch.float64)

BLASIUS_EXACT = 0.332057336215196          # f''' + f f''/2 = 0
BLASIUS_FF = np.sqrt(2.0) * BLASIUS_EXACT  # f''' + f f''   = 0  -> 0.4696000

NF = 7                                     # unknowns per node
IF, IU, IV, IG, IP, IT, IQ = range(NF)     # f u v g p theta theta'


# ---------------------------------------------------------------------------
def coeffs(xi):
    """A, B, C, E of the entire-regime system."""
    A = (2.0 + 3.0 * xi) / (2.0 * (1.0 + xi))
    B = xi / (1.0 + xi)
    C = 2.0 * xi / (1.0 + xi)
    E = (2.0 - xi) / (2.0 * (1.0 + xi))
    return A, B, C, E


def u_inf(xi):
    return (1.0 + xi) ** -0.5


# ===========================================================================
#  KELLER BOX -- second order in eta and in xi, marched in xi
# ===========================================================================
def _cell_residual(Yl, Yr, Zl, Zr, h, xi_c, dxi, Pr, Delta, first):
    """Residual of the seven equations on one (xi, eta) box.

    Yl, Yr : unknowns at eta_{j-1}, eta_j on the CURRENT xi station
    Zl, Zr : the same on the PREVIOUS station (ignored when first=True)
    Everything is centred at the box centre, which is what makes the scheme
    second order in both directions.
    """
    A, B, C, E = coeffs(xi_c)

    if first:                                    # xi = 0: no xi-derivatives
        cen = 0.5 * (Yl + Yr)
        deta = (Yr - Yl) / h
        dxi_v = torch.zeros_like(cen)
        xi_eff = 0.0
    else:
        cen = 0.25 * (Yl + Yr + Zl + Zr)
        deta = 0.5 * ((Yr - Yl) + (Zr - Zl)) / h
        dxi_v = 0.5 * ((Yr + Yl) - (Zr + Zl)) / dxi
        xi_eff = xi_c

    f, u, v, g, p, th, t = (cen[IF], cen[IU], cen[IV], cen[IG], cen[IP],
                            cen[IT], cen[IQ])
    df, du, dv, dg, dp, dth, dt = (deta[IF], deta[IU], deta[IV], deta[IG],
                                   deta[IP], deta[IT], deta[IQ])
    fx, ux, gx, thx = dxi_v[IF], dxi_v[IU], dxi_v[IG], dxi_v[IT]

    r1 = df - u
    r2 = du - v
    r3 = ((1.0 + Delta) * dv + A * f * v - B * u ** 2 + C * th + Delta * p
          - 2.0 * xi_eff * (u * ux - v * fx))
    r4 = dg - p
    r5 = ((1.0 + 0.5 * Delta) * (2.0 * f * u * p + f ** 2 * dp)
          + A * f ** 3 * p + E * f ** 2 * u * g - Delta * (2.0 * g + v)
          - 2.0 * xi_eff * f ** 2 * (u * gx - p * fx))
    r6 = dth - t
    r7 = ((1.0 / Pr) * dt + A * f * t
          - 2.0 * xi_eff * (u * thx - t * fx))
    return torch.stack([r1, r2, r3, r4, r5, r6, r7])


_cell_jac = vmap(jacrev(_cell_residual, argnums=(0, 1)),
                 in_dims=(0, 0, 0, 0, None, None, None, None, None, None))
_cell_vec = vmap(_cell_residual,
                 in_dims=(0, 0, 0, 0, None, None, None, None, None, None))


def _station_solve(Y0, Zprev, eta, xi_c, dxi, Pr, Delta, first, xi_bc,
                   tol=1e-12, itmax=40):
    """One Newton solve for the unknowns at a single xi station."""
    N = eta.size - 1
    h = eta[1] - eta[0]
    n_unk = NF * (N + 1)
    Y = torch.tensor(Y0.reshape(N + 1, NF))
    Z = torch.tensor(Zprev.reshape(N + 1, NF))

    for _ in range(itmax):
        Yl, Yr = Y[:-1], Y[1:]
        Zl, Zr = Z[:-1], Z[1:]
        R = _cell_vec(Yl, Yr, Zl, Zr, h, xi_c, dxi, Pr, Delta, first)  # (N,7)

        res = np.zeros(n_unk)
        res[7:] = R.reshape(-1).numpy()
        # seven boundary conditions in the first seven slots
        res[0] = float(Y[0, IF])
        res[1] = float(Y[0, IU])
        res[2] = float(Y[0, IT]) - 1.0
        res[3] = float(Y[0, IG]) + 0.5 * float(Y[0, IV])     # coupled wall
        res[4] = float(Y[N, IU]) - u_inf(xi_bc)              # xi-dependent
        res[5] = float(Y[N, IT])
        res[6] = float(Y[N, IG])

        if np.max(np.abs(res)) < tol:
            break

        Jl, Jr = _cell_jac(Yl, Yr, Zl, Zr, h, xi_c, dxi, Pr, Delta, first)
        Jl = Jl.numpy(); Jr = Jr.numpy()                     # (N,7,7)

        rows, cols, vals = [], [], []

        def add(r, c, v):
            rows.append(np.asarray(r).ravel())
            cols.append(np.asarray(c).ravel())
            vals.append(np.asarray(v, dtype=float).ravel())

        add([0], [NF * 0 + IF], [1.0])
        add([1], [NF * 0 + IU], [1.0])
        add([2], [NF * 0 + IT], [1.0])
        add([3, 3], [NF * 0 + IG, NF * 0 + IV], [1.0, 0.5])
        add([4], [NF * N + IU], [1.0])
        add([5], [NF * N + IT], [1.0])
        add([6], [NF * N + IG], [1.0])

        j = np.arange(N)
        eq = 7 + 7 * j[:, None, None] + np.arange(7)[None, :, None]
        cl = NF * j[:, None, None] + np.arange(7)[None, None, :]
        cr = NF * (j + 1)[:, None, None] + np.arange(7)[None, None, :]
        add(np.broadcast_to(eq, Jl.shape), np.broadcast_to(cl, Jl.shape), Jl)
        add(np.broadcast_to(eq, Jr.shape), np.broadcast_to(cr, Jr.shape), Jr)

        J = coo_matrix((np.concatenate(vals),
                        (np.concatenate(rows), np.concatenate(cols))),
                       shape=(n_unk, n_unk)).tocsr()
        dY = spsolve(J, -res)
        Y = Y + torch.tensor(dY.reshape(N + 1, NF))

    return Y.numpy().reshape(-1), float(np.max(np.abs(res)))


def initial_guess(eta, xi):
    """Blasius-like profile; good enough for the xi = 0 station."""
    N = eta.size - 1
    s = np.exp(-eta)
    Y = np.zeros((N + 1, NF))
    ui = u_inf(xi)
    Y[:, IF] = ui * (eta - 1.0 + s)
    Y[:, IU] = ui * (1.0 - s)
    Y[:, IV] = ui * s
    Y[:, IG] = -0.5 * ui * s
    Y[:, IP] = 0.5 * ui * s
    Y[:, IT] = s
    Y[:, IQ] = -s
    return Y.reshape(-1)


def keller_march(Pr=1.0, Delta=0.0, eta_max=12.0, N=400, xi_grid=None,
                 verbose=False):
    """March the entire-regime system from xi = 0 outwards.

    Returns a dict with the wall quantities at every station and the full
    field, so the same run serves the tables and the figures.
    """
    t0 = time.time()
    if xi_grid is None:
        xi_grid = np.concatenate([[0.0],
                                  np.linspace(0.05, 1.0, 20),
                                  np.linspace(1.2, 5.0, 20)])
    eta = np.linspace(0.0, eta_max, N + 1)

    out = {"xi": [], "fpp0": [], "thp0": [], "g0": [], "gp0": [],
           "newton_res": [], "fields": []}
    Y = initial_guess(eta, 0.0)
    Zprev = Y.copy()

    for k, xi in enumerate(xi_grid):
        first = (k == 0)
        if first:
            xi_c, dxi = 0.0, 1.0
        else:
            xi_c = 0.5 * (xi + xi_grid[k - 1])
            dxi = xi - xi_grid[k - 1]
        Y, r = _station_solve(Y, Zprev, eta, xi_c, dxi, Pr, Delta, first, xi)
        Zprev = Y.copy()
        F = Y.reshape(N + 1, NF)
        out["xi"].append(xi)
        out["fpp0"].append(F[0, IV])
        out["thp0"].append(F[0, IQ])
        out["g0"].append(F[0, IG])
        out["gp0"].append(F[0, IP])
        out["newton_res"].append(r)
        out["fields"].append(F.copy())
        if verbose:
            print(f"   xi={xi:8.4f}  f''(0)={F[0, IV]:.9f}  "
                  f"theta'(0)={F[0, IQ]:.9f}  |R|={r:.1e}", flush=True)

    for k in ["xi", "fpp0", "thp0", "g0", "gp0", "newton_res"]:
        out[k] = np.array(out[k])
    out["eta"] = eta
    out["fields"] = np.array(out["fields"])
    out["time"] = time.time() - t0
    out["Pr"], out["Delta"], out["N"], out["eta_max"] = Pr, Delta, N, eta_max
    return out


# ===========================================================================
#  WALL QUANTITIES, their equation (26)
# ===========================================================================
def wall_quantities(xi, fpp0, thp0, gp0, f_at, Delta):
    """tau_w, Q_w, and the couple stress amplitude, from eq. (26)."""
    xi = np.asarray(xi, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = (1.0 + Delta) * (2.0 * xi) ** -0.5 * (1.0 + xi) ** 0.75 * fpp0
        Q = (2.0 * xi) ** -0.5 * (1.0 + xi) ** 0.25 * (-thp0)
    return tau, Q


# ===========================================================================
#  EXACT LIMITS  -- the two anchors, and the eq. (24) check
# ===========================================================================
def _bvp(ode, bc, E, guess, tol=1e-11):
    x = np.linspace(0.0, E, 900)
    s = np.exp(-x)
    sol = solve_bvp(ode, bc, x, guess(x, s), tol=tol, max_nodes=400000,
                    verbose=0)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    return sol


def limit_xi0(Pr=1.0, denom=2.0, E=12.0):
    """xi -> 0, Delta = 0:  f''' + f f'' = 0  (Blasius, ff'' normalisation)."""
    c = (2.0 + 0.0) / (denom * 1.0)

    def ode(x, y):
        return np.vstack([y[1], y[2], -y[0] * y[2], y[4],
                          -c * Pr * y[0] * y[4]])

    def bc(a, b):
        return np.array([a[0], a[1], a[3] - 1.0, b[1] - 1.0, b[3]])

    s = _bvp(ode, bc, E, lambda x, s: np.vstack([x - 1 + s, 1 - s, s, s, -s]))
    return s.sol(0.0)


def limit_xiinf(Pr=1.0, denom=2.0, E=14.0):
    """xi -> infinity, Delta = 0: the free-convection limit of (22)/(24)."""
    c = 3.0 / denom

    def ode(x, y):
        return np.vstack([y[1], y[2],
                          -1.5 * y[0] * y[2] + y[1] ** 2 - 2.0 * y[3],
                          y[4], -c * Pr * y[0] * y[4]])

    def bc(a, b):
        return np.array([a[0], a[1], a[3] - 1.0, b[1], b[3]])

    s = _bvp(ode, bc, E, lambda x, s: np.vstack([0.5 * (1 - s), x * s,
                                                 s * (1 - x), s, -s]))
    return s.sol(0.0)


def ostrach(Pr=1.0, E=14.0):
    """F''' + 3FF'' - 2F'^2 + Th = 0 ;  Th'' + 3 Pr F Th' = 0."""
    def ode(x, y):
        return np.vstack([y[1], y[2],
                          -3.0 * y[0] * y[2] + 2.0 * y[1] ** 2 - y[3],
                          y[4], -3.0 * Pr * y[0] * y[4]])

    def bc(a, b):
        return np.array([a[0], a[1], a[3] - 1.0, b[1], b[3]])

    s = _bvp(ode, bc, E, lambda x, s: np.vstack([0.5 * (1 - s), x * s,
                                                 s * (1 - x), s, -s]))
    return s.sol(0.0)


def exact_limits(Pr=1.0, quiet=False):
    """Both anchors, for the printed and the corrected form of eq. (24)."""
    res = {}
    for denom, tag in [(4.0, "printed"), (2.0, "corrected")]:
        w0 = limit_xi0(Pr, denom)
        wi = limit_xiinf(Pr, denom)
        res[tag] = dict(fpp0_xi0=w0[2], thp0_xi0=w0[4],
                        fpp0_inf=wi[2], thp0_inf=wi[4])
    wo = ostrach(Pr)
    res["ostrach"] = dict(fpp0=wo[2], thp0=wo[4])
    res["blasius_ff"] = BLASIUS_FF

    if not quiet:
        print("=" * 78)
        print(" EXACT LIMITS OF THE ENTIRE-REGIME SYSTEM   (Delta = 0, "
              f"Pr = {Pr:g})")
        print("=" * 78)
        print(f"\n  xi = 0  must give Blasius in the ff'' normalisation:"
              f"  f''(0) = {BLASIUS_FF:.12f}")
        for tag in ("printed", "corrected"):
            r = res[tag]
            gap = abs(-r["thp0_xi0"] - r["fpp0_xi0"])
            print(f"    eq.(24) {tag:<10s} f''(0) = {r['fpp0_xi0']:.12f}   "
                  f"-theta'(0) = {-r['thp0_xi0']:.12f}   "
                  f"Reynolds-analogy gap = {gap:.2e}")
        print(f"\n  xi -> inf must give Ostrach under f = 2F:"
              f"  F''(0) = {wo[2]:.12f}, -Th'(0) = {-wo[4]:.12f}")
        for tag in ("printed", "corrected"):
            r = res[tag]
            print(f"    eq.(24) {tag:<10s} f''(0)/2 = {r['fpp0_inf']/2:.12f}   "
                  f"-theta'(0) = {-r['thp0_inf']:.12f}   "
                  f"err = {abs(r['fpp0_inf']/2-wo[2])/wo[2]*100:.3e} %")
        print("\n  Both anchors select the CORRECTED coefficient. Equation "
              "(24) as printed\n  carries 4(1+xi) where the momentum and "
              "angular-momentum equations\n  carry 2(1+xi); it is a "
              "typesetting slip.")
    return res

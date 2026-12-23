# ===========================================================================
#  Exact anchors and notebook figures, for all three regimes.
#
#  The exact checks are the part most papers skip and the part that catches
#  mistakes: two programs can agree and both be wrong -- same equations, same
#  truncated domain, same rounding. A closed form cannot be fooled.
# ===========================================================================
import numpy as np
from scipy.integrate import solve_ivp, cumulative_simpson

BLASIUS_EXACT = 0.332057336215196


def simpson(y, x):
    h = x[1] - x[0]
    return h / 3.0 * (y[0] + y[-1] + 4.0 * y[1:-1:2].sum() + 2.0 * y[2:-2:2].sum())


def _F_of(f, eta):
    """F(eta) = int_0^eta f. Computed on F, never on [f''/f''(0)]^Pr, which
    underflows and silently returns 0.14235 instead of 0.140029 at Pr=0.1."""
    return np.concatenate([[0.0], cumulative_simpson(f, x=eta)])


def toepfer():
    """Blasius wall shear with NO iteration and NO far-field guess.
    f -> A f(A eta) leaves the equation invariant, so solve one IVP with
    f''(0)=1, read A = f'(inf), and f''(0) = A^(-3/2)."""
    s = solve_ivp(lambda x, y: [y[1], y[2], -0.5 * y[0] * y[2]],
                  (0.0, 40.0), [0.0, 0.0, 1.0], method="DOP853",
                  rtol=1e-13, atol=1e-15)
    A = s.y[1, -1]
    return A ** (-1.5)


def exact_checks(key, sp, sol, eta_fine=None):
    """Print every exact result available for this regime."""
    if eta_fine is None:
        eta_fine = np.linspace(0.0, sp.E, 200001)
    f, fp, fpp, th, thp = sol(eta_fine)
    print("=" * 74)
    print(" EXACT CHECKS -- mathematics, not another program")
    print("=" * 74)

    if key == "forced":
        a = toepfer()
        print(f"\n (1) Toepfer non-iterative rescaling")
        print(f"     f''(0) exact    = {a:.12f}")
        print(f"     f''(0) solver   = {fpp[0]:.12f}")
        print(f"     relative error  = {abs(a-fpp[0])/a*100:.3e} %")

        F = _F_of(f, eta_fine)
        q = 1.0 / simpson(np.exp(-0.5 * sp.Pr * F), eta_fine)
        print(f"\n (2) closed-form thermal quadrature (Pr = {sp.Pr:g})")
        print(f"     -theta'(0) exact  = {q:.12f}")
        print(f"     -theta'(0) solver = {-thp[0]:.12f}")
        print(f"     difference        = {abs(q+thp[0]):.3e}")

        if abs(sp.Pr - 1.0) < 1e-12:
            print(f"\n (3) Reynolds analogy at Pr = 1:  theta = 1 - f' exactly")
            print(f"     max |theta - (1-f')| = "
                  f"{np.max(np.abs(th - (1 - fp))):.3e}")
            print(f"     -theta'(0) - f''(0)  = {abs(-thp[0]-fpp[0]):.3e}")

    elif key == "natural":
        I1 = simpson(th, eta_fine) - 5.0 * simpson(fp ** 2, eta_fine)
        print(f"\n (1) momentum integral identity")
        print(f"     f''(0) = int theta - 5 int (f')^2 = {I1:.12f}")
        print(f"     f''(0) from solver                = {fpp[0]:.12f}")
        print(f"     difference                        = {abs(I1-fpp[0]):.3e}")

        I2 = 3.0 * sp.Pr * simpson(fp * th, eta_fine)
        print(f"\n (2) energy integral identity")
        print(f"     -theta'(0) = 3 Pr int f' theta = {I2:.12f}")
        print(f"     -theta'(0) from solver         = {-thp[0]:.12f}")
        print(f"     difference                     = {abs(I2+thp[0]):.3e}")

        F = _F_of(f, eta_fine)
        q = 1.0 / simpson(np.exp(-3.0 * sp.Pr * F), eta_fine)
        print(f"\n (3) closed-form thermal quadrature")
        print(f"     -theta'(0) exact  = {q:.12f}")
        print(f"     difference        = {abs(q+thp[0]):.3e}")

    else:                                             # mixed
        s = solve_ivp(lambda x, y: [y[1], y[2], -0.5 * y[0] * y[2]],
                      (0.0, sp.E), [0.0, 0.0, BLASIUS_EXACT],
                      method="DOP853", rtol=1e-13, atol=1e-15)
        print(f"\n (1) at Ri = 0 the buoyancy term vanishes: must be Blasius")
        print(f"     f'(E) from the Blasius IVP = {s.y[1,-1]:.12f}   (must be 1)")
        print(f"     f''(0) exact               = {BLASIUS_EXACT:.12f}")

        F = _F_of(f, eta_fine)
        G = 1.0 / simpson(np.exp(-0.5 * sp.Pr * F), eta_fine)
        print(f"\n (2) closed forms for the convective wall")
        print(f"     G(Pr={sp.Pr:g}) = {G:.9f}")
        for Bi in [0.05, 0.1, 1.0, 10.0]:
            print(f"       Bi={Bi:<6g} -theta'(0) = {Bi*G/(G+Bi):.12f}   "
                  f"theta(0) = {Bi/(G+Bi):.12f}")
        Bi = sp.Bi
        print(f"     at this Bi = {Bi:g}:")
        print(f"       -theta'(0) exact  = {Bi*G/(G+Bi):.12f}   "
              f"solver = {-thp[0]:.12f}   diff {abs(Bi*G/(G+Bi)+thp[0]):.2e}")
        print(f"       theta(0)   exact  = {Bi/(G+Bi):.12f}   "
              f"solver = {th[0]:.12f}   diff {abs(Bi/(G+Bi)-th[0]):.2e}")

        I1 = -0.5 * simpson(f * fpp, eta_fine) - sp.Ri * simpson(th, eta_fine)
        print(f"\n (3) momentum integral identity")
        print(f"     f''(0) = {-I1:.12f}   solver {fpp[0]:.12f}   "
              f"diff {abs(-I1-fpp[0]):.2e}")

    print("\n  Agreement here is what licenses using the solver as a reference.")


# ---------------------------------------------------------------------------
def thickness_measures(sol, E):
    """Boundary-layer thickness by four different definitions."""
    eta = np.linspace(0.0, E, 200001)
    f, fp, fpp, th, thp = sol(eta)
    out = {"Delta_theta (conduction) = 1/|theta'(0)|": 1.0 / abs(thp[0])}
    fpmax = fp.max()
    i99 = np.argmax(fp >= 0.99 * fpmax) if fpmax > 0 else 0
    out["eta_99 (velocity, 99% of peak)"] = float(eta[i99])
    j = np.argmax(th <= 0.01)
    out["eta_th (theta drops to 0.01)"] = float(eta[j])
    out["delta_2* (momentum)"] = float(simpson(fp * (fpmax - fp), eta) / max(fpmax, 1e-30))
    return out

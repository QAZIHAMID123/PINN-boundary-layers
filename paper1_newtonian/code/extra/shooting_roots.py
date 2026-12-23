"""Item 4: does the classical shooting problem for free convection also have a
second, reversed-flow root?  Natural convection (Ostrach), unknowns a = f''(0),
b = theta'(0); far-field conditions f'(E) = 0, theta(E) = 0.  Newton (hybr) from a
grid of starting points; distinct converged roots are listed with min f'."""
import sys, numpy as np, pickle, time
from scipy.integrate import solve_ivp
from scipy.optimize import root

def roots(Pr, E, na=8, nb=6):
    def rhs(x, y):
        f, g, F, th, p = y
        return [g, F, -3*f*F + 2*g*g - th, p, -3*Pr*f*p]
    def blow(x, y): return 1e3 - np.max(np.abs(y))
    blow.terminal = True
    def sol(a, b, rt=1e-11):
        return solve_ivp(rhs, (0, E), [0, 0, a, 1, b], method="DOP853", rtol=rt, atol=1e-13,
                         events=[blow], dense_output=True)
    def miss(v):
        s = sol(*v)
        if s.status != 0 or s.t[-1] < E - 1e-9:
            return [1e3, 1e3]
        return [s.y[1, -1], s.y[3, -1]]
    found = []
    for a in np.linspace(0.2, 1.2, na):
        for b in np.linspace(-1.5, -0.1, nb):
            r = root(miss, [a, b], method="hybr", tol=1e-12)
            m = miss(r.x)
            if abs(m[0]) + abs(m[1]) > 1e-9:
                continue
            if any(abs(r.x[0] - q[0]) < 1e-7 and abs(r.x[1] - q[1]) < 1e-7 for q in found):
                continue
            s = sol(*r.x); e = np.linspace(0, E, 4001); y = s.sol(e)
            found.append((r.x[0], r.x[1], y[1].min(), y[0, -1], float(np.interp(6.0, e, y[1])) if E > 6 else np.nan))
    return sorted(found, key=lambda q: -q[0])

out = {}
for Pr in (0.72, 1.0, 7.0):
    for E in (8.0, 12.0, 16.0, 20.0):
        t = time.time(); R = roots(Pr, E); out[(Pr, E)] = R
        print("Pr=%-4g E=%-4g roots:" % (Pr, E), "; ".join("f''(0)=%.6f -th'(0)=%.6f minf'=%.3g f(E)=%.3f" % (a, -b, mn, fE) for a, b, mn, fE, _ in R), " (%.0fs)" % (time.time() - t), flush=True)
pickle.dump(out, open("shooting_roots.pkl", "wb"))

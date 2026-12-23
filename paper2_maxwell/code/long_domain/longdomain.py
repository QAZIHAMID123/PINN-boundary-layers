"""Does the inadmissible branch of the UCM stretching-sheet problem survive
as the truncation length E grows?  Shooting on a = f''(0) alone:
solve f'(E; a) = 0 and follow the inadmissible root in E by continuation."""
import numpy as np, json, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

def integ(b, a, E, dense=False):
    def rhs(x, y):
        f, g, F = y
        return [g, F, (g*g - f*F - 2*b*f*g*F)/(1 - b*f*f)]
    ev = []
    def blow(x, y): return 1e3 - np.max(np.abs(y))
    blow.terminal = True; ev.append(blow)
    if b > 0:
        def sing(x, y): return 1.0 - b*y[0]**2 - 1e-9
        sing.terminal = True; ev.append(sing)
    return solve_ivp(rhs, (0, E), [0, 1, a], method="DOP853", rtol=1e-12,
                     atol=1e-14, events=ev, dense_output=dense)

def miss(b, a, E):
    s = integ(b, a, E)
    return s.y[1, -1] if s.status == 0 else np.nan

def scan_roots(b, E, lo, hi, n=1201):
    A = np.linspace(lo, hi, n); M = np.array([miss(b, a, E) for a in A]); out = []
    for i in range(n-1):
        if np.isfinite(M[i]) and np.isfinite(M[i+1]) and M[i]*M[i+1] < 0:
            out.append(brentq(lambda a: miss(b, a, E), A[i], A[i+1], xtol=1e-15, rtol=1e-15))
    return out

PHYS = {0.0: -1.0, 0.4: -1.101903276495, 0.8: -1.196711272977}
ES = [15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 400]
res = {}
for b, ph in PHYS.items():
    print("\nbeta = %.1f   physical f''(0) = %.12f" % (b, ph))
    print("   E     inadmissible f''(0)   err %%    min f'     at eta    f(E)     #roots found in scan")
    rows = []
    for E in ES:
        roots = scan_roots(b, E, ph - 0.06, ph + 0.004)
        bad = []
        for a in roots:
            s = integ(b, a, E, dense=True); e = np.linspace(0, E, 20001); y = s.sol(e)
            if y[1].min() < -1e-8: bad.append((a, y[1].min(), e[y[1].argmin()], y[0, -1]))
        if not bad:
            print("  %4d   -- none found --                                      roots: %s" % (E, ["%.9f" % r for r in roots])); rows.append(dict(E=E, found=False)); continue
        for a, mn, at, fE in bad:
            print("  %4d   %.12f   %6.3f   %+.5f   %6.2f   %+.4f   %d" % (E, a, abs(a-ph)/abs(ph)*100, mn, at, fE, len(roots)))
            rows.append(dict(E=E, found=True, fpp0=a, err=abs(a-ph)/abs(ph)*100, minfp=mn, at=at, fE=fE))
    res[b] = rows
json.dump({str(k): v for k, v in res.items()}, open("longdomain.json", "w"), indent=1)

import numpy as np, json, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import solve_bvp
from ucm_ivp import run, crosses, a_of_E
def phys(b):
    x = np.linspace(0, 40, 4000); Y = np.vstack([1-np.exp(-x), np.exp(-x), -np.exp(-x)])
    s = solve_bvp(lambda t,y: np.vstack([y[1], y[2], (y[1]**2 - y[0]*y[2] - 2*b*y[0]*y[1]*y[2])/(1-b*y[0]**2)]),
                  lambda l,r: np.array([l[0], l[1]-1, r[1]]), x, Y, tol=1e-12, max_nodes=400000)
    return s.y[2,0]
out = {}
for b in (0.1, 0.05, 0.02, 0.01):
    ph = phys(b); print("\nbeta = %.2f  physical f''(0) = %.12f" % (b, ph), flush=True)
    lo = ph*1.03; rows = []
    for E in (25, 50, 100, 200, 400, 800, 1600):
        hi = ph - 1e-9; k = 0
        while crosses(b, hi, E) and k < 40: hi = ph - (ph-hi)*0.1; k += 1
        if not crosses(b, lo, E): print("   bracket lost"); break
        a = a_of_E(b, E, lo, hi); lo = a - 1e-12
        s = run(b, a - 2e-14, E + 1e-6, dense=True); e = np.linspace(0, min(E, s.t[-1]), 40001); y = s.sol(e)
        rows.append(dict(E=E, a=a, err=abs(a-ph)/abs(ph)*100, fE=float(y[0,-1]), FE=float(y[2,-1]), minfp=float(y[1].min())))
        print("  %5d  %.12f  err %.4f%%  f(E)=%.6f  f''(E)=%+.1e  min f'=%+.5f" % (E, a, rows[-1]["err"], rows[-1]["fE"], rows[-1]["FE"], rows[-1]["minfp"]), flush=True)
    out[str(b)] = dict(phys=ph, rows=rows)
json.dump(out, open("smallbeta.json", "w"), indent=1)

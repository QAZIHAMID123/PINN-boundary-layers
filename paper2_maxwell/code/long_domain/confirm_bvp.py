"""Independent confirmation by collocation of the second (reversed-flow)
solution on long domains, seeded from the shooting trajectory."""
import numpy as np, json, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import solve_bvp, solve_ivp
from ucm_ivp import run
AST = {0.2: -1.060715846552, 0.4: -1.110344258188, 0.6: -1.158047758405, 0.8: -1.204079827610}
PHY = {0.2: -1.051889883, 0.4: -1.101903276495, 0.6: -1.150137351501, 0.8: -1.196711272977}
Pr = 1.0; out = {}
print(" beta    E    f''(0) collocation   shooting limit      diff     f(E)       min f'   -theta'(0)   max rms resid")
for b, a in AST.items():
    for E in (200.0, 400.0):
        s = run(b, a - 3e-13, E, dense=True)           # trajectory just on the crossing side
        Eend = min(E, s.t[-1]); x = np.unique(np.concatenate([np.linspace(0, 30, 1500), np.linspace(30, E, 1500)]))
        Y = np.zeros((5, x.size)); m = x <= Eend
        Y[:3, m] = s.sol(x[m]); Y[0, ~m] = Y[0, m][-1]
        c = max(Y[0, -1], 0.05); Y[3] = np.exp(-0.5*x) if False else np.exp(-np.minimum(x, 60)*0.45)*0.6 + 0.4*np.exp(-c*x); Y[4] = np.gradient(Y[3], x)
        def ode(t, y):
            f, g, F, th, p = y
            return np.vstack([g, F, (g*g - f*F - 2*b*f*g*F)/(1 - b*f*f), p, -Pr*f*p])
        def bc(l, r): return np.array([l[0], l[1]-1, l[3]-1, r[1], r[3]])
        sol = solve_bvp(ode, bc, x, Y, tol=1e-10, max_nodes=400000)
        e = np.linspace(0, E, 80001); y = sol.sol(e)
        print(" %.1f  %4d   %.12f   %.12f   %.1e   %.6f   %+.5f   %.9f   %.1e  %s" % (b, E, sol.y[2,0], a, abs(sol.y[2,0]-a), y[0,-1], y[1].min(), -sol.y[4,0], sol.rms_residuals.max(), "ok" if sol.status==0 else "FAIL"))
        out["%s_%d" % (b, E)] = dict(fpp0=float(sol.y[2,0]), fE=float(y[0,-1]), minfp=float(y[1].min()), at=float(e[y[1].argmin()]), thp0=float(-sol.y[4,0]), status=int(sol.status))
    # physical thermal value for comparison at E=60
    xx = np.linspace(0, 60, 3000); Y0 = np.vstack([1-np.exp(-xx), np.exp(-xx), -np.exp(-xx), np.exp(-xx), -np.exp(-xx)])
    def ode(t, y):
        f, g, F, th, p = y
        return np.vstack([g, F, (g*g - f*F - 2*b*f*g*F)/(1 - b*f*f), p, -Pr*f*p])
    def bc(l, r): return np.array([l[0], l[1]-1, l[3]-1, r[1], r[3]])
    sp = solve_bvp(ode, bc, xx, Y0, tol=1e-11, max_nodes=400000)
    out["%s_phys" % b] = dict(fpp0=float(sp.y[2,0]), thp0=float(-sp.y[4,0]), finf=float(sp.y[0,-1]))
    print("      physical: f''(0)=%.12f  -theta'(0)=%.9f  f_inf=%.4f" % (sp.y[2,0], -sp.y[4,0], sp.y[0,-1]))
json.dump(out, open("confirm_bvp.json", "w"), indent=1)

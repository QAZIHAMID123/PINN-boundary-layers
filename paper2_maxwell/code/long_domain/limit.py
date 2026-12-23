"""Limit of the inadmissible branch as the truncation length E -> infinity.
For a given a = f''(0), integrate and look for the point where f' comes back
up through zero after having gone negative.  The inadmissible root at
truncation length E is the a for which that crossing happens at eta = E.
a_star(Emax) = the a for which the crossing happens exactly at Emax; if this
converges as Emax grows, the branch has a genuine semi-infinite limit."""
import numpy as np, json, sys, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import solve_ivp

def run(b, a, E, dense=False):
    def rhs(x, y):
        f, g, F = y
        return [g, F, (g*g - f*F - 2*b*f*g*F)/(1 - b*f*f)]
    def up(x, y): return y[1]                 # f' = 0, rising
    up.terminal = True; up.direction = 1
    def blow(x, y): return 50 - np.max(np.abs(y))
    blow.terminal = True
    ev = [up, blow]
    if b > 0:
        def sing(x, y): return 1.0 - b*y[0]**2 - 1e-9
        sing.terminal = True; ev.append(sing)
    return solve_ivp(rhs, (0, E), [0, 1, a], method="DOP853", rtol=1e-12, atol=1e-15,
                     events=ev, dense_output=dense)

def crosses(b, a, E):
    s = run(b, a, E)
    return len(s.t_events[0]) > 0            # f' returned to zero before E

def a_of_E(b, E, lo, hi):
    # lo: crossing occurs before E (too negative); hi: no crossing before E
    assert crosses(b, lo, E) and not crosses(b, hi, E), (b, E, lo, hi)
    for _ in range(60):
        m = 0.5*(lo+hi)
        if crosses(b, m, E): lo = m
        else: hi = m
        if hi - lo < 1e-14: break
    return 0.5*(lo+hi)

PHYS = {0.0: -1.0, 0.1: None, 0.2: -1.051889883, 0.4: -1.101903276495, 0.6: -1.150137351501, 0.8: -1.196711272977}
START = {0.0: -1.016257636370, 0.2: -1.066395138, 0.4: -1.114914663649, 0.6: -1.161875431, 0.8: -1.207360109}
betas = [float(x) for x in sys.argv[1].split(",")]
ES = [int(x) for x in sys.argv[2].split(",")]
out = {}
for b in betas:
    ph = PHYS[b]; lo = START[b] - 1e-6
    print("\nbeta = %.1f" % b, flush=True)
    print("     E      a(E) = inadmissible f''(0)    err %     min f'    at eta     f(E)     f''(E)")
    rows = []
    for E in ES:
        hi = ph - 1e-9
        k = 0
        while crosses(b, hi, E) and k < 40: hi = ph - (ph - hi)*0.1; k += 1
        a = a_of_E(b, E, lo, hi); lo = a - 1e-12
        s = run(b, a - 2e-14, E + 1e-6, dense=True)
        e = np.linspace(0, min(E, s.t[-1]), 40001); y = s.sol(e)
        rows.append(dict(E=E, a=a, err=abs(a-ph)/abs(ph)*100, minfp=float(y[1].min()), at=float(e[y[1].argmin()]), fE=float(y[0,-1]), FE=float(y[2,-1])))
        print("  %6d   %.12f   %7.4f   %+.5f   %6.2f   %+.6f   %+.2e" % (E, a, rows[-1]["err"], rows[-1]["minfp"], rows[-1]["at"], rows[-1]["fE"], rows[-1]["FE"]), flush=True)
    out[str(b)] = rows
json.dump(out, open("limit_%s.json" % sys.argv[3], "w"), indent=1)

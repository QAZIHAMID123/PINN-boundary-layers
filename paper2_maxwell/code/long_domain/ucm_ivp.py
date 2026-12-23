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


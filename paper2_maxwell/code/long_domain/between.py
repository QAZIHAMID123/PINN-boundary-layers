import numpy as np, warnings; warnings.filterwarnings("ignore")
from ucm_ivp import run
b=0.4; astar=-1.110344258188; aph=-1.101903276495
print("beta=0.4: trajectories with a between a* and a_phys, integrated to 2e5")
for fr in (1e-6, 1e-3, 0.1, 0.5, 0.9, 0.99, 0.999):
    a = astar + fr*(aph-astar)
    s = run(b, a, 2e5)
    why = "f' crossed zero upward at eta=%.1f (f=%.4g)" % (s.t_events[0][0], s.y[0,-1]) if len(s.t_events[0]) else \
          ("stopped at eta=%.1f: f=%.4g f'=%.3g f''=%.3g" % (s.t[-1], s.y[0,-1], s.y[1,-1], s.y[2,-1]))
    print("  a = a* + %-6g*(gap) = %.12f : %s" % (fr, a, why))
print("just below a*:")
for d in (1e-3, 1e-6, 1e-9, 1e-12):
    s = run(b, astar-d, 2e5)
    print("  a = a* - %g : %s" % (d, "crossed at eta=%.1f, f=%.4g" % (s.t_events[0][0], s.y[0,-1]) if len(s.t_events[0]) else "no crossing; end eta=%.1f f=%.4g f'=%.3g" % (s.t[-1], s.y[0,-1], s.y[1,-1])))

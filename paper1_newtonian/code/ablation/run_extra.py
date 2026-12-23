"""Two extra checks: (1) the forced layer without the prior b(eta);
(2) the condition number of the (column-scaled) LM Jacobian at convergence."""
import os, sys, pickle, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pinn_ablate as P
# (2) condition number, standard settings
P.OPTS.update(far_penalty=None, robin_penalty=None, guard=True, solver="qr")
w, m = P.train("forced", seed=1234, adam_epochs=1500, lm_iters=250, n_lm=1200, verbose=False)
rv, jv = P.build_functional(m); pf, pt = P.get_params(m); e = P.grid(1200, m.E)
J = jv(pf, pt, e); Js = J / J.norm(dim=0).clamp(min=1e-300)
sv = torch.linalg.svdvals(Js); sv0 = torch.linalg.svdvals(J)
print("RESULT cond scaled %.2e unscaled %.2e  fpp0 %.10f" % (float(sv[0]/sv[-1]), float(sv0[0]/sv0[-1]), w["fpp0"]), flush=True)
# (1) no prior
orig = P.base_of
P.base_of = lambda key, eta, E: 0.0 * eta
res = []
for s in (1234, 7, 99):
    w, m = P.train("forced", seed=s, adam_epochs=1500, lm_iters=250, n_lm=1200, verbose=False)
    print("RESULT noprior seed %d fpp0 %.10f err %.2e %% mse %.1e" % (s, w["fpp0"], abs(w["fpp0"]-0.332057336215196)/0.332057336215196*100, w["mse"]), flush=True)
    res.append(w)
pickle.dump(res, open("res/noprior.pkl", "wb"))

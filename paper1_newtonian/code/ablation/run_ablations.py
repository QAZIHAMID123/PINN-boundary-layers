"""Ablation studies for Paper 1 (re-measured Dec 2026). One pickle per case."""
import os, sys, pickle, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pinn_ablate as P

ADAM = dict(forced=1500, natural=3500, mixed=2000)
CASES = []
CASES += [("noguard_s%d" % s, "natural", s, dict(guard=False)) for s in (1234, 7, 99)]
CASES += [("farpen_w%g" % w, "forced", 1234, dict(far_penalty=w)) for w in (1.0, 10.0, 100.0)]
CASES += [("robinpen_w%g" % w, "mixed", 1234, dict(robin_penalty=w)) for w in (1.0, 10.0, 100.0)]
CASES += [("normaleq_forced", "forced", 1234, dict(solver="normal"))]

DEFAULT = dict(far_penalty=None, robin_penalty=None, guard=True, solver="qr")
os.makedirs("res", exist_ok=True)
for tag, key, seed, opts in CASES:
    path = "res/%s.pkl" % tag
    if os.path.exists(path):
        continue
    P.OPTS.clear(); P.OPTS.update(DEFAULT); P.OPTS.update(opts)
    print("==", tag, key, seed, opts, flush=True)
    w, m = P.train(key, seed=seed, adam_epochs=ADAM[key], lm_iters=250, n_lm=1200, verbose=True)
    eta = np.linspace(0, m.E, 4001)
    f, f1, f2, th, t1 = m.profile(eta)
    w.update(tag=tag, key=key, opts=dict(opts), min_fp=float(f1.min()), f_E=float(f[-1]),
             fp6=float(np.interp(6.0, eta, f1)), fp_E=float(f1[-1]))
    pickle.dump(w, open(path, "wb"))
    print("RESULT %s fpp0=%.10f thp0=%.10f th0=%.8f mse=%.2e minfp=%.3e fp6=%.4f fE=%.4f fpE=%.2e t=%.0f"
          % (tag, w["fpp0"], -w["thp0"], w["th0"], w["mse"], w["min_fp"], w["fp6"], w["f_E"], w["fp_E"], w["time"]), flush=True)
print("ALL DONE", flush=True)

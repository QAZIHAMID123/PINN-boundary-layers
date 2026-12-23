import sys, os, time, pickle, numpy as np, pinn_beyond as PB
cases = [(1.0,'s',20),(2.0,'s',20),(3.0,'s',20),(4.0,'s',20),(6.0,'s',20),(6.0,'s',40),
         (0.4,'s',20),(0.8,'s',20),(1.0,'c',20),(2.0,'c',20)]
for beta, kind, E in cases:
    tag = "b%g_%s_E%d" % (beta, kind, E); path = "results/%s.pkl" % tag
    if os.path.exists(path): continue
    s = np.sqrt(1 + beta) if kind == 's' else 1.0
    print("==", tag, "s=%.6f" % s, flush=True)
    w, m = PB.train(Pr=1.0, beta=beta, E=float(E), s=s, zero_last=True, seed=1234, adam_epochs=1500,
                    lm_iters=400, n_lm=1200, mse_target=1e-18, verbose=True)
    eta = np.linspace(0, E, 4001); f, f1, f2, th, t1 = m.profile(eta)
    w["profile"] = dict(eta=eta, f=f, f1=f1, f2=f2, th=th, t1=t1); w["s"] = s; w["kind"] = kind
    w["min_f1"] = float(f1.min()); w["min_D"] = float((1 - beta * f**2).min())
    pickle.dump(w, open(path, "wb"))
    print("RESULT %s fpp0=%.10f thp0=%.10f mse=%.2e minf1=%.2e minD=%.4f time=%.0f"
          % (tag, w['fpp0'], -w['thp0'], w['mse'], w['min_f1'], w['min_D'], w['time']), flush=True)

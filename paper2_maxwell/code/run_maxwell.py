#!/usr/bin/env python3
"""Production sweep for the Maxwell/UCM stretching sheet.

    python3 run_maxwell.py classical    # four mesh/shooting solvers  (~2 min)
    python3 run_maxwell.py pinn         # the network, every case     (~2.5 h)
    python3 run_maxwell.py all

Results are pickled into /root/allm/mx_results/ one case at a time, so a
crash or a timeout never costs more than the case in flight.
"""
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, "/root/allm")
import methods as M          # noqa: E402
import pinn_maxwell as PM    # noqa: E402

OUT = "/root/allm/mx_results"
os.makedirs(OUT, exist_ok=True)

E_PROD = 20.0
BETAS = [0.0, 0.2, 0.4, 0.6, 0.8]
PRS = [0.72, 1.0, 2.0, 7.0]
SEEDS = [1234, 7, 99]


def spec(Pr, beta, E=E_PROD):
    s = M.make_specs()["maxwell"]
    # rebuild through the factory so the closures capture the right beta
    import methods
    src = methods.make_specs.__globals__
    return _mk(Pr, beta, E)


def _mk(Pr, beta, E):
    """A Maxwell Spec at (Pr, beta, E)."""
    def Rf(f, g, F, th, b=beta):
        D = 1.0 - b * f * f
        return (g * g - f * F - 2.0 * b * f * g * F) / D

    def dRf(f, g, F, th, b=beta):
        D = 1.0 - b * f * f
        Nn = g * g - f * F - 2.0 * b * f * g * F
        return ((-F - 2.0 * b * g * F) / D + 2.0 * b * f * Nn / (D * D),
                (2.0 * g - 2.0 * b * f * F) / D,
                (-f - 2.0 * b * f * g) / D,
                0.0 * f)

    def guess(x):
        s = np.exp(-x)
        return (1.0 - s, s, -s, s.copy(), -s.copy())

    return M.Spec("maxwell",
                  "Maxwell/UCM stretching sheet, Pr=%g, beta=%g" % (Pr, beta),
                  Pr, E, 0.0, Rf=Rf, dRf=dRf,
                  Rt=lambda f, th, p, Pr=Pr: -Pr * f * p,
                  dRt=lambda f, th, p, Pr=Pr: (-Pr * p, 0.0 * f, -Pr * f),
                  g_wall=1.0, guess=guess, beta=beta,
                  scan_a=(-1.8, -0.5, 14), scan_b=(-1.4, -0.05, 9))


# ---------------------------------------------------------------------------
def classical():
    """All four classical solvers, every (beta, Pr), plus refinement studies."""
    res = {}

    # --- truncation study, the only place an EXACT answer exists ------------
    trunc = []
    for E in (10.0, 15.0, 20.0, 25.0, 30.0, 35.0):
        r = M.run_bvp(_mk(1.0, 0.0, E))
        trunc.append(dict(E=E, fpp0=r["fpp0"], thp0=r["thp0"]))
        print("  trunc E=%4.1f  f''(0)=%.14f  -th'(0)=%.14f"
              % (E, r["fpp0"], -r["thp0"]), flush=True)
    res["trunc"] = trunc

    # --- beta sweep at Pr = 1, four methods ---------------------------------
    for beta in BETAS:
        for Pr in PRS:
            if Pr != 1.0 and beta != 0.4:
                continue                       # Pr sweep only at beta = 0.4
            sp = _mk(Pr, beta, E_PROD)
            row = {}
            for nm, fn in (("bvp", M.run_bvp), ("shoot", M.run_shooting),
                           ("keller", lambda s: M.run_keller(s, N=4000)),
                           ("fem", lambda s: M.run_fem(s, Ne=800))):
                t = time.time()
                r = fn(sp)
                r.pop("sol", None); r.pop("grid", None); r.pop("mesh", None)
                row[nm] = r
                print("  beta=%.1f Pr=%.2f %-7s f''(0)=%.12f  -th'(0)=%.12f"
                      " (%.2fs)" % (beta, Pr, nm, r["fpp0"], -r["thp0"],
                                    time.time() - t), flush=True)
            res[(beta, Pr)] = row

    # --- mesh refinement, order of accuracy ---------------------------------
    ref = M.run_bvp(_mk(1.0, 0.4, E_PROD))
    conv = dict(ref=dict(fpp0=ref["fpp0"], thp0=ref["thp0"]), keller=[], fem=[])
    for N in (250, 500, 1000, 2000, 4000):
        r = M.run_keller(_mk(1.0, 0.4, E_PROD), N=N)
        conv["keller"].append(dict(N=N, dof=r["dof"], fpp0=r["fpp0"],
                                   thp0=r["thp0"], time=r["time"]))
        print("  keller N=%5d  f''(0)=%.12f" % (N, r["fpp0"]), flush=True)
    for Ne in (50, 100, 200, 400, 800):
        r = M.run_fem(_mk(1.0, 0.4, E_PROD), Ne=Ne)
        conv["fem"].append(dict(Ne=Ne, dof=r["dof"], fpp0=r["fpp0"],
                                thp0=r["thp0"], time=r["time"]))
        print("  fem   Ne=%5d  f''(0)=%.12f" % (Ne, r["fpp0"]), flush=True)
    res["conv"] = conv

    pickle.dump(res, open(f"{OUT}/classical.pkl", "wb"))
    print("wrote classical.pkl", flush=True)
    return res


# ---------------------------------------------------------------------------
def pinn():
    """The network on every case. One pickle per case."""
    cases = [(1.0, b, 1234) for b in BETAS]
    cases += [(1.0, 0.4, s) for s in SEEDS[1:]]
    cases += [(Pr, 0.4, 1234) for Pr in PRS if Pr != 1.0]

    for Pr, beta, seed in cases:
        tag = "pinn_Pr%g_b%g_s%d" % (Pr, beta, seed)
        path = f"{OUT}/{tag}.pkl"
        if os.path.exists(path):
            print("  skip (already done)", tag, flush=True)
            continue
        print("== %s ==" % tag, flush=True)
        w, m = PM.train(Pr=Pr, beta=beta, E=E_PROD, seed=seed,
                        adam_epochs=1500, lm_iters=400, n_lm=1200,
                        mse_target=1e-18, verbose=True)
        eta = np.linspace(0.0, E_PROD, 2001)
        f, f1, f2, th, t1 = m.profile(eta)
        w["profile"] = dict(eta=eta, f=f, f1=f1, f2=f2, th=th, t1=t1)
        pickle.dump(w, open(path, "wb"))
        print("  wrote", tag, flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("classical", "all"):
        classical()
    if what in ("pinn", "all"):
        pinn()

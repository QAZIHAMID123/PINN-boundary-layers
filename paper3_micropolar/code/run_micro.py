# ===========================================================================
#  Production run: Keller box sweeps + PINN cases, everything saved.
# ===========================================================================
import os
import pickle
import sys
import time

import numpy as np

import micropolar as M
import micropolar_pinn as P

OUT = "/root/micro/results"
os.makedirs(OUT, exist_ok=True)

XI_MAX = 5.0
XI_FINE = np.union1d(np.linspace(0.0, XI_MAX, 201),
                     np.array([0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]))
XI_TAB = np.array([0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])

KELLER_CASES = ([(1.0, d) for d in (0.0, 1.0, 2.5, 5.0)]
                + [(pr, 2.5) for pr in (0.1, 10.0, 100.0)])
PINN_CASES = ([(1.0, d, 1234) for d in (0.0, 1.0, 2.5, 5.0)]
              + [(0.1, 2.5, 1234), (10.0, 2.5, 1234)]
              + [(1.0, 1.0, 7), (1.0, 1.0, 99)])


def keller_all():
    res = {}
    for Pr, D in KELLER_CASES:
        t = time.time()
        # richer eta resolution for the stiff thermal layer at high Pr
        N = 1600 if Pr >= 10 else 800
        r = M.keller_march(Pr=Pr, Delta=D, N=N, eta_max=12.0, xi_grid=XI_FINE)
        # a coarser companion run gives the discretisation error by Richardson
        r2 = M.keller_march(Pr=Pr, Delta=D, N=N // 2, eta_max=12.0,
                            xi_grid=XI_FINE)
        r["fpp0_coarse"] = r2["fpp0"]
        r["thp0_coarse"] = r2["thp0"]
        r["fpp0_rich"] = (4.0 * r["fpp0"] - r2["fpp0"]) / 3.0
        r["thp0_rich"] = (4.0 * r["thp0"] - r2["thp0"]) / 3.0
        res[(Pr, D)] = r
        print(f"  keller Pr={Pr:<6g} Delta={D:<5g} N={N}  "
              f"({time.time()-t:.0f}s)  max|newton|={r['newton_res'].max():.1e}",
              flush=True)
    return res


def pinn_all():
    res = {}
    for Pr, D, seed in PINN_CASES:
        print(f"\n=== PINN  Pr={Pr}  Delta={D}  seed={seed}", flush=True)
        cfg = P.CFG(Pr=Pr, Delta=D, xi_max=XI_MAX, E=12.0)
        m, info = P.train(cfg, seed=seed, width=14, depth=3,
                          adam_epochs=4000, lm_iters=130, n_colloc=1400)
        w = m.wall_values(XI_FINE)
        info["xi"] = XI_FINE
        info["fpp0"] = w["fpp0"]
        info["thp0"] = w["thp0"]
        info["g0"] = w["g0"]
        info["gp0"] = w["gp0"]
        info["hard"] = m.hard_checks((0.0, 0.5, 2.0, 5.0))
        info["profiles"] = {}
        eta = np.linspace(0.0, 12.0, 601)
        for x in (0.1, 1.0, 3.0, 5.0):
            info["profiles"][x] = m.profile(x, eta)
        info["eta"] = eta
        res[(Pr, D, seed)] = info
        with open(f"{OUT}/pinn_partial.pkl", "wb") as fh:
            pickle.dump(res, fh)
    return res


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "keller"):
        print("KELLER BOX SWEEPS", flush=True)
        k = keller_all()
        with open(f"{OUT}/keller.pkl", "wb") as fh:
            pickle.dump(k, fh)
    if what in ("all", "pinn"):
        p = pinn_all()
        with open(f"{OUT}/pinn.pkl", "wb") as fh:
            pickle.dump(p, fh)
    print("\nDONE")

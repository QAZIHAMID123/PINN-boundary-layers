# ===========================================================================
#  Run every method on every regime and store everything needed for the
#  tables and figures.
# ===========================================================================
import pickle
import sys
import time

import numpy as np

import methods as M
import pinn_hq as P

ADAM = dict(forced=1500, natural=3500, mixed=2000)
SEEDS = [1234, 7, 99]
PUBLISHED = dict(
    forced=dict(fpp0=0.332057336215196, thp0=-0.332057336215196,
                label="Boyd (1999), 15 digits"),
    natural=dict(fpp0=0.6421, thp0=-0.5671,
                 label="Ostrach (1953), NACA 1111, Table I"),
    mixed=dict(fpp0=0.3688, thp0=-0.0751, th0=0.24923,
               label="Makinde (2010)"),
)
# published semi-analytical result for the free-convection problem
DTM_PADE = dict(fpp0=0.5506, thp0=-0.8654,
                label="DTM-Pade [3/3] (Peker & Oturanc 2012)")


def gold(sp):
    """Reference value: collocation and shooting must agree, and the answer
    must not move when the domain is enlarged. Both checks are reported."""
    b = M.run_bvp(sp)
    s = M.run_shooting(sp)
    E0 = sp.E
    sp.E = E0 + 4.0
    b2 = M.run_bvp(sp)
    sp.E = E0
    return dict(fpp0=b["fpp0"], thp0=b["thp0"], th0=b["th0"],
                agree_shoot=abs(b["fpp0"] - s["fpp0"]),
                agree_domain=abs(b["fpp0"] - b2["fpp0"]))


def main(which=("forced", "natural", "mixed")):
    specs = M.make_specs()
    out = {}
    for key in which:
        t_all = time.time()
        sp = specs[key]
        print(f"\n{'='*70}\n{key.upper()}  --  {sp.name}\n{'='*70}", flush=True)

        g = gold(sp)
        print(f"  reference f''(0) = {g['fpp0']:.12f}   "
              f"(shooting agrees to {g['agree_shoot']:.1e}, "
              f"domain +4 moves it {g['agree_domain']:.1e})", flush=True)

        rows = []
        rows.append(dict(PUBLISHED[key], method=PUBLISHED[key]["label"],
                         kind="published", time=np.nan, dof=np.nan))
        if key == "natural":
            rows.append(dict(DTM_PADE, method=DTM_PADE["label"],
                             kind="published", time=np.nan, dof=np.nan))

        for fn, kw in [(M.run_bvp, {}), (M.run_shooting, {}),
                       (M.run_keller, dict(N=4000)), (M.run_fem, dict(Ne=800))]:
            r = fn(sp, **kw)
            r.pop("sol", None)          # not picklable, not needed downstream
            r.pop("grid", None)
            r["kind"] = "classical"
            print(f"  {r['method']:<42s} f''(0)={r['fpp0']:.10f}  "
                  f"{r['time']:6.2f}s", flush=True)
            rows.append(r)

        # --- mesh refinement -------------------------------------------
        refine = {"keller": [], "fem": []}
        for N in [200, 400, 800, 1600, 3200]:
            r = M.run_keller(sp, N=N)
            refine["keller"].append((N, r["fpp0"], r["thp0"], r["time"],
                                     r["dof"]))
        for Ne in [50, 100, 200, 400, 800]:
            r = M.run_fem(sp, Ne=Ne)
            refine["fem"].append((Ne, r["fpp0"], r["thp0"], r["time"],
                                  r["dof"]))
        print("  mesh refinement done", flush=True)

        # --- PINN, one run per seed ------------------------------------
        pinn_runs, model = [], None
        for sd in SEEDS:
            print(f"  PINN seed {sd}", flush=True)
            w, m = P.train(key, seed=sd, adam_epochs=ADAM[key],
                           lm_iters=250, n_lm=1200, verbose=True)
            pinn_runs.append(w)
            if model is None or w["mse"] < model[1]["mse"]:
                model = (m, w)
        v = np.array([r["fpp0"] for r in pinn_runs])
        t = np.array([r["thp0"] for r in pinn_runs])
        best = min(pinn_runs, key=lambda r: r["mse"])
        rows.append(dict(method="PINN (hard BC + Gauss-Newton), best of 3",
                         kind="pinn", fpp0=best["fpp0"], thp0=best["thp0"],
                         th0=best["th0"], time=best["time"],
                         dof=best["params"], mse=best["mse"]))

        # --- profiles for the figures ----------------------------------
        eta = np.linspace(0.0, sp.E, 2001)
        bsol = M.run_bvp(sp)["sol"](eta)
        pf, pfp, pfpp, pth, pthp = model[0].profile(eta)

        out[key] = dict(
            name=sp.name, E=sp.E, Pr=sp.Pr, gold=g, rows=rows,
            refine=refine, pinn_runs=pinn_runs, seeds=SEEDS,
            eta=eta, bvp=dict(f=bsol[0], fp=bsol[1], fpp=bsol[2],
                              th=bsol[3], thp=bsol[4]),
            pinn=dict(f=pf, fp=pfp, fpp=pfpp, th=pth, thp=pthp),
            pinn_best=best,
            wall_checks=model[0].wall_far(),
        )
        print(f"  [{key} finished in {time.time()-t_all:.0f}s]", flush=True)
        # save per regime so a later failure never discards finished work
        with open(f"results_{key}.pkl", "wb") as fh:
            pickle.dump({key: out[key]}, fh)
        with open("results.pkl", "wb") as fh:
            pickle.dump(out, fh)
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["forced", "natural", "mixed"]
    main(tuple(which))
    print("\nALL DONE")

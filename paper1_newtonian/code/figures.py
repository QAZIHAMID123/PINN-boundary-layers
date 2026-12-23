# ===========================================================================
#  Tables and figures for the method comparison.
#  Every figure is written as vector PDF (for the thesis) and PNG (to look at).
# ===========================================================================
import os
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "figs"
os.makedirs(OUT, exist_ok=True)

# Colour-blind-safe categorical set, validated (Okabe-Ito derived).
# Every series also carries its own line style, so the figures survive
# greyscale printing -- the secondary encoding the contrast warning requires.
C = {"bvp": "#0072B2", "shoot": "#7B3294", "fd": "#009E73",
     "fem": "#E69F00", "pinn": "#D55E00", "grey": "#666666"}
LS = {"bvp": "-", "shoot": (0, (5, 1)), "fd": "-.", "fem": (0, (1, 1)),
      "pinn": "--"}

plt.rcParams.update({
    "font.size": 9, "axes.grid": True, "grid.alpha": 0.22,
    "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "figure.dpi": 150,
    "legend.frameon": False, "legend.fontsize": 8,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})

TITLES = {"forced": "Forced convection (Blasius)",
          "natural": "Natural convection (Ostrach)",
          "mixed": "Mixed convection (Makinde)"}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}.png", dpi=200)
    plt.close(fig)
    print("  wrote", name)


def pct(v, ref):
    return abs(v - ref) / abs(ref) * 100.0


def order(x):
    """Observed order of accuracy from successive mesh errors."""
    x = np.asarray(x, float)
    return np.log2(x[:-1] / x[1:])


# ---------------------------------------------------------------------------
# TABLES
# ---------------------------------------------------------------------------
EXACT = {"forced": 0.332057336215196}


def refs(key, D):
    """Reference for the error columns: the exact value where one exists,
    otherwise the collocation solution (whose own checks are reported)."""
    if key in EXACT:
        return EXACT[key], -EXACT[key]
    return D["gold"]["fpp0"], D["gold"]["thp0"]


def table_wall(key, D, fh, texfh):
    ref, reft = refs(key, D)
    w = f"\n{'='*104}\n  TABLE 1 [{key}] -- WALL VALUES: {D['name']}\n{'='*104}\n"
    w += ("  %-46s%14s%10s%15s%10s%9s\n" %
          ("Method", "f''(0)", "err %", "-theta'(0)", "err %", "time s"))
    w += "  " + "-" * 100 + "\n"
    tex = ["\\begin{tabular}{lrrrrr}", "\\hline",
           "Method & $f''(0)$ & err (\\%) & $-\\theta'(0)$ & err (\\%) & "
           "time (s) \\\\", "\\hline"]
    for r in D["rows"]:
        t = "" if not np.isfinite(r.get("time", np.nan)) else f"{r['time']:9.2f}"
        w += ("  %-46s%14.9f%10.2e%15.9f%10.2e%s\n" %
              (r["method"][:46], r["fpp0"], pct(r["fpp0"], ref),
               -r["thp0"], pct(-r["thp0"], -reft), t or "        -"))
        tex.append(f"{r['method'][:46]} & {r['fpp0']:.9f} & "
                   f"{pct(r['fpp0'], ref):.2e} & {-r['thp0']:.9f} & "
                   f"{pct(-r['thp0'], -reft):.2e} & {t.strip() or '--'} \\\\")
    w += "  " + "-" * 100 + "\n"
    w += (f"  reference (collocation; shooting agrees to "
          f"{D['gold']['agree_shoot']:.1e}, enlarging the domain by 4 moves "
          f"it {D['gold']['agree_domain']:.1e})\n")
    tex += ["\\hline", "\\end{tabular}"]
    fh.write(w)
    texfh.write("\n".join(tex) + "\n\n")
    return w


def table_refine(key, D, fh, texfh):
    ref, _ = refs(key, D)
    w = f"\n{'='*104}\n  TABLE 2 [{key}] -- MESH REFINEMENT AND OBSERVED ORDER\n{'='*104}\n"
    for tag, label in [("keller", "Finite difference (Keller box)"),
                       ("fem", "Finite element (P2 Galerkin)")]:
        rows = D["refine"][tag]
        errs = np.array([pct(r[1], ref) for r in rows])
        ords = np.concatenate([[np.nan], order(errs)])
        w += f"\n  {label}\n"
        w += ("  %10s%10s%16s%12s%10s%10s\n" %
              ("N", "dof", "f''(0)", "err %", "order", "time s"))
        w += "  " + "-" * 66 + "\n"
        for (n, v, tp, tm, dof), e, o in zip(rows, errs, ords):
            os_ = "     -" if not np.isfinite(o) else f"{o:6.2f}"
            w += ("  %10d%10d%16.10f%12.3e%10s%10.2f\n" %
                  (n, dof, v, e, os_, tm))
    # PINN, one line per seed
    w += "\n  PINN (hard BC + Gauss-Newton), one line per random seed\n"
    w += ("  %10s%16s%12s%12s%10s\n" %
          ("seed", "f''(0)", "err %", "residual", "time s"))
    w += "  " + "-" * 62 + "\n"
    for r in D["pinn_runs"]:
        w += ("  %10d%16.10f%12.3e%12.2e%10.0f\n" %
              (r["seed"], r["fpp0"], pct(r["fpp0"], ref), r["mse"], r["time"]))
    v = np.array([r["fpp0"] for r in D["pinn_runs"]])
    w += (f"\n  mean {v.mean():.10f}   spread {v.std():.2e}   "
          f"best-residual run {min(D['pinn_runs'], key=lambda r: r['mse'])['fpp0']:.10f}\n")
    fh.write(w)
    return w


HARD = {"f0": "f(0)", "fp0": "f'(0)", "th0": "theta(0)-1",
        "fp_inf": "f'(E)-g_inf", "th_inf": "theta(E)", "robin": "Robin defect"}


def table_wallchecks(D, fh):
    """Only the conditions the ansatz enforces identically. f''(0) and
    theta'(0) are outputs, not conditions, and are deliberately not here."""
    w = "\n  Hard boundary conditions (algebra for any weights, not learned):\n"
    for k, lab in HARD.items():
        if k not in D["wall_checks"]:
            continue
        v = D["wall_checks"][k]
        if k == "th0" and "robin" not in D["wall_checks"]:
            v = v - 1.0
        elif k == "th0":
            continue
        w += f"     {lab:>14s} = {v:+.3e}\n"
    fh.write(w)
    return w


# ---------------------------------------------------------------------------
# FIGURE 1 -- profiles and pointwise error
# ---------------------------------------------------------------------------
def fig_profiles(key, D):
    eta, b, p = D["eta"], D["bvp"], D["pinn"]
    fig, ax = plt.subplots(1, 4, figsize=(13.2, 2.9))
    for a, (yb, yp, lab) in zip(ax, [
            (b["fp"], p["fp"], r"$f'(\eta)$"),
            (b["fpp"], p["fpp"], r"$f''(\eta)$"),
            (b["th"], p["th"], r"$\theta(\eta)$")]):
        a.plot(eta, yb, ls=LS["bvp"], color=C["bvp"], lw=2.0,
               label="collocation")
        a.plot(eta, yp, ls=LS["pinn"], color=C["pinn"], lw=1.6, label="PINN")
        a.set_xlabel(r"$\eta$"); a.set_ylabel(lab); a.set_xlim(0, D["E"])
    ax[0].legend(loc="best")
    ax[3].semilogy(eta, np.abs(p["fp"] - b["fp"]) + 1e-18, ls=LS["pinn"],
                   color=C["pinn"], lw=1.4, label=r"$|\Delta f'|$")
    ax[3].semilogy(eta, np.abs(p["th"] - b["th"]) + 1e-18, ls=LS["fd"],
                   color=C["fd"], lw=1.4, label=r"$|\Delta\theta|$")
    ax[3].set_xlabel(r"$\eta$"); ax[3].set_ylabel("PINN $-$ collocation")
    ax[3].set_xlim(0, D["E"]); ax[3].legend(loc="best")
    fig.suptitle(f"{TITLES[key]}: PINN against the collocation reference",
                 y=1.04, fontsize=10)
    fig.tight_layout()
    save(fig, f"fig_{key}_profiles")


# ---------------------------------------------------------------------------
# FIGURE 2 -- mesh convergence, with the PINN placed on the same axes
# ---------------------------------------------------------------------------
def fig_convergence(key, D):
    ref, _ = refs(key, D)
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for tag, lab, ckey in [("keller", "finite difference (Keller box)", "fd"),
                           ("fem", "finite element (P2 Galerkin)", "fem")]:
        rows = D["refine"][tag]
        dof = np.array([r[4] for r in rows], float)
        err = np.array([pct(r[1], ref) for r in rows])
        ax.loglog(dof, err, ls=LS[ckey], color=C[ckey], lw=1.8, marker="o",
                  ms=5, label=lab)
        o = order(err)
        ax.annotate(f"observed order {np.nanmedian(o):.1f}",
                    (dof[-1], err[-1]), textcoords="offset points",
                    xytext=(-6, -14), ha="right", fontsize=7.5,
                    color=C[ckey])
    v = np.array([pct(r["fpp0"], ref) for r in D["pinn_runs"]])
    dofs = np.full(len(v), D["pinn_runs"][0]["params"], float)
    ax.loglog(dofs, v, "o", ms=8, color=C["pinn"], label="PINN (one per seed)")
    x = np.array([dofs[0] * 0.75, dofs[0] * 0.75])
    ax.axvline(dofs[0], color=C["grey"], lw=0.7, ls=":", zorder=0)
    ax.set_xlabel("degrees of freedom  (mesh unknowns, or network parameters)")
    ax.set_ylabel(r"error in $f''(0)$   (%)")
    ax.set_title(f"{TITLES[key]}: accuracy per unknown", fontsize=10)
    ax.legend(loc="best")
    fig.tight_layout()
    save(fig, f"fig_{key}_convergence")


# ---------------------------------------------------------------------------
# FIGURE 3 -- the honest comparison: accuracy against wall-clock cost
# ---------------------------------------------------------------------------
def fig_cost(key, D):
    ref, _ = refs(key, D)
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    pts = []
    for tag, lab, ckey in [("keller", "finite difference", "fd"),
                           ("fem", "finite element", "fem")]:
        rows = D["refine"][tag]
        t = np.array([max(r[3], 1e-3) for r in rows])
        e = np.array([pct(r[1], ref) for r in rows])
        ax.loglog(t, e, ls=LS[ckey], color=C[ckey], lw=1.6, marker="o", ms=5,
                  label=lab)
    # When collocation IS the reference its "error" is zero by definition and
    # plotting it would invent a data point; annotate its cost instead.
    is_ref = key not in EXACT
    for r in D["rows"]:
        if r["kind"] != "classical":
            continue
        if r["method"].startswith("Collocation"):
            if is_ref:
                ax.axvline(r["time"], color=C["bvp"], lw=1.2, ls="--")
                ax.annotate(f"collocation defines the\nreference  ({r['time']:.2f} s)",
                            (r["time"], 1.0), xycoords=("data", "axes fraction"),
                            textcoords="offset points", xytext=(5, -26),
                            fontsize=7.5, color=C["bvp"])
                continue
            ck, lab = "bvp", "collocation"
        elif r["method"].startswith("Shooting"):
            ck, lab = "shoot", ("shooting (agreement\nwith collocation)"
                                if is_ref else "shooting")
        else:
            continue
        ax.loglog([max(r["time"], 1e-3)], [max(pct(r["fpp0"], ref), 1e-13)],
                  marker="D", ms=9, color=C[ck], ls="none", label=lab)
    tp = np.array([r["time"] for r in D["pinn_runs"]])
    ep = np.array([pct(r["fpp0"], ref) for r in D["pinn_runs"]])
    ax.loglog(tp, ep, "o", ms=9, color=C["pinn"], label="PINN (per seed)")
    ax.set_xlabel("wall-clock time  (s)")
    ax.set_ylabel(r"error in $f''(0)$   (%)")
    ax.set_title(f"{TITLES[key]}: accuracy against cost", fontsize=10)
    ax.legend(loc="lower left", ncol=1, fontsize=7.5)
    fig.tight_layout()
    save(fig, f"fig_{key}_cost")


# ---------------------------------------------------------------------------
# FIGURE 4 -- PINN optimisation history and seed spread
# ---------------------------------------------------------------------------
def fig_pinn(key, D):
    ref, _ = refs(key, D)
    fig, ax = plt.subplots(1, 3, figsize=(12.4, 3.1))
    for i, r in enumerate(D["pinn_runs"]):
        ha = np.array(r["hist_adam"])
        ax[0].semilogy(np.arange(len(ha)) * 25, ha, lw=1.3,
                       color=[C["bvp"], C["fem"], C["fd"]][i % 3],
                       label=f"seed {r['seed']}")
    ax[0].set_xlabel("Adam epoch"); ax[0].set_ylabel("residual MSE")
    ax[0].set_title("(a) Adam warm start", fontsize=9); ax[0].legend()

    for i, r in enumerate(D["pinn_runs"]):
        hl = np.array(r["hist_lm"])
        ax[1].semilogy(np.arange(len(hl)), hl, lw=1.3,
                       color=[C["bvp"], C["fem"], C["fd"]][i % 3],
                       label=f"seed {r['seed']}")
    ax[1].set_xlabel("Gauss-Newton iteration"); ax[1].set_ylabel("residual MSE")
    ax[1].set_title("(b) Levenberg-Marquardt polish", fontsize=9)
    ax[1].legend()

    mse = np.array([r["mse"] for r in D["pinn_runs"]])
    err = np.array([pct(r["fpp0"], ref) for r in D["pinn_runs"]])
    ax[2].loglog(mse, err, "o", ms=9, color=C["pinn"])
    for r, m, e in zip(D["pinn_runs"], mse, err):
        ax[2].annotate(f"seed {r['seed']}", (m, e), fontsize=7,
                       textcoords="offset points", xytext=(7, -3))
    lo, hi = mse.min() / 3, mse.max() * 3
    xs = np.array([lo, hi])
    k = np.median(err / np.sqrt(mse))
    ax[2].loglog(xs, k * np.sqrt(xs), ls=":", color=C["grey"], lw=1.2,
                 label=r"$\propto\sqrt{\mathrm{MSE}}$")
    ax[2].set_xlabel("final residual MSE")
    ax[2].set_ylabel(r"error in $f''(0)$   (%)")
    ax[2].set_title("(c) the residual predicts the error", fontsize=9)
    ax[2].legend(loc="best")
    fig.suptitle(f"{TITLES[key]}: how the network is trained", y=1.05,
                 fontsize=10)
    fig.tight_layout()
    save(fig, f"fig_{key}_pinn")


# ---------------------------------------------------------------------------
# FIGURE 5 -- all three regimes on one chart
# ---------------------------------------------------------------------------
def fig_summary(R):
    """Only the methods that are being MEASURED get bars.

    Collocation and shooting define the reference for natural and mixed
    convection, so plotting their 'error' against themselves would be
    meaningless; their mutual agreement is drawn as a band instead, which
    is the honest statement of how well the reference is pinned down.
    """
    keys = [k for k in ["forced", "natural", "mixed"] if k in R]
    names = ["finite difference", "finite element", "PINN",
             "published semi-analytical"]
    cols = [C["fd"], C["fem"], C["pinn"], C["grey"]]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    x = np.arange(len(keys))
    wdt = 0.19
    agree = []
    for j, k in enumerate(keys):
        ref, _ = refs(k, R[k])
        d = {}
        for r in R[k]["rows"]:
            m = r["method"]
            if m.startswith("Finite difference"):
                d["finite difference"] = pct(r["fpp0"], ref)
            elif m.startswith("Finite element"):
                d["finite element"] = pct(r["fpp0"], ref)
            elif m.startswith("DTM"):
                d["published semi-analytical"] = pct(r["fpp0"], ref)
        best = min(R[k]["pinn_runs"], key=lambda r: r["mse"])
        d["PINN"] = pct(best["fpp0"], ref)
        agree.append(pct(R[k]["gold"]["fpp0"] + R[k]["gold"]["agree_shoot"], ref)
                     - pct(R[k]["gold"]["fpp0"], ref))
        for i, (n, col) in enumerate(zip(names, cols)):
            if n not in d:
                continue
            v = max(d[n], 1e-12)
            xx = j + (i - 1.5) * wdt
            ax.bar(xx, v, wdt * 0.85, color=col,
                   label=n if j == 0 or (n not in ax.get_legend_handles_labels()[1])
                   else None)
            ax.text(xx, v * 1.4, f"{v:.1e}", ha="center", fontsize=6.6,
                    rotation=90)
    lvl = max(min([a for a in agree if a > 0] or [1e-11]), 1e-12)
    ax.axhline(lvl, color=C["bvp"], lw=1.2, ls="--")
    ax.text(len(keys) - 0.5, lvl * 1.8,
            "collocation and shooting agree to here", ha="right", fontsize=7.5,
            color=C["bvp"])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([TITLES[k] for k in keys], fontsize=9)
    ax.set_ylabel(r"error in $f''(0)$   (%)")
    ax.set_ylim(lvl / 5, None)
    h, l = ax.get_legend_handles_labels()
    seen, hh, ll = set(), [], []
    for a, b in zip(h, l):
        if b not in seen:
            seen.add(b); hh.append(a); ll.append(b)
    ax.legend(hh, ll, loc="upper left", ncol=2, fontsize=8)
    fig.tight_layout()
    save(fig, "fig_summary_all_methods")


# ---------------------------------------------------------------------------
def main():
    R = pickle.load(open("results.pkl", "rb"))
    with open(f"{OUT}/tables.txt", "w") as fh, \
            open(f"{OUT}/tables.tex", "w") as texfh:
        for key in ["forced", "natural", "mixed"]:
            if key not in R:
                continue
            D = R[key]
            print(table_wall(key, D, fh, texfh))
            print(table_refine(key, D, fh, texfh))
            print(table_wallchecks(D, fh))
            fig_profiles(key, D)
            fig_convergence(key, D)
            fig_cost(key, D)
            fig_pinn(key, D)
    fig_summary(R)
    print("\nfigures and tables written to", OUT)


if __name__ == "__main__":
    main()

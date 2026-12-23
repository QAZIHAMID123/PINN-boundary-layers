# ===========================================================================
#  Tables and figures for the micropolar comparison.
# ===========================================================================
import os
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import micropolar as M

RES = "/root/micro/results"
OUT = "/root/micro/figs"
os.makedirs(OUT, exist_ok=True)

# Colour-blind-safe categorical set (Okabe-Ito derived), validated.
# Every series also carries its own line style so the figures survive
# greyscale printing.
C = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#7B3294"]
LS = ["-", "--", "-.", (0, (1, 1)), (0, (5, 1))]
C_KEL, C_PINN, C_GREY = "#0072B2", "#D55E00", "#666666"

plt.rcParams.update({
    "font.size": 9, "axes.grid": True, "grid.alpha": 0.22,
    "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.7,
    "figure.dpi": 150, "legend.frameon": False, "legend.fontsize": 8,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})

XI_TAB = np.array([0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}.png", dpi=200)
    plt.close(fig)
    print("  wrote", name)


def load():
    K = pickle.load(open(f"{RES}/keller.pkl", "rb"))
    try:
        Pn = pickle.load(open(f"{RES}/pinn.pkl", "rb"))
    except FileNotFoundError:
        Pn = pickle.load(open(f"{RES}/pinn_partial.pkl", "rb"))
    return K, Pn


def at(xi_arr, val_arr, targets):
    return np.array([val_arr[int(np.argmin(abs(xi_arr - t)))] for t in targets])


def tau_Q(xi, fpp0, thp0, Delta):
    xi = np.asarray(xi, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = (1 + Delta) * (2 * xi) ** -0.5 * (1 + xi) ** 0.75 * fpp0
        Q = (2 * xi) ** -0.5 * (1 + xi) ** 0.25 * (-thp0)
    return tau, Q


# ===========================================================================
#  TABLES
# ===========================================================================
def tables(K, Pn, fh, tex):
    ex = M.exact_limits(1.0, quiet=True)

    # ---- T1: the eq. (24) verification -----------------------------------
    w = "\n" + "=" * 92 + "\n"
    w += "  TABLE 1 -- VERIFICATION OF EQUATION (24)\n" + "=" * 92 + "\n"
    w += ("  Both limits of the entire-regime system are known exactly at "
          "Delta = 0.\n\n")
    w += "  %-26s%20s%20s%14s\n" % ("form of eq. (24)", "xi = 0: f''(0)",
                                    "xi=0: -theta'(0)", "Reyn. gap")
    w += "  " + "-" * 88 + "\n"
    for tag in ("printed", "corrected"):
        r = ex[tag]
        w += "  %-26s%20.12f%20.12f%14.2e\n" % (
            f"(2+3xi)/[{'4' if tag == 'printed' else '2'}(1+xi)]",
            r["fpp0_xi0"], -r["thp0_xi0"],
            abs(-r["thp0_xi0"] - r["fpp0_xi0"]))
    w += "  %-26s%20.12f%20.12f%14s\n" % ("exact (Blasius, ff'' form)",
                                          ex["blasius_ff"], ex["blasius_ff"],
                                          "0 by identity")
    w += "\n  %-26s%20s%20s%14s\n" % ("", "xi->inf: f''(0)/2",
                                      "xi->inf: -theta'(0)", "err vs Ostrach")
    w += "  " + "-" * 88 + "\n"
    for tag in ("printed", "corrected"):
        r = ex[tag]
        e = abs(r["fpp0_inf"] / 2 - ex["ostrach"]["fpp0"]) / ex["ostrach"]["fpp0"] * 100
        w += "  %-26s%20.12f%20.12f%13.2e%%\n" % (
            f"(2+3xi)/[{'4' if tag == 'printed' else '2'}(1+xi)]",
            r["fpp0_inf"] / 2, -r["thp0_inf"], e)
    w += "  %-26s%20.12f%20.12f%14s\n" % ("Ostrach (1953)",
                                          ex["ostrach"]["fpp0"],
                                          -ex["ostrach"]["thp0"], "reference")
    fh.write(w)
    print(w)

    # ---- T2: the benchmark table the 1995 paper never published ----------
    w = "\n" + "=" * 108 + "\n"
    w += ("  TABLE 2 -- WALL QUANTITIES  (Keller box, Richardson-extrapolated;"
          " the 1995 paper published no tables)\n")
    w += "=" * 108 + "\n"
    tex.write("\\begin{tabular}{llrrrrr}\n\\toprule\n"
              "$\\Pran$ & $\\Delta$ & $\\xi$ & $f''(\\xi,0)$ & "
              "$-\\theta'(\\xi,0)$ & $g(\\xi,0)$ & $\\tau_w$ \\\\\n\\midrule\n")
    for (Pr, D), r in sorted(K.items()):
        w += f"\n  Pr = {Pr:g},  Delta = {D:g}\n"
        w += "  %8s%20s%20s%18s%16s%16s\n" % (
            "xi", "f''(xi,0)", "-theta'(xi,0)", "g(xi,0)", "tau_w", "Q_w")
        w += "  " + "-" * 96 + "\n"
        fpp = at(r["xi"], r["fpp0_rich"], XI_TAB)
        thp = at(r["xi"], r["thp0_rich"], XI_TAB)
        g0 = at(r["xi"], r["g0"], XI_TAB)
        tau, Q = tau_Q(XI_TAB, fpp, thp, D)
        for i, x in enumerate(XI_TAB):
            ts = "        -" if not np.isfinite(tau[i]) else f"{tau[i]:16.9f}"
            qs = "        -" if not np.isfinite(Q[i]) else f"{Q[i]:16.9f}"
            w += "  %8.2f%20.12f%20.12f%18.12f%s%s\n" % (
                x, fpp[i], -thp[i], g0[i], ts, qs)
            tex.write(f"{Pr:g} & {D:g} & {x:.2f} & {fpp[i]:.9f} & "
                      f"{-thp[i]:.9f} & {g0[i]:.9f} & "
                      f"{'--' if not np.isfinite(tau[i]) else f'{tau[i]:.6f}'}"
                      " \\\\\n")
    tex.write("\\bottomrule\n\\end{tabular}\n\n")
    fh.write(w)

    # ---- T3: PINN against Keller -----------------------------------------
    w = "\n" + "=" * 104 + "\n"
    w += "  TABLE 3 -- PINN AGAINST THE KELLER BOX, SAME PROBLEM\n"
    w += "=" * 104 + "\n"
    w += "  %6s%7s%7s%9s%18s%18s%13s%13s\n" % (
        "Pr", "Delta", "seed", "xi", "Keller f''(0)", "PINN f''(0)",
        "err %", "th' err %")
    w += "  " + "-" * 100 + "\n"
    summary = {}
    for (Pr, D, seed), p in sorted(Pn.items()):
        r = K[(Pr, D)]
        kf = at(r["xi"], r["fpp0_rich"], XI_TAB)
        kt = at(r["xi"], r["thp0_rich"], XI_TAB)
        pf = at(p["xi"], p["fpp0"], XI_TAB)
        pt = at(p["xi"], p["thp0"], XI_TAB)
        ef = abs(pf - kf) / abs(kf) * 100
        et = abs(pt - kt) / abs(kt) * 100
        summary[(Pr, D, seed)] = (ef, et, p["mse"], p["time"])
        for i, x in enumerate(XI_TAB):
            w += "  %6g%7g%7d%9.2f%18.12f%18.12f%13.3e%13.3e\n" % (
                Pr, D, seed, x, kf[i], pf[i], ef[i], et[i])
        w += "  " + "-" * 100 + "\n"
    w += "\n  Case summary\n"
    w += "  %6s%7s%7s%14s%14s%14s%11s\n" % (
        "Pr", "Delta", "seed", "max err f''%", "mean err f''%",
        "residual MSE", "time s")
    w += "  " + "-" * 80 + "\n"
    for k, (ef, et, mse, tm) in sorted(summary.items()):
        w += "  %6g%7g%7d%14.3e%14.3e%14.2e%11.0f\n" % (
            k[0], k[1], k[2], ef.max(), ef.mean(), mse, tm)
    fh.write(w)
    print(w)

    # ---- T4: hard boundary conditions ------------------------------------
    w = "\n" + "=" * 96 + "\n"
    w += ("  TABLE 4 -- HARD BOUNDARY CONDITIONS  (algebra for any weights, "
          "not learned)\n") + "=" * 96 + "\n"
    w += "  %6s%7s%8s%12s%12s%14s%14s%12s%12s\n" % (
        "Pr", "Delta", "xi", "f(0)", "f'(0)", "theta(0)-1",
        "g(0)+f''(0)/2", "f'(E)-uinf", "theta(E)")
    w += "  " + "-" * 92 + "\n"
    for (Pr, D, seed), p in sorted(Pn.items()):
        if seed != 1234:
            continue
        for x, d in sorted(p["hard"].items()):
            w += "  %6g%7g%8.2f%12.1e%12.1e%14.1e%14.1e%12.1e%12.1e\n" % (
                Pr, D, x, d["f0"], d["fp0"], d["th0m1"], d["robin_g"],
                d["fp_inf"], d["th_inf"])
    fh.write(w)
    print(w)
    return summary


# ===========================================================================
#  FIGURES
# ===========================================================================
def fig_validation(K, Pn):
    key = (1.0, 1.0, 1234)
    if key not in Pn:
        key = sorted(Pn)[0]
    p = Pn[key]
    r = K[(key[0], key[1])]
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.4))
    ax[0].plot(r["xi"], r["fpp0_rich"], ls="-", color=C_KEL, lw=2.0,
               label="Keller box (this work)")
    ax[0].plot(p["xi"], p["fpp0"], ls="--", color=C_PINN, lw=1.6, label="PINN")
    ax[0].set_xlabel(r"$\xi$"); ax[0].set_ylabel(r"$f''(\xi,0)$")
    ax[0].set_title("(a) wall shear", fontsize=9); ax[0].legend(loc="best")

    ax[1].plot(r["xi"], -r["thp0_rich"], ls="-", color=C_KEL, lw=2.0,
               label="Keller box")
    ax[1].plot(p["xi"], -p["thp0"], ls="--", color=C_PINN, lw=1.6, label="PINN")
    ax[1].set_xlabel(r"$\xi$"); ax[1].set_ylabel(r"$-\theta'(\xi,0)$")
    ax[1].set_title("(b) wall heat flux", fontsize=9); ax[1].legend(loc="best")

    ef = abs(p["fpp0"] - r["fpp0_rich"]) / abs(r["fpp0_rich"]) * 100
    et = abs(p["thp0"] - r["thp0_rich"]) / abs(r["thp0_rich"]) * 100
    ax[2].semilogy(p["xi"], ef + 1e-16, ls="-", color=C_PINN, lw=1.5,
                   label=r"$f''(\xi,0)$")
    ax[2].semilogy(p["xi"], et + 1e-16, ls="-.", color="#009E73", lw=1.5,
                   label=r"$\theta'(\xi,0)$")
    ax[2].set_xlabel(r"$\xi$"); ax[2].set_ylabel("PINN vs Keller box  (%)")
    ax[2].set_title("(c) difference", fontsize=9); ax[2].legend(loc="best")
    fig.suptitle(f"Micropolar mixed convection, "
                 f"$\\mathrm{{Pr}}={key[0]:g}$, $\\Delta={key[1]:g}$: "
                 f"one PINN training run against a marched finite-difference "
                 f"solution", y=1.04, fontsize=10)
    fig.tight_layout()
    save(fig, "fig_mp_validation")


def _sweep_panel(ax, K, fixed, vary, label, which):
    for i, v in enumerate(vary):
        key = (fixed, v) if which == "Delta" else (v, fixed)
        if key not in K:
            continue
        r = K[key]
        m = r["xi"] > 0.04
        tau, Q = tau_Q(r["xi"][m], r["fpp0_rich"][m], r["thp0_rich"][m],
                       key[1])
        y = tau if label == "tau" else Q
        ax.plot(r["xi"][m], y, ls=LS[i % 5], color=C[i % 5], lw=1.6,
                label=f"${which}={v:g}$".replace("Delta", "\\Delta")
                      .replace("Pr", "\\mathrm{Pr}"))
    ax.set_xlabel(r"$\xi$")
    ax.set_ylabel(r"$\tau_w$" if label == "tau" else r"$Q_w$")
    ax.legend(loc="best")


def fig_paper_reproduction(K):
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.2))
    _sweep_panel(ax[0, 0], K, 1.0, [0.0, 1.0, 2.5, 5.0], "tau", "Delta")
    ax[0, 0].set_title(r"(a) skin friction, $\mathrm{Pr}=1$", fontsize=9)
    _sweep_panel(ax[0, 1], K, 1.0, [0.0, 1.0, 2.5, 5.0], "Q", "Delta")
    ax[0, 1].set_title(r"(b) heat transfer, $\mathrm{Pr}=1$", fontsize=9)
    _sweep_panel(ax[1, 0], K, 2.5, [0.1, 1.0, 10.0, 100.0], "tau", "Pr")
    ax[1, 0].set_title(r"(c) skin friction, $\Delta=2.5$", fontsize=9)
    _sweep_panel(ax[1, 1], K, 2.5, [0.1, 1.0, 10.0, 100.0], "Q", "Pr")
    ax[1, 1].set_title(r"(d) heat transfer, $\Delta=2.5$", fontsize=9)
    fig.suptitle("Figures 1 and 2 of Hossain, Chowdhury \\& Takhar (1995), "
                 "recomputed", y=1.01, fontsize=10)
    fig.tight_layout()
    save(fig, "fig_mp_paper_reproduction")


def fig_profiles(K, Pn):
    """Velocity, temperature and couple stress -- their Figures 3 to 5."""
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.4))
    keys = [k for k in sorted(Pn) if k[0] == 1.0 and k[2] == 1234]
    for i, k in enumerate(keys):
        p = Pn[k]
        if 1.0 not in p["profiles"]:
            continue
        pr = p["profiles"][1.0]
        lab = f"$\\Delta={k[1]:g}$"
        ax[0].plot(p["eta"], pr["fp"], ls=LS[i % 5], color=C[i % 5], lw=1.6,
                   label=lab)
        ax[1].plot(p["eta"], pr["th"], ls=LS[i % 5], color=C[i % 5], lw=1.6,
                   label=lab)
        ax[2].plot(p["eta"], pr["couple"], ls=LS[i % 5], color=C[i % 5],
                   lw=1.6, label=lab)
    ax[0].set_ylabel(r"$f'(\xi,\eta)$"); ax[0].set_title(
        "(a) velocity", fontsize=9)
    ax[1].set_ylabel(r"$\theta(\xi,\eta)$"); ax[1].set_title(
        "(b) temperature", fontsize=9)
    ax[2].set_ylabel(r"$f^2 g'$"); ax[2].set_title(
        "(c) couple stress", fontsize=9)
    for a in ax:
        a.set_xlabel(r"$\eta$"); a.set_xlim(0, 8); a.legend(loc="best")
    fig.suptitle(r"Profiles at $\xi=1$, $\mathrm{Pr}=1$ (PINN); "
                 "Figures 3--5 of the 1995 paper", y=1.04, fontsize=10)
    fig.tight_layout()
    save(fig, "fig_mp_profiles")


def fig_limits():
    ex = M.exact_limits(1.0, quiet=True)
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.6))
    names = ["eq. (24) as printed", "eq. (24) corrected"]
    cols = [C[1], C[2]]

    v = [abs(-ex["printed"]["thp0_xi0"] - ex["printed"]["fpp0_xi0"]),
         abs(-ex["corrected"]["thp0_xi0"] - ex["corrected"]["fpp0_xi0"])]
    v = [max(x, 1e-17) for x in v]
    ax[0].bar([0, 1], v, 0.5, color=cols)
    ax[0].set_yscale("log")
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(names, fontsize=8)
    ax[0].set_ylabel(r"$|\,\theta'(0)+f''(0)\,|$")
    ax[0].set_title(r"(a) $\xi=0$: Reynolds analogy at $\mathrm{Pr}=1$",
                    fontsize=9)
    for i, x in enumerate(v):
        ax[0].text(i, x * 1.6, f"{x:.1e}", ha="center", fontsize=8)

    o = ex["ostrach"]["fpp0"]
    e = [abs(ex["printed"]["fpp0_inf"] / 2 - o) / o * 100,
         max(abs(ex["corrected"]["fpp0_inf"] / 2 - o) / o * 100, 1e-15)]
    ax[1].bar([0, 1], e, 0.5, color=cols)
    ax[1].set_yscale("log")
    ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(names, fontsize=8)
    ax[1].set_ylabel(r"error in $f''(0)/2$  (%)")
    ax[1].set_title(r"(b) $\xi\to\infty$: against Ostrach (1953)", fontsize=9)
    for i, x in enumerate(e):
        ax[1].text(i, x * 1.6, f"{x:.1e}", ha="center", fontsize=8)
    fig.suptitle("Both exact limits select the corrected coefficient",
                 y=1.03, fontsize=10)
    fig.tight_layout()
    save(fig, "fig_mp_eq24_check")


def fig_training(Pn):
    fig, ax = plt.subplots(1, 3, figsize=(13.0, 3.3))
    for i, k in enumerate(sorted(Pn)):
        p = Pn[k]
        lab = f"Pr={k[0]:g}, $\\Delta$={k[1]:g}, seed {k[2]}"
        ha = np.array(p["hist_adam"])
        ax[0].semilogy(np.arange(len(ha)) * 25, ha, lw=1.2,
                       color=C[i % 5], ls=LS[i % 5], label=lab)
        hl = np.array(p["hist_lm"])
        ax[1].semilogy(np.arange(len(hl)), hl, lw=1.2, color=C[i % 5],
                       ls=LS[i % 5], label=lab)
    ax[0].set_xlabel("Adam epoch"); ax[0].set_ylabel("residual MSE")
    ax[0].set_title("(a) Adam warm start", fontsize=9)
    ax[1].set_xlabel("Gauss-Newton iteration"); ax[1].set_ylabel("residual MSE")
    ax[1].set_title("(b) Levenberg-Marquardt polish", fontsize=9)
    ax[1].legend(loc="best", fontsize=6.5)

    seeds = [k for k in sorted(Pn) if k[0] == 1.0 and k[1] == 1.0]
    if len(seeds) > 1:
        xs = np.arange(len(seeds))
        vals = [Pn[k]["fpp0"][int(np.argmin(abs(Pn[k]["xi"] - 1.0)))]
                for k in seeds]
        ax[2].plot(xs, vals, "o", ms=9, color=C_PINN)
        ax[2].set_xticks(xs)
        ax[2].set_xticklabels([str(k[2]) for k in seeds])
        ax[2].set_xlabel("random seed")
        ax[2].set_ylabel(r"$f''(1,0)$")
        ax[2].set_title("(c) seed spread", fontsize=9)
    fig.suptitle("Training the two-dimensional network", y=1.05, fontsize=10)
    fig.tight_layout()
    save(fig, "fig_mp_training")


def fig_field(Pn):
    """The whole (xi, eta) field from one training run -- the thing a
    marching method produces only station by station."""
    key = (1.0, 1.0, 1234)
    if key not in Pn:
        key = sorted(Pn)[0]
    import micropolar_pinn as P
    cfg = P.CFG(Pr=key[0], Delta=key[1], xi_max=5.0, E=12.0)
    p = Pn[key]
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 3.6))
    xs = sorted(p["profiles"])
    for i, x in enumerate(xs):
        pr = p["profiles"][x]
        ax[0].plot(p["eta"], pr["fp"], ls=LS[i % 5], color=C[i % 5], lw=1.6,
                   label=f"$\\xi={x:g}$")
        ax[1].plot(p["eta"], pr["th"], ls=LS[i % 5], color=C[i % 5], lw=1.6,
                   label=f"$\\xi={x:g}$")
    ax[0].set_ylabel(r"$f'(\xi,\eta)$")
    ax[1].set_ylabel(r"$\theta(\xi,\eta)$")
    for a in ax:
        a.set_xlabel(r"$\eta$"); a.set_xlim(0, 8); a.legend(loc="best")
    fig.suptitle(f"Evolution from forced to free convection, "
                 f"$\\mathrm{{Pr}}={key[0]:g}$, $\\Delta={key[1]:g}$ "
                 f"-- all from ONE training run", y=1.04, fontsize=10)
    fig.tight_layout()
    save(fig, "fig_mp_field")


def main():
    K, Pn = load()
    with open(f"{OUT}/tables.txt", "w") as fh, \
            open(f"{OUT}/tables.tex", "w") as tex:
        tables(K, Pn, fh, tex)
    fig_limits()
    fig_paper_reproduction(K)
    fig_validation(K, Pn)
    fig_profiles(K, Pn)
    fig_field(Pn)
    fig_training(Pn)
    print("\nwritten to", OUT)


if __name__ == "__main__":
    main()

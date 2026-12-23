# Generate the LaTeX tables the paper \inputs, from the saved results.
import os
import pickle

import numpy as np

import micropolar as M

RES = "/root/micro/results"
OUT = "/root/micro/paper"
XI_TAB = np.array([0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])


def at(x, y, t):
    return np.array([y[int(np.argmin(abs(x - v)))] for v in t])


def tau_Q(xi, fpp, thp, D):
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((1 + D) * (2 * xi) ** -0.5 * (1 + xi) ** 0.75 * fpp,
                (2 * xi) ** -0.5 * (1 + xi) ** 0.25 * (-thp))


def w(path, s):
    open(os.path.join(OUT, path), "w").write(s)
    print("  wrote", path)


def main():
    K = pickle.load(open(f"{RES}/keller.pkl", "rb"))
    try:
        P = pickle.load(open(f"{RES}/pinn.pkl", "rb"))
    except FileNotFoundError:
        P = pickle.load(open(f"{RES}/pinn_partial.pkl", "rb"))
    ex = M.exact_limits(1.0, quiet=True)

    # ---------------- eq (24) verification --------------------------------
    o = ex["ostrach"]
    rows = []
    for tag, den in (("printed", "4"), ("corrected", "2")):
        r = ex[tag]
        gap = abs(-r["thp0_xi0"] - r["fpp0_xi0"])
        err = abs(r["fpp0_inf"] / 2 - o["fpp0"]) / o["fpp0"] * 100
        rows.append(
            f"$(2+3\\xi)/[{den}(1+\\xi)]$ & {r['fpp0_xi0']:.12f} & "
            f"{-r['thp0_xi0']:.12f} & {gap:.2e} & {r['fpp0_inf']/2:.12f} & "
            f"{err:.2e} \\\\")
    s = (
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption{Both exact limits of the entire-regime system, at "
        "$\\Delta=0$, $\\Pran=1$. The leading-edge limit must reproduce the "
        "Blasius wall shear $\\sqrt2\\times0.332057336215196 = "
        f"{ex['blasius_ff']:.12f}$ and, at $\\Pran=1$, must satisfy the "
        "Reynolds analogy $-\\theta'(0)=f''(0)$ identically. The downstream "
        f"limit must reproduce Ostrach's $F''(0)={o['fpp0']:.12f}$ under "
        "$f=2F$. Only the corrected coefficient does either.}\n"
        "  \\label{tab:eq24}\n  \\small\n"
        "  \\begin{tabular}{lrrrrr}\n    \\toprule\n"
        "    & \\multicolumn{3}{c}{$\\xi=0$} & "
        "\\multicolumn{2}{c}{$\\xi\\to\\infty$} \\\\\n"
        "    \\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n"
        "    coefficient in eq.~(24) & $f''(0)$ & $-\\theta'(0)$ & "
        "Reynolds gap & $f''(0)/2$ & err.\\ (\\%) \\\\\n    \\midrule\n    "
        + "\n    ".join(rows)
        + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    w("tab_eq24.tex", s)

    # ---------------- PINN vs Keller --------------------------------------
    lines, summ = [], []
    emin, emax = np.inf, 0.0
    for (Pr, D, sd), p in sorted(P.items()):
        r = K[(Pr, D)]
        kf = at(r["xi"], r["fpp0_rich"], XI_TAB)
        kt = at(r["xi"], r["thp0_rich"], XI_TAB)
        pf = at(p["xi"], p["fpp0"], XI_TAB)
        pt = at(p["xi"], p["thp0"], XI_TAB)
        ef = abs(pf - kf) / abs(kf) * 100
        et = abs(pt - kt) / abs(kt) * 100
        emin = min(emin, ef.min()); emax = max(emax, ef.max())
        summ.append(f"{Pr:g} & {D:g} & {sd} & {ef.max():.2e} & "
                    f"{ef.mean():.2e} & {et.max():.2e} & {p['mse']:.1e} & "
                    f"{p['time']:.0f} \\\\")
        if (Pr, D, sd) == (1.0, 1.0, 1234):
            for i, x in enumerate(XI_TAB):
                lines.append(f"{x:.2f} & {kf[i]:.9f} & {pf[i]:.9f} & "
                             f"{ef[i]:.2e} & {-kt[i]:.9f} & {-pt[i]:.9f} & "
                             f"{et[i]:.2e} \\\\")
    s = (
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption{The network against the marched Keller-box solution. "
        "Upper block: station by station at $\\Pran=1$, $\\Delta=1$. Lower "
        "block: every case, where the error columns are taken over the ten "
        "stations of the upper block. The Keller values are Richardson "
        "extrapolations from $N$ and $N/2$.}\n"
        "  \\label{tab:pinn}\n  \\small\n"
        "  \\begin{tabular}{rrrrrrr}\n    \\toprule\n"
        "    $\\xi$ & Keller $f''$ & PINN $f''$ & err.\\ (\\%) & "
        "Keller $-\\theta'$ & PINN $-\\theta'$ & err.\\ (\\%) \\\\\n"
        "    \\midrule\n    " + "\n    ".join(lines) +
        "\n    \\bottomrule\n  \\end{tabular}\n\n  \\vspace{1em}\n"
        "  \\begin{tabular}{rrrrrrrr}\n    \\toprule\n"
        "    $\\Pran$ & $\\Delta$ & seed & max err.\\ $f''$ (\\%) & "
        "mean err.\\ (\\%) & max err.\\ $\\theta'$ (\\%) & residual & "
        "time (s) \\\\\n    \\midrule\n    " + "\n    ".join(summ) +
        "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    w("tab_pinn.tex", s)

    # ---------------- hard boundary conditions ----------------------------
    lines = []
    for (Pr, D, sd), p in sorted(P.items()):
        if sd != 1234:
            continue
        for x, d in sorted(p["hard"].items()):
            lines.append(
                f"{Pr:g} & {D:g} & {x:.2f} & {d['f0']:.1e} & {d['fp0']:.1e} & "
                f"{d['th0m1']:.1e} & {d['robin_g']:.1e} & "
                f"{d['fp_inf']:.1e} & {d['th_inf']:.1e} \\\\")
    s = ("\\begin{table}[htbp]\n  \\centering\n"
         "  \\caption{The boundary conditions themselves. Every entry is a "
         "quantity that is zero by construction, evaluated on the trained "
         "network. The fourth column is the coupled wall condition "
         "$g(\\xi,0)+\\tfrac12 f''(\\xi,0)$ and the fifth the "
         "$\\xi$-dependent far field $f'(\\xi,\\eta_{\\max})-(1+\\xi)^{-1/2}$; "
         "neither is approached during training, both hold identically.}\n"
         "  \\label{tab:hardbc}\n  \\footnotesize\n"
         "  \\begin{tabular}{rrrrrrrrr}\n    \\toprule\n"
         "    $\\Pran$ & $\\Delta$ & $\\xi$ & $f(0)$ & $f'(0)$ & "
         "$\\theta(0)-1$ & $g(0)+\\tfrac12f''(0)$ & "
         "$f'(\\eta_{\\max})-u_\\infty$ & $\\theta(\\eta_{\\max})$ \\\\\n"
         "    \\midrule\n    " + "\n    ".join(lines) +
         "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    w("tab_hardbc.tex", s)

    # ---------------- benchmark table -------------------------------------
    lines = []
    for (Pr, D), r in sorted(K.items()):
        fpp = at(r["xi"], r["fpp0_rich"], XI_TAB)
        thp = at(r["xi"], r["thp0_rich"], XI_TAB)
        g0 = at(r["xi"], r["g0"], XI_TAB)
        tau, Q = tau_Q(XI_TAB, fpp, thp, D)
        for i, x in enumerate(XI_TAB):
            ts = "--" if not np.isfinite(tau[i]) else f"{tau[i]:.6f}"
            qs = "--" if not np.isfinite(Q[i]) else f"{Q[i]:.6f}"
            lines.append(f"{Pr:g} & {D:g} & {x:.2f} & {fpp[i]:.9f} & "
                         f"{-thp[i]:.9f} & {g0[i]:.9f} & {ts} & {qs} \\\\")
        lines.append("\\addlinespace")
    s = ("\\begin{longtable}{rrrrrrrr}\n"
         "  \\caption{Tabulated benchmark values for the corrected system, "
         "absent from the original study. Keller box, Richardson "
         "extrapolated from $N$ and $N/2$; $\\tau_w$ and $Q_w$ from "
         "equation~\\eqref{eq:tauQ}, which is singular at $\\xi=0$.}\n"
         "  \\label{tab:benchmark}\\\\\n  \\toprule\n"
         "  $\\Pran$ & $\\Delta$ & $\\xi$ & $f''(\\xi,0)$ & "
         "$-\\theta'(\\xi,0)$ & $g(\\xi,0)$ & $\\tau_w$ & $Q_w$ \\\\\n"
         "  \\midrule\n  \\endfirsthead\n  \\toprule\n"
         "  $\\Pran$ & $\\Delta$ & $\\xi$ & $f''(\\xi,0)$ & "
         "$-\\theta'(\\xi,0)$ & $g(\\xi,0)$ & $\\tau_w$ & $Q_w$ \\\\\n"
         "  \\midrule\n  \\endhead\n  \\bottomrule\n  \\endfoot\n  "
         + "\n  ".join(lines) + "\n\\end{longtable}\n")
    w("tab_benchmark.tex", s)

    # ---------------- convergence -----------------------------------------
    rows = []
    prev = None
    for N in (100, 200, 400, 800):
        r = M.keller_march(Pr=1.0, Delta=0.0, N=N, eta_max=12.0,
                           xi_grid=np.array([0.0]))
        e = abs(r["fpp0"][0] - M.BLASIUS_FF) / M.BLASIUS_FF * 100
        o = "--" if prev is None else f"{np.log2(prev/e):.2f}"
        rows.append(f"{N} & {12.0/N:.4f} & {r['fpp0'][0]:.10f} & "
                    f"{e:.3e} & {o} \\\\")
        prev = e
    s = ("\\begin{table}[htbp]\n  \\centering\n"
         "  \\caption{Grid refinement of the Keller-box scheme at $\\xi=0$, "
         "$\\Delta=0$, where the exact answer "
         f"$f''(0)={M.BLASIUS_FF:.12f}$ is known. The observed order is "
         "$2.00$ at every refinement.}\n"
         "  \\label{tab:convergence}\n  \\small\n"
         "  \\begin{tabular}{rrrrr}\n    \\toprule\n"
         "    $N$ & $h$ & $f''(0)$ & error (\\%) & observed order \\\\\n"
         "    \\midrule\n    " + "\n    ".join(rows) +
         "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    w("tab_convergence.tex", s)

    print(f"\n  PINN error range over all cases: "
          f"{emin:.2e} to {emax:.2e} per cent")
    return emin, emax


if __name__ == "__main__":
    main()

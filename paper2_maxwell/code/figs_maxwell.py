# ===========================================================================
#  Figures and tables for the Maxwell/UCM stretching sheet.
#  Vector PDF for the thesis and the paper, PNG to look at.
# ===========================================================================
import glob
import os
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import methods as M

RES = "/root/allm/mx_results"
OUT = "/root/allm/figs_mx"
os.makedirs(OUT, exist_ok=True)

C = {"bvp": "#0072B2", "shoot": "#7B3294", "keller": "#009E73",
     "fem": "#E69F00", "pinn": "#D55E00", "grey": "#666666",
     "exact": "#000000"}
LS = {"bvp": "-", "shoot": (0, (5, 1)), "keller": "-.", "fem": (0, (1, 1)),
      "pinn": "--", "exact": "-"}
BCOL = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#7B3294"]
BLS = ["-", "--", "-.", (0, (1, 1)), (0, (5, 1, 1, 1))]

plt.rcParams.update({
    "font.size": 9, "axes.grid": True, "grid.alpha": 0.22,
    "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "figure.dpi": 150,
    "legend.frameon": False, "legend.fontsize": 8,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})

BETAS = [0.0, 0.2, 0.4, 0.6, 0.8]


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}.png", dpi=200)
    plt.close(fig)
    print("  wrote", name)


def load():
    K = pickle.load(open(f"{RES}/classical.pkl", "rb"))
    P = {}
    for p in sorted(glob.glob(f"{RES}/pinn_*.pkl")):
        w = pickle.load(open(p, "rb"))
        P[(w["Pr"], w["beta"], w["seed"])] = w
    return K, P


def pct(v, r):
    return abs(v - r) / abs(r) * 100.0


# ---------------------------------------------------------------------------
def fig_exact(K, P):
    """The exact anchor: Crane f''(0) = -1 and the closed-form -theta'(0)."""
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.3))
    t = K["trunc"]
    E = np.array([r["E"] for r in t])
    ef = np.array([abs(r["fpp0"] + 1.0) for r in t])
    th_ex = M.crane_thp0(1.0)
    et = np.array([abs(-r["thp0"] - th_ex) / th_ex for r in t])
    ax[0].semilogy(E, ef, "o-", color=C["bvp"], label=r"$|f''(0)+1|$")
    ax[0].semilogy(E, et, "s--", color=C["fem"],
                   label=r"rel. err. $-\theta'(0)$")
    ax[0].set_xlabel(r"truncation length $E$")
    ax[0].set_ylabel("error against the exact solution")
    ax[0].set_title(r"(a) collocation vs Crane, $\beta=0$, $\Pr=1$",
                    fontsize=9)
    ax[0].legend()

    Pr = np.logspace(-1, 1.2, 200)
    ax[1].loglog(Pr, [M.crane_thp0(p) for p in Pr], "-", color=C["exact"],
                 label=r"exact  $\Pr^{\Pr}e^{-\Pr}/\gamma(\Pr,\Pr)$")
    cp = K.get("crane_pr", [])
    if cp:
        ax[1].loglog([r["Pr"] for r in cp], [r["relerr"] for r in cp],
                     "o-", color=C["bvp"], ms=6,
                     label=r"collocation, $E=\max(30,\,30/\Pr)$")
        ax[1].axhline(1e-13, color=C["grey"], lw=0.6, ls=":")
        ax[1].text(0.12, 1.6e-13, "double precision", fontsize=7,
                   color=C["grey"])
    ax[1].set_xlabel(r"$\Pr$")
    ax[1].set_ylabel(r"rel. err. in $-\theta'(0)$")
    ax[1].set_ylim(1e-16, 1e-11)
    ax[1].set_title(r"(b) against the closed form, two decades of $\Pr$",
                    fontsize=9)
    ax[1].legend(loc="upper right")
    fig.suptitle("The only closed-form anchor in this work", fontsize=9.5)
    save(fig, "fig_mx_exact")


# ---------------------------------------------------------------------------
def fig_profiles(K, P):
    """Velocity and temperature across the beta sweep, PINN vs collocation."""
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.4))
    eta = np.linspace(0, 12, 800)
    for i, b in enumerate(BETAS):
        key = (1.0, b, 1234)
        if key not in P:
            continue
        pr = P[key]["profile"]
        m = pr["eta"] <= 12
        ax[0].plot(pr["eta"][m], pr["f1"][m], color=BCOL[i], ls=BLS[i],
                   lw=1.4, label=r"$\beta=%g$" % b)
        ax[1].plot(pr["eta"][m], pr["th"][m], color=BCOL[i], ls=BLS[i],
                   lw=1.4, label=r"$\beta=%g$" % b)
        ax[2].plot(pr["eta"][m], pr["f"][m], color=BCOL[i], ls=BLS[i],
                   lw=1.4, label=r"$\beta=%g$" % b)
    ax[0].set_xlabel(r"$\eta$"); ax[0].set_ylabel(r"$f'(\eta)$")
    ax[0].set_title("(a) velocity", fontsize=9); ax[0].legend()
    ax[1].set_xlabel(r"$\eta$"); ax[1].set_ylabel(r"$\theta(\eta)$")
    ax[1].set_title(r"(b) temperature, $\Pr=1$", fontsize=9)
    ax[2].set_xlabel(r"$\eta$"); ax[2].set_ylabel(r"$f(\eta)$")
    ax[2].set_title("(c) stream function", fontsize=9)
    fig.suptitle("Elastic stress thins the momentum layer and thickens the "
                 "thermal layer", fontsize=9.5)
    save(fig, "fig_mx_profiles")


# ---------------------------------------------------------------------------
def fig_sweep(K, P):
    """Wall quantities and thickness measures against beta."""
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.4))
    bb = [b for b in BETAS if (b, 1.0) in K]
    fk = [K[(b, 1.0)]["bvp"]["fpp0"] for b in bb]
    tk = [-K[(b, 1.0)]["bvp"]["thp0"] for b in bb]
    ax[0].plot(bb, fk, "o-", color=C["bvp"], label="collocation")
    ax[1].plot(bb, tk, "o-", color=C["bvp"], label="collocation")
    pb = [b for b in bb if (1.0, b, 1234) in P]
    if pb:
        ax[0].plot(pb, [P[(1.0, b, 1234)]["fpp0"] for b in pb], "x",
                   color=C["pinn"], ms=8, label="PINN")
        ax[1].plot(pb, [-P[(1.0, b, 1234)]["thp0"] for b in pb], "x",
                   color=C["pinn"], ms=8, label="PINN")
    ax[0].set_xlabel(r"$\beta$"); ax[0].set_ylabel(r"$f''(0)$")
    ax[0].set_title("(a) wall shear", fontsize=9); ax[0].legend()
    ax[1].set_xlabel(r"$\beta$"); ax[1].set_ylabel(r"$-\theta'(0)$")
    ax[1].set_title(r"(b) wall heat flux, $\Pr=1$", fontsize=9)
    ax[1].legend()

    # thickness measures
    dv = [1.0 / abs(v) for v in fk]                 # momentum: 1/|f''(0)|
    dt = [1.0 / v for v in tk]                      # conduction thermal
    ax[2].plot(bb, dv, "o-", color=C["bvp"], label=r"$1/|f''(0)|$")
    ax[2].plot(bb, dt, "s--", color=C["fem"], label=r"$1/|\theta'(0)|$")
    ax[2].set_xlabel(r"$\beta$"); ax[2].set_ylabel("thickness measure")
    ax[2].set_title("(c) boundary-layer thickness", fontsize=9)
    ax[2].legend()
    fig.suptitle(r"The two layers respond to elasticity in opposite "
                 r"directions", fontsize=9.5)
    save(fig, "fig_mx_sweep")


# ---------------------------------------------------------------------------
def fig_branch(K, P):
    """The inadmissible branch: f' goes negative and returns to zero at E."""
    from scipy.integrate import solve_ivp
    import run_maxwell as R
    sp = R._mk(1.0, 0.8, 20.0)

    def rhs(x, y):
        f, g, F, th, p = y
        return [g, F, sp.Rf(f, g, F, th), p, sp.Rt(f, th, p)]

    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.3))
    for tag, a, b, col, ls in (
            ("physical", -1.196711272977, -0.522284045647, C["bvp"], "-"),
            ("inadmissible", -1.208751160387, -0.493159150699, C["pinn"],
             "--")):
        s = solve_ivp(rhs, (0.0, 20.0), [0.0, 1.0, a, 1.0, b],
                      method="DOP853", rtol=1e-12, atol=1e-14,
                      dense_output=True)
        e = np.linspace(0, 20, 3001)
        y = s.sol(e)
        ax[0].plot(e, y[1], color=col, ls=ls, lw=1.5,
                   label=r"%s, $f''(0)=%.4f$" % (tag, a))
        ax[1].plot(e, y[0], color=col, ls=ls, lw=1.5, label=tag)
    ax[0].axhline(0.0, color=C["grey"], lw=0.6)
    ax[0].set_xlim(0, 12)
    ax[0].set_xlabel(r"$\eta$"); ax[0].set_ylabel(r"$f'(\eta)$")
    ax[0].set_title(r"(a) both satisfy $f'(E)=0$ exactly", fontsize=9)
    ax[0].legend()
    ax[1].set_xlim(0, 12)
    ax[1].set_xlabel(r"$\eta$"); ax[1].set_ylabel(r"$f(\eta)$")
    ax[1].set_title("(b) stream function", fontsize=9)
    ax[1].legend()
    fig.suptitle(r"Two roots of the same shooting problem at $\beta=0.8$; "
                 r"only $f'\geq0$ separates them", fontsize=9.5)
    save(fig, "fig_mx_branch")


# ---------------------------------------------------------------------------
def fig_training(K, P):
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.3))
    key = (1.0, 0.4, 1234)
    if key in P:
        w = P[key]
        ax[0].semilogy(np.arange(len(w["hist_adam"])) * 25, w["hist_adam"],
                       color=C["bvp"], lw=1.3)
        ax[0].set_xlabel("Adam epoch"); ax[0].set_ylabel("mean sq. residual")
        ax[0].set_title("(a) Adam warm start", fontsize=9)
        ax[1].semilogy(w["hist_lm"], color=C["pinn"], lw=1.3)
        ax[1].set_xlabel("LM iteration"); ax[1].set_ylabel("mean sq. residual")
        ax[1].set_title("(b) Gauss--Newton polish", fontsize=9)
    ex = 1.0
    ss, ee, mm = [], [], []
    for (pr, b, sd), w in sorted(P.items()):
        if pr != 1.0 or b != 0.4:
            continue
        ss.append(sd); mm.append(w["mse"])
        ee.append(pct(w["fpp0"], K[(0.4, 1.0)]["bvp"]["fpp0"]))
    if ss:
        ax[2].loglog(mm, ee, "o", color=C["pinn"], ms=7)
        for s, m, e in zip(ss, mm, ee):
            ax[2].annotate(str(s), (m, e), fontsize=7,
                           textcoords="offset points", xytext=(4, 4))
    ax[2].set_xlabel("final residual"); ax[2].set_ylabel(r"error in $f''(0)$ (\%)")
    ax[2].set_title("(c) residual predicts error", fontsize=9)
    fig.suptitle(r"Training, $\beta=0.4$, $\Pr=1$", fontsize=9.5)
    save(fig, "fig_mx_training")


# ---------------------------------------------------------------------------
# TABLES
# ---------------------------------------------------------------------------
def tab(name, s):
    open(f"{OUT}/{name}", "w").write(s)
    print("  wrote", name)


def table_branches():
    """The two-branch structure.

    Superseded (October 2026): the table now reports the width of the
    admissible window of initial slopes instead of a "physical root
    bracketed?" column, which depended on the scan spacing and on an old
    95 % singularity guard.  The corrected table is written by
    ../06_beta_confirmation/make_tabs.py and is already in 03_results/tables.
    """
    print("  tab_mx_branches.tex: kept (window-width version from make_tabs.py)")
    return
    import pickle as _p
    try:
        B = _p.load(open(f"{RES}/branches.pkl", "rb"))
    except FileNotFoundError:
        print("  (branches.pkl absent -- run branch_study.py)")
        return
    rows = []
    for (b, E) in sorted(B):
        d = B[(b, E)]
        ph = d["physical"]
        for r in d["bad"]:
            rows.append(
                "    %.1f & %.0f & %.9f & %.9f & %.2f & %+.3f & %.2f & %s "
                "\\\\" % (b, E, ph["fpp0"], r["fpp0"],
                          abs(r["fpp0"]-ph["fpp0"])/abs(ph["fpp0"])*100,
                          r["min_fp"], r["at_eta"],
                          "yes" if d["phys_bracketed"] else "\\textbf{no}"))
        if not d["bad"]:
            rows.append("    %.1f & %.0f & %.9f & -- & -- & -- & -- & %s \\\\"
                        % (b, E, ph["fpp0"],
                           "yes" if d["phys_bracketed"] else "\\textbf{no}"))
    tab("tab_mx_branches.tex",
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption[The two-branch structure]{Every $(\\beta,E)$ examined "
        "admits \\emph{two} solutions of the problem as posed. Shooting on "
        "$f''(0)$ alone reduces the momentum problem to one scalar equation "
        "$f'(E;a)=0$, which can be scanned exhaustively. The inadmissible "
        "root lets $f'$ reverse in the outer layer and return to zero at the "
        "truncation length; it satisfies every imposed condition to machine "
        "precision. The last column is the mechanism: at larger $\\beta$ the "
        "\\emph{physical} root is not bracketed by a sign change of the miss "
        "function, while the inadmissible one always is --- which is why a "
        "shooting code reaches the wrong branch first.}\n"
        "  \\label{tab:mx-branches}\n  \\footnotesize\n"
        "  \\setlength{\\tabcolsep}{4pt}\n"
        "  \\begin{tabular}{rrrrrrrc}\n    \\toprule\n"
        "    $\\beta$ & $E$ & physical $f''(0)$ & inadmissible $f''(0)$ & "
        "err.\\ (\\%) & $\\min f'$ & at $\\eta$ & phys.\\ bracketed "
        "\\\\\n    \\midrule\n" + "\n".join(rows)
        + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")


def tables(K, P):
    th_ex = M.crane_thp0(1.0)
    table_branches()

    # --- exact anchor / truncation ----------------------------------------
    rows = []
    for r in K["trunc"]:
        rows.append("    %.1f & %.12f & %.2e & %.12f & %.2e \\\\"
                    % (r["E"], r["fpp0"], abs(r["fpp0"] + 1.0),
                       -r["thp0"], abs(-r["thp0"] - th_ex) / th_ex))
    tab("tab_mx_exact.tex",
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption[Collocation against the exact Crane solution]{The "
        "collocation solver against the exact solution at $\\beta=0$, "
        "$\\Pran=1$. Crane's $f=1-e^{-\\eta}$ gives $f''(0)=-1$ with no "
        "numerical content, and the energy equation then integrates to "
        "$-\\theta'(0)=\\Pran^{\\Pran}e^{-\\Pran}/\\gamma(\\Pran,\\Pran) = "
        "%.12f$. This is the only closed-form anchor in this work; "
        "elsewhere the reference is itself a numerical solution.}\n"
        "  \\label{tab:mx-exact}\n  \\footnotesize\n"
        "  \\begin{tabular}{rrrrr}\n    \\toprule\n"
        "    $E$ & $f''(0)$ & $|f''(0)+1|$ & $-\\theta'(0)$ & rel.\\ err.\\ "
        "\\\\\n    \\midrule\n" % th_ex
        + "\n".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n"
        "\\end{table}\n")

    # --- the closed form across Prandtl number -----------------------------
    cp = K.get("crane_pr", [])
    if cp:
        rows = ["    %g & %.0f & %.14f & %.14f & %.2e \\\\"
                % (r["Pr"], r["E"], r["exact"], r["bvp"], r["relerr"])
                for r in cp]
        tab("tab_mx_crane_pr.tex",
            "\\begin{table}[htbp]\n  \\centering\n"
            "  \\caption[The closed-form anchor across Prandtl number]{The "
            "collocation solver against the closed form "
            "$-\\theta'(0)=\\Pran^{\\Pran}e^{-\\Pran}/"
            "\\gamma(\\Pran,\\Pran)$ over two decades of Prandtl "
            "number at $\\beta=0$. The thermal tail decays like "
            "$e^{-\\Pran f_\\infty\\eta}$, so the truncation length must "
            "grow as $1/\\Pran$; with $E=\\max(30,30/\\Pran)$ every case "
            "reaches double precision. At a fixed $E=30$ the $\\Pran=0.1$ "
            "case is in error by $5.3\\times10^{-2}$, which is a statement "
            "about the domain and not about the solver.}\n"
            "  \\label{tab:mx-crane-pr}\n  \\footnotesize\n"
            "  \\begin{tabular}{rrrrr}\n    \\toprule\n"
            "    $\\Pran$ & $E$ & exact $-\\theta'(0)$ & collocation & "
            "rel.\\ err.\\ \\\\\n    \\midrule\n"
            + "\n".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n"
            "\\end{table}\n")

    # --- wall values, every method, every beta -----------------------------
    rows = []
    for b in BETAS:
        if (b, 1.0) not in K:
            continue
        r = K[(b, 1.0)]
        ref = r["bvp"]["fpp0"]
        reft = r["bvp"]["thp0"]
        for nm, lab in (("bvp", "Collocation"), ("shoot", "Shooting"),
                        ("keller", "Keller box, $N=4000$"),
                        ("fem", "$P_2$ Galerkin, $N_e=800$")):
            rows.append("    %s & %s & %.10f & %.2e & %.10f & %.2e & %.2f "
                        "\\\\" % ("%.1f" % b if nm == "bvp" else "", lab,
                                  r[nm]["fpp0"], pct(r[nm]["fpp0"], ref),
                                  -r[nm]["thp0"], pct(r[nm]["thp0"], reft),
                                  r[nm]["time"]))
        k = (1.0, b, 1234)
        if k in P:
            rows.append("    & PINN (hard BC + GN) & %.10f & %.2e & %.10f & "
                        "%.2e & %.0f \\\\"
                        % (P[k]["fpp0"], pct(P[k]["fpp0"], ref),
                           -P[k]["thp0"], pct(P[k]["thp0"], reft),
                           P[k]["time"]))
        rows.append("    \\addlinespace")
    tab("tab_mx_wall.tex",
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption[Wall values across the Deborah sweep]{Wall values "
        "across the Deborah-number sweep at $\\Pran=1$, every method. "
        "Percentages are relative to the collocation solution, which at "
        "$\\beta=0$ reproduces the exact answer to $3.8\\times10^{-10}$.}\n"
        "  \\label{tab:mx-wall}\n  \\footnotesize\n"
        "  \\setlength{\\tabcolsep}{4pt}\n"
        "  \\begin{tabular}{llrrrrr}\n    \\toprule\n"
        "    $\\beta$ & method & $f''(0)$ & err.\\ (\\%) & $-\\theta'(0)$ & "
        "err.\\ (\\%) & time (s) \\\\\n    \\midrule\n"
        + "\n".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n"
        "\\end{table}\n")

    # --- order of accuracy -------------------------------------------------
    rows = []
    cv = K["conv"]
    ref = cv["ref"]["fpp0"]
    for meth, lab, kk in (("keller", "Keller box", "N"),
                          ("fem", "$P_2$ Galerkin", "Ne")):
        prev = None
        for i, s in enumerate(cv[meth]):
            e = pct(s["fpp0"], ref)
            o = "--" if prev is None else "%.2f" % np.log2(prev / e)
            rows.append("    %s & %d & %d & %.10f & %.3e & %s \\\\"
                        % (lab if i == 0 else "", s[kk], s["dof"],
                           s["fpp0"], e, o))
            prev = e
        rows.append("    \\addlinespace")
    tab("tab_mx_order.tex",
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption[Mesh refinement, Maxwell sheet]{Mesh refinement at "
        "$\\beta=0.4$, $\\Pran=1$, against the collocation reference.}\n"
        "  \\label{tab:mx-order}\n  \\footnotesize\n"
        "  \\begin{tabular}{lrrrrr}\n    \\toprule\n"
        "    method & $N$ & dof & $f''(0)$ & err.\\ (\\%) & order \\\\\n"
        "    \\midrule\n" + "\n".join(rows)
        + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")

    # --- PINN cases and hard BCs ------------------------------------------
    rows = []
    for (pr, b, sd), w in sorted(P.items()):
        if (b, pr) not in K:
            continue
        ref = K[(b, pr)]["bvp"]["fpp0"]; reft = K[(b, pr)]["bvp"]["thp0"]
        rows.append("    %g & %g & %d & %.2e & %.2e & %.1e & %.0f \\\\"
                    % (pr, b, sd, pct(w["fpp0"], ref), pct(w["thp0"], reft),
                       w["mse"], w["time"]))
    tab("tab_mx_pinn.tex",
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption[Network cases, Maxwell sheet]{Every network case "
        "against the collocation reference. Three seeds at "
        "$\\beta=0.4$ show the spread; one run is not a measurement.}\n"
        "  \\label{tab:mx-pinn}\n  \\footnotesize\n"
        "  \\begin{tabular}{rrrrrrr}\n    \\toprule\n"
        "    $\\Pran$ & $\\beta$ & seed & err.\\ $f''(0)$ (\\%) & "
        "err.\\ $\\theta'(0)$ (\\%) & residual & time (s) \\\\\n"
        "    \\midrule\n" + "\n".join(rows)
        + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")

    rows = []
    for (pr, b, sd), w in sorted(P.items()):
        if sd != 1234:
            continue
        rows.append("    %g & %g & %.1e & %.1e & %.1e & %.1e & %.1e \\\\"
                    % (pr, b, w["f0"], w["fp0"], w["th0"], w["fp_inf"],
                       w["th_inf"]))
    tab("tab_mx_hardbc.tex",
        "\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption[Boundary residuals, Maxwell sheet]{The boundary "
        "conditions themselves. Every entry is zero by construction for any "
        "set of weights, including the stretching-sheet condition "
        "$f'(0)=1$, which the Crane prior carries exactly.}\n"
        "  \\label{tab:mx-hardbc}\n  \\footnotesize\n"
        "  \\begin{tabular}{rrrrrrr}\n    \\toprule\n"
        "    $\\Pran$ & $\\beta$ & $f(0)$ & $f'(0)-1$ & $\\theta(0)-1$ & "
        "$f'(E)$ & $\\theta(E)$ \\\\\n    \\midrule\n"
        + "\n".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n"
        "\\end{table}\n")


def macros(K, P):
    """In-text numbers as macros, so the prose cannot drift from the data."""
    if not P:
        return
    keys = [(b, 1.0, 1234) for b in BETAS if (1.0, b, 1234) in P]
    if not keys:
        return
    ef, et = [], []
    for b, pr, sd in keys:
        r = K[(b, pr)]["bvp"]
        w = P[(pr, b, sd)]
        ef.append(pct(w["fpp0"], r["fpp0"]))
        et.append(pct(w["thp0"], r["thp0"]))
    th_ex = M.crane_thp0(1.0)
    w0 = P.get((1.0, 0.0, 1234))
    m = []
    m.append("\\newcommand{\\MxErrLo}{%.1e}" % min(ef))
    m.append("\\newcommand{\\MxErrHi}{%.1e}" % max(ef))
    m.append("\\newcommand{\\MxErrThLo}{%.1e}" % min(et))
    m.append("\\newcommand{\\MxErrThHi}{%.1e}" % max(et))
    m.append("\\newcommand{\\MxRatio}{%.0f}"
             % (sum(et) / sum(ef)))
    if w0:
        m.append("\\newcommand{\\MxExactF}{%.1e}"
                 % (abs(w0["fpp0"] + 1.0) * 100))
        m.append("\\newcommand{\\MxExactT}{%.1e}"
                 % (abs(-w0["thp0"] - th_ex) / th_ex * 100))
        m.append("\\newcommand{\\MxParams}{%d}" % w0["params"])
        m.append("\\newcommand{\\MxTime}{%.0f}" % w0["time"])
    tab("mx_macros.tex", "\n".join(m) + "\n")


if __name__ == "__main__":
    K, P = load()
    print("classical keys:", [k for k in K if isinstance(k, tuple)])
    print("pinn cases:", sorted(P.keys()))
    fig_exact(K, P)
    fig_branch(K, P)
    if P:
        fig_profiles(K, P)
        fig_sweep(K, P)
        fig_training(K, P)
    tables(K, P)
    macros(K, P)

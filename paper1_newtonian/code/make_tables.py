#!/usr/bin/env python3
"""Generate every LaTeX table in the Newtonian paper from results.pkl.

No number in the manuscript is typed by hand: the tables are \\input, and the
few figures quoted in the running text are emitted here as \\newcommand
macros so that the prose cannot drift from the data either.
"""
import os
import pickle

import numpy as np

RES = "/root/allm/results.pkl"
OUT = os.path.dirname(os.path.abspath(__file__))

EXACT = {"forced": 0.332057336215196}
REGIMES = ["forced", "natural", "mixed"]
TITLE = {"forced": "Forced convection (Blasius), $\\Pran=1$",
         "natural": "Natural convection (Ostrach), $\\Pran=1$",
         "mixed": "Mixed convection (Makinde), "
                  "$\\Pran=0.72$, $\\Ri=0.1$, $\\Bi=0.1$"}
SHORT = {"forced": "fc", "natural": "nc", "mixed": "mc"}


def esc(s):
    return (s.replace("_", "\\_").replace("&", "\\&")
             .replace("Toepfer", "T\\\"opfer").replace("Pade", "Pad\\'e")
             .replace("Gauss-Newton", "Gauss--Newton")
             .replace("DTM-", "DTM--"))


def pct(v, r):
    return abs(v - r) / abs(r) * 100.0


def sci(x):
    """1.4e-14 -> $1.4\\times10^{-14}$, so captions typeset properly."""
    m, e = ("%.1e" % x).split("e")
    return "$%s\\times10^{%d}$" % (m, int(e))


def w(name, s):
    open(os.path.join(OUT, name), "w").write(s)
    print("  wrote", name)


def ref_of(k, D):
    if k in EXACT:
        return EXACT[k], -EXACT[k]
    return D["gold"]["fpp0"], D["gold"]["thp0"]


# ---------------------------------------------------------------------------
def table_wall(R):
    blocks = []
    for k in REGIMES:
        D = R[k]
        rf, rt = ref_of(k, D)
        lines = []
        for r in D["rows"]:
            tv = r.get("time")
            t = ("--" if tv is None or not np.isfinite(tv)
                 else "%.2f" % tv)
            lines.append(
                "    %s & %.9f & %.2e & %.9f & %.2e & %s \\\\"
                % (esc(r.get("label", r["method"])), r["fpp0"],
                   pct(r["fpp0"], rf),
                   -r["thp0"], pct(r["thp0"], rt), t))
        g = D["gold"]
        note = ("The reference is the high-precision value "
                "$f''(0)=0.332057336215196$ of Boyd (1999)."
                if k in EXACT else
                "The reference is the collocation solution; the shooting "
                "solution agrees with it to %s and enlarging the truncation "
                "length by four moves it by %s."
                % (sci(g["agree_shoot"]), sci(g["agree_domain"])))
        blocks.append(
            "\\begin{table}[htbp]\n  \\centering\n"
            "  \\caption{Wall values, %s. %s}\n"
            "  \\label{tab:wall-%s}\n  \\footnotesize\n"
            "  \\setlength{\\tabcolsep}{4pt}\n"
            "  \\begin{tabular}{lrrrrr}\n    \\toprule\n"
            "    Method & $f''(0)$ & err.\\ (\\%%) & $-\\theta'(0)$ & "
            "err.\\ (\\%%) & time (s) \\\\\n    \\midrule\n"
            % (TITLE[k].replace("$\\Pran", "$\\mathrm{Pr}")
               .replace("\\Ri", "\\mathrm{Ri}").replace("\\Bi", "\\mathrm{Bi}"),
               note, SHORT[k])
            + "\n".join(lines)
            + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    w("tab_wall.tex", "\n".join(blocks))


# ---------------------------------------------------------------------------
def table_order(R):
    rows = []
    for k in REGIMES:
        D = R[k]
        rf, _ = ref_of(k, D)
        for meth, lab in (("keller", "Keller box"), ("fem", "$P_2$ Galerkin")):
            seq = D["refine"][meth]
            prev = None
            for i, row in enumerate(seq):
                n, fpp0, _thp0, _t, dof = row
                e = pct(fpp0, rf)
                o = ("--" if prev is None or e <= 0 or prev <= 0
                     else "%.2f" % (np.log2(prev / e)))
                rows.append("    %s & %s & %d & %d & %.10f & %.3e & %s \\\\"
                            % (SHORT[k] if i == 0 and meth == "keller" else "",
                               lab if i == 0 else "", n, dof, fpp0, e, o))
                prev = e
            rows.append("    \\addlinespace")
    w("tab_order.tex",
      "\\begin{table}[htbp]\n  \\centering\n"
      "  \\caption{Mesh refinement and observed order of accuracy in "
      "$f''(0)$, all three regimes. The Keller box attains its design order "
      "$2$ everywhere. The $P_2$ element attains $3$ on the Blasius layer "
      "and drops to $2$ once a quadratic term enters the momentum "
      "equation.}\n"
      "  \\label{tab:order}\n  \\footnotesize\n"
      "  \\setlength{\\tabcolsep}{4pt}\n"
      "  \\begin{tabular}{llrrrrr}\n    \\toprule\n"
      "    regime & method & $N$ & dof & $f''(0)$ & err.\\ (\\%) & order "
      "\\\\\n    \\midrule\n" + "\n".join(rows)
      + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")


# ---------------------------------------------------------------------------
def table_seeds(R):
    rows = []
    for k in REGIMES:
        D = R[k]
        rf, _ = ref_of(k, D)
        for i, p in enumerate(D["pinn_runs"]):
            rows.append("    %s & %d & %.10f & %.3e & %.2e & %.0f \\\\"
                        % (SHORT[k] if i == 0 else "", p["seed"], p["fpp0"],
                           pct(p["fpp0"], rf), p["mse"], p["time"]))
        v = [p["fpp0"] for p in D["pinn_runs"]]
        best = min(D["pinn_runs"], key=lambda p: p["mse"])
        rows.append("    & mean & %.10f & %.3e & spread %s & \\\\"
                    % (np.mean(v), pct(np.mean(v), rf),
                       sci(max(v) - min(v))))
        rows.append("    & best res. & %.10f & %.3e & %.2e & \\\\"
                    % (best["fpp0"], pct(best["fpp0"], rf), best["mse"]))
        rows.append("    \\addlinespace")
    w("tab_seeds.tex",
      "\\begin{table}[htbp]\n  \\centering\n"
      "  \\caption{Seed-to-seed variation of the network. One training run "
      "is not a measurement; the spread is reported so that the accuracy "
      "claims can be read as measurements rather than as best cases. The "
      "final residual, which is computable without knowing the answer, "
      "selects a good run.}\n"
      "  \\label{tab:seeds}\n  \\footnotesize\n"
      "  \\begin{tabular}{llrrrr}\n    \\toprule\n"
      "    regime & seed & $f''(0)$ & err.\\ (\\%) & residual & time (s) "
      "\\\\\n    \\midrule\n" + "\n".join(rows)
      + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")


# ---------------------------------------------------------------------------
def table_hardbc(R):
    keys = [("f0", "$f(0)$"), ("fp0", "$f'(0)$"),
            ("th0", "$\\theta(0)-1$"), ("fp_inf", "$f'(E)-f'_\\infty$"),
            ("th_inf", "$\\theta(E)$"), ("robin", "Robin defect")]
    rows = []
    for k in REGIMES:
        c = R[k]["wall_checks"]
        cells = []
        for kk, _ in keys:
            cells.append("--" if kk not in c else "%.1e" % c[kk])
        rows.append("    %s & %s \\\\" % (SHORT[k], " & ".join(cells)))
    w("tab_hardbc.tex",
      "\\begin{table}[htbp]\n  \\centering\n"
      "  \\caption{The boundary conditions themselves, evaluated on the "
      "trained networks. Every entry is a quantity that is zero by "
      "construction for any set of weights. They are not approached during "
      "training; they hold identically, as algebra.}\n"
      "  \\label{tab:hardbc}\n  \\footnotesize\n"
      "  \\begin{tabular}{lrrrrrr}\n    \\toprule\n    regime & "
      + " & ".join(t for _, t in keys)
      + " \\\\\n    \\midrule\n" + "\n".join(rows)
      + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")


# ---------------------------------------------------------------------------
def macros(R):
    """Numbers quoted in the running text, as macros, so prose cannot drift."""
    m = []
    for k in REGIMES:
        D = R[k]
        rf, rt = ref_of(k, D)
        best = min(D["pinn_runs"], key=lambda p: p["mse"])
        mant, ex = ("%.1e" % pct(best["fpp0"], rf)).split("e")
        m.append("\\newcommand{\\Err%s}{%s\\times10^{%d}}"
                 % (k.capitalize(), mant, int(ex)))
        m.append("\\newcommand{\\Time%s}{%.0f}" % (k.capitalize(),
                                                   best["time"]))
    P = R["forced"]["pinn_runs"][0]["params"]
    m.append("\\newcommand{\\Nparams}{%d}" % P)
    kel = R["forced"]["refine"]["keller"][-1]
    m.append("\\newcommand{\\KellerDof}{%d}" % kel[4])
    m.append("\\newcommand{\\KellerN}{%d}" % kel[0])
    for k in REGIMES:
        t = [r for r in R[k]["rows"]
             if "Collocation" in r.get("label", r["method"])][0]["time"]
        m.append("\\newcommand{\\TimeBvp%s}{%.2f}" % (k.capitalize(), t))
    w("macros.tex", "\n".join(m) + "\n")


if __name__ == "__main__":
    R = pickle.load(open(RES, "rb"))
    table_wall(R)
    table_order(R)
    table_seeds(R)
    table_hardbc(R)
    macros(R)

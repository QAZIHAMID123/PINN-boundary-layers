"""Tables and in-text macros for the December 2026 additions to Paper 1.
Reads shooting_roots.pkl, xtfc.pkl, xtfc_noguard.pkl, seeds/*.pkl, baseline.pkl,
inverse.pkl and ../ablation/res/*.pkl; writes tab_shoot.tex, tab_xtfc.tex,
tab_seeds10.tex, tab_baseline.tex, tab_inverse.tex and extra_macros.tex."""
import os, glob, pickle, numpy as np
REF = dict(forced=0.332057336215196, natural=0.6421881397, mixed=0.3688155398)
NAME = dict(forced="forced", natural="natural", mixed="mixed")
M = {}
def tex(x):
    m, e = ("%.1e" % x).split("e"); return "%s\\times10^{%d}" % (m, int(e))
def ex(x): return "$%s$" % tex(x)

# ---- spurious roots of the shooting problem (natural convection) -------------
if os.path.exists("shooting_roots.pkl"):
    S = pickle.load(open("shooting_roots.pkl", "rb"))
    L = [r"""\begin{table}[htbp]
  \centering
  \caption{Roots of the classical shooting problem for free convection, found by Newton's
  method from a grid of 48 starting points for $(f''(0),\theta'(0))$. The physical root has
  $f'\ge0$; every other root has reversed flow ($\min f'<0$) and satisfies the far-field
  conditions $f'(E)=\theta(E)=0$ to $10^{-9}$ or better.}
  \label{tab:shoot}
  \footnotesize
  \begin{tabular}{rrrrrr}
    \toprule
    $\Pran$ & $E$ & physical $f''(0)$ & spurious $f''(0)$ & error (\%) & $\min f'$ \\
    \midrule"""]
    nsp, ncase, errs = 0, 0, []
    for (Pr, E), R in sorted(S.items()):
        ncase += 1
        phys = [r for r in R if r[2] > -1e-9]; spur = [r for r in R if r[2] <= -1e-9]
        pv = phys[0][0] if phys else float("nan")
        if spur: nsp += 1
        if not spur:
            L.append("    %g & %g & %.6f & -- & -- & -- \\\\" % (Pr, E, pv))
        for j, r in enumerate(spur):
            e = abs(r[0] - pv)/pv*100; errs.append(e)
            L.append("    %s & %s & %s & %.6f & %.2f & %.3f \\\\" % (("%g" % Pr) if j == 0 else "", ("%g" % E) if j == 0 else "",
                     ("%.6f" % pv) if j == 0 else "", r[0], e, r[2]))
    L.append(r"""    \bottomrule
  \end{tabular}
\end{table}""")
    open("tab_shoot.tex", "w").write("\n".join(L) + "\n")
    M.update(ShootCases=str(ncase), ShootSpur=str(nsp), ShootErrLo="%.2f" % min(errs), ShootErrHi="%.1f" % max(errs))

# ---- X-TFC ---------------------------------------------------------------------
if os.path.exists("xtfc.pkl"):
    X = pickle.load(open("xtfc.pkl", "rb"))
    L = [r"""\begin{table}[htbp]
  \centering
  \caption{An X-TFC-type solver: the same constrained expressions as the network, with the
  deep network replaced by $L$ random tanh features whose input weights are fixed; only the
  $2(L+1)$ output weights are solved for, by Levenberg--Marquardt (300 iterations). Errors in
  $f''(0)$ and $\theta'(0)$, median (min--max) over three random feature sets; time is the
  median wall time on two cores shared with other jobs.}
  \label{tab:xtfc}
  \footnotesize
  \begin{tabular}{lrrrr}
    \toprule
    regime & $L$ & err.\ $f''(0)$ (\%) & err.\ $\theta'(0)$ (\%) & time (s) \\
    \midrule"""]
    for key in ("forced", "natural", "mixed"):
        for Lf in (50, 100, 200):
            r = [w for w in X if w["key"] == key and w["L"] == Lf]
            e = sorted(w["err"] for w in r); et = sorted(w["errt"] for w in r); t = np.median([w["time"] for w in r])
            L.append("    %s & %d & %s (%s--%s) & %s & %.0f \\\\" % (NAME[key] if Lf == 50 else "", Lf, ex(e[1]), ex(e[0]), ex(e[2]), ex(et[1]), t))
        if key != "mixed": L.append("    \\addlinespace")
    L.append(r"""    \bottomrule
  \end{tabular}
\end{table}""")
    open("tab_xtfc.tex", "w").write("\n".join(L) + "\n")
    r200 = [w for w in X if w["L"] == 200]
    M.update(XtfcErrLo=tex(min(w["err"] for w in r200)), XtfcErrHi=tex(max(w["err"] for w in r200)),
             XtfcTime="%.0f" % np.median([w["time"] for w in r200]),
             XtfcTimeHundred="%.0f" % np.median([w["time"] for w in X if w["L"] == 100]))
if os.path.exists("xtfc_noguard.pkl"):
    N = pickle.load(open("xtfc_noguard.pkl", "rb"))
    M.update(XtfcNgErrHi=tex(max(w["err"] for w in N)))

# ---- ten seeds -----------------------------------------------------------------
paper_seeds = {  # the three seeds of the October tables (tab_seeds.tex)
    "forced": [(1234, 0.3320574005, 3.58e-11), (7, 0.3320568146, 2.33e-11), (99, 0.3320573006, 4.92e-12)],
    "natural": [(1234, 0.6421890232, 6.14e-11), (7, 0.6421882400, 1.76e-10), (99, 0.6421868504, 4.33e-11)],
    "mixed": [(1234, 0.3688155953, 1.02e-11), (7, 0.3688159983, 2.78e-11), (99, 0.3688152993, 4.65e-11)]}
rows = {k: [dict(seed=s, fpp0=v, mse=m) for s, v, m in paper_seeds[k]] for k in REF}
for p in glob.glob("seeds/*.pkl"):
    w = pickle.load(open(p, "rb")); rows[w["key"]].append(dict(seed=w["seed"], fpp0=w["fpp0"], mse=w["mse"]))
L = [r"""\begin{table}[htbp]
  \centering
  \caption{Ten training runs per regime (seeds 1--8, 99 and 1234), identical settings.
  Errors in $f''(0)$; ``failed'' counts runs whose Levenberg--Marquardt phase stopped with
  a residual above $10^{-9}$. $\rho$ is Spearman's rank correlation between final residual
  and error over the runs that did not fail.}
  \label{tab:seeds10}
  \footnotesize
  \begin{tabular}{lrrrrrr}
    \toprule
    regime & runs & median err.\ (\%) & best & worst & failed & $\rho$ \\
    \midrule"""]
def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return np.corrcoef(ra, rb)[0, 1]
allok = []
for key in ("forced", "natural", "mixed"):
    R = rows[key]; e = np.array([abs(r["fpp0"] - REF[key])/REF[key]*100 for r in R]); m = np.array([r["mse"] for r in R])
    ok = m < 1e-9; rho = spearman(m[ok], e[ok]) if ok.sum() > 2 else float("nan")
    L.append("    %s & %d & %s & %s & %s & %d & %.2f \\\\" % (NAME[key], len(R), ex(np.median(e)), ex(e.min()), ex(e.max()), (~ok).sum(), rho))
    M["SeedMed" + key.capitalize()] = tex(np.median(e[ok])); M["SeedRuns" + key.capitalize()] = str(len(R))
    M["SeedFail" + key.capitalize()] = str(int((~ok).sum())); M["SeedRho" + key.capitalize()] = "%.2f" % rho
    if (~ok).any(): M["SeedFailErr" + key.capitalize()] = tex(e[~ok].max())
    allok += list(e[ok])
L.append(r"""    \bottomrule
  \end{tabular}
\end{table}""")
open("tab_seeds10.tex", "w").write("\n".join(L) + "\n")
M["SeedAllLo"] = tex(min(allok)); M["SeedAllHi"] = tex(max(allok))

# ---- typical baseline ----------------------------------------------------------
if os.path.exists("baseline.pkl"):
    B = pickle.load(open("baseline.pkl", "rb"))
    L = [r"""\begin{table}[htbp]
  \centering
  \caption{A typical physics-informed network with the same 1186 weights: raw coordinate
  input, $f$ and $\theta$ as direct outputs, every boundary condition as a penalty of weight
  one, no prior and no admissibility term; Adam (5000 steps) then L-BFGS (up to 2000
  iterations). Error in $f''(0)$, largest boundary-condition violation, and $\min f'$.}
  \label{tab:baseline}
  \footnotesize
  \begin{tabular}{lrrrrr}
    \toprule
    regime & seed & $f''(0)$ & err.\ (\%) & max.\ BC violation & $\min f'$ \\
    \midrule"""]
    for w in B:
        L.append("    %s & %d & %.8f & %s & %s & %.1e \\\\" % (NAME[w["key"]], w["seed"], w["fpp0"], ex(w["err"]),
                 ex(max(abs(v) for v in w["bc"])), w["min_fp"]))
    L.append(r"""    \bottomrule
  \end{tabular}
\end{table}""")
    open("tab_baseline.tex", "w").write("\n".join(L) + "\n")
    M.update(BaseErrLo=tex(min(w["err"] for w in B)), BaseErrHi=tex(max(w["err"] for w in B)),
             BaseBcHi=tex(max(max(abs(v) for v in w["bc"]) for w in B)),
             BaseTime="%.0f" % np.median([w["time"] for w in B]))

# ---- inverse problem -------------------------------------------------------------
if os.path.exists("inverse.pkl"):
    I = pickle.load(open("inverse.pkl", "rb"))
    L = [r"""\begin{table}[htbp]
  \centering
  \caption{Inverse problem: Richardson and Biot numbers recovered from eight velocity and
  eight temperature values in the mixed-convection layer (true values $\Ri=\Bi=0.1$; start
  $0.3$). Noise is Gaussian, relative to each value. Network: the paper's construction with
  $\Ri$ and $\Bi$ as two extra unknowns, one training run. Classical: nonlinear least squares
  over $(\Ri,\Bi)$ with a collocation solve in every evaluation.}
  \label{tab:inverse}
  \footnotesize
  \begin{tabular}{rrrrrrrr}
    \toprule
    noise & sample & \multicolumn{3}{c}{network} & \multicolumn{3}{c}{classical} \\
    \cmidrule(lr){3-5}\cmidrule(lr){6-8}
     & & $\Ri$ & $\Bi$ & time (s) & $\Ri$ & $\Bi$ & time (s) \\
    \midrule"""]
    for c in I:
        n, cl = c["network"], c["classical"]
        L.append("    %g\\,\\%% & %d & %.5f & %.5f & %.0f & %.5f & %.5f & %.1f \\\\" % (c["noise"]*100, c["seed"], n["Ri"], n["Bi"], n["time"], cl["Ri"], cl["Bi"], cl["time"]))
    L.append(r"""    \bottomrule
  \end{tabular}
\end{table}""")
    open("tab_inverse.tex", "w").write("\n".join(L) + "\n")
    c0 = [c for c in I if c["noise"] == 0][0]
    M.update(InvRiErr=tex(abs(c0["network"]["Ri"] - 0.1)/0.1*100), InvBiErr=tex(abs(c0["network"]["Bi"] - 0.1)/0.1*100),
             InvNetTime="%.0f" % np.median([c["network"]["time"] for c in I]),
             InvClTime="%.1f" % np.median([c["classical"]["time"] for c in I]),
             InvNoisyDev="%.1f" % max(max(abs(c["network"]["Ri"] - c["classical"]["Ri"]), abs(c["network"]["Bi"] - c["classical"]["Bi"]))/0.1*100 for c in I if c["noise"] > 0))

with open("extra_macros.tex", "w") as fh:
    for k, v in M.items(): fh.write("\\newcommand{\\%s}{%s}\n" % (k, v))
for k, v in M.items(): print(k, v)

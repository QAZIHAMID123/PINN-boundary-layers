"""Tables for 'the network beyond beta = 1' and the corrected Table 9 thermal column.
Reads results/*.pkl (network runs, run_beyond.py) and refs.pkl (collocation, refs.py)."""
import pickle, glob, numpy as np
R = pickle.load(open("refs.pkl", "rb"))
paper_crane = {0.4: (4.35e-04, 9.05e-03), 0.8: (1.38e-03, 5.95e-02)}   # Table 7 (Crane prior)
rows = {}
for p in glob.glob("results/*.pkl"):
    w = pickle.load(open(p, "rb")); E = int(w["E"])
    rows[(w["beta"], w["kind"], E)] = w

def e(x): return "%.1e" % x
def tex_e(x):
    if x >= 1: return "%.0f" % x
    m, ex = ("%.1e" % x).split("e"); return "%s\\times10^{%d}" % (m, int(ex))

L = []
L.append(r"""\begin{table}[htbp]
  \centering
  \caption[The network beyond $\beta=1$]{The network beyond $\beta=1$, $\Pran=1$,
  one seed (1234), the same architecture, optimiser and budget as
  \cref{tab:mx-pinn}. \emph{Scaled prior}: \cref{eq:scaledprior} with
  $s=\sqrt{1+\beta}$. \emph{Crane prior}: \cref{eq:ansatz} unchanged. Errors are
  against collocation on the same domain. The last two columns are the two
  admissibility checks of \cref{sec:beyond}, evaluated on 4001 points.}
  \label{tab:mx-pinn-beyond}
  \footnotesize
  \setlength{\tabcolsep}{3.5pt}
  \begin{tabular}{rlrrrrrrr}
    \toprule
    $\beta$ & prior & $E$ & network $f''(0)$ & err.\ (\%) & err.\ $\theta'(0)$ (\%) &
    residual & $\min f'$ & $\min(1-\beta f^{2})$ \\
    \midrule""")
order = sorted(rows, key=lambda k: (k[1] != 's', k[0], k[2]))
ERR = {}
for i, k in enumerate(order):
    if i > 0 and k[1] == 'c' and order[i-1][1] == 's':
        L.append("    \\midrule")
    beta, kind, E = k; w = rows[k]
    fr, tr, _ = R[(round(beta, 2), E)]
    ef = abs(w["fpp0"] - fr) / abs(fr) * 100; et = abs(-w["thp0"] - tr) / tr * 100
    ERR[k] = (ef, et)
    L.append("    %g & %s & %d & %.10f & %s & %s & %s & %s & %.4f \\\\"
             % (beta, "scaled" if kind == 's' else "Crane", E, w["fpp0"], e(ef), e(et),
                e(w["mse"]), e(w["min_f1"]), w["min_D"]))
    print(k, "err f %.2e th %.2e  mse %.1e minf1 %.1e minD %.4f  t=%.0f" % (ef, et, w["mse"], w["min_f1"], w["min_D"], w["time"]))
L.append(r"""    \bottomrule
  \end{tabular}
\end{table}""")
open("tab_mx_pinn_beyond.tex", "w").write("\n".join(L) + "\n")
# in-text numbers, so that none is typed by hand
big = [k for k in ERR if k[1] == 's' and k[0] >= 1.0]
M = dict(MxBydFLo=min(ERR[k][0] for k in big), MxBydFHi=max(ERR[k][0] for k in big),
         MxBydTLo=min(ERR[k][1] for k in big), MxBydTHi=max(ERR[k][1] for k in big),
         MxBydCraneTwoF=ERR[(2.0, 'c', 20)][0], MxBydCraneTwoT=ERR[(2.0, 'c', 20)][1],
         MxBydCraneOneF=ERR[(1.0, 'c', 20)][0], MxBydCraneOneT=ERR[(1.0, 'c', 20)][1],
         MxBydSixTtwenty=ERR[(6.0, 's', 20)][1], MxBydSixTforty=ERR[(6.0, 's', 40)][1],
         MxBydPtEightF=ERR[(0.8, 's', 20)][0], MxBydPtEightT=ERR[(0.8, 's', 20)][1],
         MxBydPtFourF=ERR[(0.4, 's', 20)][0], MxBydPtFourT=ERR[(0.4, 's', 20)][1])
w2 = rows[(2.0, 'c', 20)]
extra = dict(MxBydCraneTwoMinD="%.2f" % w2["min_D"], MxBydCraneTwoFpp="%.4f" % w2["fpp0"])
with open("mx_beyond_macros.tex", "w") as fh:
    for k, v in M.items():
        fh.write("\\newcommand{\\%s}{%s}\n" % (k, tex_e(v)))
    for k, v in extra.items():
        fh.write("\\newcommand{\\%s}{%s}\n" % (k, v))
print(open("mx_beyond_macros.tex").read())

# ---------------------------------------------------------------------------
# Table 9 (tab_mx_beyond): replace the -theta'(0) column, computed at E = 20,
# by the value at E = 80, where it is converged to ten figures (refs.py checks
# E = 20, 40, 80, 120).  f''(0) is unchanged: it is domain-insensitive.
import re, sys
src = sys.argv[1] if len(sys.argv) > 1 else None
if src:
    t = open(src).read()
    def fix(m):
        beta = round(float(m.group(1)), 2)
        return m.group(0)[:m.start(2) - m.start(0)] + "%.9f" % R[(beta, 80)][1] + m.group(0)[m.end(2) - m.start(0):]
    t = re.sub(r"^\s*(\d\.\d) & .* & (0\.\d{9}) \\\\$", fix, t, flags=re.M)
    t = t.replace(r"$f_\infty$ & $1-\beta f_\infty^2$ & $-\theta'(0)$ \\",
                  r"$f_\infty$ & $1-\beta f_\infty^2$ & $-\theta'(0)$, $E=80$ \\")
    t = t.replace(r"""Enlarging the domain to $E=30$ changes
  $f''(0)$ by less than $3\times10^{-14}$ at every $\beta$ from $1$ to $3$.}""",
    r"""Enlarging the domain to $E=30$ changes
  $f''(0)$ by less than $3\times10^{-14}$ at every $\beta$ from $1$ to $3$.
  The wall heat flux is not so tolerant, because the thermal layer decays like
  $e^{-\Pran f_\infty\eta}$ and $f_\infty$ falls with $\beta$: at $E=20$ it is
  too high by $6.7\times10^{-5}\,\%$ at $\beta=1$ and $0.049\,\%$ at $\beta=6$.
  The last column is therefore computed at $E=80$, where it agrees with
  $E=120$ to ten figures.}""")
    open(src.replace(".tex", "_new.tex"), "w").write(t)
    print(t)

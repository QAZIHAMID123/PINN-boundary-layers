"""Writes tab_mx_longdomain.tex from limit_zero2.json, limit_pos2.json and
confirm_bvp.json (run limit.py and confirm_bvp.py first)."""
import json
Z = json.load(open("limit_zero2.json")); P = json.load(open("limit_pos2.json")); C = json.load(open("confirm_bvp.json"))
rows = []
for b, src in (("0.0", Z), ("0.2", P), ("0.4", P), ("0.6", P), ("0.8", P)):
    r = {x["E"]: x for x in src[b]}
    cells = ["%.9f" % r[E]["a"] for E in (50, 100, 200, 400, 800)]
    last = r[800]
    conf = "--" if b == "0.0" else "$%.0e$" % abs(C["%s_400" % b]["fpp0"] - r[400]["a"])
    conf = conf.replace("e-", "\\times10^{-").replace("$1\\times", "$1\\times") if conf != "--" else conf
    if conf != "--":
        m, e = ("%.0e" % abs(C["%s_400" % b]["fpp0"] - r[400]["a"])).split("e-"); conf = "$%s\\times10^{-%d}$" % (m, int(e))
    rows.append("    %s & %s & %.2f & %.4f & %s \\\\" % (b, " & ".join(cells), last["err"], last["fE"], conf))
    if b == "0.0": rows.append("    \\addlinespace")
open("tab_mx_longdomain.tex", "w").write(r"""\begin{table}[htbp]
  \centering
  \caption[The second root on long domains]{The second root $f''(0)$ of the
  truncated problem as the truncation length $E$ grows, found by shooting.
  For $\beta>0$ it converges to a value that no longer depends on $E$, and
  collocation started from the shooting profile reproduces it at $E=400$ (last
  column: difference between the two methods). At $\beta=0$ it does not
  converge but drifts slowly towards Crane's exact value $-1$. The error is
  measured against the physical solution, and $f(E)$ is the value at the edge
  of the domain; for the physical solution $f_\infty$ lies between $0.76$ and
  $1$.}
  \label{tab:mx-long}
  \footnotesize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{rrrrrrrrr}
    \toprule
    $\beta$ & $E=50$ & $E=100$ & $E=200$ & $E=400$ & $E=800$ &
    err.\ (\%) & $f(E)$ & colloc. \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")
print(open("tab_mx_longdomain.tex").read())
for b in ("0.2","0.4","0.6","0.8"):
    s=C[b+"_400"]; p=C[b+"_phys"]; print(b, "heat-flux diff %.2f%%" % (abs(s["thp0"]-p["thp0"])/p["thp0"]*100), "f_inf phys %.3f" % p["finf"], "shear diff %.3f%%" % (abs(s["fpp0"]-p["fpp0"])/abs(p["fpp0"])*100))

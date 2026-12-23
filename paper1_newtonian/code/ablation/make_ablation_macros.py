"""Write ablation_macros.tex from res/*.pkl (run_ablations.py)."""
import pickle, glob, os
REF = dict(forced=0.332057336215196, natural=0.6421881397, mixed=0.3688155398)
R = {os.path.basename(p)[:-4]: pickle.load(open(p, "rb")) for p in glob.glob("res/*.pkl") if "noprior" not in p}
def err(w): return abs(w["fpp0"] - REF[w["key"]]) / REF[w["key"]] * 100
def tex(x):
    m, e = ("%.1e" % x).split("e"); return "%s\\times10^{%d}" % (m, int(e))
M = {}
ng = [R["noguard_s%d" % s] for s in (1234, 7, 99) if "noguard_s%d" % s in R]
if ng:
    es = [err(w) for w in ng]
    M.update(NgErrLo="%.2f" % min(es), NgErrHi="%.2f" % max(es),
             NgResLo=tex(min(w["mse"] for w in ng)), NgResHi=tex(max(w["mse"] for w in ng)),
             NgMinFpLo="%.3f" % min(w["min_fp"] for w in ng), NgMinFpHi="%.3f" % max(w["min_fp"] for w in ng),
             NgFpSixA="%.3f" % ng[0]["fp6"], NgFEA="%.3f" % ng[0]["f_E"],
             NgSpread=tex(max(w["fpp0"] for w in ng) - min(w["fpp0"] for w in ng)),
             NgThErrLo="%.1f" % min(abs(-w["thp0"] - 0.5671464741)/0.5671464741*100 for w in ng),
             NgThErrHi="%.1f" % max(abs(-w["thp0"] - 0.5671464741)/0.5671464741*100 for w in ng))
for w_ in (1, 10, 100):
    k = "farpen_w%d" % w_
    if k in R:
        M["SoftFarErr" + {1: "A", 10: "B", 100: "C"}[w_]] = tex(err(R[k]))
        M["SoftFarBc" + {1: "A", 10: "B", 100: "C"}[w_]] = tex(abs(R[k]["fp_inf"]))
    k = "robinpen_w%d" % w_
    if k in R:
        M["SoftRobErr" + {1: "A", 10: "B", 100: "C"}[w_]] = tex(err(R[k]))
        M["SoftRobBc" + {1: "A", 10: "B", 100: "C"}[w_]] = tex(abs(R[k]["robin"]) if "robin" in R[k] else 0.0)
for w_, nm in ((50, "D"), (500, "E")):
    k = "farpen_w%d" % w_
    if k in R:
        M["SoftFarErr" + nm] = ("%.2f" % err(R[k])) if err(R[k]) < 10 else ("%.1f" % err(R[k]))
zs = [R[k] for k in ("noguard_zero_s1234", "noguard_zero_s7") if k in R]
if zs:
    M.update(NgZeroErrHi=tex(max(err(w) for w in zs)), NgZeroMinFp="%.1e" % min(w["min_fp"] for w in zs), NgZeroRuns=str(len(zs)))
if "normaleq_forced" in R:
    w = R["normaleq_forced"]
    M.update(NormalErr=tex(err(w)), NormalRes=tex(w["mse"]))
with open("ablation_macros.tex", "w") as fh:
    for k, v in M.items():
        fh.write("\\newcommand{\\%s}{%s}\n" % (k, v))
for k, v in M.items(): print(k, v)
for k, w in sorted(R.items()):
    print(k, "err %.2e %%" % err(w), "mse %.1e" % w["mse"], "fp_inf %.1e" % w.get("fp_inf", float('nan')),
          "robin %.1e" % w.get("robin", float('nan')))

# the forced layer without the prior b(eta) (run_extra.py)
if os.path.exists("res/noprior.pkl"):
    npr = pickle.load(open("res/noprior.pkl", "rb"))
    es = sorted(abs(w["fpp0"] - REF["forced"]) / REF["forced"] * 100 for w in npr)
    with open("ablation_macros.tex", "a") as fh:
        for name, v in zip(("NoPriorErrA", "NoPriorErrB", "NoPriorErrC"), es):
            fh.write("\\newcommand{\\%s}{%s}\n" % (name, tex(v)))
    print("no prior errors", es)

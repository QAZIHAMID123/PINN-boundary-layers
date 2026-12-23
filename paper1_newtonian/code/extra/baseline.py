"""Item 2: a TYPICAL physics-informed network, as most papers on these layers use
it, with the same network size (two 16x3 tanh networks, 1186 weights):
  * inputs eta/E mapped to [-1, 1], outputs f and theta directly;
  * every boundary condition as a penalty with weight 1;
  * no prior, no admissibility term;
  * Adam (lr 1e-3, 5000 steps) then L-BFGS (strong Wolfe, up to 2000 iterations),
    on 600 uniformly spaced points."""
import os, sys, time, pickle, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pinn_hq as P
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
REF = dict(forced=0.332057336215196, natural=0.6421881397, mixed=0.3688155398)

def d(y, x): return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]

def run(key, seed, adam=5000, lbfgs=2000):
    c = P.CFG[key]; E = c["E"]
    torch.manual_seed(seed); nf, nt = P.MLP(16, 3), P.MLP(16, 3)
    eta = torch.linspace(0, E, 600).reshape(-1, 1).requires_grad_(True)
    z0 = torch.zeros(1, 1, requires_grad=True); zE = torch.full((1, 1), E, requires_grad=True)
    x = lambda e: 2*e/E - 1
    def loss():
        f = nf(x(eta)); f1 = d(f, eta); f2 = d(f1, eta); f3 = d(f2, eta)
        th = nt(x(eta)); t1 = d(th, eta); t2 = d(t1, eta)
        rm = f3 - P.rhs_f(key, c, f, f1, f2, th); rt = t2 - P.rhs_t(key, c, f, th, t1)
        F0 = nf(x(z0)); F01 = d(F0, z0); T0 = nt(x(z0)); T01 = d(T0, z0)
        FE = nf(x(zE)); FE1 = d(FE, zE); TE = nt(x(zE))
        wall_t = (T0 - 1) if c["Bi"] is None else (T01 + c["Bi"]*(1 - T0))
        bc = torch.cat([F0, F01, wall_t, FE1 - c["g_inf"], TE]).reshape(-1)
        return (rm**2).mean() + (rt**2).mean() + (bc**2).sum(), bc
    ps = list(nf.parameters()) + list(nt.parameters())
    t0 = time.time()
    opt = torch.optim.Adam(ps, lr=1e-3)
    for it in range(adam):
        opt.zero_grad(); L, _ = loss(); L.backward(); opt.step()
    opt = torch.optim.LBFGS(ps, lr=1.0, max_iter=lbfgs, history_size=50, tolerance_grad=1e-12,
                            tolerance_change=1e-15, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); L, _ = loss(); L.backward(); return L
    opt.step(closure)
    L, bc = loss()
    f = nf(x(z0)); f1 = d(f, z0); f2 = d(f1, z0)
    e = torch.linspace(0, E, 4001).reshape(-1, 1).requires_grad_(True); fp = d(nf(x(e)), e)
    fpp0 = float(f2)
    return dict(key=key, seed=seed, fpp0=fpp0, err=abs(fpp0 - REF[key])/REF[key]*100, loss=float(L),
                bc=[float(v) for v in bc], min_fp=float(fp.min()), time=time.time() - t0)

if __name__ == "__main__":
    out = []
    for key in ("forced", "natural", "mixed"):
        for seed in (1234, 7):
            w = run(key, seed); out.append(w)
            print("RESULT %s seed %d fpp0 %.8f err %.2e%% loss %.1e maxbc %.1e minfp %.2e t %.0fs"
                  % (key, seed, w["fpp0"], w["err"], w["loss"], max(abs(v) for v in w["bc"]), w["min_fp"], w["time"]), flush=True)
            pickle.dump(out, open("baseline.pkl", "wb"))
    print("ALL DONE", flush=True)

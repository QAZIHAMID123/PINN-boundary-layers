"""Item 5: an X-TFC-style solver (Schiassi et al. 2021) on the same three layers.

Same constrained expressions as the paper's network (prior, multiplier, defect
subtraction, Robin correction, admissibility residual), but the free function is a
single hidden layer of L random tanh features with FIXED input weights and biases.
Then f, f', f'', f''' and theta, theta', theta'' are AFFINE in the output weights
(beta_f, beta_t); the residual is quadratic in them and its Jacobian is assembled
analytically.  Levenberg-Marquardt (QR, as in the paper) solves for beta."""
import os, sys, time, pickle, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pinn_hq as P
from torch.func import jacfwd, vmap
torch.set_default_dtype(torch.float64)
REF = dict(forced=0.332057336215196, natural=0.6421881397, mixed=0.3688155398)
USE_GUARD = True
REFT = dict(forced=0.332057336215196, natural=0.5671464741, mixed=0.0750771582)

def basis(key, L, seed, scale, pts):
    """Return affine maps: f^(k) = Af[k] @ bf + af[k] (k=0..3), th^(k) = At[k] @ bt + at[k] (k=0..2)."""
    c = P.CFG[key]; E = c["E"]; k = c["kcorr"]
    g = torch.Generator().manual_seed(seed)
    W = [(2*torch.rand(L, generator=g) - 1)*scale for _ in range(4)]
    Wf, Bf, Wt, Bt = W
    one = lambda e: torch.ones(1)
    # momentum: f = base + m*[phi, 1] beta + D a,  D = g_inf - (base'(E) + (m [phi,1])'(E) beta)
    def G(e):  return P.mult_of(key, e, E)*torch.cat([torch.tanh(Wf*P.uin(key, e) + Bf), one(e)])
    def b(e):  return P.base_of(key, e, E)
    def a(e):  return E*(e/E)**(k + 1)/(k + 1)
    def T(e):
        z = e/E; ph = torch.cat([torch.tanh(Wt*P.uin(key, e) + Bt), one(e)])
        return (1 - z)**2*z*ph if c["Bi"] is None else (1 - z)**2*ph
    def tb(e):
        z = e/E
        return (1 - z)**2 if c["Bi"] is None else 0.0*e
    def ders(fun, n):
        out = [fun]; 
        for _ in range(n): out.append(jacfwd(out[-1]))
        return out
    Gd, bd, ad, Td, tbd = ders(G, 3), ders(b, 3), ders(a, 3), ders(T, 2), ders(tb, 2)
    eE, e0 = torch.tensor(E), torch.tensor(0.0)
    GE1, bE1 = Gd[1](eE), bd[1](eE)
    Af, af = [], []
    for j in range(4):
        Gm = vmap(Gd[j])(pts); bv = vmap(bd[j])(pts); av = vmap(ad[j])(pts)
        Af.append(Gm - av[:, None]*GE1[None, :]); af.append(bv + av*(c["g_inf"] - bE1))
    At = [vmap(Td[j])(pts) for j in range(3)]; at = [vmap(tbd[j])(pts) for j in range(3)]
    if c["Bi"] is not None:     # Robin: th = T beta - R * eta(1-z)^2,  R = T'(0)beta + Bi(1 - T(0)beta)
        cc = lambda e: e*(1 - e/E)**2
        ccd = ders(cc, 2)
        Rrow = Td[1](e0) - c["Bi"]*Td[0](e0); R0 = c["Bi"]
        for j in range(3):
            cv = vmap(ccd[j])(pts)
            At[j] = At[j] - cv[:, None]*Rrow[None, :]; at[j] = at[j] - cv*R0
    to = lambda x: x.detach().numpy()
    return [to(x) for x in Af], [to(x) for x in af], [to(x) for x in At], [to(x) for x in at]

def residual(key, Af, af, At, at, bf, bt, want_J=True):
    c = P.CFG[key]; Pr = c["Pr"]; Ri = c["Ri"] or 0.0
    f = [Af[j] @ bf + af[j] for j in range(4)]; th = [At[j] @ bt + at[j] for j in range(3)]
    if key == "forced":
        rm = f[3] + 0.5*f[0]*f[2]; dmf = Af[3] + 0.5*(f[2][:, None]*Af[0] + f[0][:, None]*Af[2]); dmt = 0*At[0]
        ce = 0.5*Pr
    elif key == "natural":
        rm = f[3] + 3*f[0]*f[2] - 2*f[1]**2 + th[0]
        dmf = Af[3] + 3*(f[2][:, None]*Af[0] + f[0][:, None]*Af[2]) - 4*f[1][:, None]*Af[1]; dmt = At[0]
        ce = 3.0*Pr
    else:
        rm = f[3] + 0.5*f[0]*f[2] + Ri*th[0]
        dmf = Af[3] + 0.5*(f[2][:, None]*Af[0] + f[0][:, None]*Af[2]); dmt = Ri*At[0]
        ce = 0.5*Pr
    rt = th[2] + ce*f[0]*th[1]; dtf = ce*th[1][:, None]*Af[0]; dtt = At[2] + ce*f[0][:, None]*At[1]
    neg = (f[1] < 0) & USE_GUARD; ra = np.sqrt(30.0)*np.where(neg, -f[1], 0.0); daf = -np.sqrt(30.0)*neg[:, None]*Af[1]
    r = np.concatenate([rm, rt, ra])
    if not want_J: return r, f, th
    J = np.block([[dmf, dmt], [dtf, dtt], [daf, 0*dmt]])
    return r, J, f, th

def lm_solve(J, r, lam):
    cn = np.maximum(np.linalg.norm(J, axis=0), 1e-300); Js = J/cn; m = Js.shape[1]
    A = np.vstack([Js, np.sqrt(lam)*np.eye(m)]); b = np.concatenate([-r, np.zeros(m)])
    Q, R = np.linalg.qr(A)
    return np.linalg.solve(R, Q.T @ b)/cn

def solve(key, L=100, seed=0, scale=2.0, n=1200, iters=300):
    E = P.CFG[key]["E"]
    t0 = time.time()
    pts = P.grid(n, E)
    Af, af, At, at = basis(key, L, seed, scale, pts)
    tb = time.time() - t0
    bf, bt = np.zeros(L + 1), np.zeros(L + 1)
    r, J, f, th = residual(key, Af, af, At, at, bf, bt); cost = np.mean(r**2); lam = 1e-2
    for it in range(iters):
        w0 = np.concatenate([bf, bt]); ok = False
        for _ in range(16):
            w = w0 + lm_solve(J, r, lam)
            rn, _, _ = residual(key, Af, af, At, at, w[:L + 1], w[L + 1:], want_J=False)
            new = np.mean(rn**2)
            if np.isfinite(new) and new < cost:
                bf, bt, cost = w[:L + 1], w[L + 1:], new; lam = max(lam/8, 1e-16); ok = True; break
            lam *= 10
        if not ok or cost < 1e-26: break
        r, J, f, th = residual(key, Af, af, At, at, bf, bt)
    T = time.time() - t0
    # wall values: evaluate the affine maps at eta = 0
    A0f, a0f, A0t, a0t = basis(key, L, seed, scale, torch.tensor([0.0]))
    fpp0 = float((A0f[2] @ bf + a0f[2])[0]); thp0 = float((A0t[1] @ bt + a0t[1])[0])
    Ag, ag, _, _ = basis(key, L, seed, scale, torch.linspace(0, E, 4001))
    minfp = float((Ag[1] @ bf + ag[1]).min())
    return dict(key=key, L=L, seed=seed, fpp0=fpp0, thp0=thp0, mse=cost, time=T, t_basis=tb, iters=it + 1,
                err=abs(fpp0 - REF[key])/REF[key]*100, errt=abs(-thp0 - REFT[key])/REFT[key]*100, min_fp=minfp)

if __name__ == "__main__":
    res = []
    for key in ("forced", "natural", "mixed"):
        for L in (50, 100, 200):
            for seed in (0, 1, 2):
                w = solve(key, L=L, seed=seed); res.append(w)
                print("RESULT %s L=%d seed=%d fpp0=%.10f err=%.2e%% errt=%.2e%% mse=%.1e minfp=%.1e t=%.1fs it=%d"
                      % (key, L, seed, w["fpp0"], w["err"], w["errt"], w["mse"], w["min_fp"], w["time"], w["iters"]), flush=True)
                pickle.dump(res, open("xtfc.pkl", "wb"))

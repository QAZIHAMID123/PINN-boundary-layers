"""Item 1: an inverse problem.  Mixed convection with a convective wall
(Pr = 0.72); the Richardson number Ri and the Biot number Bi are UNKNOWN and are
recovered, together with the whole solution, from 8 velocity and 8 temperature
values.  The network is the paper's (same constrained expressions, same
optimiser); Ri and Bi are two extra trainable numbers.  The defect subtraction
for the Robin wall holds for whatever value Bi currently has.

Comparison: the classical route, nonlinear least squares over (Ri, Bi) with a
collocation solve inside every residual evaluation (scipy least_squares)."""
import os, sys, time, pickle, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pinn_hq as P
from torch.func import functional_call, jacfwd, jacrev, vmap
from scipy.integrate import solve_bvp
from scipy.optimize import least_squares
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
KEY = "mixed"; C = P.CFG[KEY]; E = C["E"]; PR = C["Pr"]; K = C["kcorr"]
RI_TRUE, BI_TRUE = 0.1, 0.1
ETA_D = np.linspace(0.5, 4.0, 8)                      # measurement positions

def collocation(Ri, Bi, E=E):
    def ode(x, y):
        f, g, F, th, p = y
        return np.vstack([g, F, -0.5*f*F - Ri*th, p, -0.5*PR*f*p])
    def bc(a, b): return np.array([a[0], a[1], a[4] + Bi*(1 - a[3]), b[1] - 1, b[3]])
    x = np.linspace(0, E, 800); s = np.exp(-x)
    return solve_bvp(ode, bc, x, np.vstack([x - 1 + s, 1 - s, s, s, -s]), tol=1e-10, max_nodes=300000)

def make_data(noise, seed):
    s = collocation(RI_TRUE, BI_TRUE); y = s.sol(ETA_D)
    u, th = y[1].copy(), y[3].copy()
    rng = np.random.default_rng(seed)
    if noise > 0:
        u *= 1 + noise*rng.standard_normal(u.size); th *= 1 + noise*rng.standard_normal(th.size)
    return u, th

def train(u_d, th_d, seed=1234, adam=2000, lm=250, n_lm=1200, w_data=1.0, q0=(0.3, 0.3)):
    m = P.Model(KEY, 16, 3, seed); nf, nt = m.nf, m.nt
    e_end, e0 = torch.tensor(E), torch.tensor(0.0)
    ed = torch.tensor(ETA_D); ud = torch.tensor(u_d); td = torch.tensor(th_d)
    def ftil(pf, e):
        n = functional_call(nf, pf, (P.uin(KEY, e).reshape(1, 1),)).reshape(())
        return P.base_of(KEY, e, E) + P.mult_of(KEY, e, E)*n
    dftil = jacfwd(ftil, argnums=1)
    def fs(pf, e):
        D = 1.0 - dftil(pf, e_end); return ftil(pf, e) + D*E*(e/E)**(K + 1)/(K + 1)
    def ttil(pt, e):
        n = functional_call(nt, pt, (P.uin(KEY, e).reshape(1, 1),)).reshape(()); z = e/E
        return (1 - z)**2*n
    dttil = jacfwd(ttil, argnums=1)
    def ts(pt, q, e):
        R = dttil(pt, e0) + q[1]*(1 - ttil(pt, e0))
        return ttil(pt, e) - R*e*(1 - e/E)**2
    f1 = jacfwd(fs, argnums=1); f2 = jacfwd(f1, argnums=1); f3 = jacfwd(f2, argnums=1)
    t1 = jacfwd(ts, argnums=2); t2 = jacfwd(t1, argnums=2)
    def r1(pf, pt, q, e):
        F, F1, F2, T, T1 = fs(pf, e), f1(pf, e), f2(pf, e), ts(pt, q, e), t1(pt, q, e)
        return torch.stack([f3(pf, e) + 0.5*F*F2 + q[0]*T, t2(pt, q, e) + 0.5*PR*F*T1, P.guard(F1)])
    def rdata(pf, pt, q):
        um = vmap(f1, in_dims=(None, 0))(pf, ed); tm = vmap(ts, in_dims=(None, None, 0))(pt, q, ed)
        return torch.cat([um - ud, tm - td])
    rv = vmap(r1, in_dims=(None, None, None, 0)); jv = vmap(jacrev(r1, argnums=(0, 1, 2)), in_dims=(None, None, None, 0))
    jd = jacrev(rdata, argnums=(0, 1, 2))
    pf = {k: v.detach().clone() for k, v in nf.named_parameters()}
    pt = {k: v.detach().clone() for k, v in nt.named_parameters()}
    q = torch.tensor(q0)
    kf, kt = sorted(pf), sorted(pt)
    def full_r(pf, pt, q, e):
        r = rv(pf, pt, q, e).reshape(-1); n3 = r.numel(); nd = 2*len(ETA_D)
        return torch.cat([r, np.sqrt(w_data*n3/nd)*rdata(pf, pt, q)])
    t0 = time.time()
    # Adam (all weights and q), batched autograd as in pinn_hq.Model (fast)
    ea = P.grid(600, E).reshape(-1, 1).requires_grad_(True)
    edd = torch.tensor(ETA_D).reshape(-1, 1).requires_grad_(True)
    qa = torch.tensor(q0, requires_grad=True)
    dd = lambda y, x: torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]
    def theta_b(e):
        z0 = torch.zeros(1, 1, requires_grad=True); t0_ = m.thtilde(z0)
        R = dd(t0_, z0) + qa[1]*(1 - t0_)
        return m.thtilde(e) - R*e*(1 - e/E)**2
    def loss_adam():
        D = m.defect(); f = m.f_of(ea, D); f1 = dd(f, ea); f2 = dd(f1, ea); f3 = dd(f2, ea)
        th = theta_b(ea); t1 = dd(th, ea); t2 = dd(t1, ea)
        r = torch.cat([f3 + 0.5*f*f2 + qa[0]*th, t2 + 0.5*PR*f*t1, P.guard(f1)], 1).reshape(-1)
        um = dd(m.f_of(edd, D), edd).reshape(-1); tm = theta_b(edd).reshape(-1)
        rd = torch.cat([um - ud, tm - td])
        return ((r**2).sum() + w_data*(3*600/len(rd))*(rd**2).sum())/(3*600)
    ps = list(nf.parameters()) + list(nt.parameters()) + [qa]
    opt = torch.optim.Adam(ps, lr=5e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adam, 1e-5)
    for it in range(adam):
        opt.zero_grad(); L = loss_adam(); L.backward(); opt.step(); sch.step()
    print("    adam done %.0fs  Ri %.4f Bi %.4f" % (time.time() - t0, float(qa[0]), float(qa[1])), flush=True)
    pf = {k: v.detach().clone() for k, v in nf.named_parameters()}
    pt = {k: v.detach().clone() for k, v in nt.named_parameters()}
    q = qa.detach().clone(); q_adam = q.clone()
    # Levenberg-Marquardt
    el = P.grid(n_lm, E)
    def flat(pf, pt, q): return torch.cat([pf[k].reshape(-1) for k in kf] + [pt[k].reshape(-1) for k in kt] + [q])
    def unflat(w):
        of, ot, i = {}, {}, 0
        for k in kf: n = pf[k].numel(); of[k] = w[i:i + n].view_as(pf[k]); i += n
        for k in kt: n = pt[k].numel(); ot[k] = w[i:i + n].view_as(pt[k]); i += n
        return of, ot, w[i:i + 2]
    def jac(pf, pt, q):
        a, b, c = jv(pf, pt, q, el); n = el.shape[0]
        J1 = torch.cat([a[k].reshape(3*n, -1) for k in kf] + [b[k].reshape(3*n, -1) for k in kt] + [c.reshape(3*n, -1)], 1)
        a, b, c = jd(pf, pt, q); nd = 2*len(ETA_D)
        J2 = torch.cat([a[k].reshape(nd, -1) for k in kf] + [b[k].reshape(nd, -1) for k in kt] + [c.reshape(nd, -1)], 1)
        return torch.cat([J1, np.sqrt(w_data*3*n/nd)*J2], 0)
    r = full_r(pf, pt, q, el); cost = float((r**2).sum()/(3*n_lm)); lam = 1e-2
    for it in range(lm):
        r = full_r(pf, pt, q, el); J = jac(pf, pt, q); w0 = flat(pf, pt, q); ok = False
        for _ in range(16):
            try: d = P.lm_solve(J, r, lam)
            except Exception: lam *= 10; continue
            a, b, c = unflat(w0 + d); new = float((full_r(a, b, c, el)**2).sum()/(3*n_lm))
            if np.isfinite(new) and new < cost:
                pf, pt, q, cost = a, b, c, new; lam = max(lam/8, 1e-16); ok = True; break
            lam *= 10
        if it % 50 == 0: print("    lm %d cost %.2e Ri %.6f Bi %.6f (%.0fs)" % (it, cost, float(q[0]), float(q[1]), time.time() - t0), flush=True)
        if not ok or cost < 1e-14: break
    T = time.time() - t0
    phys = float((rv(pf, pt, q, el)**2).mean())
    fpp0 = float(f2(pf, e0)); th0 = float(ts(pt, q, e0))
    return dict(Ri=float(q[0]), Bi=float(q[1]), q_adam=q_adam.tolist(), fpp0=fpp0, th0=th0,
                mse=cost, phys=phys, time=T)

def classical(u_d, th_d, q0=(0.3, 0.3)):
    t0 = time.time(); nfev = [0]
    def res(qq):
        nfev[0] += 1
        s = collocation(qq[0], qq[1]); y = s.sol(ETA_D)
        return np.concatenate([y[1] - u_d, y[3] - th_d])
    r = least_squares(res, q0, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return dict(Ri=r.x[0], Bi=r.x[1], nfev=nfev[0], time=time.time() - t0)

if __name__ == "__main__":
    out = []
    for noise, nseed in ((0.0, 0), (0.01, 1), (0.01, 2), (0.01, 3)):
        u, th = make_data(noise, nseed)
        c = classical(u, th)
        print("CLASSICAL noise=%g seed=%d Ri=%.6f Bi=%.6f nfev=%d t=%.2fs" % (noise, nseed, c["Ri"], c["Bi"], c["nfev"], c["time"]), flush=True)
        w = train(u, th)
        print("NETWORK   noise=%g seed=%d Ri=%.6f Bi=%.6f (after Adam %.4f %.4f) phys=%.1e t=%.0fs fpp0=%.8f"
              % (noise, nseed, w["Ri"], w["Bi"], w["q_adam"][0], w["q_adam"][1], w["phys"], w["time"], w["fpp0"]), flush=True)
        out.append(dict(noise=noise, seed=nseed, classical=c, network=w))
        pickle.dump(out, open("inverse.pkl", "wb"))
    print("ALL DONE", flush=True)

import numpy as np
from scipy.integrate import solve_bvp
def run(beta, E, Pr=1.0, guess=None):
    def ode(x,y):
        f,g,h,t,p=y
        return np.vstack([g,h,(g*g-f*h-2*beta*f*g*h)/(1-beta*f*f),p,-Pr*f*p])
    def bc(a,b): return np.array([a[0],a[1]-1,b[1],a[3]-1,b[3]])
    x=np.linspace(0,E,3000)
    if guess is None:
        s=np.sqrt(1+beta); e=np.exp(-s*x)
        y=np.vstack([(1-e)/s,e,-s*e,np.exp(-x/s*0.8),-np.exp(-x/s*0.8)])
    else: y=guess(x)
    r=solve_bvp(ode,bc,x,y,tol=1e-11,max_nodes=500000)
    return r
if __name__=="__main__":
     for beta in [0.4,0.8,1,2,3,4,6]:
        out=[]
        for E in [20,40,80]:
            r=run(beta,E); out.append((E,r.status,r.sol(0)[2],-r.sol(0)[4],r.sol(E)[0]))
        print(beta," ".join("E=%d st%d f''=%.12f -t'=%.10f finf=%.4f"%o for o in out),flush=True)

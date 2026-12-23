import numpy as np, pickle
from collocation_check import run
out={}
for beta in [0.4,0.8]+list(np.arange(1.0,6.01,0.5)):
    beta=round(float(beta),2)
    for E in [20,40,80,120]:
        r=run(beta,E); assert r.status==0
        out[(beta,E)]=(r.sol(0)[2],-r.sol(0)[4],r.sol(E)[0])
    print(beta, ["%.10f"%out[(beta,E)][1] for E in [20,40,80,120]], flush=True)
pickle.dump(out,open("refs.pkl","wb"))

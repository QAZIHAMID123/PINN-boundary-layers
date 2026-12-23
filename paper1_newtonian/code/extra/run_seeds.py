"""Seven more seeds per regime with the paper's exact settings (run_all.py), so that
every regime has ten.  One pickle per run."""
import os, sys, pickle, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pinn_hq as P
import torch; torch.set_num_threads(1)
ADAM = dict(forced=1500, natural=3500, mixed=2000)
os.makedirs("seeds", exist_ok=True)
for seed in (1, 2, 3, 4, 5, 6, 8):
    for key in ("forced", "natural", "mixed"):
        path = "seeds/%s_s%d.pkl" % (key, seed)
        if os.path.exists(path):
            continue
        w, m = P.train(key, seed=seed, adam_epochs=ADAM[key], lm_iters=250, n_lm=1200, verbose=True)
        w["key"] = key
        pickle.dump({k: v for k, v in w.items() if not k.startswith("hist")}, open(path, "wb"))
        print("RESULT %s seed %d fpp0 %.10f thp0 %.10f mse %.2e t %.0f" % (key, seed, w["fpp0"], -w["thp0"], w["mse"], w["time"]), flush=True)
print("ALL DONE", flush=True)

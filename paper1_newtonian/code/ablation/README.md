# Ablation studies (re-measured 3 Dec 2026)

`run_ablations.py` (about 70 min on 2 CPU cores) and `run_extra.py` (about 25 min)
use `../pinn_ablate.py`, which is `pinn_hq.py` with switches:

| case | what is changed | paper |
|---|---|---|
| `noguard_s*` | natural convection without the admissibility residual, 3 seeds | Section 4 |
| `farpen_w*` | Blasius far field as a penalty, weights 1, 10, 100 (50, 500 in run_ablations2.py) | Section 7.7 |
| `robinpen_w*` | Robin wall as a penalty, weights 1, 10, 100 | Section 3 |
| `normaleq_forced` | LM step through the normal equations instead of QR | Section 5 |
| `noprior` (run_extra) | Blasius without the prior b(eta), 3 seeds | Section 3 |

`make_ablation_macros.py` writes `ablation_macros.tex`, which the paper inputs.
These runs replaced several numbers of the October draft that could not be
reproduced (penalty errors of 58 % and 94 %, "seeds agree to six figures",
"normal equations stall four orders short", a Robin-penalty error of 1.5 %).

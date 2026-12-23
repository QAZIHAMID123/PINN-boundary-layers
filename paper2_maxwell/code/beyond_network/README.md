# The network beyond beta = 1 (Paper 2, Section 7.4, Table 11) — 19 Nov 2026

| file | what it does |
|---|---|
| `pinn_maxwell_scaled.py` | the network with a scaled prior (`s`) and zero-initialised last layer (`zero_last`) |
| `run_beyond.py` | the ten runs of Table 11 (about 12 min each on 2 CPU cores), one pickle per run in `results/` |
| `collocation_check.py`, `references.py` | collocation references at E = 20, 40, 80, 120, from the scaled starting guess, no continuation (`refs.pkl`) |
| `make_tables.py` | writes `tab_mx_pinn_beyond.tex`, `mx_beyond_macros.tex`; with a file argument, rewrites the -theta'(0) column of Table 9 at E = 80 |
| `results_random_init/` | the first attempt, scaled prior with random initial weights: works at beta = 1, 2; fails at beta >= 3 (`full_xavier.log`) |

Run order: `python3 references.py; python3 run_beyond.py; python3 make_tables.py tab_mx_beyond.tex`

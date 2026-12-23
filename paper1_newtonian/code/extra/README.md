# Additions of 3 December 2026 (items 1-5 of the publishability review)

| script | what | time on 2 cores | paper |
|---|---|---|---|
| `run_seeds.py` | 7 more seeds per regime (10 in all) | ~3 h | Table 8, Sec. 7.4 |
| `baseline.py` | a typical PINN: penalties, raw input, Adam + L-BFGS | ~6 min | Table 9, Sec. 7.6 |
| `xtfc.py` | X-TFC-type random-feature solver, same constrained expressions | ~10 min | Table 10, Sec. 7.8 |
| `shooting_roots.py` | all shooting roots for free convection, Pr x E grid | ~20 min | Table 1, Sec. 4 |
| `inverse.py` | recover Ri and Bi from 16 data values; classical least squares too | ~1 h | Table 11, Sec. 8 |
| `make_extra_tables.py` | writes the tables above and `extra_macros.tex` | seconds | |

`../ablation/run_ablations2.py` adds the penalty weights 50 and 500 and the zero-initialised
runs without the admissibility term. `../make_cf.py` builds the Computers & Fluids version.

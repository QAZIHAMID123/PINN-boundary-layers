# Long-domain study of the second (reversed-flow) root

Question: does the inadmissible root of the truncated UCM stretching-sheet
problem disappear when the truncation length E is increased?

| script | what it does | output |
|---|---|---|
| `ucm_ivp.py` | shared routines: integrate from the wall for a given f''(0); find the root for which f' returns to zero exactly at eta = E | - |
| `limit.py` | follows the second root in E. `python limit.py 0.2,0.4,0.6,0.8 50,100,200,400,800 pos2` and `python limit.py 0.0 50,100,200,400,800 zero2` | `limit_*.json`, `limit_*.log` |
| `confirm_bvp.py` | collocation (solve_bvp) on E = 200 and 400, seeded from the shooting profile; also the wall heat flux of both solutions | `confirm_bvp.json/.log` |
| `smallbeta.py` | the same limit for beta = 0.1, 0.05, 0.02, 0.01 | `smallbeta.json/.log` |
| `between.py` | what trial slopes between the second root and the physical root do (they never return to f' = 0) | prints |
| `longdomain.py` | first exhaustive scan, E = 15 ... 400 | `longdomain.log` |
| `make_long_table.py` | writes `tab_mx_longdomain.tex` from the JSON files | table |

Result. For beta > 0 the second root converges to a value independent of E
(unchanged to 1e-11 between E = 400 and 800; collocation agrees to 1e-13):
0.62-0.84 % from the physical f''(0), with f -> 0.07-0.08 at the edge. For
beta = 0 it does not converge and drifts slowly towards Crane's value -1
(0.49 % away at E = 800). Results at beta = 0 beyond E of about 1000 are
limited by double precision and are not used.

Pure numpy/scipy. Each script runs in a few minutes.

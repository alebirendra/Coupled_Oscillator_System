# Automated Validation Report

Generated: 2026-12-17T05:12:51+00:00  
Package version: 1.0.0  
Command: `coupled-oscillators benchmark`

All numbers below are produced by the command that wrote this file. They are
not hard-coded. The benchmark uses NumPy/SciPy in double precision.

## 1. Eigenfrequencies versus exact uniform-chain formulas

`tables/eigen_benchmark.csv` contains 36 rows covering uniform
fixed, free, and periodic chains for N = 3, 4, 5, 6, 8, 12 and both eigensolvers.

- Largest relative frequency error: 1.4460e-14
- Largest eigenpair residual: 6.4715e-14
- Largest M-orthogonality error: 1.1163e-14
- Slowest eigensolve in this table: 8.740 ms

| n_masses | boundary | method | max_rel_frequency_error | max_residual | orthogonality_error |
|---|---|---|---|---|---|
| 3 | fixed | dense | 2.0308e-15 | 5.9273e-16 | 5.1848e-16 |
| 3 | fixed | jacobi | 0 | 5.5349e-17 | 3.7784e-16 |
| 4 | fixed | dense | 6.4670e-15 | 9.9460e-16 | 5.5141e-16 |
| 4 | fixed | jacobi | 1.7964e-16 | 1.1091e-16 | 6.3491e-16 |
| 5 | fixed | dense | 8.5791e-15 | 8.0172e-16 | 1.1584e-15 |
| 5 | fixed | jacobi | 2.1448e-16 | 1.1819e-16 | 1.2971e-15 |
| 6 | fixed | dense | 7.2345e-15 | 7.3196e-16 | 7.6383e-16 |
| 6 | fixed | jacobi | 1.7807e-16 | 1.3044e-16 | 2.2064e-15 |
| 8 | fixed | dense | 1.2627e-14 | 8.5553e-16 | 4.3547e-15 |
| 8 | fixed | jacobi | 3.2461e-16 | 1.6539e-16 | 3.9657e-15 |
| 12 | fixed | dense | 4.1448e-15 | 4.6870e-16 | 1.1163e-14 |
| 12 | fixed | jacobi | 5.7989e-16 | 1.6283e-16 | 4.9867e-15 |
| 3 | free | dense | 9.9920e-16 | 7.3140e-16 | 5.3098e-16 |
| 3 | free | jacobi | 0 | 1.7200e-16 | 6.9627e-16 |
| 4 | free | dense | 7.2529e-16 | 5.7159e-16 | 5.8793e-16 |
| 4 | free | jacobi | 2.9012e-16 | 1.1189e-16 | 6.8714e-16 |
| 5 | free | dense | 5.8368e-16 | 3.7222e-16 | 5.4608e-16 |
| 5 | free | jacobi | 3.5928e-16 | 1.1126e-16 | 2.1326e-15 |
| 6 | free | dense | 3.0027e-15 | 9.2246e-16 | 4.7390e-15 |
| 6 | free | jacobi | 2.5640e-16 | 1.2585e-16 | 1.9559e-15 |
| 8 | free | dense | 8.5362e-16 | 3.8707e-16 | 2.9942e-15 |
| 8 | free | jacobi | 1.9983e-16 | 1.1918e-16 | 2.8746e-15 |
| 12 | free | dense | 1.4460e-14 | 6.0197e-16 | 9.9989e-15 |
| 12 | free | jacobi | 4.2896e-16 | 6.4715e-14 | 5.2545e-15 |
| 3 | periodic | dense | 1.2820e-16 | 3.3918e-16 | 9.0993e-16 |
| 3 | periodic | jacobi | 1.2820e-16 | 3.3269e-17 | 4.0095e-16 |
| 4 | periodic | dense | 3.1402e-16 | 5.6576e-16 | 7.1158e-16 |
| 4 | periodic | jacobi | 0 | 8.7817e-15 | 9.6390e-16 |
| 5 | periodic | dense | 5.6665e-16 | 4.8774e-16 | 9.8431e-16 |
| 5 | periodic | jacobi | 1.8888e-16 | 1.1600e-16 | 1.2886e-15 |
| 6 | periodic | dense | 1.1102e-15 | 3.9952e-16 | 7.4062e-16 |
| 6 | periodic | jacobi | 3.3307e-16 | 3.7941e-15 | 2.0579e-15 |
| 8 | periodic | dense | 2.4660e-15 | 4.2025e-16 | 1.5804e-15 |
| 8 | periodic | jacobi | 3.1402e-16 | 1.5216e-16 | 2.2837e-15 |
| 12 | periodic | dense | 9.2226e-15 | 6.3118e-16 | 2.8494e-15 |
| 12 | periodic | jacobi | 6.4344e-16 | 1.7579e-16 | 5.9694e-15 |

## 2. Analytical reference database

`tables/reference_database_validation.csv` checks 32 case/solver
combinations against reference values evaluated from closed-form expressions.

- All cases passed: yes
- Largest relative frequency error: 8.5791e-15

| case | method | max_rel_frequency_error | max_residual | passed |
|---|---|---|---|---|
| uniform_fixed_N3_m1_k1 | dense | 2.0308e-15 | 5.9273e-16 | yes |
| uniform_fixed_N3_m1_k1 | jacobi | 1.5701e-16 | 5.5349e-17 | yes |
| uniform_free_N3_m1_k1 | dense | 8.8818e-16 | 7.3140e-16 | yes |
| uniform_free_N3_m1_k1 | jacobi | 1.1102e-16 | 1.7200e-16 | yes |
| uniform_periodic_N3_m1_k1 | dense | 0 | 3.3918e-16 | yes |
| uniform_periodic_N3_m1_k1 | jacobi | 0 | 3.3269e-17 | yes |
| uniform_fixed_N4_m1_k1 | dense | 6.2873e-15 | 9.9460e-16 | yes |
| uniform_fixed_N4_m1_k1 | jacobi | 1.3723e-16 | 1.1091e-16 | yes |
| uniform_free_N4_m1_k1 | dense | 7.2529e-16 | 5.7159e-16 | yes |
| uniform_free_N4_m1_k1 | jacobi | 2.9012e-16 | 1.1189e-16 | yes |
| uniform_periodic_N4_m1_k1 | dense | 3.1402e-16 | 5.6576e-16 | yes |
| uniform_periodic_N4_m1_k1 | jacobi | 1.5701e-16 | 8.7817e-15 | yes |
| uniform_fixed_N5_m1_k1 | dense | 8.5791e-15 | 8.0172e-16 | yes |
| uniform_fixed_N5_m1_k1 | jacobi | 2.1448e-16 | 1.1819e-16 | yes |
| uniform_free_N5_m1_k1 | dense | 7.1855e-16 | 3.7222e-16 | yes |
| uniform_free_N5_m1_k1 | jacobi | 5.3891e-16 | 1.1126e-16 | yes |
| uniform_periodic_N5_m1_k1 | dense | 7.5553e-16 | 4.8774e-16 | yes |
| uniform_periodic_N5_m1_k1 | jacobi | 1.1674e-16 | 1.1600e-16 | yes |
| uniform_fixed_N6_m1_k1 | dense | 7.2345e-15 | 7.3196e-16 | yes |
| uniform_fixed_N6_m1_k1 | jacobi | 1.7807e-16 | 1.3044e-16 | yes |
| uniform_free_N6_m1_k1 | dense | 3.0027e-15 | 9.2246e-16 | yes |
| uniform_free_N6_m1_k1 | jacobi | 2.5640e-16 | 1.2585e-16 | yes |
| uniform_periodic_N6_m1_k1 | dense | 1.2212e-15 | 3.9952e-16 | yes |
| uniform_periodic_N6_m1_k1 | jacobi | 2.2204e-16 | 3.7941e-15 | yes |
| uniform_fixed_N5_m2.5_k4 | dense | 6.4433e-15 | 4.0945e-16 | yes |
| uniform_fixed_N5_m2.5_k4 | jacobi | 1.8173e-16 | 8.1244e-17 | yes |
| uniform_free_N4_m0.8_k1.7 | dense | 7.9607e-16 | 5.2328e-16 | yes |
| uniform_free_N4_m0.8_k1.7 | jacobi | 3.9803e-16 | 8.8397e-17 | yes |
| uniform_periodic_N5_m1.3_k2.2 | dense | 4.3559e-16 | 5.5314e-16 | yes |
| uniform_periodic_N5_m1.3_k2.2 | jacobi | 2.9039e-16 | 1.3773e-16 | yes |
| uniform_fixed_N1_m1.4_k2.6 | dense | 1.1521e-16 | 0 | yes |
| uniform_fixed_N1_m1.4_k2.6 | jacobi | 1.1521e-16 | 0 | yes |

## 3. Disordered chain cross-check (not an analytical validation)

A random non-uniform chain (N = 8, seed = 7) has no closed-form reference.
The dense and Jacobi solvers are compared with each other.

- Maximum relative eigenvalue difference: 1.6863e-14
- Maximum residual, dense: 6.8914e-16
- Maximum residual, Jacobi: 1.4710e-16
- M-orthogonality error, dense: 6.3672e-15
- M-orthogonality error, Jacobi: 4.0127e-15

This confirms agreement between independent algorithms, not agreement with an
external exact solution.

## 4. Time-integration convergence and energy conservation

Reference: exact modal propagation of a fixed uniform chain with N = 4, mode 1,
amplitude 0.1 m, final time 4 s.

| method | dt_s | max_abs_error_m | relative_error | max_relative_energy_deviation | observed_order |
|---|---|---|---|---|---|
| verlet | 0.04 | 2.7874e-06 | 4.6340e-05 | 1.5277e-04 | 2.000025 |
| verlet | 0.02 | 6.9681e-07 | 1.1585e-05 | 3.8197e-05 | 2.000025 |
| verlet | 0.01 | 1.7420e-07 | 2.8961e-06 | 9.5491e-06 | 2.000025 |
| verlet | 0.005 | 4.3550e-08 | 7.2403e-07 | 2.3873e-06 | 2.000025 |
| rk4 | 0.04 | 3.4413e-10 | 5.7212e-09 | 3.1701e-10 | 4.000695 |
| rk4 | 0.02 | 2.1401e-11 | 3.5580e-10 | 9.9080e-12 | 4.000695 |
| rk4 | 0.01 | 1.3348e-12 | 2.2191e-11 | 3.0837e-13 | 4.000695 |
| rk4 | 0.005 | 8.3940e-14 | 1.3955e-12 | 9.0831e-15 | 4.000695 |

- Observed Verlet order: 2.000 (theory: 2)
- Observed RK4 order: 4.001 (theory: 4)
- Finest-step Verlet error: 4.3550e-08 m
- Finest-step RK4 error: 8.3940e-14 m

## 5. Driven resonance curve (approximate steady-state model)

Uniform fixed chain, N = 5, force amplitude 1 N on the last mass, uniform modal
damping γ = 0.05 s⁻¹. The response uses the steady-state modal transfer
function, not a time-domain transient simulation.

- Peak sampled drive frequency: 0.9920 rad/s
- Peak sampled amplitude: 2.6238 m
- Grid: 1000 points from 0 to 1.5 ω_max

## 6. Disorder-induced localization (ensemble, seeded)

`tables/disorder_localization.csv` uses N = 16, 40
realizations per strength, seed = 42. These are numerical experiment
results for the stated log-normal disorder model.

| disorder_strength | mean_ipr_all | mean_ipr_high_modes | std_ipr_high_modes | max_ipr_high_modes |
|---|---|---|---|---|
| 0 | 0.088235 | 0.088235 | 0 | 0.088235 |
| 0.05 | 0.094703 | 0.100796 | 0.007563 | 0.214063 |
| 0.1 | 0.105669 | 0.121408 | 0.015348 | 0.328466 |
| 0.2 | 0.133356 | 0.170584 | 0.023483 | 0.410438 |
| 0.4 | 0.184272 | 0.253263 | 0.035542 | 0.486054 |
| 0.6 | 0.236786 | 0.325706 | 0.048111 | 0.651818 |

## 7. Chain-length parameter sweep

`tables/size_sweep.csv` covers fixed uniform chains from N = 2 to N = 24.
Largest error against exact frequencies: 8.8628e-14.
The largest chain has lowest frequency 0.125581 rad/s
and highest frequency 1.996053 rad/s.

## 8. Representative simulation energy check

Verlet simulation, N = 8, 4 s, step 0.01 s.

- Maximum relative energy deviation: 2.9170e-06
- Final signed relative energy drift: -2.9170e-06

## Files

- `benchmark_summary.json`: machine-readable summary
- `tables/`: CSV tables referenced above
- `figures/`: static PNG figures
- `simulation/`: NPZ, CSV, and JSON for the representative run
- `interactive_dashboard.html`: Plotly dashboard

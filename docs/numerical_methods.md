# Numerical Methods

This document explains the algorithms used in `solvers.py` and `simulation.py`, their stability and convergence properties, computational cost, and the measured performance on the benchmark machine. The model equations are in [physics_theory.md](physics_theory.md).

## 1. Overview

| Task | Method | Implementation |
|---|---|---|
| Eigenpairs of `K v = omega^2 M v` | Symmetric reduction + LAPACK `dsyevr` | `solve_eigenproblem(..., method="dense")` |
| Independent eigenpair cross-check | Cyclic Jacobi rotations | `solve_eigenproblem(..., method="jacobi")`, `jacobi_eigh` |
| Conservative time evolution | Velocity Verlet (kick-drift-kick) | `velocity_verlet` |
| High-order time evolution | Classical RK4 | `rk4_integrate` |
| Reference time evolution | Exact modal propagation | `exact_propagate` |
| Steady-state forced response | Modal transfer function / complex dynamic stiffness | `damped_transfer_function`, `resonance_curve` |

All floating-point work is IEEE-754 double precision. No spatial discretization (finite difference, finite element, or spectral basis) is needed because the physical model is already a finite set of point masses and ideal springs.

## 2. Eigensolvers

### 2.1 Symmetric reduction and dense LAPACK solver

**Formulation.** With `M = diag(m_j)` positive definite, define

```text
A = M^{-1/2} K M^{-1/2},       A u_n = lambda_n u_n.
```

The matrix `A` is real symmetric. Solve with `scipy.linalg.eigh(A, driver="evr")`, which calls LAPACK's `dsyevr` (MRRR algorithm) for symmetric tridiagonal matrices after reduction. Then

```text
omega_n = sqrt(lambda_n),       v_n = u_n / sqrt(m)   (element-wise).
```

**Algorithm.**

1. Validate parameters and assemble `K` spring by spring.
2. Form `A_ij = K_ij / sqrt(m_i m_j)`.
3. Call `eigh`; eigenvalues come out ascending.
4. If the smallest raw eigenvalue is below `-1e-10 * max|lambda|`, raise `ValueError` (input is not physically valid).
5. Clip tiny negative round-off to zero.
6. Set eigenvalues with `lambda <= 1e-12 * lambda_max` to exactly zero; see the zero-mode note below.
7. Transform eigenvectors, sort, and apply a deterministic sign: the largest-magnitude component of each column is positive.
8. Compute the relative residual per mode:

```text
r_n = ||K v_n - lambda_n M v_n||_2 / (||K||_F + |lambda_n| ||m||_2).
```

**Advantages.** Backward-stable, fast, handles degenerate eigenvalues, returns a complete orthonormal basis, widely tested LAPACK implementation.

**Limitations.** Dense `O(N^3)` time and `O(N^2)` memory; does not exploit the tridiagonal structure of `K`; for extreme stiffness ratios the small eigenvalues lose relative accuracy, as with any double-precision dense eigensolver.

**Complexity.** `O(N^3)` time, `O(N^2)` memory. Observed times are in Section 5.

**Zero-mode treatment.** A free or periodic uniform chain has an exact translation zero mode. LAPACK may return its eigenvalue as `+O(eps * ||A||)`, for example `2.7e-15` for `N = 4`; taking a square root would create an artificial frequency near `5e-8 rad/s`. Eigenvalues at or below `1e-12 * lambda_max` are therefore set to zero. This is consistent with double-precision resolution but means a physically real mode with `omega <= 1e-6 * omega_max` would also be reported as zero. That limitation is documented and tested.

### 2.2 Cyclic Jacobi solver

**Formulation.** For a real symmetric `A`, choose a rotation in the `(p, q)` plane,

```text
J = [[c, -s], [s, c]],        J^T J = I,
A' = J^T A J,
```

with `t = tan(angle)` chosen so that `A'_pq = 0`. With `theta = (A_qq - A_pp) / (2 A_pq)`, the smaller root of `t^2 - 2 theta t - 1 = 0` is

```text
t = -sign(theta) / (|theta| + sqrt(theta^2 + 1)),       c = 1/sqrt(1+t^2),   s = t c.
```

The diagonal and off-diagonal updates are

```text
A_pp <- A_pp + t A_pq,          A_qq <- A_qq - t A_pq,          A_pq <- A_qp <- 0,
A_rp' = c A_rp + s A_rq,        A_rq' = -s A_rp + c A_rq       (r != p, q).
```

Eigenvectors accumulate as `V <- V J`:

```text
V_p' = c V_p + s V_q,           V_q' = -s V_p + c V_q.
```

**Algorithm.** A full sweep visits every pair `(p, q)` with `0 <= p < q < N` once. After each sweep, compute the off-diagonal Frobenius norm `off = sqrt(sum_{p != q} A_pq^2)`. Stop when `off <= tol * max(1, ||A||_F)` (`tol = 1e-13` by default). If the tolerance is not reached within `max_sweeps = 100`, raise `RuntimeError`. Eigenvalues are the diagonal entries; sort ascending and fix mode signs.

**Advantages.** Simple, independent of LAPACK, high relative accuracy for small matrices, preserves orthogonality well, excellent for validation and teaching.

**Limitations.** Python inner loops make it much slower than LAPACK for large `N`. It is intended as a cross-check, not a large-scale production solver. Degenerate eigenspaces produce some orthonormal basis that may differ from LAPACK's basis; tests compare eigenvalues, residuals, orthogonality, and projection overlaps rather than raw degenerate vectors.

**Complexity.** One sweep has `N(N-1)/2` rotations, each updating `O(N)` entries: `O(N^3)` per sweep, `O(N^2)` memory.

### 2.3 Which solver should I use?

Use `"dense"` for production runs, `N` above roughly 12, and all CLI/UI defaults. Use `"jacobi"` to cross-check small systems, in teaching demonstrations, or when an independent algorithm is required.

## 3. Time integrators

Write the state as `(q, p)` with `p = M q_dot`. The first-order system is

```text
q_dot = M^{-1} p,       p_dot = -K q.
```

Here `K q` is one dense matrix-vector product, `O(N^2)` work per evaluation. A sparse representation would reduce this to `O(N)` for nearest-neighbour coupling, but dense matrices are adequate for the validated size range and simplify residual and energy calculations.

### 3.1 Velocity Verlet

For a step `h` (the code calls it `dt`):

```text
p_{k+1/2} = p_k + (h/2) (-K q_k)
q_{k+1}   = q_k + h M^{-1} p_{k+1/2}
p_{k+1}   = p_{k+1/2} + (h/2) (-K q_{k+1})
```

**Properties.**

- Second-order accurate: global displacement error `O(h^2)` for fixed final time.
- Symplectic and time-reversible for a symmetric `K`: it preserves the symplectic two-form and has no systematic secular energy drift; the energy error oscillates with bounded amplitude `O(h^2)`.
- Requires one new force evaluation per step after the initial one.
- Stable for harmonic modes when `omega_max h < 2`. The engine checks `omega_max * dt_actual >= 2` and raises `ValueError` with the maximum permitted step.
- Not self-starting in the sense that the first kick needs `-K q_0`; this is computed once.

Tests verify second-order convergence (observed order about `2.000`), time reversibility by integrating forward and backward, pure-mode accuracy, momentum conservation for free/periodic chains, and bounded energy error.

### 3.2 Classical fourth-order Runge–Kutta

With `y = (q, p)` and `f(y) = (M^{-1} p, -K q)`:

```text
k1 = f(y_k)
k2 = f(y_k + (h/2) k1)
k3 = f(y_k + (h/2) k2)
k4 = f(y_k + h k3)
y_{k+1} = y_k + (h/6)(k1 + 2 k2 + 2 k3 + k4)
```

**Properties.**

- Fourth-order accurate: global error `O(h^4)`.
- Not symplectic. Energy error is small at practical steps but can drift secularly over very long integrations. In the convergence test at `t = 4 s`, its maximum relative energy deviation at `h = 0.005 s` is `9.1e-15`; the `O(h^4)` error dominates. At very long times or near the stability boundary, RK4 is a poorer choice than Verlet for conservative dynamics.
- For purely imaginary eigenvalues `i omega`, the stability region on the imaginary axis extends to `|omega h| <= 2 sqrt(2) = 2.8284...`. The engine rejects `omega_max * dt_actual >= 2 sqrt(2)`.
- Four derivative evaluations per step, so about four times the cost of Verlet at the same step.

### 3.3 Exact modal propagation

Given mass-orthonormal modes `V` and frequencies `omega_n`:

```text
eta_n(0) = v_n^T M q(0),       eta_dot_n(0) = v_n^T p(0),
eta_n(t) = eta_n(0) cos(omega_n t) + eta_dot_n(0) t sinc(omega_n t / pi),
eta_dot_n(t) = -omega_n eta_n(0) sin(omega_n t) + eta_dot_n(0) cos(omega_n t),
q(t) = V eta(t),       p(t) = M V eta_dot(t).
```

**Properties.**

- No time-discretization error. For linear chains its only error comes from the eigenproblem and floating-point arithmetic.
- Handles zero modes without special branching because `t sinc(omega t / pi) -> t` as `omega -> 0` and `np.sinc(0) = 1`.
- Has no step-size stability restriction; `dt` only chooses sample times.
- Accepts arbitrary evaluation times, including unsorted and negative times (used in the time-reversibility test).
- Cost per full output grid: `O(N^2 n_times)` for the modal evaluations and two matrix products; memory `O(N n_times)` for the result.
- Only valid for undamped, unforced, time-independent linear systems.

### 3.4 Time grid, sampling, and step control

The requested step `dt_req` is not always a divisor of `t_end`. The engine sets

```text
n_steps = max(1, ceil(t_end / dt_req - 1e-12)),
dt_actual = t_end / n_steps.
```

Thus `dt_actual <= dt_req` and the last time is exactly `t_end` (up to rounding). `SimulationResult.dt` is `dt_actual`, `requested_dt` is the input, and `n_steps` is computed from `t_end / dt_actual`, independent of sampling. With `store_every = s`, samples are kept at step indices `0, s, 2s, ...` plus the final step. Integrators still take every step; `store_every` only reduces stored output and energy evaluation.

The stability guard uses `dt_actual`, so a slightly reduced actual step can be stable even if the requested step was at the boundary.

## 4. Other numerical calculations

### 4.1 Energy

- Kinetic energy: `T_k = 0.5 * sum_j p_{k,j}^2 / m_j`, vectorized with `numpy`.
- Potential energy: `V_k = 0.5 * sum_j (q_k @ K)_j q_{k,j}`, clipped at zero for tiny negative round-off.
- Total energy: `E_k = T_k + V_k`.

Because `K` is assembled from non-negative spring constants, `V` is non-negative analytically; clipping affects only values of order round-off.

### 4.2 Convergence order estimate

For each method, `convergence_study` fits a straight line to `log(max_abs_error)` versus `log(dt)` across all tested steps. The slope is the observed order. Errors are computed against the exact modal solution on the same time grid, so sample alignment does not contaminate the estimate. Steps are sorted only for plotting; the fit uses the recorded actual steps.

### 4.3 Resonance transfer function

`damped_transfer_function` builds a `(n_frequencies, n_modes)` denominator matrix

```text
D_kn = omega_n^2 - Omega_k^2 - 2 i gamma Omega_k
```

and computes `q_hat = (diag(f_hat) D^{-1}) V^T` vectorized over frequencies. The single-oscillator case is checked against the closed-form amplitude, and a multi-mass case is checked against a direct complex linear solve with `scipy.linalg.solve` of `[K - (Omega^2 + 2 i gamma Omega) M] q_hat = F0`.

### 4.4 Disorder ensemble

Each realization builds new coupling springs from log-normal factors and calls the dense eigensolver. The ensemble uses a single `numpy.random.default_rng(seed)` stream; strengths are processed in the given order, so results are exactly reproducible for the same package version, inputs, and seed. Eigenvalue ordering is deterministic, and modes are sorted by ascending frequency before IPR statistics are collected. For strength zero, factors are exactly one, reproducing the unperturbed chain.

## 5. Performance measurements

Measured with `scripts/performance_benchmark.py` on the workspace machine. Median wall-clock times from 5 repetitions (`N <= 64`) or 3 repetitions (`N = 128`); values are machine-dependent.

Environment: Python 3.12.3, Linux x86_64 (gVisor), NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0, Pandas 3.1.2.

### 5.1 Eigensolvers

| `N` | Dense (ms) | Jacobi (ms) | Ratio |
|---:|---:|---:|---:|
| 8 | 0.233 | 5.88 | 25 |
| 16 | 0.319 | 45.2 | 142 |
| 32 | 0.460 | 343 | 746 |
| 64 | 0.506 | 2,169 | 4,286 |
| 128 | 14.36 | not measured | — |

Timings include only `solve_eigenproblem` on a prebuilt chain. The dense solver is far faster for all sizes, as expected. The `N = 128` dense time is higher than a smooth `N^3` extrapolation from `N = 64` would suggest; LAPACK's driver switches to a slower path for larger matrices and timing at small sizes includes Python overhead. Jacobi was not measured at `N = 128` because it is explicitly a validation solver and is slow above `N ~ 64`.

### 5.2 Time integration

Uniform chain with `N = 16`, actual step `dt = 0.005 s`, median of 3 runs. Each run includes building mode initial conditions and computing energies for all stored samples.

| Steps | Simulated time (s) | Verlet (ms) | RK4 (ms) | Exact (ms) |
|---:|---:|---:|---:|---:|
| 1,000 | 5 | 15.75 | 57.75 | 2.12 |
| 10,000 | 50 | 88.81 | 448.67 | 16.40 |
| 100,000 | 500 | 1,238.15 | 4,981.81 | 300.11 |

Verlet is about 3.6–4 times cheaper than RK4 at the same step, matching the number of derivative evaluations. Exact propagation is vectorized over all sample times and is the fastest way to obtain a dense reference trajectory for this linear system. Absolute times include Python loop overhead and are not a claim about compiled or sparse implementations.

### 5.3 Memory

For `N` masses and `n_times` stored samples:

- matrices `K`, `A`, `M`: `O(N^2)`;
- modes and eigenvalues: `O(N^2)`;
- stored state and energies: `O(N n_times)`;
- integrator working arrays: `O(N)`.

For very long runs, use `store_every` to limit stored samples. `save_result` writes compressed NPZ; CSV size grows linearly with `N n_times`.

## 6. Stability and convergence summary

| Method | Order | Symplectic | Time-reversible | Stability condition | Energy behavior |
|---|---|---|---|---|---|
| Velocity Verlet | 2 | Yes | Yes | `omega_max dt < 2` | Bounded oscillation, `O(dt^2)` |
| RK4 | 4 | No | Not exactly | `omega_max dt < 2 sqrt(2)` | Very small at moderate step; possible long-time drift |
| Exact modal | Exact | Exact flow | Yes | None | Machine-precision conservation |
| Dense eigensolver | Backward stable | — | — | — | Residual `O(eps)` times conditioning |
| Jacobi | Quadratic near convergence | — | — | Iteration tolerance/sweeps | Residual limited by `tol * ||A||` |

The measured convergence slopes for a four-mass fixed chain are `2.000025` (Verlet) and `4.000695` (RK4) over `dt = 0.04, 0.02, 0.01, 0.005 s` at `t = 4 s`. Full table in [validation.md](validation.md).

## 7. References

1. E. Anderson et al., *LAPACK Users' Guide*, 3rd ed., SIAM, 1999. `dsyevr`, symmetric eigensolvers.
2. G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., Johns Hopkins University Press, 2013. Symmetric and generalized eigenproblems, Jacobi methods.
3. W. H. Press et al., *Numerical Recipes: The Art of Scientific Computing*, 3rd ed., Cambridge University Press, 2007. Jacobi rotations and Runge–Kutta methods.
4. E. Hairer, C. Lubich, and G. Wanner, *Geometric Numerical Integration*, 2nd ed., Springer, 2006. Störmer–Verlet methods, symplecticity, backward error analysis.
5. E. Hairer, S. P. Nørsett, and G. Wanner, *Solving Ordinary Differential Equations I*, 2nd ed., Springer, 1993. RK stability regions.
6. P. Virtanen et al., "SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python," *Nature Methods* **17**, 261–272 (2020).

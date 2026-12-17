# Physics Theory

This document states the physical model, derives the equations used by the code, lists units and assumptions, and summarizes the analytical reference solutions. It is the theoretical basis for `src/coupled_oscillators/models.py`, `physics.py`, and `solvers.py`.

## 1. Physical phenomenon

A system of coupled oscillators exchanges energy between localized degrees of freedom through coupling elements. When the coupling and masses are linear and time-independent, the motion separates into **normal modes**: collective patterns in which every mass moves sinusoidally at the same angular frequency. The mode frequencies are the **eigenfrequencies** of the system.

Normal-mode analysis is important because it:

- predicts resonant frequencies and mode shapes before any time integration;
- reduces a coupled `N`-body problem to `N` independent scalar oscillators;
- explains energy transfer, beating, and spatial structure in molecules, crystal lattices (phonons), micro-electromechanical resonators, tuned-mass dampers, and coupled pendulums;
- provides an exact reference against which numerical integrators can be tested.

The software models a one-dimensional chain of `N` point masses `m_j` connected by nearest-neighbour springs, with optional wall springs. The same mathematics describes small longitudinal displacements, small transverse displacements of a taut string with discrete beads, or torsional oscillators after renaming variables.

## 2. Variables, parameters, and SI units

| Symbol | Meaning | SI unit |
|---|---|---|
| `N` | Number of masses | dimensionless |
| `m_j`, `j = 1..N` | Mass of oscillator `j` | kg |
| `k_j` | Coupling spring constant between adjacent masses | N/m = kg/s² |
| `k_left`, `k_right` | Wall spring constants for fixed ends | N/m |
| `q_j(t)` | Displacement of mass `j` from equilibrium along the chain | m |
| `p_j(t)` | Canonical momentum, `p_j = m_j q_dot_j` | kg·m/s = N·s |
| `M` | Mass matrix, `diag(m_1, ..., m_N)` | kg |
| `K` | Stiffness matrix | N/m = kg/s² |
| `t` | Time | s |
| `omega_n` | Angular eigenfrequency of mode `n` | rad/s = 1/s |
| `f_n = omega_n / (2 pi)` | Ordinary frequency | Hz = 1/s |
| `T_n = 2 pi / omega_n` | Period | s |
| `v_n` | Mass-orthonormal mode shape (column vector) | kg^(-1/2) |
| `eta_n(t)` | Normal coordinate | m |
| `T`, `V`, `E` | Kinetic, potential, total mechanical energy | J = N·m |
| `F_j` | External force component | N |
| `gamma` | Uniform modal damping rate | 1/s |
| `Omega` | Angular drive frequency | rad/s |
| `kappa` | Dimensionless phase shift (wave number) per cell | rad |
| `sigma` | Log-normal coupling disorder strength | dimensionless |
| `IPR` | Inverse participation ratio | dimensionless |

`rad` is dimensionless in SI, so angular frequency and damping rate both have unit 1/s.

## 3. Assumptions

1. **Small displacements:** deviations from equilibrium are small enough that `sin(theta) ~ theta` and spring extensions are linear in the displacements.
2. **Hookean springs:** the elastic potential of each spring is `(1/2) k (extension)^2`.
3. **Massless, ideal springs:** springs store potential energy but have no inertia or dissipation.
4. **Point masses:** each mass is a single translational coordinate; rotational and internal degrees of freedom are absent.
5. **One dimension:** motion is along the chain axis (or a single transverse direction for a taut discrete string).
6. **Equilibrium reference:** `q_j = 0` is a stable equilibrium; no pre-stress or geometric stiffness is included.
7. **Free dynamics are conservative:** no damping or external force in `M q'' + K q = 0`.
8. **Time-independent parameters:** masses and spring constants do not change during a simulation.
9. **Driven response:** steady state, harmonic forcing, and damping proportional to the mass matrix so that `V^T C V = 2 gamma I`.

When these assumptions fail (large amplitude, nonlinear springs, impacts, slack springs, or damping that couples modes differently), the model is only a local linear approximation.

## 4. Lagrangian and equations of motion

### 4.1 General chain

Let `q = (q_1, ..., q_N)^T`. The kinetic energy is

```text
T = (1/2) sum_j m_j q_dot_j^2 = (1/2) q_dot^T M q_dot,      M = diag(m_1, ..., m_N).
```

A spring of constant `k` with endpoints `a` and `b` has extension `q_b - q_a` (for two masses), or `q_j` (for a spring from mass `j` to a rigid wall). Its potential is `(1/2) k (extension)^2`. Summing all springs gives

```text
V = (1/2) q^T K q,
```

where `K` is assembled spring by spring:

| Spring type | Endpoints | Contribution to `K` |
|---|---|---|
| Internal or periodic coupling `(a, b, k)` with `a != b` | masses `a`, `b` | `K_aa += k`, `K_bb += k`, `K_ab -= k`, `K_ba -= k` |
| Wall spring `(wall, b, k)` | wall, mass `b` | `K_bb += k` |
| Self-loop `(a, a, k)` | same mass | none (no extension) |

The Lagrangian is

```text
L(q, q_dot) = T - V = (1/2) q_dot^T M q_dot - (1/2) q^T K q.
```

The Euler–Lagrange equations

```text
d/dt (dL / d q_dot_j) - dL / d q_j = 0
```

give

```text
M q_ddot + K q = 0,       or       q_ddot = -M^{-1} K q.
```

In canonical form with `p = M q_dot`:

```text
q_dot = M^{-1} p,          p_dot = -K q.
```

These first-order equations are what the time integrators advance.

### 4.2 Boundary-condition matrices

**Fixed ends.** With coupling springs `k_1, ..., k_{N-1}` between masses `j` and `j+1`, left wall spring `k_L`, and right wall spring `k_R`:

```text
K_11 = k_L + k_1,
K_jj = k_{j-1} + k_j           (2 <= j <= N-1),
K_NN = k_{N-1} + k_R,
K_{j,j+1} = K_{j+1,j} = -k_j,
other entries zero.
```

For `N = 1`, `K_11 = k_L + k_R`. Both wall springs can be zero; at least one must be positive for a nonzero eigenfrequency.

**Free ends.** Same as fixed with `k_L = k_R = 0`. For `N = 1`, `K = [0]`. The all-ones vector is in the null space: rigid translation costs no energy. Total momentum is conserved because no external force acts.

**Periodic ring.** Springs `k_1, ..., k_N`, where spring `j` connects mass `j` to mass `j+1 (mod N)`. Each spring adds its rank-one contribution to `K`. For `N >= 3` this gives a cyclic tridiagonal matrix. For `N = 2`, both springs join the same pair, so `K = [[k_1+k_2, -(k_1+k_2)], [-(k_1+k_2), k_1+k_2]]`. For `N = 1`, a self-loop cannot stretch and gives `K = [0]`. A periodic ring also conserves total momentum and has one translation zero mode for positive springs.

For non-negative spring constants, `K = sum_s k_s a_s a_s^T` is symmetric positive semidefinite by construction. Fixed chains with positive couplings and at least one positive wall spring are positive definite.

## 5. Generalized eigenproblem and normal modes

Seek separated solutions `q(t) = v cos(omega t + phi)`. Substitution into `M q'' + K q = 0` gives

```text
K v = omega^2 M v.
```

This is a generalized symmetric eigenproblem with `M` positive definite and `K` symmetric positive semidefinite. Because `M` is positive definite, it can be converted to a standard symmetric eigenproblem. Define

```text
A = M^{-1/2} K M^{-1/2},       u = M^{1/2} v.
```

Then

```text
A u_n = lambda_n u_n,        lambda_n = omega_n^2,        u_r^T u_s = delta_rs.
```

The physical mode shapes are `v_n = M^{-1/2} u_n = u_n / sqrt(m)` (element-wise division by `sqrt(m_j)`), and they satisfy

```text
K v_n = omega_n^2 M v_n,       v_r^T M v_s = delta_rs.
```

The `N` real eigenvalues are non-negative; `omega_n = sqrt(lambda_n)`. Repeated eigenvalues occur for symmetry-related modes (for example, the periodic ring and the alternating high modes of some free chains). In a degenerate eigenspace, individual eigenvectors are not unique, but the subspace and all physical invariants are unique.

**Completeness.** The mass-orthonormal modes form a basis, so for any `N`-vector `f`:

```text
f = sum_n v_n (v_n^T M f),       sum_n v_n v_n^T = M^{-1}.
```

**Mode sign.** The numerical solver fixes a deterministic sign convention: the component with the largest magnitude in each column is positive. This does not change any physical result.

## 6. Initial-value solution and modal coordinates

Define the normal coordinates and their velocities by projecting the physical state onto the mass-orthonormal modes:

```text
eta_n = v_n^T M q,          eta_dot_n = v_n^T p.
```

Because `q = sum_n eta_n v_n` and `p = M q_dot = sum_n eta_dot_n M v_n`, orthonormality gives the inverse relations directly. Substituting into the equations of motion decouples them:

```text
eta_ddot_n + omega_n^2 eta_n = 0.
```

For each mode,

```text
eta_n(t) = eta_n(0) cos(omega_n t) + eta_dot_n(0) sin(omega_n t) / omega_n.
```

For a zero mode (`omega_n = 0`) this reduces to `eta_n(t) = eta_n(0) + eta_dot_n(0) t`. The code writes the solution as

```text
eta_n(t) = eta_n(0) cos(omega_n t) + eta_dot_n(0) t sinc(omega_n t / pi),
sinc(x) = sin(pi x) / (pi x),        sinc(0) = 1,
```

which is regular at `omega_n = 0` and avoids division by zero. Reconstructing

```text
q(t) = sum_n eta_n(t) v_n,       p(t) = sum_n eta_dot_n(t) M v_n
```

is the exact modal propagator implemented in `exact_propagate`.

A pure normal-mode initial condition in the engine is `q(0) = A v_n`, `p(0) = 0`, where `A` is the modal displacement amplitude. Then `eta_n(0) = A`, all other `eta_m(0) = 0`, and `q(t) = A cos(omega_n t) v_n`.

## 7. Energy and modal energy

In physical coordinates,

```text
T = (1/2) p^T M^{-1} p = (1/2) sum_j p_j^2 / m_j,
V = (1/2) q^T K q,
E = T + V.
```

Using `q = V eta`, `p = M V eta_dot`, `V^T M V = I`, and `V^T K V = diag(omega_n^2)`:

```text
T = (1/2) sum_n eta_dot_n^2,       V = (1/2) sum_n omega_n^2 eta_n^2,
E = sum_n E_n,       E_n = (1/2) (eta_dot_n^2 + omega_n^2 eta_n^2).
```

Therefore the modal energy fractions `E_n / E` are non-negative and sum to one at every time. This identity is independent of any time integrator and is used as a physical consistency check. For a pure normal mode, `E = (1/2) omega_n^2 A^2`.

For free and periodic chains, total canonical momentum `P = sum_j p_j` is conserved because `K` has zero column sums (no external forces). The center of mass `q_cm = (sum_j m_j q_j) / (sum_j m_j)` moves as `q_cm(t) = q_cm(0) + (P / M_tot) t`. For fixed chains the walls exert external forces, so `P` is not conserved.

## 8. Uniform-chain analytical solutions

Let every mass equal `m`, every coupling equal `k`, and (for fixed ends) both wall springs equal `k`. Define `omega_0 = sqrt(k / m)`.

### 8.1 Fixed ends

Try `q_j = A sin(kappa j)` for `j = 1..N`, with fictitious wall positions `q_0 = q_{N+1} = 0`. Substituting into

```text
m q_ddot_j + k (2 q_j - q_{j-1} - q_{j+1}) = 0
```

gives the dispersion relation

```text
omega(kappa) = 2 omega_0 sin(kappa / 2)
```

for `0 <= kappa <= pi`. The boundary condition at `j = N+1` requires `sin(kappa (N+1)) = 0`, so

```text
kappa_n = n pi / (N+1),        n = 1, 2, ..., N,
omega_n = 2 sqrt(k/m) sin(n pi / (2(N+1))),
v_n,j = sqrt(2 / ((N+1) m)) sin(n pi j / (N+1)).
```

The mode shapes are mass-orthonormal. There are `N` modes and no zero mode. The lowest frequency is slightly above `pi sqrt(k/m) / (N+1)` for large `N`, and the highest approaches `2 sqrt(k/m)` from below as `N` grows.

### 8.2 Free ends

The wall conditions are replaced by zero spring force at both ends. The modes are

```text
kappa_n = n pi / N,        n = 0, 1, ..., N-1,
omega_n = 2 sqrt(k/m) sin(n pi / (2N)),
v_0,j = 1 / sqrt(N m),
v_n,j = sqrt(2 / (N m)) cos(n pi (j - 1/2) / N),       n >= 1.
```

`n = 0` is uniform translation with `omega_0 = 0`. For `N = 1` only the zero mode remains.

### 8.3 Periodic ring

Plane waves `q_j = A exp(i(kappa j - omega t))` give the same dispersion relation, with periodic boundary condition `kappa_n = 2 pi n / N`, `n = 0..N-1`. Hence

```text
omega_n = 2 sqrt(k/m) |sin(pi n / N)|,        n = 0, 1, ..., N-1.
```

The spectrum has one zero mode. Frequencies for `n` and `N - n` are degenerate; for even `N`, `n = N/2` is a non-degenerate edge mode at `omega = 2 sqrt(k/m)`. For `N = 3`, the frequencies are `(0, sqrt(3k/m), sqrt(3k/m))`. Because of degeneracy, there is no unique real mass-orthonormal eigenbasis, so `uniform_chain_reference` returns frequencies and folded wave numbers and raises if real mode shapes are requested for a periodic chain. The numerical eigensolver still returns an orthonormal real basis.

### 8.4 Infinite-chain dispersion

In the limit `N -> infinity`, the discrete wave numbers fill `[0, pi]` and the dispersion branch is

```text
omega(kappa) = 2 sqrt(k/m) sin(kappa / 2),       0 <= kappa <= pi,
```

with `omega(0) = 0` and `omega(pi) = 2 sqrt(k/m)`. The finite-chain frequencies are samples of this curve at the quantized wave numbers listed above. This is the monatomic nearest-neighbour phonon dispersion relation of a one-dimensional lattice.

## 9. Damped harmonic drive (steady-state model)

For a harmonic external force `F(t) = F0 cos(Omega t)` with damping matrix `C`, the equations are

```text
M q'' + C q' + K q = F0 cos(Omega t).
```

The code models **uniform modal damping**:

```text
V^T C V = 2 gamma I.
```

Since `V^T M V = I`, one convenient physical damping matrix satisfying this is `C = 2 gamma M` (mass-proportional damping from Rayleigh damping with zero stiffness coefficient). Other damping matrices with the same projection onto the modal basis give the same modal response.

With the complex convention `F(t) = Re[F0 exp(-i Omega t)]` and `q(t) = Re[q_hat exp(-i Omega t)]`, the modal equation is

```text
(omega_n^2 - Omega^2 - 2 i gamma Omega) eta_hat_n = f_hat_n,
f_hat_n = v_n^T F0.
```

The physical displacement amplitude vector is

```text
q_hat(Omega) = sum_n v_n (v_n^T F0) / (omega_n^2 - Omega^2 - 2 i gamma Omega).
```

The steady-state displacement amplitude measured at mass `j` is `|q_hat_j(Omega)|`. Equivalently, in physical coordinates the standard dynamic stiffness is

```text
[K - (Omega^2 + 2 i gamma Omega) M] q_hat = F0,
```

which is how the implementation is checked independently in the tests. Different sign conventions for the Fourier phase flip the sign of the imaginary part but do not change the amplitude.

For a single oscillator with stiffness `k`, mass `m`, and `gamma > 0`, the amplitude reduces to

```text
|q(Omega)| = F0 / sqrt((k - m Omega^2)^2 + (2 gamma m Omega)^2).
```

Define `omega_0 = sqrt(k/m)` and `zeta = gamma / omega_0`. The displacement amplitude peaks at

```text
Omega_r = omega_0 sqrt(1 - 2 zeta^2)       for zeta < 1/sqrt(2),
```

with peak amplitude `F0 / (2 gamma m omega_r)`. Damping shifts the resonance slightly below `omega_0` and makes all amplitudes finite. The code requires `gamma > 0` for a finite steady-state curve; it does not simulate the transient switch-on.

## 10. Mode localization and inverse participation ratio

For a mass-normalized mode `v_n`, define the fraction of modal mass on oscillator `j`:

```text
p_j = m_j v_n,j^2 / sum_l m_l v_n,l^2.
```

The mass-weighted inverse participation ratio is

```text
IPR(v_n) = sum_j p_j^2.
```

It is invariant under mode scaling. If all modal mass sits on one oscillator, `IPR = 1` (strongly localized). If the modal mass is spread evenly over `N` oscillators, `IPR = 1/N` (delocalized). Fixed uniform-chain sine modes have a finite-size value between these limits; for the fundamental mode, `IPR = 3 / (2(N+1))`.

To study disorder, each coupling is multiplied by an independent log-normal factor

```text
k_j -> k_j exp(sigma z_j - sigma^2 / 2),        z_j ~ N(0, 1),
```

so `E[exp(...)] = 1` and the mean coupling is unchanged. The masses and wall springs are not perturbed. For a fixed chain with `N = 16`, the zero-disorder mean IPR over all modes is `3/(2*17) = 0.088235`, and at `sigma = 0.6` the upper half of the spectrum reaches a mean IPR of about `0.326` in a 40-realization seeded ensemble. This reproduces the physically expected trend that coupling disorder localizes the higher-frequency modes more strongly than the low-frequency ones. It is a numerical model of disorder, not a claim about a specific material.

## 11. Comparison of models

| Approach | What it provides | When it is appropriate | Limits in this project |
|---|---|---|---|
| Analytical uniform-chain solution | Exact frequencies, mode shapes, dispersion | Uniform chains, validation, teaching, quick estimates | Requires equal masses and springs and ideal boundaries |
| Dense generalized eigensolver | All `N` eigenfrequencies and modes for arbitrary validated parameters | General non-uniform chains up to a few hundred masses | Dense `O(N^3)` cost and `O(N^2)` memory; double-precision zero-mode threshold |
| Jacobi eigensolver | Independent eigenvalue/eigenvector computation | Cross-checking dense results, small matrices, teaching rotations | Slower than LAPACK for large `N`; no sparse or banded exploitation |
| Exact modal propagation | Machine-precision trajectory for the linear model at arbitrary sample times | Linear validation, long-time behavior, steady oscillations, pure-mode studies | Requires solved eigenpairs; not applicable to nonlinear or time-varying systems |
| Velocity Verlet | Symplectic, second-order trajectory | Conservative long-time dynamics when a small step is affordable | Step restricted by `omega_max dt < 2`; energy error oscillates at `O(dt^2)` |
| RK4 | Fourth-order trajectory | Accurate moderate-time runs and method comparison | Not symplectic; energy can drift slowly; step restricted by `omega_max dt < 2 sqrt(2)` |
| Frequency-domain modal damping | Steady-state amplitudes and resonances under harmonic forcing | Design of resonances and damping studies | No transient, assumes uniform modal damping, requires `gamma > 0` |

## 12. Boundary and initial conditions

- **Boundary conditions** are encoded in `K` (fixed, free, periodic). They are not imposed separately during time integration.
- **Default initial condition:** pure mode `n` with `q(0) = amplitude * v_n`, `p(0) = 0`.
- **Custom initial condition:** `q0` in m and `p0` in kg·m/s, both length `N`, finite. A missing component defaults to zero; supplying either one overrides the pure-mode option.
- **Initial energy:** finite and non-negative. If it is zero, energy deviation diagnostics return absolute deviations and relative drift is reported as zero.

## 13. References

1. S. T. Thornton and J. B. Marion, *Classical Dynamics of Particles and Systems*, 5th ed., Brooks/Cole, 2004. Chapters on coupled oscillators and normal modes.
2. J. R. Taylor, *Classical Mechanics*, University Science Books, 2005. Lagrangian formulation and small oscillations.
3. H. Goldstein, C. P. Poole, and J. L. Safko, *Classical Mechanics*, 3rd ed., Addison-Wesley, 2002. Normal modes and secular equations.
4. L. Meirovitch, *Fundamentals of Vibrations*, McGraw-Hill, 2001. Multi-degree-of-freedom systems, modal analysis, harmonic response, damping.
5. N. W. Ashcroft and N. D. Mermin, *Solid State Physics*, Saunders, 1976. Monatomic linear-chain phonon dispersion.
6. P. W. Anderson, "Absence of diffusion in certain random lattices," *Physical Review* **109**, 1492 (1958). Localization concept behind participation-ratio diagnostics.
7. G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., Johns Hopkins University Press, 2013. Symmetric and generalized eigenproblems.
8. E. Hairer, C. Lubich, and G. Wanner, *Geometric Numerical Integration*, 2nd ed., Springer, 2006. Symplectic integration and energy behavior of Verlet-type methods.

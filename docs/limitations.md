# Limitations and Future Work

This project is a validated linear model, not a general-purpose nonlinear dynamics code. This document lists the boundaries of its validity, how each limitation affects results, and concrete extensions.

## 1. Physical model limitations

### 1.1 Linear Hookean springs only

The force from each spring is exactly proportional to its extension. Real springs soften, harden, buckle, go slack, or hit stops at large extensions. The code therefore applies only while displacements are small enough that the linear term dominates. There is no amplitude-dependent frequency, no nonlinear normal mode, and no chaos.

**Possible extension:** add cubic or piecewise-linear spring potentials and integrate with a symplectic or implicit scheme. That would require abandoning the exact modal propagator and revalidating convergence and energy behavior.

### 1.2 One-dimensional point masses

Each mass has one translational coordinate. The model does not include rotations, bending, torsion, internal resonances, rigid-body modes in more than one direction, or two- and three-dimensional lattices.

**Possible extension:** allow a `(N, d)` displacement matrix with vector springs. The eigenproblem becomes block-structured, but the same symmetric reduction applies.

### 1.3 Ideal springs and no damping in free dynamics

Springs are massless and dissipation-free. Free time integration (`M q'' + K q = 0`) conserves energy exactly in the continuum model. Real systems lose energy through material damping, air drag, or supports. The only damping model in the package is the steady-state uniform modal damping used for resonance curves.

**Possible extension:** add a viscous damping matrix `C` and integrate `M q'' + C q' + K q = 0` with an appropriate method, checking the non-conservative energy balance. Modal damping with proportional `C` could still use a semi-analytic propagator.

### 1.4 Boundary conditions

Only fixed (wall springs), free (no wall springs), and periodic (ring) boundaries are supported. There are no prescribed time-dependent boundary displacements, attached rigid bodies, or finite-stiffness supports shared between chains. Wall springs may be zero, but a "fixed" chain with both wall springs zero is physically a free chain while keeping the fixed parameter label.

### 1.5 Steady-state resonance assumptions

`resonance_curve` and `damped_transfer_function` assume:

- a single-frequency harmonic point force, turned on forever;
- steady state, with no transient switch-on or beating;
- damping proportional to the mass matrix in physical coordinates (`C = 2 gamma M`), which gives uniform modal damping `V^T C V = 2 gamma I`;
- linear response without contact, friction, or amplitude-dependent damping.

For a general physical damping matrix, modal equations are coupled and the diagonal transfer function is not exact. The single-oscillator and multi-mode formulas are checked only for the stated damping model.

**Possible extension:** allow general `C`, compute complex modes via a `2N` state-space eigenproblem, and add time-domain forced integration with a transient.

### 1.6 Disorder model

The disorder ensemble multiplies only coupling springs by independent log-normal factors. Masses and wall springs remain unchanged, and the number of realizations is finite (40 in the benchmark). This is not a model of a specific disordered material. It does not include mass disorder, spatial correlations, long-range coupling, or temperature.

### 1.7 No thermal noise or quantum effects

The software is purely deterministic classical mechanics at zero temperature. It cannot describe thermal equipartition, Brownian motion, zero-point energy, or quantum phonons. A fluctuation-dissipation treatment would be a different model.

## 2. Numerical limitations

### 2.1 Zero-eigenvalue cutoff

Eigenvalues at or below `1e-12 * lambda_max` are set to exactly zero. This removes spurious frequencies from round-off in symmetry-protected zero modes of free and periodic chains. The trade-off is that a physically real mode with `omega <= 1e-6 * omega_max` is also reported as zero. If a chain has a genuine extremely soft mode relative to its stiffest mode (for example, a very weak end spring), inspect the eigenproblem or rescale units before relying on the lowest frequency.

### 2.2 Double precision and high stiffness ratios

All calculations use IEEE-754 double precision. Accuracy of small eigenvalues degrades when the condition number of `A = M^{-1/2} K M^{-1/2}` is huge. The residuals and frequency benchmark errors are at the `1e-14` relative level for the tested cases, not a guarantee for extreme stiffness ratios above about `1e10`. Higher precision or a different formulation would be needed there.

### 2.3 Dense eigensolvers and memory

`K`, `A`, `M`, and `V` are dense `N x N` arrays. Time and memory scale as `O(N^3)` and `O(N^2)`. This is adequate for a few hundred masses, but not for chains with tens of thousands of masses. The matrices are banded or cyclic tridiagonal, so sparse or banded solvers could be used for larger `N`.

### 2.4 Jacobi eigensolver is slow

Cyclic Jacobi is implemented for validation and teaching. It uses Python loops and is far slower than LAPACK for large matrices (2.17 s at `N = 64` in the measured run). It is not intended as a production solver. It is also skipped for `N > 64` in the performance script.

### 2.5 Explicit time-step limits

Velocity Verlet requires `omega_max * dt < 2`; RK4 requires `omega_max * dt < 2 sqrt(2)`. The engine rejects steps outside these limits. For stiff chains (`omega_max` large), this can force very small steps. The exact modal propagator has no such limit but works only for the undamped, unforced, linear, time-independent problem.

### 2.6 RK4 is not symplectic

RK4 has fourth-order accuracy and very small energy error at moderate steps, but it does not preserve phase-space volume. Over very long runs, energy can drift. Use Verlet for long conservative runs when second-order accuracy is sufficient, or the exact propagator for linear chains.

### 2.7 Time grid is fixed, not adaptive

The actual step is `t_end / ceil(t_end / dt_requested)`. It is never larger than requested, and the run ends exactly at `t_end`. However, a requested `dt` that is not a divisor of `t_end` is silently reduced; `result.dt` and `result.requested_dt` record the difference. There is no adaptive step control, event detection, or interpolation to arbitrary times for numerical integrators. Use `method="exact"` or choose a compatible step when exact sample times matter.

### 2.8 Sampling and storage

With `store_every > 1`, only every `s`-th step plus the final step is stored and energy is evaluated only at stored samples. The maximum reported energy deviation is therefore a sampled maximum, not a bound over every integration step. For strict energy diagnostics, use `store_every = 1`.

### 2.9 Degenerate eigenspaces and deterministic signs

For repeated eigenvalues, individual eigenvectors are arbitrary within the degenerate subspace. The solver returns some mass-orthonormal basis; only subspace quantities are physically meaningful. The sign convention (largest component positive) makes non-degenerate outputs reproducible, but it does not make degenerate eigenvectors unique across solvers or platforms. Tests compare eigenvalues, residuals, orthogonality, and subspace overlaps for those cases.

### 2.10 Resonance frequency grids

A resonance curve samples a continuous transfer function on a uniform frequency grid. Narrow peaks at small damping (`gamma << omega_max`) can be under-resolved. A peak position is only accurate to roughly one grid spacing. For the benchmark five-mass curve with 1000 points and `gamma = 0.05 1/s`, the grid spacing is about `0.003 rad/s`; a finer grid is needed for precise peak frequencies. At exact `Omega = omega_n` with `gamma = 0`, the response diverges, so the code requires `gamma > 0`.

### 2.11 Statistical sampling

The disorder ensemble uses a single seeded random stream and a finite number of realizations. Results are exactly reproducible for the same inputs and package version, but changing the order or number of strengths changes which random numbers go to each case. The reported standard deviations are ensemble spreads, not confidence intervals. Increasing realizations reduces sampling noise at linear cost.

## 3. Software limitations

- **No parallel or GPU execution.** The code is serial. NumPy and LAPACK use optimized CPU kernels internally, but there is no multiprocessing or GPU path. A large ensemble or parameter scan would benefit from process-based parallelism or batching.
- **Reference-database loading.** The analytical JSON is installed as package data. A custom path can be passed to `load_reference_modes(path=...)`. Regenerating it requires SymPy and the project source layout.
- **Interactive HTML network dependency.** `save_interactive_html` defaults to loading Plotly.js from a CDN. Without internet access, pass `include_plotlyjs=True` or use the CLI flag `--inline-html`; the file then grows to several megabytes.
- **Outputs are overwritten.** CLI runs and `save_result` write fixed filenames into the chosen directory. Running twice in the same directory replaces earlier files. Use distinct output directories for runs you want to keep.
- **Streamlit interface scope.** The app exposes the main engine features and downloads, but not every analysis function (for example, disorder statistics and custom non-uniform inputs). The overview page, the **Run simulation** button, and the summary metrics were checked in the preview browser. The other tabs, download buttons, and different viewport sizes were not individually inspected; check them in the target browser.
- **Notebook environment.** Executing the notebooks requires `nbformat`, `nbclient`, and `ipykernel`, plus an installed package or project-root import path. `scripts/build_notebooks.py` registers no kernel itself; on a new environment run `python -m ipykernel install --sys-prefix --name python3` if the `python3` kernel is absent.
- **Single-platform validation.** All measured results come from one Linux x86_64 environment. BLAS/LAPACK differences may shift round-off-level errors and timings on other platforms.
- **No checkpoint/restart or streaming output.** Long simulations keep selected samples in memory and write at the end. Very long runs with `store_every = 1` can exhaust memory.
- **No unit conversion system.** All inputs and outputs use SI units. Users must convert millimetres, grams, hertz, or degrees themselves; labels state the expected units.
- **API stability.** Version 1.0.0 is a research-grade code. Function signatures may change in future versions.

## 4. Validation gaps

- No experimental dataset is included or compared against.
- Non-uniform and disordered chains are cross-checked between two solvers, not against published reference values.
- The disorder statistics are numerical experiments for one log-normal coupling model, not a finite-size scaling study of localization length.
- The Streamlit app's remaining tabs and download buttons were not individually inspected in this workspace. The Plotly dashboard was generated in HTML and notebook MIME outputs, but was not visually inspected in multiple browsers.

## 5. Future work

1. **Sparse and banded solvers:** use `scipy.linalg.eigh_tridiagonal` or sparse Lanczos methods for large chains, keeping dense solvers as references.
2. **Nonlinear springs and nonlinear normal modes:** add polynomial or piecewise potentials, energy diagnostics, and integrator validation in the nonlinear regime.
3. **General damping and transient forcing:** support full `C` matrices, state-space eigensolutions, and time-domain driven simulations.
4. **Two- and three-dimensional lattices:** generalize to vector displacements and crystal unit cells.
5. **Adaptive and structure-preserving integrators:** add symplectic higher-order schemes and event handling.
6. **Uncertainty and sensitivity analysis:** propagate parameter distributions through eigenfrequencies and response curves using Sobol indices or polynomial chaos.
7. **Parallel ensembles and GPU batching:** accelerate disorder and parameter sweeps for large ensembles.
8. **Experimental comparison case:** provide a documented workflow for importing measured normal-mode data and fitting masses/springs with uncertainty estimates.
9. **Packaging and CI:** add automated tests on multiple Python versions and operating systems, and include notebooks and example data in release artifacts.
10. **Interactive UI expansion:** expose non-uniform parameters, custom initial states, disorder analysis, and session-state persistence in the Streamlit app, with browser-based UI tests.

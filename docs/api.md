# API Reference

This page summarizes the public API. Complete parameter descriptions and notes are in the source docstrings. All physical quantities use SI units unless stated otherwise.

```python
import coupled_oscillators as co
```

Top-level exports are listed in `coupled_oscillators.__all__`: `ChainParameters`, `OscillatorChain`, `SimulationEngine`, `SimulationResult`, `EigenSolution`, `AnalyticalModes`, the functions listed below, and `__version__`.

## Conventions

| Quantity | Unit | Notes |
|---|---|---|
| Displacement `q` | m | Vector length `N`; arrays have shape `(n_times, N)` |
| Canonical momentum `p` | kg·m/s | `p = M q_dot`, not velocity |
| Mass `m` | kg | Strictly positive |
| Spring constant `k` | N/m | Couplings strictly positive; wall springs may be zero |
| Angular frequency `omega` | rad/s | `omega = 2 pi f`; sorted ascending |
| Frequency `f` | Hz | `f = omega / (2 pi)` |
| Time | s | |
| Energy | J | |
| Damping `gamma` | 1/s | Modal damping rate |
| Drive frequency `Omega` | rad/s | |
| Force amplitude | N | |
| Mode shapes | kg^(-1/2) | Mass-orthonormal columns: `V.T @ M @ V = I` |

Eigenvalues stored in `EigenSolution.eigenvalues` are `omega^2` in `1/s^2`.

## Models: `coupled_oscillators.models`

### `ChainParameters`

```python
@dataclass(frozen=True)
class ChainParameters:
    n_masses: int = 8
    masses: float | Sequence[float] = 1.0
    spring_constants: float | Sequence[float] = 1.0
    boundary: Literal["fixed", "free", "periodic"] = "fixed"
    k_left: float | None = None
    k_right: float | None = None
```

Frozen, validated parameter set. `__post_init__` normalizes `masses` to a tuple of length `N` (scalar broadcasts), `spring_constants` to a tuple of length `N-1` (fixed/free) or `N` (periodic), and resolves wall springs. `None` wall springs default to the adjacent coupling; for `N = 1` with a scalar spring input both default to that scalar.

- **Raises:** `TypeError` for non-integer `n_masses` (including `bool`), non-numeric entries; `ValueError` for `N < 1`, unknown boundary, non-finite or non-positive mass/coupling, wrong sequence length, negative or non-finite wall spring.
- **Class method:** `ChainParameters.uniform(n_masses=8, mass=1.0, spring_constant=1.0, boundary="fixed")`.
- **Properties:** `masses_array`, `couplings_array`, `is_uniform`.
- **Methods:** `to_dict() -> dict`.

### `OscillatorChain`

```python
class OscillatorChain:
    def __init__(self, params: ChainParameters | None = None) -> None
```

Assembles and stores the mass and stiffness matrices for validated parameters. `None` uses the default parameters. Raises `TypeError` for a non-`ChainParameters` argument.

- **Properties:** `n_masses`, `boundary`, `masses`, `couplings`, `k_left`, `k_right`, `inverse_mass`, `is_uniform`, `uniform_mass`, `uniform_coupling`. Returned arrays are copies. `uniform_mass`/`uniform_coupling` raise `ValueError` when not applicable.
- **Methods:**
  - `spring_list() -> list[tuple[int | None, int | None, float]]` — springs as `(i, j, k)`, with `None` for a wall and periodic wrap-around.
  - `mass_matrix()`, `stiffness_matrix()`, `dynamic_matrix()` — dense copies; dynamic matrix is `M^{-1/2} K M^{-1/2}`.
  - `potential(q)`, `kinetic(p)`, `total_energy(q, p)` — accept shape `(N,)` or `(n_times, N)`; return J.

## Analytical physics: `coupled_oscillators.physics`

### `AnalyticalModes`

Frozen dataclass with fields `frequencies` (rad/s, ascending), `modes` (`(N, N)` columns or `None` for periodic), `wave_numbers` (rad, in `[0, pi]`, aligned with frequencies), `mass`, `spring_constant`, `boundary`.

### Functions

| Function | Description |
|---|---|
| `dispersion_uniform(kappa, mass, spring_constant)` | Infinite-chain `omega = 2 sqrt(k/m) sin(kappa/2)`. `kappa` in rad. |
| `uniform_frequencies(n_masses, mass=1.0, spring_constant=1.0, boundary="fixed")` | Exact sorted angular frequencies in rad/s for a uniform chain. |
| `uniform_chain_reference(n_masses, mass=1.0, spring_constant=1.0, boundary="fixed")` | `AnalyticalModes` with real mass-orthonormal mode shapes and wave numbers. Raises `ValueError` for `boundary="periodic"` because degenerate modes have no unique real basis. |
| `kinetic_energy(p, masses)` | `0.5 * sum(p^2 / m)` over the last axis; J. |
| `potential_energy(q, stiffness)` | `0.5 q^T K q` over the last axis, tiny negative round-off clipped to zero; J. |
| `modal_coordinates(q, p, modes, masses)` | Returns `(eta, eta_dot) = (V^T M q, V^T p)` for one-dimensional `q`, `p`. |
| `inverse_participation_ratio(mode, masses)` | Mass-weighted IPR, `1/N <= IPR <= 1`; invariant under mode scaling. |
| `damped_transfer_function(omega, frequencies, modes, masses, drive_vector, damping, response_index=None)` | Complex steady-state response `q_hat` for `F(t) = F0 cos(Omega t)` with `V^T C V = 2 gamma I`; shape `(n_freq, N)` or `(n_freq,)` if `response_index` is given. Denominator uses `omega_n^2 - Omega^2 - 2 i gamma Omega`. Requires `damping > 0`. |

Common validation errors: length mismatches and non-finite inputs raise `ValueError`; non-integer indices raise `TypeError`; out-of-range mass index raises `IndexError`; zero mode weight raises `ValueError` in IPR.

## Numerical solvers: `coupled_oscillators.solvers`

Constants: `EIGEN_METHODS = ("dense", "jacobi")`, `TIME_METHODS = ("verlet", "rk4", "exact")`.

### `EigenSolution`

Frozen dataclass with fields `eigenvalues` (omega² in 1/s², clipped at zero), `frequencies` (rad/s), `modes` (`(N, N)` columns, M-orthonormal), `residuals` (relative per mode), `method`.

### Eigensolver functions

```python
jacobi_eigh(matrix, *, tol=1e-13, max_sweeps=100) -> tuple[np.ndarray, np.ndarray]
solve_eigenproblem(chain, method="dense") -> EigenSolution
```

- `jacobi_eigh`: cyclic Jacobi for a real symmetric square matrix. Returns `(eigenvalues ascending, eigenvectors as columns)`. Raises `ValueError` for non-square, empty, non-finite, significantly asymmetric input or invalid tolerance/sweeps; `TypeError` for non-integer `max_sweeps`; `RuntimeError` if not converged within `max_sweeps`.
- `solve_eigenproblem`: `method="dense"` uses `scipy.linalg.eigh(..., driver="evr")`; `method="jacobi"` uses `jacobi_eigh`. Raises `ValueError` for unknown method, non-finite matrix, or a significantly negative eigenvalue; `RuntimeError` for non-finite solver output. Eigenvalues `<= 1e-12 * lambda_max` are set to zero; modes are M-normalized and signed deterministically.

### Time propagators

```python
velocity_verlet(stiffness, inverse_mass, q0, p0, dt, n_steps, *, store_every=1)
    -> tuple[times, q, p]
rk4_integrate(stiffness, inverse_mass, q0, p0, dt, n_steps, *, store_every=1)
    -> tuple[times, q, p]
exact_propagate(chain, eigen, q0, p0, times) -> tuple[q, p]
```

- `velocity_verlet`: kick-drift-kick on `(q, p)`. `dt` may be negative for time reversal. Returns saved times `(n_saved,)`, `q` and `p` `(n_saved, N)`.
- `rk4_integrate`: classical RK4 on `(q, p)` with the same signature and return convention.
- For both: `n_steps >= 0` integer, `store_every >= 1` integer; first and final steps are always kept. Raises `ValueError` for bad `dt` (zero/non-finite), state shapes, non-finite state, negative `n_steps`, or `store_every < 1`; `TypeError` for non-integer `n_steps`/`store_every`.
- `exact_propagate`: evaluates the exact modal solution at arbitrary finite 1D `times` (unsorted and negative allowed). `q, p` have shape `(len(times), N)`. Zero modes use `t sinc(omega t / pi)` and need no branch. Raises `ValueError` for non-1D/non-finite times, wrong state shape, or mismatched eigen dimensions.

## Simulation: `coupled_oscillators.simulation`

### `SimulationResult`

Frozen dataclass with fields:

| Field | Type / shape | Meaning |
|---|---|---|
| `params` | `ChainParameters` | Normalized model |
| `times` | `(n_samples,)` s | Starts at 0, ends at `t_end` |
| `q`, `p` | `(n_samples, N)` | Displacement (m), canonical momentum (kg·m/s) |
| `eigen` | `EigenSolution` | Eigensystem used |
| `method` | str | `verlet`, `rk4`, or `exact` |
| `dt`, `requested_dt` | float, s | Actual and requested time step |
| `initial_mode` | int or None | One-based mode, or `None` for custom state |
| `amplitude` | float, m | Modal amplitude, or zero for custom state |
| `kinetic`, `potential`, `total` | `(n_samples,)` J | Energies |

Properties and methods:

- `n_masses`, `frequencies` (rad/s), `modes`, `n_steps` (true integration steps, independent of sampling).
- `initial_energy() -> float`.
- `max_energy_deviation() -> float` — max `|E - E0| / |E0|`; absolute deviation if `E0 = 0`.
- `relative_energy_drift() -> float` — `(E_final - E0) / |E0|`, or 0 for zero initial energy.
- `modal_energy_fractions() -> ndarray` — shape `(n_samples, N)`, rows sum to 1; zero rows for zero energy.
- `summary() -> dict` — JSON-friendly parameters, methods, frequencies in rad/s and Hz, residuals, energies, drift, minimum dominant modal fraction.

### `SimulationEngine`

```python
class SimulationEngine:
    def __init__(self, params: ChainParameters | None = None, eigen_method: str = "dense")
    def initial_state(self, mode=1, amplitude=0.1, q0=None, p0=None)
        -> tuple[q0, p0, initial_mode, amplitude]
    def run(self, t_end=20.0, dt=0.01, method="verlet", mode=1, amplitude=0.1,
            q0=None, p0=None, store_every=1) -> SimulationResult
```

- Solves the eigenproblem once at construction. Raises `TypeError` for invalid `params`; `ValueError` for unknown `eigen_method`.
- `initial_state`: with both `q0` and `p0` as `None`, returns a pure mode `(amplitude * V[:, mode-1], zeros, mode, amplitude)`. Otherwise uses the supplied state (missing component is zero), ignores `mode`, and returns `initial_mode=None`, `amplitude=0.0`. Raises `TypeError` for non-integer `mode`; `ValueError` for out-of-range mode, non-finite amplitude, wrong state shape, or non-finite state.
- `run`: validates `t_end > 0`, `dt > 0`, finite values, known method, and integer `store_every >= 1`. Sets `n_steps = max(1, ceil(t_end / dt - 1e-12))` and `dt_actual = t_end / n_steps`. Rejects `omega_max * dt_actual >= 2` for Verlet and `>= 2*sqrt(2)` for RK4. `exact` has no step limit. Returns a `SimulationResult`.

### `save_result`

```python
save_result(result: SimulationResult, output_dir: str | Path) -> dict[str, Path]
```

Writes `simulation_data.npz`, `observables.csv`, and `summary.json`, creating directories as needed. Returns `{"npz": ..., "csv": ..., "summary": ...}`. Raises `TypeError` if `result` is not a `SimulationResult`.

NPZ keys: `times_s`, `q_m`, `p_kg_m_s`, `kinetic_energy_J`, `potential_energy_J`, `total_energy_J`, `masses_kg`, `coupling_springs_N_m`, `k_left_N_m`, `k_right_N_m`, `stiffness_matrix_N_m`, `eigenfrequencies_rad_s`, `modes`.

CSV columns: `time_s`, `kinetic_energy_J`, `potential_energy_J`, `total_energy_J`, `q_1_m ... q_N_m`, `p_1_kg_m_s ... p_N_kg_m_s`.

## Analysis: `coupled_oscillators.analysis`

| Function | Returns | Notes |
|---|---|---|
| `benchmark_eigenproblem(n_values=(3,4,5,6,8), boundaries=("fixed","free","periodic"), methods=("dense","jacobi"), mass=1.0, spring_constant=1.0)` | `DataFrame` | Compares both solvers against closed-form uniform frequencies; columns include absolute/relative error, residual, orthogonality error, elapsed ms. |
| `nonuniform_crosscheck(n_masses=8, seed=7)` | `dict` | Dense vs Jacobi on one random fixed chain, masses `U(0.7,1.3)` kg, springs `U(0.6,1.4)` N/m. Cross-method check only. |
| `load_reference_modes(path=None)` | `dict` | Parses analytical reference JSON. Defaults to the installed package copy, then project `data/` copy. |
| `validate_reference_database(path=None, methods=("dense","jacobi"), rtol=1e-11)` | `DataFrame` | Error/residual/orthogonality and `passed` flag (`max_rel <= rtol`, residual `<= 1e-10`, orthogonality `<= 1e-10`). |
| `size_sweep(n_min=2, n_max=20, mass=1.0, spring_constant=1.0, boundary="fixed")` | `DataFrame` | Uniform chains over `N`; lowest/highest/bandwidth frequency and max relative analytic error. |
| `convergence_study(params=None, t_end=4.0, dts=(0.04,0.02,0.01,0.005), methods=("verlet","rk4"), mode=1, amplitude=0.1)` | `DataFrame` | Error against exact propagation on the same grid, energy deviation/drift, observed slope per method. Needs at least two distinct positive steps and only `verlet`/`rk4`. |
| `resonance_curve(params, drive_mass=0, response_mass=None, damping=0.05, force_amplitude=1.0, omega_min=0.0, omega_max=None, n_points=800)` | `DataFrame` | Columns `drive_frequency_rad_s`, `amplitude_m`, `amplitude_per_newton_m_per_N`. Indices are zero-based. `omega_max` defaults to `1.5 * max(eigenfrequency)`. Requires `damping > 0`, `force_amplitude > 0`, `0 <= omega_min < omega_max`, `n_points >= 2`. |
| `disorder_statistics(params=None, strengths=(0.0,0.05,0.1,0.2,0.4), n_realizations=40, seed=42)` | `DataFrame` | Mean/std IPR across seeded log-normal coupling disorder realizations, all modes and lower/upper halves. Default base: fixed uniform chain with 16 masses. |

Exceptions: analysis functions raise `TypeError` for wrong argument types (for example a string instead of `ChainParameters`) and `ValueError` for invalid step sets, frequency bounds, damping, strengths, `n_points`, or realization counts.

## Visualization: `coupled_oscillators.visualization`

All static functions return a Matplotlib `Figure`. If `path` is given, the figure is saved as PNG at 200 dpi with a white background and tight bounding box.

| Function | Purpose |
|---|---|
| `plot_mode_shapes(engine, modes=None, amplitude=1.0, path=None)` | Mode displacement profiles vs mass index. `modes` are one-based; default first up to six. |
| `plot_time_series(result, masses=None, path=None, max_masses=4)` | Displacement vs time for selected zero-based masses. Default up to four evenly spaced masses including both ends. |
| `plot_energy(result, path=None)` | Kinetic, potential, and total energy vs time. |
| `plot_dispersion(engine, path=None)` | Eigenfrequencies vs dimensionless wave number with infinite-chain curve for uniform chains; vs mode index for non-uniform chains. |
| `plot_resonance(curve, eigenfrequencies, path=None, title="Steady-state harmonic response")` | Amplitude curve with dotted lines at in-range eigenfrequencies. |
| `plot_convergence(frame, path=None)` | Log-log error and energy deviation vs `dt` for each method. |
| `plot_localization(frame, path=None)` | Mean IPR vs disorder strength with standard-deviation error bars and `1/N` reference line. |
| `plot_size_sweep(frame, path=None)` | Lowest and highest eigenfrequencies vs chain length with filled band. |
| `plot_dashboard(result, path=None)` | Four panels: selected trajectories, energy balance, lowest modes, eigenfrequency spectrum. |
| `build_interactive_figure(engine, result) -> plotly.graph_objects.Figure` | Three linked panels: mode shapes, all mass trajectories, energy. Use `fig.show()` in notebooks. |
| `save_interactive_html(engine, result, path="oscillator_dashboard.html", include_plotlyjs="cdn") -> Path` | Writes the Plotly dashboard. Use `include_plotlyjs=True` for a self-contained offline file. |

Input errors raise `ValueError` for missing DataFrame columns or out-of-range mode numbers, `TypeError` for non-integer mode/mass selectors, and `IndexError` for out-of-range mass indices.

## Command line: `coupled_oscillators.cli`

```bash
coupled-oscillators run [options]
coupled-oscillators benchmark [options]
```

`build_parser() -> argparse.ArgumentParser`; `main(argv=None) -> int` returns 0 on success and 2 for invalid physics/input errors (message on stderr).

`run` options: `--n-masses` (8), `--mass` (1.0 kg), `--spring` (1.0 N/m), `--boundary` (`fixed`), `--mode` (1), `--amplitude` (0.1 m), `--t-end` (20 s), `--dt` (0.01 s), `--method` (`verlet`), `--eigen-method` (`dense`), `--store-every` (1), `--output-dir` (`results/run`), `--inline-html`.

`benchmark` options: `--n-masses` (8), `--t-end` (4.0 s), `--dt` (0.01 s), `--seed` (42), `--disorder-realizations` (40), `--output-dir` (`results/benchmark`), `--inline-html`.

## Utilities: `coupled_oscillators.utils`

- `Timer` — context manager; `elapsed` in seconds, `elapsed_ms` in milliseconds.
- `ensure_directory(path) -> Path` — creates a directory and parents.
- `relative_error(approx, exact) -> ndarray` — `|a - e| / max(|e|, tiny)`; absolute error at exact zeros.
- `to_jsonable(value)` — recursive conversion of NumPy arrays/scalars and `Path` to JSON types; non-finite floats become `None`.
- `write_json(path, payload) -> Path` — formatted UTF-8 JSON with trailing newline.

## Quick reference example

```python
import numpy as np
from coupled_oscillators import (
    ChainParameters, SimulationEngine, convergence_study,
    resonance_curve, save_result,
)
from coupled_oscillators.visualization import plot_dashboard

params = ChainParameters.uniform(6, mass=1.0, spring_constant=1.0, boundary="fixed")
engine = SimulationEngine(params)
result = engine.run(t_end=20.0, dt=0.01, method="verlet", mode=2, amplitude=0.1)
print(result.frequencies)                         # rad/s
print(result.max_energy_deviation())              # relative
plot_dashboard(result, path="dashboard.png")
save_result(result, "results/demo")

frame = convergence_study(params=ChainParameters.uniform(4), t_end=4.0)
curve = resonance_curve(params, drive_mass=5, response_mass=5, damping=0.05)
```

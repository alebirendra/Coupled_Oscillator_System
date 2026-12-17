# Coupled Oscillator System

A scientific Python package for normal modes, eigenfrequencies, and dynamics of one-dimensional coupled oscillator chains. It is designed for undergraduate and graduate physics teaching, research prototyping, and numerical-method validation.

The package models a chain of point masses connected by nearest-neighbour Hookean springs, with fixed, free, or periodic boundaries. It supports arbitrary positive masses and springs, analytic uniform-chain references, two independent eigensolvers, three time propagators, driven resonance, disorder-induced localization, reproducible parameter sweeps, static and interactive visualizations, and an automated validation suite.

![Four-panel simulation dashboard](results/benchmark/figures/dashboard.png)

## Scientific scope

- **Model:** small displacements about equilibrium in one dimension; massless springs; linear Hooke's law; point masses.
- **Free dynamics:** `M q'' + K q = 0` with no damping or external drive.
- **Steady-state drive:** harmonic point force with uniform modal damping, solved in the frequency domain.
- **Boundaries:** fixed ends, free ends, and a periodic ring.
- **Not included:** nonlinear springs, large rotations, multi-dimensional lattices, damping in the free time integration, transient forced response, or parameter fitting. See [docs/limitations.md](docs/limitations.md).

## Features

| Area | Capabilities |
|---|---|
| Physics model | Arbitrary `N`, non-uniform masses and couplings, finite wall springs, fixed/free/periodic boundaries, validated parameters with SI units |
| Eigensolvers | Dense symmetric reduction with LAPACK (`scipy.linalg.eigh`, driver `evr`) and an independent cyclic Jacobi implementation; mass-orthonormal modes and residuals |
| Time integration | Exact modal propagator, velocity Verlet (symplectic, second order), classical RK4 (fourth order); stability checks for explicit steps |
| Analysis | Analytical frequency errors, 16-case reference database, integrable convergence study, chain-length sweep, steady-state resonance curve, seeded disorder-localization ensemble, non-uniform dense-vs-Jacobi cross-check |
| Visualization | Matplotlib mode shapes, trajectories, energy, dispersion, resonance, convergence, localization, size-sweep, and four-panel dashboard; Plotly interactive HTML dashboard with three linked panels |
| Interface | Command-line tool (`run`, `benchmark`), Streamlit application, five executable notebooks, two example scripts |
| Outputs | NPZ arrays, CSV observables, JSON summaries, PNG figures, interactive HTML, Markdown reports |
| Quality | 150 pytest checks, physical conservation checks, analytical references, deterministic seeds, headless script support |

## Validation at a glance

All numbers in this table were measured by `coupled-oscillators benchmark` and `pytest` in the project workspace on 2026-12-17. Full details are in [docs/validation.md](docs/validation.md) and [results/benchmark/validation_report.md](results/benchmark/validation_report.md).

| Check | Result |
|---|---|
| Eigenfrequencies vs exact uniform-chain formulas (36 cases, both solvers, `N = 3..12`) | max relative error `1.45e-14` |
| Analytical reference database (16 cases × 2 solvers) | all 32 pass; max relative error `8.58e-15` |
| Eigenpair residual / M-orthogonality, uniform benchmark | `6.47e-14` / `1.12e-14` |
| Disordered chain, dense vs Jacobi | max relative eigenvalue difference `1.69e-14`; residuals `6.89e-16` and `1.47e-16` |
| Velocity Verlet observed order | `2.000` (theory 2) |
| RK4 observed order | `4.001` (theory 4) |
| Finest-step error at `t = 4 s`, mode 1, `dt = 0.005 s` | Verlet `4.36e-8 m`; RK4 `8.39e-14 m` |
| Fixed-chain maximum relative energy deviation, `N = 8`, Verlet, `dt = 0.01 s`, `t = 4 s` | `2.92e-6` |
| Representative run: `N = 6`, mode 2, Verlet, `t = 20 s`, `dt = 0.01 s` | max relative energy deviation `1.88e-5`; modal-2 energy fraction stays `1.0` |
| Automated test suite | **150 tests pass** in 5–7 s (Python 3.12.3) |

**Evidence levels.** Uniform-chain frequencies and modes are verified against independent closed-form references. The non-uniform and disordered chains have no closed-form reference; they are checked by residuals, orthogonality, and agreement between two independent eigensolvers. Convergence slopes are measured against exact modal propagation. Resonance and disorder results are numerical experiments with stated assumptions.

## Project structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── app.py                         # Streamlit interface (separate from the engine)
├── data/
│   └── reference_modes.json       # 16 analytical reference cases (SymPy, 50 digits)
├── docs/
│   ├── physics_theory.md
│   ├── numerical_methods.md
│   ├── validation.md
│   ├── limitations.md
│   └── api.md
├── examples/
│   ├── basic_example.py
│   └── advanced_example.py
├── notebooks/
│   ├── 01_introduction.ipynb
│   ├── 02_physics_model.ipynb
│   ├── 03_numerical_simulation.ipynb
│   ├── 04_visualization.ipynb
│   └── 05_validation.ipynb
├── scripts/
│   ├── generate_reference_data.py
│   ├── build_notebooks.py
│   └── performance_benchmark.py
├── src/coupled_oscillators/
│   ├── __init__.py
│   ├── models.py                  # ChainParameters, OscillatorChain, stiffness assembly
│   ├── physics.py                 # Closed-form relations, energies, transfer function, IPR
│   ├── solvers.py                 # Dense/Jacobi eigensolvers and time propagators
│   ├── simulation.py              # SimulationEngine, SimulationResult, data export
│   ├── analysis.py                # Benchmarks, convergence, resonance, disorder, sweeps
│   ├── visualization.py           # Matplotlib and Plotly figures
│   ├── cli.py                     # Command-line interface and report generation
│   ├── utils.py                   # JSON conversion, timing, relative error
│   └── data/reference_modes.json  # Installed copy of the analytical references
├── tests/
│   ├── conftest.py
│   ├── test_physics.py            # 50 tests
│   ├── test_solvers.py            # 30 tests
│   ├── test_simulation.py         # 43 tests
│   ├── test_validation.py         # 23 tests
│   └── test_cli.py                # 4 tests
└── results/                       # Generated outputs (kept as evidence)
```

## Installation

Python 3.10 or newer is required; the results here were produced with Python 3.12.3.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

For notebook, Streamlit, and test dependencies in one step:

```bash
pip install -e ".[dev]"
python -m ipykernel install --sys-prefix --name python3   # optional, for notebooks
```

Core runtime dependencies: NumPy, SciPy, SymPy, Matplotlib, Pandas, Plotly. Testing and interactive extras: pytest, nbformat, nbclient, ipykernel, Streamlit. No GPU or compiled extension is required.

## Quick start

### Command line

```bash
# One simulation: N=6, mode 2, velocity Verlet, 20 s at dt=0.01 s
coupled-oscillators run --n-masses 6 --mode 2 --amplitude 0.1 \
    --t-end 20 --dt 0.01 --method verlet --output-dir results/example_run

# Full validation suite, tables, figures, and report (about 4–5 s here)
coupled-oscillators benchmark --output-dir results/benchmark

# Equivalent module invocation if the console script is not on PATH
python -m coupled_oscillators.cli --help
```

`run` accepts `--boundary {fixed,free,periodic}`, `--mass`, `--spring`, `--mode`, `--amplitude`, `--t-end`, `--dt`, `--method {verlet,rk4,exact}`, `--eigen-method {dense,jacobi}`, `--store-every`, and `--inline-html`. Invalid physics, unstable steps, and bad shapes produce a clear error and exit code 2. The `benchmark` output is in [results/benchmark](results/benchmark).

### Python API

```python
from coupled_oscillators import ChainParameters, SimulationEngine, save_result

params = ChainParameters(
    n_masses=4,
    masses=[1.0, 1.7, 0.8, 1.3],
    spring_constants=[2.0, 1.1, 2.4],   # N-1 couplings for fixed/free; N for periodic
    boundary="fixed",
    k_left=1.2,
    k_right=0.9,
)
engine = SimulationEngine(params)          # dense eigensolver by default
print(engine.frequencies)                  # rad/s, ascending

result = engine.run(t_end=4.0, dt=0.01, method="verlet", mode=2, amplitude=0.1)
print(result.summary()["max_relative_energy_deviation"])
paths = save_result(result, "results/my_run")   # NPZ, CSV, JSON
```

Custom initial states use canonical momentum `p = M q_dot`:

```python
import numpy as np
result = engine.run(t_end=3.0, dt=0.01, method="exact", q0=np.array([0.02, 0, 0, 0]),
                    p0=np.zeros(4))
```

### Streamlit application

```bash
streamlit run app.py
```

The app provides parameter controls, mode shapes, trajectories, energy, dispersion, resonance, convergence, interactive Plotly output, and NPZ/CSV/JSON downloads. The interface calls the same validated engine and does not contain physics formulas of its own apart from explanatory text. In this environment the app was opened in the preview browser: the overview page loaded, **Run simulation** produced the summary for the default 8-mass chain (2000 steps, max relative energy deviation about `3e-6`), and the summary metrics were readable. The other tabs, downloads, and narrow mobile layouts were not individually inspected. When hosting behind a reverse proxy with a different WebSocket origin, start Streamlit with `--server.enableCORS false --server.enableXsrfProtection false` for that trusted preview environment.

### Notebooks and examples

```bash
jupyter lab notebooks/                              # if Jupyter is installed
python examples/basic_example.py                    # a few seconds
python examples/advanced_example.py                 # about 8 s here
python scripts/build_notebooks.py                   # rebuild and execute all five notebooks
python scripts/performance_benchmark.py             # timing study (~38 s)
python scripts/generate_reference_data.py           # regenerate the SymPy reference JSON
```

The five notebooks are stored with executed outputs:

1. `01_introduction.ipynb` — model, frequencies, mode shapes, dispersion, single-mode run.
2. `02_physics_model.ipynb` — matrices, SymPy characteristic polynomial, orthogonality, modal energy.
3. `03_numerical_simulation.ipynb` — integrator comparison, convergence, long-time energy, stability guard.
4. `04_visualization.ipynb` — static dashboard, interactive Plotly notebook output, dispersion, resonance, sweeps, localization.
5. `05_validation.ipynb` — analytical benchmarks, reference database, cross-method check, convergence, single-oscillator resonance.

Each notebook was executed from the project root with `nbclient`; all cells completed without errors and outputs are stored in the files.

## Model and parameters

For `N` masses with displacements `q_j(t)`, mass matrix `M = diag(m_j)`, and symmetric stiffness matrix `K`, the free equation of motion is `M q'' + K q = 0`. The generalized eigenproblem is

```text
K v_n = omega_n^2 M v_n,        v_r^T M v_s = delta_rs.
```

`solve_eigenproblem` forms `A = M^(-1/2) K M^(-1/2)` and diagonalizes it. The physical modes are `v_n = M^(-1/2) u_n`.

| Parameter | Meaning | Units | Rules |
|---|---|---|---|
| `n_masses` | Number of oscillators `N` | — | Integer `>= 1` |
| `masses` | Scalar or length-`N` sequence | kg | Finite, strictly positive |
| `spring_constants` | Scalar or sequence: length `N-1` for fixed/free, `N` for periodic | N/m | Finite, strictly positive |
| `boundary` | `fixed`, `free`, or `periodic` | — | Case-insensitive string |
| `k_left`, `k_right` | Wall springs for fixed ends | N/m | Finite, `>= 0`; `None` defaults to adjacent coupling |
| `amplitude` | Initial modal displacement | m | Finite; zero is allowed |
| `mode` | One-based mode index for pure-mode start | — | Integer in `[1, N]` |
| `t_end`, `dt` | Final time and requested step | s | Finite, strictly positive |
| `store_every` | Sample thinning interval | steps | Integer `>= 1`; first and last samples always kept |

`M` is in kg, `K` in N/m = kg/s², `A` and `omega^2` in 1/s², `omega` in rad/s, canonical momentum `p` in kg·m/s, and energy in J. `ChainParameters` normalizes all inputs to immutable tuples, so invalid parameters fail early with an informative message.

### Boundaries

- **Fixed:** mass 1 is attached to a left wall by `k_left`; mass `N` is attached to a right wall by `k_right`. For a uniform chain the default wall springs equal the coupling. No zero mode.
- **Free:** no wall springs. Uniform translation is a zero-frequency mode. For `N = 1`, `K = 0`.
- **Periodic:** springs `j = 1..N` connect mass `j` to mass `j+1 (mod N)`. For `N = 2`, both springs act between the same pair, so relative stiffness is `k_1 + k_2`. A one-mass self-loop exerts no net force.

## Numerical methods

- **Dense eigensolver (default):** symmetric reduction followed by LAPACK `dsyevr`. Cost `O(N^3)`, memory `O(N^2)`. Measured at `0.23 ms` (`N=8`) to `14.4 ms` (`N=128`) on this machine.
- **Cyclic Jacobi:** independent high-accuracy reference solver for small matrices. Cost `O(s N^3)` for `s` sweeps. Measured at `5.9 ms` (`N=8`) to `2.17 s` (`N=64`).
- **Exact modal propagation:** evaluates `cos(omega t)` and `t sinc(omega t / pi)`, so zero modes need no special branch. Error is limited by the eigenproblem and round-off; no time-step stability limit.
- **Velocity Verlet:** symplectic, time-reversible, second order. Stable for `omega_max * dt < 2`. Energy error stays bounded in the tests.
- **RK4:** fourth order; accurate at practical step sizes but not symplectic. Stable for `omega_max * dt < 2*sqrt(2)`. Energy can drift over very long runs.
- **Time grid:** the actual step is `t_end / ceil(t_end / dt_requested)`, never larger than requested, so the grid ends exactly at `t_end`. `SimulationResult.dt` reports the actual step and `SimulationResult.n_steps` reports the true integration-step count even when `store_every > 1`.
- **Stability guard:** explicit methods reject steps beyond their linear stability limit. Use `--method exact` for long steps.

Algorithms, stability analysis, complexity, and the full performance table are in [docs/numerical_methods.md](docs/numerical_methods.md).

## Output files

A CLI run or `save_result` writes:

- `simulation_data.npz` — times, `q`, `p`, energies, masses, couplings, wall springs, stiffness matrix, eigenfrequencies, modes.
- `observables.csv` — `time_s`, kinetic/potential/total energy, and `q_j`, `p_j` columns with units in the names.
- `summary.json` — parameters, methods, eigenfrequencies in rad/s and Hz, residuals, energy diagnostics, dominant modal fraction.
- Static PNG figures and a Markdown report from the CLI.
- `dashboard.html` — Plotly dashboard with mode shapes, all mass trajectories, and energy. The default uses the Plotly CDN; `--inline-html` embeds Plotly.js for offline use (about 4–5 MB).

## Example results

Uniform fixed chain, five unit masses and unit springs: `omega = [0.6180, 1.1756, 1.6180, 1.9021, 1.9890] rad/s`.

![Normal mode shapes](results/benchmark/figures/mode_shapes.png)

![Convergence study](results/benchmark/figures/convergence.png)

![Driven resonance](results/benchmark/figures/resonance.png)

![Disorder localization](results/benchmark/figures/localization.png)

Additional outputs are in [results/example_run](results/example_run), [results/basic_example](results/basic_example), [results/advanced_example](results/advanced_example), [results/notebooks](results/notebooks), and [results/performance](results/performance).

## Reproducibility

From a clean checkout:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
coupled-oscillators benchmark --output-dir results/benchmark --inline-html
python examples/basic_example.py
python examples/advanced_example.py
python scripts/performance_benchmark.py
python scripts/build_notebooks.py
```

- Random inputs use explicit seeds (`numpy.random.default_rng`): disorder `seed=42`, non-uniform cross-check `seed=7`, notebook examples use stated seeds.
- Eigensolver mode signs are fixed deterministically: the largest-magnitude component of each mode is positive.
- The reference JSON is regenerated from symbolic expressions, not from the numerical solvers.
- Timing values are machine-dependent; accuracy values are deterministic for a given platform and library set.
- `results/benchmark/benchmark_summary.json` records the UTC generation time and package version.

## Testing

```bash
pytest -q
```

The 150 tests cover parameter validation, matrix assembly, analytical frequencies and modes, energy and modal fractions, conservation of total momentum for free and periodic chains, center-of-mass motion, superposition, reproducibility, export round trips, stability limits, Jacobi properties, convergence orders, reference data, resonance against closed-form and direct linear solves, disorder ensemble reproducibility, and CLI output files. The suite runs in 5–7 s here across repeated runs.

## Documentation

- [Physics theory](docs/physics_theory.md) — derivations, governing equations, boundaries, units, analytical solutions, damping, localization, references.
- [Numerical methods](docs/numerical_methods.md) — algorithms, stability, convergence, complexity, performance.
- [Validation](docs/validation.md) — benchmarks, conservation checks, test matrix, evidence levels, limitations of validation.
- [Limitations](docs/limitations.md) — physical, numerical, and software limits, and future work.
- [API reference](docs/api.md) — public classes and functions, inputs, outputs, exceptions.

## Limitations

Key limits: linear Hookean springs and small displacements only; 1D point-mass chain; free dynamics have no damping; resonance uses steady-state uniform modal damping with no transient; disorder is coupling-only log-normal noise; eigenvalues at or below `1e-12 * lambda_max` are treated as exact zeros, which excludes physically real modes softer than about `1e-6 * omega_max`; dense eigensolvers are intended for chain sizes from a few to a few hundred masses; Jacobi is a validation solver and is slow above `N ~ 64`. Read [docs/limitations.md](docs/limitations.md) before using the code outside its regime.

## References

1. S. T. Thornton and J. B. Marion, *Classical Dynamics of Particles and Systems*, 5th ed., Brooks/Cole, 2004.
2. J. R. Taylor, *Classical Mechanics*, University Science Books, 2005.
3. H. Goldstein, C. P. Poole, and J. L. Safko, *Classical Mechanics*, 3rd ed., Addison-Wesley, 2002.
4. L. Meirovitch, *Fundamentals of Vibrations*, McGraw-Hill, 2001.
5. N. W. Ashcroft and N. D. Mermin, *Solid State Physics*, Saunders, 1976.
6. P. W. Anderson, "Absence of diffusion in certain random lattices," *Physical Review* **109**, 1492 (1958).
7. G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., Johns Hopkins University Press, 2013.
8. E. Hairer, C. Lubich, and G. Wanner, *Geometric Numerical Integration*, 2nd ed., Springer, 2006.
9. W. H. Press et al., *Numerical Recipes: The Art of Scientific Computing*, 3rd ed., Cambridge University Press, 2007.
10. E. Anderson et al., *LAPACK Users' Guide*, 3rd ed., SIAM, 1999.
11. P. Virtanen et al., "SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python," *Nature Methods* **17**, 261–272 (2020).
12. C. R. Harris et al., "Array programming with NumPy," *Nature* **585**, 357–362 (2020).
13. A. Meurer et al., "SymPy: symbolic computing in Python," *PeerJ Computer Science* **3**, e103 (2017).
14. J. D. Hunter, "Matplotlib: A 2D Graphics Environment," *Computing in Science & Engineering* **9**, 90–95 (2007).

## License

MIT License. See [LICENSE](LICENSE).

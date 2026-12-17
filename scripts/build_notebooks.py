"""Build and execute the five example notebooks.

Run from the project root:

    python scripts/build_notebooks.py

Requires ``nbformat``, ``nbclient``, and ``ipykernel``. Each notebook is
executed from the project root so that all outputs are stored in the ``.ipynb``
file and figures/tables land in ``results/notebooks``.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"

SETUP = """\
%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from IPython.display import display

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
OUT = ROOT / "results" / "notebooks"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 140)
print("Project root:", ROOT)
"""


def notebook(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    return nbf.v4.new_notebook(
        cells=[
            nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text)
            for kind, text in cells
        ],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
    )


def build_01() -> nbf.NotebookNode:
    return notebook(
        [
            (
                "md",
                "# 01 — Introduction to coupled oscillator chains\n\n"
                "This notebook introduces the model: $N$ point masses connected by nearest-neighbour "
                "Hookean springs. We compute normal modes and eigenfrequencies, inspect the mode shapes "
                "and dispersion relation, and run a single-mode simulation.\n\n"
                "**Learning goals**\n\n"
                "- Build a validated chain model and solve the generalized eigenproblem.\n"
                "- Interpret angular eigenfrequencies, mode shapes, and the frequency band.\n"
                "- Run a time simulation and check energy conservation.",
            ),
            ("md", "## Setup\n\nImport the package and choose an output folder for notebook figures."),
            ("code", SETUP),
            (
                "code",
                "from coupled_oscillators import ChainParameters, SimulationEngine\n"
                "from coupled_oscillators.visualization import (\n"
                "    plot_mode_shapes, plot_dispersion, plot_time_series, plot_energy,\n"
                ")\n\n"
                "params = ChainParameters.uniform(n_masses=5, mass=1.0, spring_constant=1.0, boundary='fixed')\n"
                "engine = SimulationEngine(params)\n\n"
                "frequencies = pd.DataFrame({\n"
                "    'mode n': np.arange(1, params.n_masses + 1),\n"
                "    'omega (rad/s)': engine.frequencies,\n"
                "    'f (Hz)': engine.frequencies / (2 * np.pi),\n"
                "    'period (s)': 2 * np.pi / engine.frequencies,\n"
                "})\n"
                "display(frequencies.round(6))",
            ),
            (
                "md",
                "## Mode shapes and dispersion relation\n\n"
                "The lowest mode has no interior node and the highest mode alternates sign at every mass. "
                "For a uniform chain the discrete points lie exactly on the infinite-chain curve "
                "$\\omega(\\kappa) = 2\\sqrt{k/m}\\,\\sin(\\kappa/2)$ evaluated at "
                "$\\kappa_n = n\\pi/(N+1)$.",
            ),
            (
                "code",
                "fig = plot_mode_shapes(engine, modes=[1, 2, 3, 4, 5], amplitude=0.1)\n"
                "fig.savefig(OUT / '01_mode_shapes.png', dpi=150, bbox_inches='tight')\n"
                "plt.show()\n\n"
                "fig = plot_dispersion(engine)\n"
                "fig.savefig(OUT / '01_dispersion.png', dpi=150, bbox_inches='tight')\n"
                "plt.show()",
            ),
            (
                "md",
                "The fundamental frequency is below $\\omega_0=\\sqrt{k/m}=1$ rad/s, while the highest "
                "frequency approaches $2\\omega_0=2$ rad/s from below. Longer chains fill the band "
                "$0<\\omega<2\\omega_0$ more densely.",
            ),
            ("md", "## A single-mode simulation\n\nStart in mode 2 with a 0.1 m modal amplitude and integrate with velocity Verlet."),
            (
                "code",
                "result = engine.run(t_end=20.0, dt=0.01, method='verlet', mode=2, amplitude=0.1)\n"
                "print(f'Steps: {result.n_steps}, samples: {result.times.size}, actual dt: {result.dt:.6g} s')\n"
                "print(f'Initial energy: {float(result.total[0]):.10g} J')\n"
                "print(f'Exact pure-mode energy 1/2*omega^2*A^2: {0.5 * engine.frequencies[1]**2 * 0.1**2:.10g} J')\n"
                "print(f'Maximum relative energy deviation: {result.max_energy_deviation():.3e}')\n"
                "print(f'Minimum modal-2 energy fraction: {result.modal_energy_fractions()[:, 1].min():.12f}')\n\n"
                "fig = plot_time_series(result, masses=[0, 2, 4])\n"
                "fig.savefig(OUT / '01_time_series.png', dpi=150, bbox_inches='tight')\n"
                "plt.show()\n\n"
                "fig = plot_energy(result)\n"
                "fig.savefig(OUT / '01_energy.png', dpi=150, bbox_inches='tight')\n"
                "plt.show()",
            ),
            (
                "md",
                "Velocity Verlet is symplectic and second order. Its relative energy error stays at the "
                "$10^{-5}$ level for this step size and does not grow over the run. In a pure normal mode "
                "the modal energy fractions remain $(0, 1, 0, 0, 0)$ up to round-off.",
            ),
            (
                "md",
                "**Next:** `02_physics_model.ipynb` derives and checks the matrices, the eigenproblem, "
                "and modal energy. `03_numerical_simulation.ipynb` compares integrators. "
                "`04_visualization.ipynb` builds interactive figures. `05_validation.ipynb` summarizes "
                "the automated validation.",
            ),
        ]
    )


def build_02() -> nbf.NotebookNode:
    return notebook(
        [
            (
                "md",
                "# 02 — Physics model and analytical checks\n\n"
                "We inspect the stiffness matrix $K$ and mass matrix $M$, verify the generalized "
                "eigenproblem $K V = M V\\,\\mathrm{diag}(\\omega^2)$ with "
                "$V^\\mathsf{T} M V = I$, derive the characteristic polynomial for a small uniform "
                "chain with SymPy, and check modal energy conservation.",
            ),
            ("code", SETUP),
            (
                "code",
                "import sympy as sp\n"
                "from coupled_oscillators import (\n"
                "    ChainParameters, OscillatorChain, SimulationEngine, uniform_chain_reference,\n"
                ")\n"
                "from coupled_oscillators.physics import modal_coordinates\n\n"
                "params = ChainParameters(\n"
                "    n_masses=4,\n"
                "    masses=[1.0, 1.7, 0.8, 1.3],\n"
                "    spring_constants=[2.0, 1.1, 2.4],\n"
                "    k_left=1.2,\n"
                "    k_right=0.9,\n"
                "    boundary='fixed',\n"
                ")\n"
                "chain = OscillatorChain(params)\n"
                "K = chain.stiffness_matrix()\n"
                "M = chain.mass_matrix()\n"
                "print('M =')\n"
                "display(M)\n"
                "print('K =')\n"
                "display(K)\n"
                "print('K symmetric:', np.allclose(K, K.T))\n"
                "print('K eigenvalues:', np.linalg.eigvalsh(K))",
            ),
            (
                "md",
                "## SymPy check: characteristic polynomial for a uniform three-mass fixed chain\n\n"
                "With equal masses $m$ and equal springs $k$, the stiffness matrix is tridiagonal with "
                "$2k$ on the diagonal and $-k$ on the off-diagonals. Solving "
                "$\\det(K-\\omega^2 M)=0$ in $x=\\omega^2$ gives the three squared frequencies.",
            ),
            (
                "code",
                "m, k, x = sp.symbols('m k x', positive=True)\n"
                "K3 = sp.Matrix([[2*k, -k, 0], [-k, 2*k, -k], [0, -k, 2*k]])\n"
                "M3 = m * sp.eye(3)\n"
                "polynomial = sp.factor((K3 - x * M3).det())\n"
                "squared_frequencies = sp.solve(polynomial, x)\n"
                "print('Characteristic polynomial:', polynomial)\n"
                "print('Squared frequencies:', squared_frequencies)\n\n"
                "numeric_m, numeric_k = 1.7, 2.3\n"
                "symbolic_values = sorted(float(sp.N(value.subs({m: numeric_m, k: numeric_k}), 30)) for value in squared_frequencies)\n"
                "engine_uniform = SimulationEngine(ChainParameters.uniform(3, numeric_m, numeric_k, 'fixed'))\n"
                "print('Symbolic omega^2:', symbolic_values)\n"
                "print('Numerical omega^2:', engine_uniform.eigen.eigenvalues)\n"
                "np.testing.assert_allclose(engine_uniform.eigen.eigenvalues, symbolic_values, rtol=1e-12)\n"
                "print('SymPy and numerical eigenvalues agree.')",
            ),
            (
                "md",
                "## Eigenproblem residual and orthogonality for the non-uniform chain\n\n"
                "The solver returns columns of $V$ normalized so that $V^\\mathsf{T} M V = I$.",
            ),
            (
                "code",
                "engine = SimulationEngine(params)\n"
                "V = engine.modes\n"
                "omega2 = engine.eigen.eigenvalues\n"
                "residual = K @ V - (M @ V) * omega2[None, :]\n"
                "gram = V.T @ M @ V\n"
                "print('frequencies (rad/s):', engine.frequencies)\n"
                "print('max |K V - M V omega^2|:', np.max(np.abs(residual)))\n"
                "print('max |V^T M V - I|:', np.max(np.abs(gram - np.eye(4))))\n"
                "np.testing.assert_allclose(residual, 0.0, atol=1e-11)\n"
                "np.testing.assert_allclose(gram, np.eye(4), atol=1e-11)\n\n"
                "# Compare a uniform chain with the closed-form sine modes.\n"
                "reference = uniform_chain_reference(5, 1.2, 2.0, 'fixed')\n"
                "uniform_engine = SimulationEngine(ChainParameters.uniform(5, 1.2, 2.0, 'fixed'))\n"
                "overlap = np.abs(reference.modes.T @ (1.2 * uniform_engine.modes))\n"
                "np.testing.assert_allclose(overlap, np.eye(5), atol=1e-11)\n"
                "print('Numerical uniform modes match the closed-form sine modes (absolute overlaps = I).')",
            ),
            (
                "md",
                "## Normal coordinates and energy partition\n\n"
                "For $q=V\\eta$ with $V^\\mathsf{T} M V=I$, the total energy is\n\n"
                "$E=\\frac12\\dot\\eta^\\mathsf{T}\\dot\\eta+\\frac12\\eta^\\mathsf{T}\\mathrm{diag}(\\omega^2)\\eta$.\n\n"
                "We start from a superposition of modes 1 and 3 and integrate with the exact modal propagator.",
            ),
            (
                "code",
                "amplitudes = np.array([0.08, 0.0, -0.05, 0.0])\n"
                "q0 = V @ amplitudes\n"
                "p0 = np.zeros(4)\n"
                "eta, eta_dot = modal_coordinates(q0, p0, V, chain.masses)\n"
                "print('Normal coordinates at t=0:', eta)\n"
                "np.testing.assert_allclose(eta, amplitudes, atol=1e-13)\n"
                "np.testing.assert_allclose(eta_dot, 0.0, atol=1e-15)\n\n"
                "result = engine.run(t_end=12.0, dt=0.02, method='exact', q0=q0, p0=p0)\n"
                "fractions = result.modal_energy_fractions()\n"
                "print('Maximum modal energy fraction in modes 2 and 4:', fractions[:, [1, 3]].max())\n"
                "print('Max |sum(modal fractions) - 1|:', np.max(np.abs(fractions.sum(axis=1) - 1.0)))\n"
                "print('Max relative energy deviation:', result.max_energy_deviation())\n"
                "display(pd.DataFrame({'mode': np.arange(1, 5), 'omega (rad/s)': result.frequencies, 'initial energy fraction': fractions[0]}).round(6))",
            ),
            (
                "md",
                "Modes 2 and 4 never receive energy because the initial state has zero projection on them. "
                "Total energy is constant to round-off and the modal fractions sum to one at every time. "
                "This is a direct numerical check of modal orthogonality and energy conservation.",
            ),
        ]
    )


def build_03() -> nbf.NotebookNode:
    return notebook(
        [
            (
                "md",
                "# 03 — Numerical simulation and integrator comparison\n\n"
                "We compare velocity Verlet and classical RK4 against the exact modal propagator, "
                "measure observed convergence orders, and examine energy behavior and the stability guard.",
            ),
            ("code", SETUP),
            (
                "code",
                "from coupled_oscillators import ChainParameters, SimulationEngine, convergence_study\n"
                "from coupled_oscillators.visualization import plot_convergence, plot_energy, plot_time_series\n\n"
                "params = ChainParameters.uniform(n_masses=4, mass=1.0, spring_constant=1.0, boundary='fixed')\n"
                "engine = SimulationEngine(params)\n"
                "print('Eigenfrequencies (rad/s):', engine.frequencies)",
            ),
            (
                "md",
                "## Same step size, three methods\n\n"
                "All runs start in mode 1 with amplitude 0.1 m and end at $t=4$ s. Error is the maximum "
                "absolute displacement difference from the exact solution on the same time grid.",
            ),
            (
                "code",
                "rows = []\n"
                "dt = 0.02\n"
                "exact = engine.run(t_end=4.0, dt=dt, method='exact', mode=1, amplitude=0.1)\n"
                "for method in ('verlet', 'rk4', 'exact'):\n"
                "    run = engine.run(t_end=4.0, dt=dt, method=method, mode=1, amplitude=0.1)\n"
                "    rows.append({\n"
                "        'method': method,\n"
                "        'n_steps': run.n_steps,\n"
                "        'max abs error vs exact (m)': float(np.max(np.abs(run.q - exact.q))),\n"
                "        'max relative energy deviation': run.max_energy_deviation(),\n"
                "        'final relative energy drift': run.relative_energy_drift(),\n"
                "    })\n"
                "display(pd.DataFrame(rows))",
            ),
            (
                "md",
                "## Convergence study\n\n"
                "Halving $\\Delta t$ reduces a second-order method's error by about $4$ and a fourth-order "
                "method's error by about $16$. The table reports the observed slope from a log-log fit.",
            ),
            (
                "code",
                "convergence = convergence_study(\n"
                "    params=params, t_end=4.0, dts=(0.04, 0.02, 0.01, 0.005), methods=('verlet', 'rk4')\n"
                ")\n"
                "convergence.to_csv(OUT / '03_convergence.csv', index=False)\n"
                "display(convergence)\n\n"
                "orders = convergence.groupby('method')['observed_order'].first()\n"
                "print(f\"Observed order: Verlet = {orders['verlet']:.4f}, RK4 = {orders['rk4']:.4f}\")\n"
                "assert 1.9 < orders['verlet'] < 2.1\n"
                "assert 3.8 < orders['rk4'] < 4.2\n\n"
                "fig = plot_convergence(convergence)\n"
                "fig.savefig(OUT / '03_convergence.png', dpi=150, bbox_inches='tight')\n"
                "plt.show()",
            ),
            (
                "md",
                "## Long-time energy behavior\n\n"
                "Verlet is symplectic: its energy error oscillates and stays bounded without secular drift. "
                "RK4 is more accurate at a given step size here, but it is not symplectic; its main "
                "advantage is fourth-order accuracy on short and moderate runs.",
            ),
            (
                "code",
                "fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False, constrained_layout=True)\n"
                "for method, color in (('verlet', '#1f77b4'), ('rk4', '#d62728')):\n"
                "    long_run = engine.run(t_end=200.0, dt=0.05, method=method, mode=1, amplitude=0.1)\n"
                "    deviation = np.abs(long_run.total - long_run.total[0]) / long_run.total[0]\n"
                "    axes[0].plot(long_run.times, deviation, color=color, label=method)\n"
                "    axes[1].plot(long_run.times, long_run.q[:, 0], color=color, label=method, alpha=0.8)\n"
                "    print(f'{method}: max relative energy deviation over 200 s = {deviation.max():.3e}')\n"
                "axes[0].set_xlabel('Time t (s)'); axes[0].set_ylabel('|E(t) - E(0)| / E(0)'); axes[0].set_yscale('log')\n"
                "axes[0].set_title('Energy deviation, dt = 0.05 s'); axes[0].legend(frameon=False); axes[0].grid(alpha=0.3)\n"
                "axes[1].set_xlabel('Time t (s)'); axes[1].set_ylabel('q_1 (m)'); axes[1].set_title('Mass 1 trajectory'); axes[1].legend(frameon=False); axes[1].grid(alpha=0.3)\n"
                "fig.savefig(OUT / '03_long_time_energy.png', dpi=150, bbox_inches='tight')\n"
                "plt.show()",
            ),
            (
                "md",
                "## Stability guard\n\n"
                "For harmonic modes, velocity Verlet requires $\\omega_{\\max}\\Delta t < 2$ and RK4 requires "
                "$\\omega_{\\max}\\Delta t < 2\\sqrt{2}$. The engine rejects unstable steps with an informative "
                "error instead of returning exploding numbers.",
            ),
            (
                "code",
                "for method, bad_dt in (('verlet', 5.0), ('rk4', 7.0)):\n"
                "    try:\n"
                "        engine.run(t_end=bad_dt, dt=bad_dt, method=method)\n"
                "    except ValueError as error:\n"
                "        print(f'{method}: {error}')",
            ),
            (
                "md",
                "The exact propagator has no time-step stability restriction because $\\Delta t$ enters only "
                "through the evaluation times $\\cos(\\omega_n t)$ and $\\sin(\\omega_n t)/\\omega_n$.",
            ),
        ]
    )


def build_04() -> nbf.NotebookNode:
    return notebook(
        [
            (
                "md",
                "# 04 — Scientific visualization and interactive exploration\n\n"
                "All figures are generated from computed engine results. This notebook shows the static "
                "dashboard, the dispersion relation, the driven resonance curve, and a linked Plotly "
                "dashboard that can be exported as HTML.",
            ),
            ("code", SETUP),
            (
                "code",
                "from plotly.offline import init_notebook_mode\n"
                "from coupled_oscillators import ChainParameters, SimulationEngine, resonance_curve\n"
                "from coupled_oscillators.visualization import (\n"
                "    build_interactive_figure, plot_dashboard, plot_dispersion, plot_localization,\n"
                "    plot_resonance, plot_size_sweep, save_interactive_html,\n"
                ")\n"
                "from coupled_oscillators.analysis import disorder_statistics, size_sweep\n\n"
                "init_notebook_mode(connected=True)\n\n"
                "params = ChainParameters.uniform(n_masses=8, mass=1.0, spring_constant=1.0, boundary='fixed')\n"
                "engine = SimulationEngine(params)\n"
                "result = engine.run(t_end=12.0, dt=0.01, method='verlet', mode=2, amplitude=0.1)\n"
                "print('Frequencies (rad/s):', np.round(engine.frequencies, 6))",
            ),
            (
                "md",
                "## Static four-panel dashboard\n\n"
                "The dashboard combines trajectories, the energy balance, the lowest mode shapes, and the "
                "eigenfrequency spectrum. Axes carry physical units.",
            ),
            (
                "code",
                "fig = plot_dashboard(result)\n"
                "fig.savefig(OUT / '04_dashboard.png', dpi=150, bbox_inches='tight')\n"
                "plt.show()",
            ),
            (
                "md",
                "## Interactive Plotly dashboard\n\n"
                "The figure below has three linked panels: mode shapes, displacement histories for every "
                "mass, and the energy balance. Hover to read values, click legend entries to hide traces, "
                "and use the toolbar to zoom, pan, or save a PNG. The same figure is written to "
                "`results/notebooks/04_interactive_dashboard.html`; by default the HTML loads plotly.js "
                "from a CDN, so it needs internet access. Pass `include_plotlyjs=True` for an offline file.",
            ),
            (
                "code",
                "figure = build_interactive_figure(engine, result)\n"
                "figure.show()\n"
                "html_path = save_interactive_html(engine, result, OUT / '04_interactive_dashboard.html')\n"
                "print('Saved interactive HTML:', html_path)",
            ),
            (
                "md",
                "## Dispersion relation and resonance\n\n"
                "Left: discrete eigenfrequencies compared with the infinite-chain dispersion curve. "
                "Right: steady-state displacement amplitude of the driven last mass for a five-mass chain "
                "with modal damping $\\gamma=0.05\\,\\mathrm{s}^{-1}$. Dotted lines mark the undamped "
                "eigenfrequencies.",
            ),
            (
                "code",
                "forced_params = ChainParameters.uniform(5)\n"
                "forced_engine = SimulationEngine(forced_params)\n"
                "curve = resonance_curve(\n"
                "    forced_params, drive_mass=4, response_mass=4, damping=0.05,\n"
                "    force_amplitude=1.0, omega_min=0.0, n_points=1000,\n"
                ")\n"
                "curve.to_csv(OUT / '04_resonance_curve.csv', index=False)\n\n"
                "fig = plot_dispersion(engine)\n"
                "fig.savefig(OUT / '04_dispersion.png', dpi=150, bbox_inches='tight')\n"
                "plt.show()\n\n"
                "fig = plot_resonance(\n"
                "    curve, forced_engine.frequencies,\n"
                "    title='Driven response of the last mass (N=5, gamma=0.05 1/s)',\n"
                ")\n"
                "fig.savefig(OUT / '04_resonance.png', dpi=150, bbox_inches='tight')\n"
                "plt.show()\n\n"
                "peak = curve.loc[curve['amplitude_m'].idxmax()]\n"
                "print(f\"Peak sampled drive frequency: {peak['drive_frequency_rad_s']:.4f} rad/s\")\n"
                "print(f\"Peak sampled amplitude: {peak['amplitude_m']:.4f} m\")",
            ),
            (
                "md",
                "The response has five resonances near the five eigenfrequencies, with different peak "
                "heights because the mode shapes have different amplitudes at the driven and measured mass. "
                "The peak is shifted slightly below the undamped eigenfrequency by damping.",
            ),
            (
                "md",
                "## Parameter sweep and disorder localization\n\n"
                "These two figures show how the frequency band grows with chain length and how coupling "
                "disorder localizes the upper modes of a 16-mass chain. The disorder ensemble is seeded "
                "and reproducible.",
            ),
            (
                "code",
                "sweep = size_sweep(n_min=2, n_max=24, boundary='fixed')\n"
                "sweep.to_csv(OUT / '04_size_sweep.csv', index=False)\n"
                "fig = plot_size_sweep(sweep)\n"
                "fig.savefig(OUT / '04_size_sweep.png', dpi=150, bbox_inches='tight')\n"
                "plt.show()\n\n"
                "disorder = disorder_statistics(\n"
                "    ChainParameters.uniform(16), strengths=(0.0, 0.05, 0.1, 0.2, 0.4, 0.6),\n"
                "    n_realizations=40, seed=42,\n"
                ")\n"
                "disorder.to_csv(OUT / '04_disorder.csv', index=False)\n"
                "display(disorder.round(6))\n"
                "fig = plot_localization(disorder)\n"
                "fig.savefig(OUT / '04_localization.png', dpi=150, bbox_inches='tight')\n"
                "plt.show()",
            ),
            (
                "md",
                "At zero disorder the mean IPR equals $3/(2(N+1)) = 0.088235$ for all 16 modes, the known "
                "value for sine modes. Stronger disorder raises the mean IPR of the upper half of the "
                "spectrum, which signals localization. These are numerical experiment results for the "
                "stated log-normal coupling model.",
            ),
        ]
    )


def build_05() -> nbf.NotebookNode:
    return notebook(
        [
            (
                "md",
                "# 05 — Validation against analytical references\n\n"
                "This notebook summarizes the three evidence levels used by the project:\n\n"
                "1. **Analytical validation** of uniform-chain eigenfrequencies and modes.\n"
                "2. **Cross-method validation** on a disordered chain with no closed-form solution.\n"
                "3. **Numerical experiments** for time-integration convergence, resonance, and disorder.\n\n"
                "The full automated test suite is run separately with `pytest -q`.",
            ),
            ("code", SETUP),
            (
                "code",
                "from coupled_oscillators import (\n"
                "    benchmark_eigenproblem, convergence_study, load_reference_modes,\n"
                "    nonuniform_crosscheck, resonance_curve, validate_reference_database,\n"
                ")\n"
                "from coupled_oscillators import ChainParameters",
            ),
            (
                "md",
                "## 1. Eigenfrequencies versus exact uniform-chain formulas\n\n"
                "Each solver is tested on fixed, free, and periodic chains. The reference values come from "
                "$\\omega_n = 2\\sqrt{k/m}\\,\\sin(\\kappa_n/2)$ with the appropriate quantized wave numbers.",
            ),
            (
                "code",
                "eigen_table = benchmark_eigenproblem(\n"
                "    n_values=(3, 4, 5, 6, 8, 12), boundaries=('fixed', 'free', 'periodic'), methods=('dense', 'jacobi')\n"
                ")\n"
                "eigen_table.to_csv(OUT / '05_eigen_benchmark.csv', index=False)\n"
                "print('Rows:', len(eigen_table))\n"
                "print(f\"Max relative frequency error: {eigen_table['max_rel_frequency_error'].max():.3e}\")\n"
                "print(f\"Max eigenpair residual:       {eigen_table['max_residual'].max():.3e}\")\n"
                "print(f\"Max M-orthogonality error:    {eigen_table['orthogonality_error'].max():.3e}\")\n"
                "assert eigen_table['max_rel_frequency_error'].max() < 1e-12\n"
                "display(eigen_table.loc[eigen_table['n_masses'] == 12].round(4))",
            ),
            (
                "md",
                "## 2. Analytical reference database\n\n"
                "`data/reference_modes.json` stores 16 cases evaluated from SymPy closed-form expressions at "
                "50 digits and rounded to double precision. It is independent of both numerical eigensolvers.",
            ),
            (
                "code",
                "database = load_reference_modes()\n"
                "print('Database cases:', len(database['cases']))\n"
                "print('Method:', database['method'])\n"
                "reference_validation = validate_reference_database()\n"
                "reference_validation.to_csv(OUT / '05_reference_validation.csv', index=False)\n"
                "print('All reference cases passed:', bool(reference_validation['passed'].all()))\n"
                "print(f\"Max relative error: {reference_validation['max_rel_frequency_error'].max():.3e}\")\n"
                "assert reference_validation['passed'].all()\n"
                "display(reference_validation.tail(8).round(6))",
            ),
            (
                "md",
                "## 3. Cross-method check on a disordered chain\n\n"
                "A random non-uniform chain has no closed-form eigensolution. Agreement between dense LAPACK "
                "and cyclic Jacobi confirms internal consistency, not an external exact benchmark.",
            ),
            (
                "code",
                "crosscheck = nonuniform_crosscheck(n_masses=8, seed=7)\n"
                "for key, value in crosscheck.items():\n"
                "    print(f'{key}: {value}')\n"
                "assert crosscheck['max_rel_eigenvalue_difference'] < 1e-10\n"
                "assert crosscheck['max_residual_dense'] < 1e-11 and crosscheck['max_residual_jacobi'] < 1e-11",
            ),
            (
                "md",
                "## 4. Time-integration convergence and energy conservation\n\n"
                "Reference: exact modal propagation of a fixed uniform chain with four masses, initial "
                "mode 1, amplitude 0.1 m, final time 4 s.",
            ),
            (
                "code",
                "convergence = convergence_study(\n"
                "    params=ChainParameters.uniform(4), t_end=4.0, dts=(0.04, 0.02, 0.01, 0.005),\n"
                "    methods=('verlet', 'rk4'), mode=1, amplitude=0.1,\n"
                ")\n"
                "convergence.to_csv(OUT / '05_convergence.csv', index=False)\n"
                "display(convergence)\n"
                "orders = convergence.groupby('method')['observed_order'].first()\n"
                "print(f\"Observed order: Verlet = {orders['verlet']:.4f} (theory 2), RK4 = {orders['rk4']:.4f} (theory 4)\")\n"
                "assert 1.9 < orders['verlet'] < 2.1\n"
                "assert 3.8 < orders['rk4'] < 4.2\n"
                "assert convergence.loc[convergence['dt_s'] == 0.005, 'max_relative_energy_deviation'].max() < 1e-5",
            ),
            (
                "md",
                "## 5. Damped steady-state response via two independent calculations\n\n"
                "For a single oscillator with stiffness $k$, mass $m$, damping rate $\\gamma$, and force "
                "amplitude $F$, the exact amplitude is\n\n"
                "$|q(\\Omega)| = F / \\sqrt{(k-m\\Omega^2)^2 + (2\\gamma m\\Omega)^2}$.\n\n"
                "The resonance curve helper uses the modal transfer function; here we compare it directly "
                "with this closed-form expression.",
            ),
            (
                "code",
                "mass, stiffness, damping, force = 1.3, 2.7, 0.15, 1.7\n"
                "single = ChainParameters(\n"
                "    n_masses=1, masses=mass, spring_constants=stiffness,\n"
                "    boundary='fixed', k_left=stiffness, k_right=0.0,\n"
                ")\n"
                "curve = resonance_curve(\n"
                "    single, drive_mass=0, damping=damping, force_amplitude=force,\n"
                "    omega_min=0.0, omega_max=3.0, n_points=2001,\n"
                ")\n"
                "omega = curve['drive_frequency_rad_s'].to_numpy()\n"
                "closed_form = force / np.sqrt((stiffness - mass * omega**2)**2 + (2 * damping * mass * omega)**2)\n"
                "max_error = np.max(np.abs(curve['amplitude_m'].to_numpy() - closed_form))\n"
                "print(f'Max amplitude error against closed form: {max_error:.3e} m')\n"
                "assert max_error < 1e-12\n\n"
                "omega0 = np.sqrt(stiffness / mass)\n"
                "zeta = damping / omega0\n"
                "peak_frequency = omega0 * np.sqrt(1 - 2 * zeta**2)\n"
                "sampled_peak = curve.loc[curve['amplitude_m'].idxmax(), 'drive_frequency_rad_s']\n"
                "spacing = omega[1] - omega[0]\n"
                "print(f'Peak frequency: analytic {peak_frequency:.6f} rad/s, sampled {sampled_peak:.6f} rad/s')\n"
                "print(f'Grid spacing: {spacing:.3e} rad/s; deviation in grid steps: {abs(sampled_peak - peak_frequency) / spacing:.2f}')\n"
                "assert abs(sampled_peak - peak_frequency) <= 1.5 * spacing",
            ),
            (
                "md",
                "## Validation status summary\n\n"
                "| Evidence | Status |\n"
                "|---|---|\n"
                "| Uniform-chain eigenfrequencies (fixed, free, periodic) | Verified against closed-form references to about $10^{-14}$ relative |\n"
                "| Uniform-chain mode shapes | Verified against analytical sine/cosine modes |\n"
                "| Non-uniform chain eigenpairs | Residual and orthogonality checks passed; dense and Jacobi agree, but no closed-form reference exists |\n"
                "| Exact propagator | Verified by pure-mode cosine, time reversibility, energy, and momentum checks |\n"
                "| Velocity Verlet | Second-order convergence observed; bounded energy error |\n"
                "| RK4 | Fourth-order convergence observed; energy error is small but not symplectic |\n"
                "| Resonance curve | Verified against the single-oscillator closed form and a direct dynamic-stiffness solve |\n"
                "| Disorder localization | Numerical experiment with fixed seed; not an analytical benchmark |\n\n"
                "Run the complete automated suite from the project root with `pytest -q`. "
                "The saved report from `coupled-oscillators benchmark` is in `results/benchmark/validation_report.md`.",
            ),
        ]
    )


def main() -> None:
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "01_introduction.ipynb": build_01,
        "02_physics_model.ipynb": build_02,
        "03_numerical_simulation.ipynb": build_03,
        "04_visualization.ipynb": build_04,
        "05_validation.ipynb": build_05,
    }
    for filename, builder in builders.items():
        nb = builder()
        path = NOTEBOOK_DIR / filename
        nbf.write(nb, path)
        print(f"Executing {filename} ...")
        client = NotebookClient(
            nb,
            timeout=180,
            kernel_name="python3",
            resources={"metadata": {"path": str(ROOT)}},
            record_timing=False,
        )
        client.execute()
        nbf.write(nb, path)
        print(f"  wrote {path} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()

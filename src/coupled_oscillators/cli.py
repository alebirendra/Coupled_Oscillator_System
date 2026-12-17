"""Command-line interface for simulations and the validation benchmark suite."""

from __future__ import annotations

import os

# Headless-safe default for script use. Notebook users select their own backend.
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import __version__
from .analysis import (
    benchmark_eigenproblem,
    convergence_study,
    disorder_statistics,
    nonuniform_crosscheck,
    resonance_curve,
    size_sweep,
    validate_reference_database,
)
from .models import ChainParameters
from .simulation import SimulationEngine, save_result
from .utils import ensure_directory, write_json
from .visualization import (
    plot_convergence,
    plot_dashboard,
    plot_dispersion,
    plot_energy,
    plot_localization,
    plot_mode_shapes,
    plot_resonance,
    plot_size_sweep,
    plot_time_series,
    save_interactive_html,
)


def _format_cell(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "yes" if bool(value) else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            return "n/a"
        if number != 0.0 and (abs(number) < 1.0e-3 or abs(number) >= 1.0e5):
            return f"{number:.4e}"
        return f"{number:.6f}".rstrip("0").rstrip(".")
    return str(value)


def _markdown_table(frame: pd.DataFrame, columns: Sequence[str] | None = None) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table."""
    subset = frame.loc[:, list(columns)] if columns is not None else frame
    headers = [str(column) for column in subset.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for _, row in subset.iterrows():
        lines.append("| " + " | ".join(_format_cell(row[column]) for column in subset.columns) + " |")
    return "\n".join(lines)


def _write_run_report(
    result: Any,
    files: dict[str, Path | str],
    output_dir: Path,
) -> Path:
    summary = result.summary()
    frequency_table = pd.DataFrame(
        {
            "mode n": np.arange(1, result.n_masses + 1),
            "omega_rad_s": result.frequencies,
            "frequency_Hz": result.frequencies / (2.0 * np.pi),
            "period_s": np.divide(
                2.0 * np.pi,
                result.frequencies,
                out=np.full_like(result.frequencies, np.inf),
                where=result.frequencies > 0.0,
            ),
        }
    )
    table = _markdown_table(frequency_table)
    file_lines = "\n".join(f"- `{Path(path).name}`: {description}" for path, description in files.items())
    text = f"""# Coupled Oscillator Simulation Report

## Model

- Number of masses: {result.n_masses}
- Boundary condition: `{result.params.boundary}`
- Masses (kg): {list(result.params.masses)}
- Coupling springs (N/m): {list(result.params.spring_constants)}
- Left and right wall springs (N/m): {result.params.k_left}, {result.params.k_right}
- Time integrator: `{result.method}`
- Eigensolver: `{result.eigen.method}`
- Initial condition: {"pure mode " + str(result.initial_mode) + f", amplitude {result.amplitude:g} m" if result.initial_mode is not None else "custom state"}
- Final time: {result.times[-1]:g} s; actual step: {result.dt:g} s; steps: {result.n_steps}

## Normal-mode frequencies

{table}

## Energy diagnostics

- Initial total energy: {float(result.total[0]):.10g} J
- Final total energy: {float(result.total[-1]):.10g} J
- Maximum relative energy deviation: {result.max_energy_deviation():.4e}
- Signed relative energy drift: {result.relative_energy_drift():.4e}
- Maximum eigenpair residual: {float(np.max(result.eigen.residuals)):.4e}

## Generated files

{file_lines}

The interactive HTML dashboard uses Plotly. If it was written with the CDN
option, an internet connection is needed to display it.
"""
    target = output_dir / "report.md"
    target.write_text(text, encoding="utf-8")
    return target


def _run_command(args: argparse.Namespace) -> int:
    params = ChainParameters(
        n_masses=args.n_masses,
        masses=args.mass,
        spring_constants=args.spring,
        boundary=args.boundary,
    )
    engine = SimulationEngine(params, eigen_method=args.eigen_method)
    result = engine.run(
        t_end=args.t_end,
        dt=args.dt,
        method=args.method,
        mode=args.mode,
        amplitude=args.amplitude,
        store_every=args.store_every,
    )
    output_dir = ensure_directory(args.output_dir)
    saved = save_result(result, output_dir)
    files: dict[str, Path | str] = {
        saved["npz"]: "full numerical arrays (NPZ)",
        saved["csv"]: "time series and energy observables (CSV)",
        saved["summary"]: "summary metrics (JSON)",
    }
    figure_specs = [
        (output_dir / "mode_shapes.png", "normal-mode shapes", lambda path: plot_mode_shapes(engine, path=path)),
        (output_dir / "time_series.png", "selected displacements", lambda path: plot_time_series(result, path=path)),
        (output_dir / "energy.png", "energy balance", lambda path: plot_energy(result, path=path)),
        (output_dir / "dispersion.png", "eigenfrequency/dispersion plot", lambda path: plot_dispersion(engine, path=path)),
        (output_dir / "dashboard.png", "four-panel dashboard", lambda path: plot_dashboard(result, path=path)),
    ]
    for figure_path, description, plot_function in figure_specs:
        plot_function(figure_path)
        files[figure_path] = description
    plt.close("all")
    html_path = save_interactive_html(
        engine,
        result,
        path=output_dir / "dashboard.html",
        include_plotlyjs=True if args.inline_html else "cdn",
    )
    files[html_path] = "interactive HTML dashboard"
    report_path = _write_run_report(result, files, output_dir)
    files[report_path] = "this report"

    print(f"Coupled oscillator run: N={result.n_masses}, boundary={result.params.boundary}, method={result.method}")
    print("Eigenfrequencies (rad/s): " + ", ".join(f"{value:.6g}" for value in result.frequencies))
    print(f"Initial total energy: {float(result.total[0]):.10g} J")
    print(f"Max relative energy deviation: {result.max_energy_deviation():.4e}")
    print(f"Output directory: {output_dir.resolve()}")
    return 0


def _benchmark_command(args: argparse.Namespace) -> int:
    output_dir = ensure_directory(args.output_dir)
    csv_dir = ensure_directory(output_dir / "tables")
    figure_dir = ensure_directory(output_dir / "figures")

    # One representative simulation and its plots.
    model = ChainParameters.uniform(args.n_masses)
    engine = SimulationEngine(model, eigen_method="dense")
    result = engine.run(t_end=args.t_end, dt=args.dt, method="verlet", mode=1, amplitude=0.1)
    save_result(result, output_dir / "simulation")
    plot_dashboard(result, path=figure_dir / "dashboard.png")
    plot_dispersion(engine, path=figure_dir / "dispersion.png")
    plot_mode_shapes(engine, path=figure_dir / "mode_shapes.png")
    save_interactive_html(
        engine,
        result,
        path=output_dir / "interactive_dashboard.html",
        include_plotlyjs=True if args.inline_html else "cdn",
    )

    # 1. Eigenvalue accuracy against exact uniform-chain formulas.
    eigen_table = benchmark_eigenproblem(
        n_values=(3, 4, 5, 6, 8, 12),
        boundaries=("fixed", "free", "periodic"),
        methods=("dense", "jacobi"),
    )
    eigen_path = csv_dir / "eigen_benchmark.csv"
    eigen_table.to_csv(eigen_path, index=False)

    # 2. Analytical reference database.
    reference_table = validate_reference_database()
    reference_path = csv_dir / "reference_database_validation.csv"
    reference_table.to_csv(reference_path, index=False)

    # 3. Independent cross-check on a disordered chain (no closed-form reference).
    crosscheck = nonuniform_crosscheck(n_masses=8, seed=7)
    write_json(output_dir / "nonuniform_crosscheck.json", crosscheck)

    # 4. Time-integration convergence and energy conservation.
    convergence = convergence_study(
        params=ChainParameters.uniform(4),
        t_end=args.t_end,
        dts=(0.04, 0.02, 0.01, 0.005),
        methods=("verlet", "rk4"),
        mode=1,
        amplitude=0.1,
    )
    convergence_path = csv_dir / "convergence.csv"
    convergence.to_csv(convergence_path, index=False)
    plot_convergence(convergence, path=figure_dir / "convergence.png")

    # 5. Driven resonance curve.
    resonance = resonance_curve(
        ChainParameters.uniform(5),
        drive_mass=4,
        response_mass=4,
        damping=0.05,
        force_amplitude=1.0,
        omega_min=0.0,
        n_points=1000,
    )
    resonance_path = csv_dir / "resonance_curve.csv"
    resonance.to_csv(resonance_path, index=False)
    resonance_engine = SimulationEngine(ChainParameters.uniform(5), eigen_method="dense")
    plot_resonance(
        resonance,
        resonance_engine.frequencies,
        path=figure_dir / "resonance.png",
        title="Driven response of the last mass (N=5, γ=0.05 s$^{-1}$)",
    )

    # 6. Disorder-induced localization ensemble.
    disorder = disorder_statistics(
        ChainParameters.uniform(16),
        strengths=(0.0, 0.05, 0.1, 0.2, 0.4, 0.6),
        n_realizations=args.disorder_realizations,
        seed=args.seed,
    )
    disorder_path = csv_dir / "disorder_localization.csv"
    disorder.to_csv(disorder_path, index=False)
    plot_localization(disorder, path=figure_dir / "localization.png")

    # 7. Parameter sweep over chain length.
    sweep = size_sweep(n_min=2, n_max=24, mass=1.0, spring_constant=1.0, boundary="fixed")
    sweep_path = csv_dir / "size_sweep.csv"
    sweep.to_csv(sweep_path, index=False)
    plot_size_sweep(sweep, path=figure_dir / "size_sweep.png")
    plt.close("all")

    verlet_row = convergence.loc[convergence["method"] == "verlet"].iloc[0]
    rk4_row = convergence.loc[convergence["method"] == "rk4"].iloc[0]
    summary: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "analytical_eigenbenchmark": {
            "rows": int(len(eigen_table)),
            "max_rel_frequency_error": float(eigen_table["max_rel_frequency_error"].max()),
            "max_residual": float(eigen_table["max_residual"].max()),
            "max_orthogonality_error": float(eigen_table["orthogonality_error"].max()),
            "max_elapsed_ms": float(eigen_table["elapsed_ms"].max()),
        },
        "reference_database": {
            "rows": int(len(reference_table)),
            "all_passed": bool(reference_table["passed"].all()),
            "max_rel_frequency_error": float(reference_table["max_rel_frequency_error"].max()),
        },
        "nonuniform_crosscheck": crosscheck,
        "convergence": {
            "verlet_observed_order": float(verlet_row["observed_order"]),
            "rk4_observed_order": float(rk4_row["observed_order"]),
            "verlet_finest_error_m": float(
                convergence.loc[convergence["method"] == "verlet", "max_abs_error_m"].min()
            ),
            "rk4_finest_error_m": float(
                convergence.loc[convergence["method"] == "rk4", "max_abs_error_m"].min()
            ),
        },
        "resonance": {
            "n_masses": 5,
            "damping_per_s": 0.05,
            "peak_frequency_rad_s": float(resonance.loc[resonance["amplitude_m"].idxmax(), "drive_frequency_rad_s"]),
            "peak_amplitude_m": float(resonance["amplitude_m"].max()),
        },
        "disorder": disorder.to_dict(orient="records"),
        "size_sweep": {
            "last_row": sweep.iloc[-1].to_dict(),
            "max_rel_frequency_error": float(sweep["max_rel_frequency_error"].max()),
        },
        "benchmark_simulation": result.summary(),
    }
    write_json(output_dir / "benchmark_summary.json", summary)

    report = f"""# Automated Validation Report

Generated: {summary["generated_utc"]}  
Package version: {__version__}  
Command: `coupled-oscillators benchmark`

All numbers below are produced by the command that wrote this file. They are
not hard-coded. The benchmark uses NumPy/SciPy in double precision.

## 1. Eigenfrequencies versus exact uniform-chain formulas

`tables/eigen_benchmark.csv` contains {len(eigen_table)} rows covering uniform
fixed, free, and periodic chains for N = 3, 4, 5, 6, 8, 12 and both eigensolvers.

- Largest relative frequency error: {summary["analytical_eigenbenchmark"]["max_rel_frequency_error"]:.4e}
- Largest eigenpair residual: {summary["analytical_eigenbenchmark"]["max_residual"]:.4e}
- Largest M-orthogonality error: {summary["analytical_eigenbenchmark"]["max_orthogonality_error"]:.4e}
- Slowest eigensolve in this table: {summary["analytical_eigenbenchmark"]["max_elapsed_ms"]:.3f} ms

{_markdown_table(eigen_table, ["n_masses", "boundary", "method", "max_rel_frequency_error", "max_residual", "orthogonality_error"])}

## 2. Analytical reference database

`tables/reference_database_validation.csv` checks {len(reference_table)} case/solver
combinations against reference values evaluated from closed-form expressions.

- All cases passed: {"yes" if summary["reference_database"]["all_passed"] else "no"}
- Largest relative frequency error: {summary["reference_database"]["max_rel_frequency_error"]:.4e}

{_markdown_table(reference_table, ["case", "method", "max_rel_frequency_error", "max_residual", "passed"])}

## 3. Disordered chain cross-check (not an analytical validation)

A random non-uniform chain (N = 8, seed = 7) has no closed-form reference.
The dense and Jacobi solvers are compared with each other.

- Maximum relative eigenvalue difference: {crosscheck["max_rel_eigenvalue_difference"]:.4e}
- Maximum residual, dense: {crosscheck["max_residual_dense"]:.4e}
- Maximum residual, Jacobi: {crosscheck["max_residual_jacobi"]:.4e}
- M-orthogonality error, dense: {crosscheck["orthogonality_error_dense"]:.4e}
- M-orthogonality error, Jacobi: {crosscheck["orthogonality_error_jacobi"]:.4e}

This confirms agreement between independent algorithms, not agreement with an
external exact solution.

## 4. Time-integration convergence and energy conservation

Reference: exact modal propagation of a fixed uniform chain with N = 4, mode 1,
amplitude 0.1 m, final time {args.t_end:g} s.

{_markdown_table(convergence, ["method", "dt_s", "max_abs_error_m", "relative_error", "max_relative_energy_deviation", "observed_order"])}

- Observed Verlet order: {summary["convergence"]["verlet_observed_order"]:.3f} (theory: 2)
- Observed RK4 order: {summary["convergence"]["rk4_observed_order"]:.3f} (theory: 4)
- Finest-step Verlet error: {summary["convergence"]["verlet_finest_error_m"]:.4e} m
- Finest-step RK4 error: {summary["convergence"]["rk4_finest_error_m"]:.4e} m

## 5. Driven resonance curve (approximate steady-state model)

Uniform fixed chain, N = 5, force amplitude 1 N on the last mass, uniform modal
damping γ = 0.05 s⁻¹. The response uses the steady-state modal transfer
function, not a time-domain transient simulation.

- Peak sampled drive frequency: {summary["resonance"]["peak_frequency_rad_s"]:.4f} rad/s
- Peak sampled amplitude: {summary["resonance"]["peak_amplitude_m"]:.4f} m
- Grid: 1000 points from 0 to 1.5 ω_max

## 6. Disorder-induced localization (ensemble, seeded)

`tables/disorder_localization.csv` uses N = 16, {args.disorder_realizations}
realizations per strength, seed = {args.seed}. These are numerical experiment
results for the stated log-normal disorder model.

{_markdown_table(disorder, ["disorder_strength", "mean_ipr_all", "mean_ipr_high_modes", "std_ipr_high_modes", "max_ipr_high_modes"])}

## 7. Chain-length parameter sweep

`tables/size_sweep.csv` covers fixed uniform chains from N = 2 to N = 24.
Largest error against exact frequencies: {summary["size_sweep"]["max_rel_frequency_error"]:.4e}.
The largest chain has lowest frequency {sweep.iloc[-1]["lowest_frequency_rad_s"]:.6f} rad/s
and highest frequency {sweep.iloc[-1]["highest_frequency_rad_s"]:.6f} rad/s.

## 8. Representative simulation energy check

Verlet simulation, N = {args.n_masses}, {args.t_end:g} s, step {args.dt:g} s.

- Maximum relative energy deviation: {result.max_energy_deviation():.4e}
- Final signed relative energy drift: {result.relative_energy_drift():.4e}

## Files

- `benchmark_summary.json`: machine-readable summary
- `tables/`: CSV tables referenced above
- `figures/`: static PNG figures
- `simulation/`: NPZ, CSV, and JSON for the representative run
- `interactive_dashboard.html`: Plotly dashboard
"""
    report_path = output_dir / "validation_report.md"
    report_path.write_text(report, encoding="utf-8")

    print("Coupled oscillator benchmark complete")
    print(
        "Max relative eigenfrequency error (analytic): "
        f"{summary['analytical_eigenbenchmark']['max_rel_frequency_error']:.3e}"
    )
    print(f"Reference database all passed: {summary['reference_database']['all_passed']}")
    print(f"Verlet observed order: {summary['convergence']['verlet_observed_order']:.3f}")
    print(f"RK4 observed order: {summary['convergence']['rk4_observed_order']:.3f}")
    print(f"Report: {report_path.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="coupled-oscillators",
        description=(
            "Normal modes, eigenfrequencies, and dynamics of one-dimensional "
            "coupled oscillator chains."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run", help="Run one simulation and write data, figures, and a report."
    )
    run_parser.add_argument("--n-masses", type=int, default=8, help="number of masses (default: 8)")
    run_parser.add_argument("--mass", type=float, default=1.0, help="common mass in kg (default: 1.0)")
    run_parser.add_argument("--spring", type=float, default=1.0, help="coupling spring constant in N/m (default: 1.0)")
    run_parser.add_argument(
        "--boundary", choices=("fixed", "free", "periodic"), default="fixed", help="boundary condition"
    )
    run_parser.add_argument("--mode", type=int, default=1, help="one-based normal mode for initial state (default: 1)")
    run_parser.add_argument("--amplitude", type=float, default=0.1, help="initial modal amplitude in m (default: 0.1)")
    run_parser.add_argument("--t-end", type=float, default=20.0, help="final time in s (default: 20)")
    run_parser.add_argument("--dt", type=float, default=0.01, help="requested time step in s (default: 0.01)")
    run_parser.add_argument(
        "--method", choices=("verlet", "rk4", "exact"), default="verlet", help="time integrator"
    )
    run_parser.add_argument(
        "--eigen-method", choices=("dense", "jacobi"), default="dense", help="eigensolver"
    )
    run_parser.add_argument("--store-every", type=int, default=1, help="store every k-th step (default: 1)")
    run_parser.add_argument("--output-dir", type=Path, default=Path("results/run"), help="output directory")
    run_parser.add_argument(
        "--inline-html",
        action="store_true",
        help="embed plotly.js in the HTML dashboard instead of loading it from a CDN",
    )
    run_parser.set_defaults(func=_run_command)

    bench_parser = subparsers.add_parser(
        "benchmark", help="Run the full validation and benchmark suite."
    )
    bench_parser.add_argument("--n-masses", type=int, default=8, help="masses in the representative run (default: 8)")
    bench_parser.add_argument("--t-end", type=float, default=4.0, help="final time in s (default: 4.0)")
    bench_parser.add_argument("--dt", type=float, default=0.01, help="time step in s (default: 0.01)")
    bench_parser.add_argument("--seed", type=int, default=42, help="random seed for disorder statistics (default: 42)")
    bench_parser.add_argument(
        "--disorder-realizations",
        type=int,
        default=40,
        help="ensemble size per disorder strength (default: 40)",
    )
    bench_parser.add_argument(
        "--output-dir", type=Path, default=Path("results/benchmark"), help="output directory"
    )
    bench_parser.add_argument(
        "--inline-html",
        action="store_true",
        help="embed plotly.js in the HTML dashboard instead of loading it from a CDN",
    )
    bench_parser.set_defaults(func=_benchmark_command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns 0 on success and 2 on invalid input."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, TypeError, IndexError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

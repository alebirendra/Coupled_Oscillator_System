"""Benchmarks, convergence studies, resonance curves, and disorder analysis."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from . import physics
from .models import ChainParameters
from .simulation import SimulationEngine
from .solvers import EIGEN_METHODS, TIME_METHODS, EigenMethod, solve_eigenproblem
from .utils import Timer

__all__ = [
    "benchmark_eigenproblem",
    "convergence_study",
    "disorder_statistics",
    "load_reference_modes",
    "nonuniform_crosscheck",
    "resonance_curve",
    "size_sweep",
    "validate_reference_database",
]

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_REFERENCE_PATHS = (
    Path(__file__).resolve().parent / "data" / "reference_modes.json",
    _PROJECT_ROOT / "data" / "reference_modes.json",
)


def _orthogonality_error(modes: np.ndarray, masses: np.ndarray) -> float:
    n = modes.shape[1]
    gram = modes.T @ (masses[:, None] * modes)
    return float(np.linalg.norm(gram - np.eye(n), ord="fro"))


def benchmark_eigenproblem(
    n_values: Sequence[int] = (3, 4, 5, 6, 8),
    boundaries: Sequence[str] = ("fixed", "free", "periodic"),
    methods: Sequence[EigenMethod] = ("dense", "jacobi"),
    mass: float = 1.0,
    spring_constant: float = 1.0,
) -> pd.DataFrame:
    """Compare numerical eigensolvers with exact uniform-chain frequencies.

    For every combination of ``N``, boundary condition, and solver, the
    requested method is run on a uniform chain and compared with
    :func:`coupled_oscillators.physics.uniform_frequencies`. The table reports
    absolute and relative frequency errors, residuals, M-orthogonality error,
    and eigensolver wall-clock time (which excludes model construction).

    The exact frequencies are independent of the solvers, so this is an
    analytical validation rather than a solver-to-solver comparison.

    Returns
    -------
    pandas.DataFrame
        One row per case and method.
    """
    rows: list[dict[str, Any]] = []
    for boundary in boundaries:
        for n in n_values:
            params = ChainParameters.uniform(n, mass, spring_constant, boundary)
            reference = physics.uniform_frequencies(n, mass, spring_constant, boundary)
            for method in methods:
                with Timer() as timer:
                    chain = _build_chain(params)
                    eigen = solve_eigenproblem(chain, method=method)
                abs_error = np.abs(eigen.frequencies - reference)
                rel_error = abs_error / np.maximum(reference, np.finfo(float).tiny)
                rows.append(
                    {
                        "n_masses": int(n),
                        "boundary": boundary,
                        "method": method,
                        "mass_kg": float(mass),
                        "spring_constant_N_m": float(spring_constant),
                        "max_abs_frequency_error_rad_s": float(np.max(abs_error)),
                        "max_rel_frequency_error": float(np.max(rel_error)),
                        "max_residual": float(np.max(eigen.residuals)),
                        "orthogonality_error": _orthogonality_error(
                            eigen.modes, chain.masses
                        ),
                        "elapsed_ms": timer.elapsed_ms,
                    }
                )
    return pd.DataFrame(rows)


def _build_chain(params: ChainParameters):
    from .models import OscillatorChain

    return OscillatorChain(params)


def nonuniform_crosscheck(
    n_masses: int = 8,
    seed: int = 7,
) -> dict[str, float | int | str]:
    """Compare dense and Jacobi solvers on one reproducible disordered chain.

    There is no closed-form reference for this general chain. The check
    therefore compares two independent algorithms and verifies eigenpair
    residuals and M-orthogonality. It is reported as a cross-method check,
    not as an analytical validation.

    The random masses are drawn uniformly from [0.7, 1.3] kg and the coupling
    springs from [0.6, 1.4] N/m using ``numpy.random.default_rng(seed)``.
    """
    if isinstance(n_masses, (bool, np.bool_)) or not isinstance(n_masses, (int, np.integer)):
        raise TypeError("n_masses must be an integer.")
    n = int(n_masses)
    if n < 2:
        raise ValueError("n_masses must be at least 2 for a non-uniform chain.")
    rng = np.random.default_rng(int(seed))
    masses = rng.uniform(0.7, 1.3, size=n)
    springs = rng.uniform(0.6, 1.4, size=n - 1)
    params = ChainParameters(
        n_masses=n, masses=masses, spring_constants=springs, boundary="fixed"
    )
    chain = _build_chain(params)
    dense = solve_eigenproblem(chain, method="dense")
    jacobi = solve_eigenproblem(chain, method="jacobi")
    eigen_difference = np.abs(dense.eigenvalues - jacobi.eigenvalues) / np.maximum(
        dense.eigenvalues, np.finfo(float).tiny
    )
    return {
        "n_masses": n,
        "seed": int(seed),
        "boundary": "fixed",
        "statement": (
            "Cross-method check only: dense LAPACK and cyclic Jacobi agree on "
            "a disordered chain with no closed-form reference."
        ),
        "max_rel_eigenvalue_difference": float(np.max(eigen_difference)),
        "max_residual_dense": float(np.max(dense.residuals)),
        "max_residual_jacobi": float(np.max(jacobi.residuals)),
        "orthogonality_error_dense": _orthogonality_error(dense.modes, chain.masses),
        "orthogonality_error_jacobi": _orthogonality_error(jacobi.modes, chain.masses),
    }


def load_reference_modes(path: str | Path | None = None) -> dict[str, Any]:
    """Load the analytical reference-mode database.

    Parameters
    ----------
    path : str or Path or None
        JSON file path. ``None`` uses the copy installed with the package
        (``coupled_oscillators/data/reference_modes.json``) or, if that is
        absent, ``data/reference_modes.json`` at the project root.

    Returns
    -------
    dict
        Parsed JSON document. Each case contains the exact chain parameters
        and ``frequencies_rad_s`` evaluated from closed-form expressions with
        SymPy high-precision arithmetic.
    """
    if path is not None:
        target = Path(path)
    else:
        target = next(
            (candidate for candidate in _DEFAULT_REFERENCE_PATHS if candidate.is_file()),
            _DEFAULT_REFERENCE_PATHS[-1],
        )
    if not target.is_file():
        raise FileNotFoundError(
            f"Reference database not found at {target}. Run "
            "'python scripts/generate_reference_data.py' from the project root."
        )
    with target.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if "cases" not in data or not isinstance(data["cases"], list):
        raise ValueError("Reference database must contain a 'cases' list.")
    return data


def validate_reference_database(
    path: str | Path | None = None,
    methods: Sequence[EigenMethod] = ("dense", "jacobi"),
    rtol: float = 1.0e-11,
) -> pd.DataFrame:
    """Check both eigensolvers against every case in the reference database.

    Returns a DataFrame with absolute and relative frequency errors, maximum
    residual, orthogonality error, and a boolean ``passed`` flag. A row passes
    when the relative frequency error is at most ``rtol``, the residual is at
    most 1e-10, and the orthogonality error is at most 1e-10.
    """
    database = load_reference_modes(path)
    rows: list[dict[str, Any]] = []
    for case in database["cases"]:
        params = ChainParameters(
            n_masses=case["n_masses"],
            masses=case["mass_kg"],
            spring_constants=case["spring_constant_N_m"],
            boundary=case["boundary"],
        )
        reference = np.asarray(case["frequencies_rad_s"], dtype=float)
        for method in methods:
            chain = _build_chain(params)
            eigen = solve_eigenproblem(chain, method=method)
            abs_error = np.abs(eigen.frequencies - reference)
            rel_error = abs_error / np.maximum(reference, np.finfo(float).tiny)
            residual = float(np.max(eigen.residuals))
            orth = _orthogonality_error(eigen.modes, chain.masses)
            max_rel = float(np.max(rel_error))
            passed = bool(max_rel <= rtol and residual <= 1.0e-10 and orth <= 1.0e-10)
            rows.append(
                {
                    "case": case["name"],
                    "n_masses": int(case["n_masses"]),
                    "boundary": case["boundary"],
                    "method": method,
                    "max_abs_frequency_error_rad_s": float(np.max(abs_error)),
                    "max_rel_frequency_error": max_rel,
                    "max_residual": residual,
                    "orthogonality_error": orth,
                    "passed": passed,
                }
            )
    return pd.DataFrame(rows)


def size_sweep(
    n_min: int = 2,
    n_max: int = 20,
    mass: float = 1.0,
    spring_constant: float = 1.0,
    boundary: str = "fixed",
) -> pd.DataFrame:
    """Sweep chain length and record the lowest and highest eigenfrequencies.

    This is a parameter sweep over the number of masses for a uniform chain.
    Each row reports the edge frequencies, their difference (bandwidth), and
    the maximum relative frequency error against the closed-form uniform
    solution. For fixed chains the lowest frequency decreases with ``N`` and
    the highest approaches ``2 sqrt(k/m)``.

    Returns
    -------
    pandas.DataFrame
        Columns: ``n_masses``, ``lowest_frequency_rad_s``,
        ``highest_frequency_rad_s``, ``bandwidth_rad_s``,
        ``max_rel_frequency_error``.
    """
    for label, value in (("n_min", n_min), ("n_max", n_max)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{label} must be an integer.")
    if n_min < 1:
        raise ValueError("n_min must be at least 1.")
    if n_max < n_min:
        raise ValueError("n_max must be at least n_min.")
    rows: list[dict[str, Any]] = []
    for n in range(int(n_min), int(n_max) + 1):
        params = ChainParameters.uniform(n, mass, spring_constant, boundary)
        engine = SimulationEngine(params)
        reference = physics.uniform_frequencies(n, mass, spring_constant, boundary)
        error = np.abs(engine.frequencies - reference) / np.maximum(
            reference, np.finfo(float).tiny
        )
        rows.append(
            {
                "n_masses": n,
                "lowest_frequency_rad_s": float(engine.frequencies[0]),
                "highest_frequency_rad_s": float(engine.frequencies[-1]),
                "bandwidth_rad_s": float(engine.frequencies[-1] - engine.frequencies[0]),
                "max_rel_frequency_error": float(np.max(error)),
            }
        )
    return pd.DataFrame(rows)


def convergence_study(
    params: ChainParameters | None = None,
    t_end: float = 4.0,
    dts: Iterable[float] = (0.04, 0.02, 0.01, 0.005),
    methods: Sequence[str] = ("verlet", "rk4"),
    mode: int = 1,
    amplitude: float = 0.1,
) -> pd.DataFrame:
    """Measure time-integration error against exact propagation.

    For each time step and method, the simulation error is the maximum
    absolute displacement error over all masses and sample times compared
    with the exact modal solution on the same time grid. The relative error
    divides by the maximum absolute exact displacement over that grid.
    ``observed_order`` is the slope of a least-squares line through
    ``(log(dt), log(max_abs_error))`` for each method across all steps.
    Energy columns report the maximum relative deviation from initial total
    energy during the run and the final signed relative energy drift.

    Parameters
    ----------
    params : ChainParameters or None
        Chain model. Defaults to a fixed uniform chain with 4 unit masses and
        unit springs.
    t_end : float, default 4.0
        Final time in s. Use a value exactly divisible by every step in
        ``dts`` if the requested step sizes are to be used without reduction.
    dts : iterable of float
        Requested time steps in s, usually in decreasing order.
    methods : sequence of {"verlet", "rk4"}
        Numerical integrators to test.
    mode : int, default 1
        One-based normal mode for the initial condition.
    amplitude : float, default 0.1
        Initial amplitude in m.

    Returns
    -------
    pandas.DataFrame
        Columns: ``method``, ``dt_s``, ``t_end_s``, ``n_steps``,
        ``max_abs_error_m``, ``relative_error``,
        ``max_relative_energy_deviation``, ``relative_energy_drift``,
        ``observed_order``.
    """
    if params is None:
        params = ChainParameters.uniform(4)
    if not isinstance(params, ChainParameters):
        raise TypeError("params must be ChainParameters or None.")
    method_list = list(methods)
    for method in method_list:
        if method not in TIME_METHODS or method == "exact":
            raise ValueError(f"methods must be drawn from ('verlet', 'rk4'); got {method!r}.")
    step_values = [float(step) for step in dts]
    if len(step_values) < 2:
        raise ValueError("At least two time steps are needed to estimate convergence order.")
    if any(not np.isfinite(step) or step <= 0.0 for step in step_values):
        raise ValueError("All time steps must be finite positive numbers.")
    if len(set(step_values)) != len(step_values):
        raise ValueError("Time steps must be distinct.")

    engine = SimulationEngine(params)
    rows: list[dict[str, Any]] = []
    for method in method_list:
        for dt in step_values:
            exact = engine.run(
                t_end=t_end, dt=dt, method="exact", mode=mode, amplitude=amplitude
            )
            numerical = engine.run(
                t_end=t_end, dt=dt, method=method, mode=mode, amplitude=amplitude
            )
            max_abs = float(np.max(np.abs(numerical.q - exact.q)))
            exact_scale = float(np.max(np.abs(exact.q)))
            relative = max_abs / exact_scale if exact_scale > np.finfo(float).tiny else max_abs
            rows.append(
                {
                    "method": method,
                    "dt_s": float(numerical.dt),
                    "t_end_s": float(t_end),
                    "n_steps": numerical.n_steps,
                    "max_abs_error_m": max_abs,
                    "relative_error": float(relative),
                    "max_relative_energy_deviation": numerical.max_energy_deviation(),
                    "relative_energy_drift": numerical.relative_energy_drift(),
                    "observed_order": np.nan,
                }
            )

    frame = pd.DataFrame(rows)
    for method in method_list:
        mask = frame["method"] == method
        subset = frame.loc[mask]
        valid = (subset["dt_s"] > 0.0) & (subset["max_abs_error_m"] > 0.0)
        if int(valid.sum()) >= 2:
            slope = np.polyfit(
                np.log(subset.loc[valid, "dt_s"].to_numpy()),
                np.log(subset.loc[valid, "max_abs_error_m"].to_numpy()),
                1,
            )[0]
            frame.loc[mask, "observed_order"] = float(slope)
    return frame


def resonance_curve(
    params: ChainParameters,
    drive_mass: int = 0,
    response_mass: int | None = None,
    damping: float = 0.05,
    force_amplitude: float = 1.0,
    omega_min: float = 0.0,
    omega_max: float | None = None,
    n_points: int = 800,
) -> pd.DataFrame:
    """Compute the steady-state harmonic response amplitude versus drive frequency.

    A harmonic point force ``F(t) = force_amplitude cos(Omega t)`` acts on
    ``drive_mass`` (zero-based index). Damping is uniform in the modal basis,
    ``V^T C V = 2 * damping * I``. The response amplitude is
    ``abs(q_hat_response(Omega))`` from
    :func:`coupled_oscillators.physics.damped_transfer_function`.

    Parameters
    ----------
    params : ChainParameters
        Chain model.
    drive_mass : int, default 0
        Zero-based index of the driven mass.
    response_mass : int or None, default None
        Zero-based index of the measured mass. ``None`` uses ``drive_mass``.
    damping : float, default 0.05
        Modal damping rate in 1/s; must be positive.
    force_amplitude : float, default 1.0
        Force amplitude in N.
    omega_min, omega_max : float
        Drive angular frequency range in rad/s. ``omega_max`` defaults to
        ``1.5 * max(eigenfrequency)``. Must satisfy ``0 <= omega_min < omega_max``.
    n_points : int, default 800
        Number of frequency samples (at least 2).

    Returns
    -------
    pandas.DataFrame
        Columns ``drive_frequency_rad_s``, ``amplitude_m``,
        ``amplitude_per_newton_m_per_N``. The last column equals the middle
        column divided by ``force_amplitude``.
    """
    if not isinstance(params, ChainParameters):
        raise TypeError("params must be a ChainParameters instance.")
    n = params.n_masses
    if response_mass is None:
        response_mass = drive_mass
    for label, index in (("drive_mass", drive_mass), ("response_mass", response_mass)):
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"{label} must be an integer.")
        if not 0 <= int(index) < n:
            raise IndexError(f"{label} must lie in [0, {n - 1}].")
    damping = float(damping)
    if not np.isfinite(damping) or damping <= 0.0:
        raise ValueError("damping must be finite and positive.")
    force = float(force_amplitude)
    if not np.isfinite(force) or force <= 0.0:
        raise ValueError("force_amplitude must be finite and positive.")
    if isinstance(n_points, (bool, np.bool_)) or not isinstance(n_points, (int, np.integer)):
        raise TypeError("n_points must be an integer.")
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")

    engine = SimulationEngine(params)
    upper = float(1.5 * np.max(engine.frequencies)) if omega_max is None else float(omega_max)
    lower = float(omega_min)
    if not np.isfinite(lower) or not np.isfinite(upper):
        raise ValueError("omega_min and omega_max must be finite.")
    if lower < 0.0 or upper <= lower:
        raise ValueError("Frequency bounds must satisfy 0 <= omega_min < omega_max.")

    frequencies = np.linspace(lower, upper, int(n_points))
    drive_vector = np.zeros(n, dtype=float)
    drive_vector[int(drive_mass)] = force
    response = physics.damped_transfer_function(
        frequencies,
        engine.frequencies,
        engine.modes,
        engine.params.masses_array,
        drive_vector,
        damping,
        response_index=int(response_mass),
    )
    amplitude = np.abs(response)
    return pd.DataFrame(
        {
            "drive_frequency_rad_s": frequencies,
            "amplitude_m": amplitude,
            "amplitude_per_newton_m_per_N": amplitude / force,
        }
    )


def disorder_statistics(
    params: ChainParameters | None = None,
    strengths: Iterable[float] = (0.0, 0.05, 0.1, 0.2, 0.4),
    n_realizations: int = 40,
    seed: int = 42,
) -> pd.DataFrame:
    """Ensemble statistics of modal localization versus coupling disorder.

    Each coupling spring is multiplied by an independent log-normal factor
    ``exp(sigma * z - sigma^2 / 2)`` with ``z ~ N(0, 1)``, so every spring
    keeps a mean equal to its unperturbed value. Masses and wall springs are
    unchanged. For each realization, all eigenmodes are computed and their
    mass-weighted inverse participation ratios (IPR) are evaluated. Higher
    IPR means stronger localization.

    Parameters
    ----------
    params : ChainParameters or None
        Base chain. Defaults to a fixed uniform chain with 16 unit masses and
        unit springs. A larger chain makes localization trends clearer.
    strengths : iterable of float, default (0.0, 0.05, 0.1, 0.2, 0.4)
        Log-normal standard deviations ``sigma >= 0``.
    n_realizations : int, default 40
        Ensemble size for every strength. Must be at least 1.
    seed : int, default 42
        Seed for ``numpy.random.default_rng``. The same seed and inputs give
        exactly the same table.

    Returns
    -------
    pandas.DataFrame
        One row per strength with columns ``disorder_strength``,
        ``n_realizations``, ``n_masses``, ``mean_ipr_all``, ``std_ipr_all``,
        ``mean_ipr_low_modes``, ``mean_ipr_high_modes``,
        ``std_ipr_high_modes``, and ``max_ipr_high_modes``. The low/high
        groups are the lower and upper halves of the sorted mode list.

    Notes
    -----
    At ``strength = 0`` the disorder factors are exactly one, so the result
    reproduces the unperturbed uniform chain.
    """
    if params is None:
        params = ChainParameters.uniform(16)
    if not isinstance(params, ChainParameters):
        raise TypeError("params must be a ChainParameters instance or None.")
    if isinstance(n_realizations, (bool, np.bool_)) or not isinstance(
        n_realizations, (int, np.integer)
    ):
        raise TypeError("n_realizations must be an integer.")
    if n_realizations < 1:
        raise ValueError("n_realizations must be at least 1.")
    strength_values = [float(value) for value in strengths]
    if len(strength_values) == 0:
        raise ValueError("At least one disorder strength is required.")
    if any(not np.isfinite(value) or value < 0.0 for value in strength_values):
        raise ValueError("Disorder strengths must be finite and non-negative.")

    n = params.n_masses
    base_couplings = params.couplings_array.copy()
    high_slice = slice(n // 2, n)
    low_slice = slice(0, max(1, n // 2))
    rng = np.random.default_rng(int(seed))
    rows: list[dict[str, Any]] = []
    for strength in strength_values:
        all_ipr = np.empty((int(n_realizations), n), dtype=float)
        for realization in range(int(n_realizations)):
            if strength == 0.0:
                factors = np.ones_like(base_couplings)
            else:
                z = rng.standard_normal(base_couplings.shape[0])
                factors = np.exp(strength * z - 0.5 * strength * strength)
            perturbed = replace(
                params,
                spring_constants=tuple(float(value) for value in base_couplings * factors),
            )
            chain = _build_chain(perturbed)
            eigen = solve_eigenproblem(chain, method="dense")
            for mode_index in range(n):
                all_ipr[realization, mode_index] = physics.inverse_participation_ratio(
                    eigen.modes[:, mode_index], chain.masses
                )
        per_realization_all = np.mean(all_ipr, axis=1)
        high_ipr = all_ipr[:, high_slice]
        low_ipr = all_ipr[:, low_slice]
        rows.append(
            {
                "disorder_strength": strength,
                "n_realizations": int(n_realizations),
                "n_masses": int(n),
                "mean_ipr_all": float(np.mean(per_realization_all)),
                "std_ipr_all": float(np.std(per_realization_all, ddof=0)),
                "mean_ipr_low_modes": float(np.mean(low_ipr)),
                "mean_ipr_high_modes": float(np.mean(high_ipr)),
                "std_ipr_high_modes": float(np.std(np.mean(high_ipr, axis=1), ddof=0)),
                "max_ipr_high_modes": float(np.max(high_ipr)),
            }
        )
    return pd.DataFrame(rows)

"""Simulation engine, result container, and data export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import physics
from .models import ChainParameters, OscillatorChain
from .solvers import (
    EIGEN_METHODS,
    TIME_METHODS,
    EigenMethod,
    EigenSolution,
    TimeMethod,
    exact_propagate,
    rk4_integrate,
    solve_eigenproblem,
    velocity_verlet,
)
from .utils import ensure_directory, to_jsonable, write_json

__all__ = ["SimulationEngine", "SimulationResult", "save_result"]

_RK4_STABILITY_LIMIT = 2.0 * np.sqrt(2.0)
_VERLET_STABILITY_LIMIT = 2.0


@dataclass(frozen=True)
class SimulationResult:
    """Time-domain result of a coupled-oscillator simulation.

    Attributes
    ----------
    params : ChainParameters
        Normalized model parameters.
    times : ndarray, shape (n_times,)
        Sample times in s, starting at 0 and ending at ``t_end``.
    q, p : ndarray, shape (n_times, N)
        Displacements in m and canonical momenta in kg m/s.
    eigen : EigenSolution
        Eigensystem used for initial conditions and exact propagation.
    method : str
        Time integrator: ``"verlet"``, ``"rk4"``, or ``"exact"``.
    dt : float
        Actual time step used in s (``<= requested_dt``).
    requested_dt : float
        Requested time step in s.
    initial_mode : int or None
        One-based mode number used for the initial condition, or ``None`` for
        a custom state.
    amplitude : float
        Initial displacement amplitude in m for a normal-mode initial state.
        Zero for custom states.
    kinetic, potential, total : ndarray, shape (n_times,)
        Kinetic, potential, and total mechanical energy in J.
    """

    params: ChainParameters
    times: np.ndarray
    q: np.ndarray
    p: np.ndarray
    eigen: EigenSolution
    method: str
    dt: float
    requested_dt: float
    initial_mode: int | None
    amplitude: float
    kinetic: np.ndarray
    potential: np.ndarray
    total: np.ndarray

    @property
    def n_masses(self) -> int:
        """Number of oscillators."""
        return self.params.n_masses

    @property
    def frequencies(self) -> np.ndarray:
        """Angular eigenfrequencies in rad/s."""
        return self.eigen.frequencies

    @property
    def modes(self) -> np.ndarray:
        """Mass-orthonormal mode shapes as columns."""
        return self.eigen.modes

    @property
    def n_steps(self) -> int:
        """Number of integration steps from t=0 to t=t_end.

        This is independent of sampling: with ``store_every > 1`` fewer
        samples are kept, but the number of integration steps is unchanged.
        """
        return int(round(float(self.times[-1]) / float(self.dt)))

    def initial_energy(self) -> float:
        """Total energy at t=0 in J."""
        return float(self.total[0])

    def max_energy_deviation(self) -> float:
        """Maximum relative deviation of total energy from its initial value.

        Returns the maximum absolute deviation when the initial energy is zero.
        """
        initial = float(self.total[0])
        if abs(initial) <= np.finfo(float).tiny:
            return float(np.max(np.abs(self.total - initial)))
        return float(np.max(np.abs(self.total - initial)) / abs(initial))

    def relative_energy_drift(self) -> float:
        """Signed relative change ``(E_final - E_initial) / E_initial``."""
        initial = float(self.total[0])
        if abs(initial) <= np.finfo(float).tiny:
            return 0.0
        return float((self.total[-1] - initial) / abs(initial))

    def modal_energy_fractions(self) -> np.ndarray:
        """Fraction of total energy in each normal mode at every sample time.

        Returns an array of shape ``(n_times, N)``. For each row the fractions
        sum to one (up to round-off). Rows for which total energy is zero are
        returned as zeros. The identity ``sum_n E_n = E_total`` is a direct
        consequence of modal orthogonality.
        """
        masses = self.params.masses_array
        modes = self.modes
        eta = self.q @ (masses[:, None] * modes)
        eta_dot = self.p @ modes
        modal_energy = 0.5 * eta_dot**2 + 0.5 * (eta**2) * (
            self.frequencies[None, :] ** 2
        )
        total = np.sum(modal_energy, axis=1, keepdims=True)
        fractions = np.zeros_like(modal_energy)
        nonzero = total[:, 0] > np.finfo(float).tiny
        fractions[nonzero] = modal_energy[nonzero] / total[nonzero]
        return fractions

    def summary(self) -> dict[str, object]:
        """Return a JSON-friendly summary of parameters and diagnostics."""
        fractions = self.modal_energy_fractions()
        # For a pure mode, the dominant modal fraction should be one.
        dominant = np.max(fractions, axis=1) if fractions.size else np.zeros(0)
        return {
            "model": self.params.to_dict(),
            "method": self.method,
            "eigen_method": self.eigen.method,
            "n_masses": self.n_masses,
            "n_steps": self.n_steps,
            "n_samples": int(self.times.size),
            "t_end_s": float(self.times[-1]),
            "dt_s": float(self.dt),
            "requested_dt_s": float(self.requested_dt),
            "initial_mode": self.initial_mode,
            "amplitude_m": float(self.amplitude),
            "eigenfrequencies_rad_s": self.frequencies.tolist(),
            "eigenfrequencies_hz": (self.frequencies / (2.0 * np.pi)).tolist(),
            "max_eigen_residual": float(np.max(self.eigen.residuals)),
            "initial_energy_J": float(self.total[0]),
            "final_energy_J": float(self.total[-1]),
            "max_relative_energy_deviation": self.max_energy_deviation(),
            "relative_energy_drift": self.relative_energy_drift(),
            "min_dominant_modal_energy_fraction": float(np.min(dominant))
            if dominant.size
            else 0.0,
        }


class SimulationEngine:
    """Compute normal modes and integrate the dynamics of a chain.

    The engine is independent of any user interface. It validates inputs,
    solves the eigenproblem once, builds initial states, integrates with the
    selected method, and computes energies and diagnostics.

    Parameters
    ----------
    params : ChainParameters or None, default None
        Model parameters. ``None`` uses the package defaults (8 unit masses,
        unit springs, fixed ends).
    eigen_method : {"dense", "jacobi"}, default "dense"
        Eigensolver.

    Examples
    --------
    >>> engine = SimulationEngine(ChainParameters.uniform(4))
    >>> result = engine.run(t_end=2.0, dt=0.01, method="verlet", mode=2)
    >>> result.q.shape[0] == 201
    True
    """

    def __init__(
        self,
        params: ChainParameters | None = None,
        eigen_method: EigenMethod = "dense",
    ) -> None:
        if params is None:
            params = ChainParameters()
        if not isinstance(params, ChainParameters):
            raise TypeError("params must be a ChainParameters instance or None.")
        if eigen_method not in EIGEN_METHODS:
            raise ValueError(f"Unknown eigen method {eigen_method!r}. Choose from {EIGEN_METHODS}.")
        self.params = params
        self.chain = OscillatorChain(params)
        self.eigen: EigenSolution = solve_eigenproblem(self.chain, method=eigen_method)

    @property
    def frequencies(self) -> np.ndarray:
        """Angular eigenfrequencies in rad/s."""
        return self.eigen.frequencies.copy()

    @property
    def modes(self) -> np.ndarray:
        """Mass-orthonormal mode shapes as columns."""
        return self.eigen.modes.copy()

    def initial_state(
        self,
        mode: int | None = 1,
        amplitude: float = 0.1,
        q0: np.ndarray | None = None,
        p0: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int | None, float]:
        """Build and validate an initial state.

        If both ``q0`` and ``p0`` are ``None``, the state is a pure normal
        mode: ``q0 = amplitude * V[:, mode-1]`` and ``p0 = 0``. Otherwise the
        supplied ``q0``/``p0`` are used (a missing one is zero) and the mode
        number is ignored.

        Returns
        -------
        q0, p0 : ndarray, shape (N,)
            Initial displacement and momentum.
        initial_mode : int or None
            One-based mode number, or ``None`` for a custom state.
        amplitude : float
            Amplitude in m for a normal-mode state, or zero for a custom state.
        """
        n = self.chain.n_masses
        if q0 is None and p0 is None:
            if isinstance(mode, (bool, np.bool_)) or not isinstance(mode, (int, np.integer)):
                raise TypeError("mode must be an integer.")
            mode_number = int(mode)
            if not 1 <= mode_number <= n:
                raise ValueError(f"mode must lie in [1, {n}]; got {mode_number}.")
            amp = float(amplitude)
            if not np.isfinite(amp):
                raise ValueError("amplitude must be finite.")
            q = amp * self.eigen.modes[:, mode_number - 1].copy()
            p = np.zeros(n, dtype=float)
            return q, p, int(mode_number), amp

        q_arr = np.zeros(n, dtype=float) if q0 is None else np.asarray(q0, dtype=float)
        p_arr = np.zeros(n, dtype=float) if p0 is None else np.asarray(p0, dtype=float)
        if q_arr.shape != (n,) or p_arr.shape != (n,):
            raise ValueError(f"q0 and p0 must both have shape ({n},).")
        if not np.all(np.isfinite(q_arr)) or not np.all(np.isfinite(p_arr)):
            raise ValueError("q0 and p0 must contain only finite values.")
        return q_arr.copy(), p_arr.copy(), None, 0.0

    def run(
        self,
        t_end: float = 20.0,
        dt: float = 0.01,
        method: TimeMethod = "verlet",
        mode: int | None = 1,
        amplitude: float = 0.1,
        q0: np.ndarray | None = None,
        p0: np.ndarray | None = None,
        store_every: int = 1,
    ) -> SimulationResult:
        """Run a time-domain simulation.

        Parameters
        ----------
        t_end : float, default 20.0
            Final time in s (must be positive and finite).
        dt : float, default 0.01
            Requested time step in s. The actual step is
            ``t_end / ceil(t_end / dt)``, so it never exceeds ``dt`` and the
            time grid ends exactly at ``t_end``.
        method : {"verlet", "rk4", "exact"}, default "verlet"
            Time integrator. ``"exact"`` evaluates the analytical modal flow.
        mode : int or None, default 1
            One-based normal mode for a pure-mode initial state.
        amplitude : float, default 0.1
            Initial modal displacement amplitude in m.
        q0, p0 : ndarray or None
            Optional custom initial state; see :meth:`initial_state`.
        store_every : int, default 1
            Store every ``store_every``-th step (plus the first and last).

        Returns
        -------
        SimulationResult

        Raises
        ------
        ValueError
            For invalid time controls, an unknown method, a custom state with
            a wrong shape, or a time step outside the linear stability limit.
        """
        if method not in TIME_METHODS:
            raise ValueError(f"Unknown time method {method!r}. Choose from {TIME_METHODS}.")
        end_time = float(t_end)
        requested_step = float(dt)
        if not np.isfinite(end_time) or end_time <= 0.0:
            raise ValueError("t_end must be a finite positive number.")
        if not np.isfinite(requested_step) or requested_step <= 0.0:
            raise ValueError("dt must be a finite positive number.")
        if isinstance(store_every, (bool, np.bool_)) or not isinstance(
            store_every, (int, np.integer)
        ):
            raise TypeError("store_every must be an integer.")
        if store_every < 1:
            raise ValueError("store_every must be at least 1.")

        n_steps = max(1, int(np.ceil(end_time / requested_step - 1.0e-12)))
        actual_step = end_time / n_steps
        omega_max = float(np.max(self.eigen.frequencies)) if self.eigen.frequencies.size else 0.0
        if method == "verlet" and omega_max * actual_step >= _VERLET_STABILITY_LIMIT:
            raise ValueError(
                "Time step is outside the velocity-Verlet stability limit: "
                f"omega_max * dt = {omega_max * actual_step:.4g} >= 2. "
                f"Use dt < {_VERLET_STABILITY_LIMIT / omega_max if omega_max > 0 else np.inf:.4g} s "
                "or choose the exact propagator."
            )
        if method == "rk4" and omega_max * actual_step >= _RK4_STABILITY_LIMIT:
            raise ValueError(
                "Time step is outside the RK4 stability limit: "
                f"omega_max * dt = {omega_max * actual_step:.4g} >= 2*sqrt(2). "
                f"Use dt < {_RK4_STABILITY_LIMIT / omega_max if omega_max > 0 else np.inf:.4g} s "
                "or choose the exact propagator."
            )

        q_init, p_init, initial_mode, initial_amplitude = self.initial_state(
            mode=mode, amplitude=amplitude, q0=q0, p0=p0
        )
        stiffness = self.chain.stiffness_matrix()
        inverse_mass = self.chain.inverse_mass

        if method == "exact":
            saved_steps = np.arange(0, n_steps + 1, int(store_every))
            if saved_steps[-1] != n_steps:
                saved_steps = np.append(saved_steps, n_steps)
            times = saved_steps.astype(float) * actual_step
            q, p = exact_propagate(self.chain, self.eigen, q_init, p_init, times)
        elif method == "verlet":
            times, q, p = velocity_verlet(
                stiffness,
                inverse_mass,
                q_init,
                p_init,
                actual_step,
                n_steps,
                store_every=int(store_every),
            )
        else:
            times, q, p = rk4_integrate(
                stiffness,
                inverse_mass,
                q_init,
                p_init,
                actual_step,
                n_steps,
                store_every=int(store_every),
            )

        kinetic = np.asarray(self.chain.kinetic(p), dtype=float)
        potential = np.asarray(self.chain.potential(q), dtype=float)
        total = kinetic + potential
        return SimulationResult(
            params=self.params,
            times=np.asarray(times, dtype=float),
            q=np.asarray(q, dtype=float),
            p=np.asarray(p, dtype=float),
            eigen=self.eigen,
            method=method,
            dt=float(actual_step),
            requested_dt=float(requested_step),
            initial_mode=initial_mode,
            amplitude=float(initial_amplitude),
            kinetic=kinetic,
            potential=potential,
            total=total,
        )


def save_result(result: SimulationResult, output_dir: str | Path) -> dict[str, Path]:
    """Save a simulation result as NPZ, CSV, and JSON files.

    Writes ``simulation_data.npz`` (full arrays), ``observables.csv``
    (time, displacement, momentum, and energy columns), and ``summary.json``.

    Returns
    -------
    dict[str, Path]
        Mapping with keys ``"npz"``, ``"csv"``, and ``"summary"``.
    """
    if not isinstance(result, SimulationResult):
        raise TypeError("result must be a SimulationResult.")
    directory = ensure_directory(output_dir)
    npz_path = directory / "simulation_data.npz"
    csv_path = directory / "observables.csv"
    summary_path = directory / "summary.json"

    stiffness = OscillatorChain(result.params).stiffness_matrix()
    np.savez_compressed(
        npz_path,
        times_s=result.times,
        q_m=result.q,
        p_kg_m_s=result.p,
        kinetic_energy_J=result.kinetic,
        potential_energy_J=result.potential,
        total_energy_J=result.total,
        masses_kg=result.params.masses_array,
        coupling_springs_N_m=result.params.couplings_array,
        k_left_N_m=np.asarray(result.params.k_left, dtype=float),
        k_right_N_m=np.asarray(result.params.k_right, dtype=float),
        stiffness_matrix_N_m=stiffness,
        eigenfrequencies_rad_s=result.frequencies,
        modes=result.modes,
    )

    data: dict[str, object] = {
        "time_s": result.times,
        "kinetic_energy_J": result.kinetic,
        "potential_energy_J": result.potential,
        "total_energy_J": result.total,
    }
    for index in range(result.n_masses):
        data[f"q_{index + 1}_m"] = result.q[:, index]
    for index in range(result.n_masses):
        data[f"p_{index + 1}_kg_m_s"] = result.p[:, index]
    pd.DataFrame(data).to_csv(csv_path, index=False, float_format="%.12g")
    write_json(summary_path, to_jsonable(result.summary()))
    return {"npz": npz_path, "csv": csv_path, "summary": summary_path}

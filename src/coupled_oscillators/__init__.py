"""Coupled oscillator chains: normal modes, eigenfrequencies, and dynamics.

Public API
----------
Model
    :class:`ChainParameters`, :class:`OscillatorChain`
Analytical relations
    :func:`uniform_frequencies`, :func:`uniform_chain_reference`,
    :func:`dispersion_uniform`, :func:`inverse_participation_ratio`
Numerics
    :class:`SimulationEngine`, :class:`SimulationResult`, ``solve_eigenproblem``,
    ``jacobi_eigh``, ``velocity_verlet``, ``rk4_integrate``, ``exact_propagate``
Analysis
    ``benchmark_eigenproblem``, ``convergence_study``, ``resonance_curve``,
    ``disorder_statistics``
"""

from .analysis import (
    benchmark_eigenproblem,
    convergence_study,
    disorder_statistics,
    load_reference_modes,
    nonuniform_crosscheck,
    resonance_curve,
    size_sweep,
    validate_reference_database,
)
from .models import ChainParameters, OscillatorChain
from .physics import (
    AnalyticalModes,
    damped_transfer_function,
    dispersion_uniform,
    inverse_participation_ratio,
    kinetic_energy,
    modal_coordinates,
    potential_energy,
    uniform_chain_reference,
    uniform_frequencies,
)
from .simulation import SimulationEngine, SimulationResult, save_result
from .solvers import (
    EIGEN_METHODS,
    TIME_METHODS,
    EigenSolution,
    exact_propagate,
    jacobi_eigh,
    rk4_integrate,
    solve_eigenproblem,
    velocity_verlet,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AnalyticalModes",
    "ChainParameters",
    "EIGEN_METHODS",
    "EigenSolution",
    "OscillatorChain",
    "SimulationEngine",
    "SimulationResult",
    "TIME_METHODS",
    "benchmark_eigenproblem",
    "convergence_study",
    "damped_transfer_function",
    "disorder_statistics",
    "dispersion_uniform",
    "exact_propagate",
    "inverse_participation_ratio",
    "jacobi_eigh",
    "kinetic_energy",
    "load_reference_modes",
    "modal_coordinates",
    "nonuniform_crosscheck",
    "potential_energy",
    "resonance_curve",
    "rk4_integrate",
    "save_result",
    "size_sweep",
    "solve_eigenproblem",
    "uniform_chain_reference",
    "uniform_frequencies",
    "validate_reference_database",
    "velocity_verlet",
]

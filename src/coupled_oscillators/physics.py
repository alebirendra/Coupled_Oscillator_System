"""Closed-form physics relations for one-dimensional coupled oscillator chains.

The functions in this module are independent of the numerical eigen-solvers.
They provide analytical reference formulas, energy definitions, modal
coordinates, participation ratios, and the steady-state damped response.
All quantities use SI units unless a function documents otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "AnalyticalModes",
    "damped_transfer_function",
    "dispersion_uniform",
    "inverse_participation_ratio",
    "kinetic_energy",
    "modal_coordinates",
    "potential_energy",
    "uniform_chain_reference",
    "uniform_frequencies",
]

Boundary = Literal["fixed", "free", "periodic"]
_BOUNDARIES = ("fixed", "free", "periodic")


@dataclass(frozen=True)
class AnalyticalModes:
    """Exact normal-mode data for a uniform chain.

    Attributes
    ----------
    frequencies : ndarray, shape (n,)
        Angular eigenfrequencies in rad/s, sorted in ascending order.
    modes : ndarray, shape (n, n) or None
        Mass-orthonormal mode shapes as columns for fixed and free chains.
        ``None`` for periodic chains, whose complex plane-wave eigenvectors
        form degenerate pairs that have no unique real basis.
    wave_numbers : ndarray, shape (n,)
        Dimensionless wave numbers in [0, pi] in the same order as
        ``frequencies``. They satisfy omega = 2*sqrt(k/m)*sin(kappa/2).
    mass : float
        Common mass in kg.
    spring_constant : float
        Common coupling spring constant in N/m.
    boundary : str
        Boundary condition.
    """

    frequencies: NDArray[np.float64]
    modes: NDArray[np.float64] | None
    wave_numbers: NDArray[np.float64]
    mass: float
    spring_constant: float
    boundary: str


def _validate_uniform_inputs(
    n_masses: int, mass: float, spring_constant: float, boundary: str
) -> tuple[int, float, float, str]:
    if isinstance(n_masses, (bool, np.bool_)) or not isinstance(n_masses, (int, np.integer)):
        raise TypeError("n_masses must be an integer.")
    n = int(n_masses)
    if n < 1:
        raise ValueError("n_masses must be at least 1.")
    m = float(mass)
    k = float(spring_constant)
    if not np.isfinite(m) or m <= 0.0:
        raise ValueError("mass must be a finite positive number.")
    if not np.isfinite(k) or k <= 0.0:
        raise ValueError("spring_constant must be a finite positive number.")
    bc = str(boundary).lower()
    if bc not in _BOUNDARIES:
        raise ValueError(f"boundary must be one of {_BOUNDARIES}; got {boundary!r}.")
    return n, m, k, bc


def dispersion_uniform(kappa: ArrayLike, mass: float, spring_constant: float) -> NDArray[np.float64]:
    """Infinite-chain dispersion relation ``omega(kappa)``.

    ``omega = 2 * sqrt(k / m) * sin(kappa / 2)`` for a monatomic chain with
    nearest-neighbour coupling ``k`` and on-site mass ``m``. ``kappa`` is the
    dimensionless phase shift per cell and lies in [0, pi] for the first
    Brillouin zone.
    """
    m = float(mass)
    k = float(spring_constant)
    if not np.isfinite(m) or m <= 0.0:
        raise ValueError("mass must be a finite positive number.")
    if not np.isfinite(k) or k <= 0.0:
        raise ValueError("spring_constant must be a finite positive number.")
    kappa_arr = np.asarray(kappa, dtype=float)
    return 2.0 * np.sqrt(k / m) * np.sin(0.5 * kappa_arr)


def uniform_frequencies(
    n_masses: int,
    mass: float = 1.0,
    spring_constant: float = 1.0,
    boundary: str = "fixed",
) -> NDArray[np.float64]:
    """Return exact angular frequencies of a uniform N-mass chain in rad/s.

    The chain has equal masses ``m`` and equal springs ``k``:

    * ``fixed``: both ends attached to rigid walls with springs ``k``;
      ``omega_n = 2 sqrt(k/m) sin(n pi / (2(N+1)))``, ``n = 1..N``.
    * ``free``: no wall springs; ``omega_n = 2 sqrt(k/m) sin(n pi / (2N))``,
      ``n = 0..N-1`` (``n = 0`` is uniform translation).
    * ``periodic``: ring of ``N`` masses and ``N`` springs;
      ``omega_n = 2 sqrt(k/m) |sin(pi n / N)|``, ``n = 0..N-1``,
      returned in ascending order.
    """
    n, m, k, bc = _validate_uniform_inputs(n_masses, mass, spring_constant, boundary)
    omega0 = np.sqrt(k / m)
    if bc == "fixed":
        index = np.arange(1, n + 1, dtype=float)
        return 2.0 * omega0 * np.sin(index * np.pi / (2.0 * (n + 1)))
    if bc == "free":
        index = np.arange(0, n, dtype=float)
        return 2.0 * omega0 * np.sin(index * np.pi / (2.0 * n))
    # Periodic ring. Sort because |sin(pi n / N)| is not monotone in n.
    index = np.arange(0, n, dtype=float)
    values = 2.0 * omega0 * np.abs(np.sin(index * np.pi / n))
    return np.sort(values)


def uniform_chain_reference(
    n_masses: int,
    mass: float = 1.0,
    spring_constant: float = 1.0,
    boundary: str = "fixed",
) -> AnalyticalModes:
    """Return exact frequencies, mode shapes, and wave numbers of a uniform chain.

    Mode shapes are real and mass-orthonormal: ``V.T @ (m * I) @ V = I``.
    For fixed chains ``V[j, n-1] = sqrt(2/((N+1)m)) sin(pi n (j+1)/(N+1))``.
    For free chains the ``n = 0`` mode is uniform translation with component
    ``1/sqrt(N m)``; the remaining modes are
    ``sqrt(2/(N m)) cos(pi n (j+1/2)/N)``.

    Raises
    ------
    ValueError
        If a uniform periodic chain is requested for mode shapes. Use
        :func:`uniform_frequencies` for that case.
    """
    n, m, k, bc = _validate_uniform_inputs(n_masses, mass, spring_constant, boundary)
    omega0 = np.sqrt(k / m)
    j = np.arange(1, n + 1, dtype=float)

    if bc == "fixed":
        order = np.arange(1, n + 1, dtype=float)
        theta = order * np.pi / (n + 1.0)
        frequencies = 2.0 * omega0 * np.sin(order * np.pi / (2.0 * (n + 1.0)))
        modes = np.sqrt(2.0 / ((n + 1.0) * m)) * np.sin(np.outer(j, theta))
        return AnalyticalModes(frequencies, modes, theta, m, k, bc)

    if bc == "free":
        order = np.arange(0, n, dtype=float)
        theta = order * np.pi / n
        frequencies = 2.0 * omega0 * np.sin(order * np.pi / (2.0 * n))
        modes = np.empty((n, n), dtype=float)
        modes[:, 0] = 1.0 / np.sqrt(n * m)
        if n > 1:
            modes[:, 1:] = np.sqrt(2.0 / (n * m)) * np.cos(
                np.outer(j - 0.5, theta[1:])
            )
        return AnalyticalModes(frequencies, modes, theta, m, k, bc)

    raise ValueError(
        "Real mass-orthonormal mode shapes are not unique for a periodic chain "
        "because of degeneracies. Use uniform_frequencies() instead."
    )


def kinetic_energy(p: ArrayLike, masses: ArrayLike) -> NDArray[np.float64]:
    """Kinetic energy ``T = 1/2 p^T M^{-1} p`` in joules.

    ``p`` has shape ``(N,)`` or ``(n_times, N)``; ``masses`` has shape ``(N,)``.
    """
    p_arr = np.asarray(p, dtype=float)
    m_arr = np.asarray(masses, dtype=float)
    if p_arr.shape[-1] != m_arr.shape[0]:
        raise ValueError("The last axis of p must match the number of masses.")
    return 0.5 * np.sum(p_arr * p_arr / m_arr, axis=-1)


def potential_energy(q: ArrayLike, stiffness: ArrayLike) -> NDArray[np.float64]:
    """Potential energy ``V = 1/2 q^T K q`` in joules.

    ``q`` has shape ``(N,)`` or ``(n_times, N)``; ``K`` has shape ``(N, N)``.
    Tiny negative values caused only by floating-point round-off are clipped
    to zero for a positive-semidefinite stiffness matrix.
    """
    q_arr = np.asarray(q, dtype=float)
    k_arr = np.asarray(stiffness, dtype=float)
    if k_arr.ndim != 2 or k_arr.shape[0] != k_arr.shape[1]:
        raise ValueError("stiffness must be a square matrix.")
    if q_arr.shape[-1] != k_arr.shape[0]:
        raise ValueError("The last axis of q must match the stiffness matrix size.")
    raw = 0.5 * np.sum((q_arr @ k_arr) * q_arr, axis=-1)
    return np.maximum(raw, 0.0)


def modal_coordinates(
    q: ArrayLike,
    p: ArrayLike,
    modes: ArrayLike,
    masses: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project a state onto mass-orthonormal normal coordinates.

    Parameters
    ----------
    q, p : ndarray, shape (N,)
        Displacement in m and canonical momentum in kg m/s.
    modes : ndarray, shape (N, N)
        Mass-orthonormal mode shapes as columns.
    masses : ndarray, shape (N,)
        Masses in kg.

    Returns
    -------
    eta, eta_dot : ndarray, shape (N,)
        Normal coordinates in m and their time derivatives in m/s, where
        ``eta = V^T M q`` and ``eta_dot = V^T p``.
    """
    q_arr = np.asarray(q, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    v = np.asarray(modes, dtype=float)
    m = np.asarray(masses, dtype=float)
    if q_arr.ndim != 1 or p_arr.ndim != 1:
        raise ValueError("q and p must be one-dimensional for modal_coordinates.")
    if v.ndim != 2 or v.shape[1] != m.shape[0] or q_arr.shape[0] != m.shape[0]:
        raise ValueError("q, p, modes, and masses have inconsistent shapes.")
    eta = v.T @ (m * q_arr)
    eta_dot = v.T @ p_arr
    return eta, eta_dot


def inverse_participation_ratio(mode: ArrayLike, masses: ArrayLike) -> float:
    """Mass-weighted inverse participation ratio (IPR) of one mode.

    ``p_j = m_j a_j^2 / sum_l m_l a_l^2`` is the fraction of modal mass on
    mass ``j``, and ``IPR = sum_j p_j^2``. For an M-normalized mode this is
    simply ``sum_j (m_j a_j^2)^2``. A mode localized on one mass has
    ``IPR = 1``; a mode spread evenly over all ``N`` masses has ``IPR = 1/N``.
    The result is independent of mode normalization.
    """
    a = np.asarray(mode, dtype=float)
    m = np.asarray(masses, dtype=float)
    if a.ndim != 1 or m.ndim != 1 or a.shape != m.shape:
        raise ValueError("mode and masses must be one-dimensional arrays of equal length.")
    weights = m * a * a
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Mode has zero or non-finite mass weight.")
    fractions = weights / total
    return float(np.sum(fractions * fractions))


def damped_transfer_function(
    omega: ArrayLike,
    frequencies: ArrayLike,
    modes: ArrayLike,
    masses: ArrayLike,
    drive_vector: ArrayLike,
    damping: float,
    response_index: int | None = None,
) -> NDArray[np.complex128]:
    """Steady-state response to a harmonic force with uniform modal damping.

    The equations of motion are

    ``M q'' + C q' + K q = F0 cos(Omega t)``,

    where ``V^T C V = 2 * damping * I`` in the mass-orthonormal modal basis.
    With the complex convention ``F(t) = Re(F0 exp(-i Omega t))``, the complex
    displacement amplitude at drive angular frequency ``Omega`` is

    ``q_hat(Omega) = sum_n V[:, n] (V[:, n]^T F0)
                      / (omega_n^2 - Omega^2 - 2 i damping Omega)``.

    The negative imaginary part follows from the convention
    ``q(t) = Re(q_hat exp(-i Omega t))``. The displacement amplitude
    ``abs(q_hat)`` does not depend on this sign convention.

    Parameters
    ----------
    omega : array_like, shape (n_frequencies,)
        Drive angular frequencies in rad/s.
    frequencies : array_like, shape (N,)
        Undamped angular eigenfrequencies in rad/s.
    modes : array_like, shape (N, N)
        Mass-orthonormal mode shapes as columns.
    masses : array_like, shape (N,)
        Masses in kg. Kept for interface consistency; the formula already
        uses mass-orthonormal modes.
    drive_vector : array_like, shape (N,)
        Force amplitude components in newtons.
    damping : float
        Uniform modal damping rate ``gamma`` in 1/s. Must be positive for a
        finite steady-state resonance curve.
    response_index : int or None
        If given (zero-based), return only that mass's complex amplitude.

    Returns
    -------
    ndarray of complex128
        Shape ``(n_frequencies,)`` when ``response_index`` is given, otherwise
        ``(n_frequencies, N)``. The physical displacement is
        ``Re(q_hat exp(-i Omega t))`` and its amplitude is ``abs(q_hat)``.
    """
    omega_arr = np.atleast_1d(np.asarray(omega, dtype=float))
    if omega_arr.ndim != 1 or omega_arr.size == 0:
        raise ValueError("omega must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(omega_arr)):
        raise ValueError("omega must contain only finite values.")
    w = np.asarray(frequencies, dtype=float)
    v = np.asarray(modes, dtype=float)
    m = np.asarray(masses, dtype=float)
    f0 = np.asarray(drive_vector, dtype=float)
    n = m.shape[0]
    if w.shape != (n,) or v.shape != (n, n) or f0.shape != (n,):
        raise ValueError("frequencies, modes, masses, and drive_vector have inconsistent shapes.")
    gamma = float(damping)
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("damping must be a finite positive number for steady-state response.")
    if response_index is not None:
        if isinstance(response_index, (bool, np.bool_)) or not isinstance(
            response_index, (int, np.integer)
        ):
            raise TypeError("response_index must be an integer or None.")
        if not 0 <= int(response_index) < n:
            raise IndexError(f"response_index must lie in [0, {n - 1}].")
    modal_forces = v.T @ f0
    # Denominator matrix has shape (n_frequencies, n_modes).
    denominator = w[None, :] ** 2 - omega_arr[:, None] ** 2 - 2j * gamma * omega_arr[:, None]
    modal_amplitudes = modal_forces[None, :] / denominator
    response = modal_amplitudes @ v.T
    if response_index is not None:
        return response[:, int(response_index)]
    return response

"""Eigenproblem solvers and time integrators for coupled oscillator chains.

Two independent eigensolvers are provided: a dense LAPACK-backed solver on the
symmetric dynamic matrix and a cyclic Jacobi solver. Three time propagators
are provided: velocity Verlet, classical fourth-order Runge-Kutta, and exact
modal propagation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import eigh as scipy_eigh

from .models import OscillatorChain

__all__ = [
    "EIGEN_METHODS",
    "TIME_METHODS",
    "EigenSolution",
    "exact_propagate",
    "jacobi_eigh",
    "rk4_integrate",
    "solve_eigenproblem",
    "velocity_verlet",
]

EigenMethod = Literal["dense", "jacobi"]
TimeMethod = Literal["verlet", "rk4", "exact"]
EIGEN_METHODS = ("dense", "jacobi")
TIME_METHODS = ("verlet", "rk4", "exact")


@dataclass(frozen=True)
class EigenSolution:
    """Result of the generalized eigenproblem ``K V = M V diag(omega^2)``.

    Attributes
    ----------
    eigenvalues : ndarray, shape (N,)
        Angular eigenfrequency squared, omega_n^2, in rad^2/s^2 (1/s^2),
        sorted in ascending order and clipped at zero for tiny round-off
        negatives.
    frequencies : ndarray, shape (N,)
        Angular eigenfrequencies omega_n in rad/s, sorted ascending.
    modes : ndarray, shape (N, N)
        Mass-orthonormal mode shapes as columns: ``V.T @ M @ V = I``.
    residuals : ndarray, shape (N,)
        Relative eigenpair residuals ``||K v - omega^2 M v|| / scale``.
    method : str
        Eigensolver that produced this solution.
    """

    eigenvalues: np.ndarray
    frequencies: np.ndarray
    modes: np.ndarray
    residuals: np.ndarray
    method: str


def _deterministic_mode_signs(vectors: np.ndarray) -> np.ndarray:
    """Fix each column's sign so its largest-magnitude entry is positive."""
    result = np.array(vectors, dtype=float, copy=True)
    if result.size == 0:
        return result
    pivot = np.argmax(np.abs(result), axis=0)
    signs = np.sign(result[pivot, np.arange(result.shape[1])])
    signs[signs == 0.0] = 1.0
    return result * signs[None, :]


def jacobi_eigh(
    matrix: np.ndarray,
    *,
    tol: float = 1.0e-13,
    max_sweeps: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Diagonalize a real symmetric matrix with cyclic Jacobi rotations.

    Parameters
    ----------
    matrix : ndarray, shape (N, N)
        Real symmetric matrix. Only the symmetric part is used; a clear
        asymmetry raises ValueError.
    tol : float, default 1e-13
        Convergence tolerance relative to ``max(1, ||A||_F)``. Iteration stops
        when the Frobenius norm of the off-diagonal part is at most
        ``tol * max(1, ||A||_F)``.
    max_sweeps : int, default 100
        Maximum number of full cyclic sweeps over all off-diagonal pairs.

    Returns
    -------
    eigenvalues : ndarray, shape (N,)
        Eigenvalues in ascending order.
    eigenvectors : ndarray, shape (N, N)
        Orthonormal eigenvectors as columns in the same order.

    Raises
    ------
    ValueError
        If the input is not square, is not symmetric within tolerance, or if
        ``tol``/``max_sweeps`` are invalid.
    RuntimeError
        If the requested tolerance is not reached within ``max_sweeps``.

    Notes
    -----
    Each rotation annihilates one off-diagonal element. A sweep visits all
    ``N(N-1)/2`` pairs. Convergence is quadratic in the off-diagonal norm near
    the solution, but a sweep costs ``O(N^2)`` rotations, each updating
    ``O(N)`` entries, so one sweep costs ``O(N^3)``. This implementation is an
    independent cross-check for the dense LAPACK solver; it is not intended
    to replace LAPACK for large matrices.
    """
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("matrix must be square.")
    if a.shape[0] == 0:
        raise ValueError("matrix must not be empty.")
    if not np.all(np.isfinite(a)):
        raise ValueError("matrix must contain only finite values.")
    asymmetry = np.max(np.abs(a - a.T))
    symmetry_scale = max(1.0, float(np.max(np.abs(a))))
    if asymmetry > 1.0e-10 * symmetry_scale:
        raise ValueError("matrix must be symmetric to within numerical tolerance.")
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be a finite positive number.")
    if isinstance(max_sweeps, (bool, np.bool_)) or not isinstance(max_sweeps, (int, np.integer)):
        raise TypeError("max_sweeps must be an integer.")
    if max_sweeps < 1:
        raise ValueError("max_sweeps must be at least 1.")

    a = 0.5 * (a + a.T)
    n = a.shape[0]
    vectors = np.eye(n, dtype=float)
    norm_scale = max(1.0, float(np.linalg.norm(a, ord="fro")))

    converged = False
    for _ in range(int(max_sweeps)):
        off_diagonal = float(np.sqrt(np.sum(np.triu(a, 1) ** 2) * 2.0))
        if off_diagonal <= tol * norm_scale:
            converged = True
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p, q]
                if abs(apq) <= 1.0e-300:
                    continue
                # With J = [[c, -s], [s, c]] and t = tan(angle), zeroing the
                # off-diagonal requires t^2 - 2*theta*t - 1 = 0, where
                # theta = (a_qq - a_pp) / (2 a_pq). Use its smaller root.
                theta = (a[q, q] - a[p, p]) / (2.0 * apq)
                t = -np.copysign(1.0, theta) / (abs(theta) + np.sqrt(theta * theta + 1.0))
                if not np.isfinite(t):
                    t = -1.0
                c = 1.0 / np.sqrt(1.0 + t * t)
                s = t * c

                # Update off-diagonal entries that involve p or q.
                for r in range(n):
                    if r == p or r == q:
                        continue
                    arp = a[r, p]
                    arq = a[r, q]
                    new_rp = c * arp + s * arq
                    new_rq = -s * arp + c * arq
                    a[r, p] = new_rp
                    a[p, r] = new_rp
                    a[r, q] = new_rq
                    a[q, r] = new_rq

                a[p, p] += t * apq
                a[q, q] -= t * apq
                a[p, q] = 0.0
                a[q, p] = 0.0

                # Accumulate eigenvectors: V <- V J with J = [[c, -s], [s, c]].
                vp = vectors[:, p].copy()
                vq = vectors[:, q].copy()
                vectors[:, p] = c * vp + s * vq
                vectors[:, q] = -s * vp + c * vq

    off_diagonal = float(np.sqrt(np.sum(np.triu(a, 1) ** 2) * 2.0))
    if off_diagonal > tol * norm_scale:
        raise RuntimeError(
            f"Jacobi eigensolver did not converge in {max_sweeps} sweeps "
            f"(off-diagonal norm {off_diagonal:.3e} > {tol * norm_scale:.3e})."
        )

    eigenvalues = np.diag(a).copy()
    order = np.argsort(eigenvalues, kind="mergesort")
    eigenvalues = eigenvalues[order]
    vectors = vectors[:, order]
    vectors = _deterministic_mode_signs(vectors)
    return eigenvalues, vectors


def solve_eigenproblem(
    chain: OscillatorChain,
    method: EigenMethod = "dense",
) -> EigenSolution:
    """Solve ``K v = omega^2 M v`` for a chain.

    The symmetric dynamic matrix ``A = M^{-1/2} K M^{-1/2}`` is diagonalized.
    If ``A u = lambda u`` with ``u^T u = 1``, then ``v = M^{-1/2} u`` satisfies
    ``v^T M v = 1`` and ``K v = lambda M v``.

    Parameters
    ----------
    chain : OscillatorChain
        Validated physical model.
    method : {"dense", "jacobi"}, default "dense"
        ``"dense"`` uses ``scipy.linalg.eigh`` (LAPACK, divide-and-conquer
        driver ``evr``). ``"jacobi"`` uses the independent cyclic Jacobi
        implementation in this module.

    Returns
    -------
    EigenSolution
        Frequencies sorted ascending, mass-orthonormal modes, and residuals.

    Raises
    ------
    ValueError
        For an unknown method, non-finite matrix entries, or an eigenvalue
        that is negative beyond the round-off tolerance.
    RuntimeError
        For any other failure to produce a finite eigensystem.
    """
    if method not in EIGEN_METHODS:
        raise ValueError(f"Unknown eigen method {method!r}. Choose from {EIGEN_METHODS}.")
    a = chain.dynamic_matrix()
    if not np.all(np.isfinite(a)):
        raise ValueError("Dynamic matrix contains non-finite entries.")

    if method == "dense":
        raw_values, vectors = scipy_eigh(a, driver="evr", check_finite=True)
    else:
        raw_values, vectors = jacobi_eigh(a)

    if not np.all(np.isfinite(raw_values)) or not np.all(np.isfinite(vectors)):
        raise RuntimeError("Eigensolver returned non-finite values.")

    largest = float(np.max(np.abs(raw_values))) if raw_values.size else 0.0
    scale = max(largest, np.finfo(float).tiny)
    negative_tol = 1.0e-10 * scale
    if float(np.min(raw_values)) < -negative_tol:
        raise ValueError(
            "Dynamic matrix has a significantly negative eigenvalue "
            f"({float(np.min(raw_values)):.6e} 1/s^2); check the chain parameters."
        )
    eigenvalues = np.maximum(raw_values, 0.0)
    # A symmetry-protected zero mode (free or periodic translation) can come
    # out of LAPACK as +O(eps * ||A||). Its square root would be an artificial
    # slow oscillation. Treat eigenvalues at round-off level as exact zeros.
    zero_tol = 1.0e-12 * largest
    eigenvalues = np.where(eigenvalues <= zero_tol, 0.0, eigenvalues)
    order = np.argsort(eigenvalues, kind="mergesort")
    eigenvalues = eigenvalues[order]
    vectors = vectors[:, order]

    modes = vectors / np.sqrt(chain.masses)[:, None]
    modes = _deterministic_mode_signs(modes)
    frequencies = np.sqrt(eigenvalues)

    stiffness = chain.stiffness_matrix()
    residual_vectors = stiffness @ modes - (chain.masses[:, None] * modes) * eigenvalues[None, :]
    residual_norms = np.linalg.norm(residual_vectors, axis=0)
    stiffness_norm = float(np.linalg.norm(stiffness, ord="fro"))
    mass_norm = float(np.linalg.norm(chain.masses))
    scales = stiffness_norm + np.abs(eigenvalues) * mass_norm
    scales = np.maximum(scales, np.finfo(float).tiny)
    residuals = residual_norms / scales

    return EigenSolution(
        eigenvalues=np.asarray(eigenvalues, dtype=float),
        frequencies=np.asarray(frequencies, dtype=float),
        modes=np.asarray(modes, dtype=float),
        residuals=np.asarray(residuals, dtype=float),
        method=method,
    )


def _validate_state(q0: np.ndarray, p0: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(q0, dtype=float)
    p = np.asarray(p0, dtype=float)
    if q.shape != (n,) or p.shape != (n,):
        raise ValueError(f"q0 and p0 must both have shape ({n},).")
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(p)):
        raise ValueError("q0 and p0 must contain only finite values.")
    return q.copy(), p.copy()


def _save_steps(n_steps: int, store_every: int) -> np.ndarray:
    if isinstance(n_steps, (bool, np.bool_)) or not isinstance(n_steps, (int, np.integer)):
        raise TypeError("n_steps must be an integer.")
    if n_steps < 0:
        raise ValueError("n_steps must be non-negative.")
    if isinstance(store_every, (bool, np.bool_)) or not isinstance(
        store_every, (int, np.integer)
    ):
        raise TypeError("store_every must be an integer.")
    if store_every < 1:
        raise ValueError("store_every must be at least 1.")
    indices = list(range(0, int(n_steps) + 1, int(store_every)))
    if indices[-1] != int(n_steps):
        indices.append(int(n_steps))
    return np.asarray(indices, dtype=int)


def velocity_verlet(
    stiffness: np.ndarray,
    inverse_mass: np.ndarray,
    q0: np.ndarray,
    p0: np.ndarray,
    dt: float,
    n_steps: int,
    *,
    store_every: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate ``q' = M^{-1} p``, ``p' = -K q`` with velocity Verlet.

    The kick-drift-kick scheme is symplectic and time-reversible, second-order
    accurate, and stable for harmonic modes when ``omega_max * dt < 2``.

    Parameters
    ----------
    stiffness : ndarray, shape (N, N)
        Symmetric stiffness matrix in N/m.
    inverse_mass : ndarray, shape (N,)
        ``1 / m_j`` in 1/kg.
    q0, p0 : ndarray, shape (N,)
        Initial displacement (m) and canonical momentum (kg m/s).
    dt : float
        Time step in s. May be negative for a time-reversed step.
    n_steps : int
        Number of steps.
    store_every : int, default 1
        Keep every ``store_every``-th step and always keep step 0 and the
        final step.

    Returns
    -------
    times : ndarray, shape (n_saved,)
        Times in s.
    q, p : ndarray, shape (n_saved, N)
        Displacement and momentum at the saved times.
    """
    k = np.asarray(stiffness, dtype=float)
    inv_m = np.asarray(inverse_mass, dtype=float)
    n = inv_m.shape[0]
    if k.shape != (n, n):
        raise ValueError("stiffness and inverse_mass have inconsistent shapes.")
    step = float(dt)
    if not np.isfinite(step) or step == 0.0:
        raise ValueError("dt must be a finite non-zero number.")
    q, p = _validate_state(q0, p0, n)
    save_indices = _save_steps(n_steps, store_every)
    save_set = {int(index): slot for slot, index in enumerate(save_indices)}
    q_out = np.empty((save_indices.size, n), dtype=float)
    p_out = np.empty((save_indices.size, n), dtype=float)

    if 0 in save_set:
        slot = save_set[0]
        q_out[slot] = q
        p_out[slot] = p

    force = -(k @ q)
    for step_index in range(1, int(n_steps) + 1):
        p_half = p + 0.5 * step * force
        q = q + step * inv_m * p_half
        force = -(k @ q)
        p = p_half + 0.5 * step * force
        if step_index in save_set:
            slot = save_set[step_index]
            q_out[slot] = q
            p_out[slot] = p

    times = save_indices.astype(float) * step
    return times, q_out, p_out


def _rk4_derivative(
    state: np.ndarray, stiffness: np.ndarray, inverse_mass: np.ndarray
) -> np.ndarray:
    n = inverse_mass.shape[0]
    q = state[:n]
    p = state[n:]
    derivative = np.empty_like(state)
    derivative[:n] = inverse_mass * p
    derivative[n:] = -(stiffness @ q)
    return derivative


def rk4_integrate(
    stiffness: np.ndarray,
    inverse_mass: np.ndarray,
    q0: np.ndarray,
    p0: np.ndarray,
    dt: float,
    n_steps: int,
    *,
    store_every: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the Hamiltonian equations with classical fourth-order RK4.

    RK4 is not symplectic. It gives fourth-order local accuracy and small
    energy error at practical step sizes, but energy may drift secularly over
    very long integrations. For purely imaginary eigenvalues ``i omega`` the
    stability limit is ``omega * dt <= 2*sqrt(2)``.

    Returns
    -------
    times, q, p : ndarray
        Same convention as :func:`velocity_verlet`.
    """
    k = np.asarray(stiffness, dtype=float)
    inv_m = np.asarray(inverse_mass, dtype=float)
    n = inv_m.shape[0]
    if k.shape != (n, n):
        raise ValueError("stiffness and inverse_mass have inconsistent shapes.")
    step = float(dt)
    if not np.isfinite(step) or step == 0.0:
        raise ValueError("dt must be a finite non-zero number.")
    q, p = _validate_state(q0, p0, n)
    save_indices = _save_steps(n_steps, store_every)
    save_set = {int(index): slot for slot, index in enumerate(save_indices)}
    q_out = np.empty((save_indices.size, n), dtype=float)
    p_out = np.empty((save_indices.size, n), dtype=float)
    state = np.concatenate((q, p))

    if 0 in save_set:
        slot = save_set[0]
        q_out[slot] = state[:n]
        p_out[slot] = state[n:]

    for step_index in range(1, int(n_steps) + 1):
        k1 = _rk4_derivative(state, k, inv_m)
        k2 = _rk4_derivative(state + 0.5 * step * k1, k, inv_m)
        k3 = _rk4_derivative(state + 0.5 * step * k2, k, inv_m)
        k4 = _rk4_derivative(state + step * k3, k, inv_m)
        state = state + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if step_index in save_set:
            slot = save_set[step_index]
            q_out[slot] = state[:n]
            p_out[slot] = state[n:]

    times = save_indices.astype(float) * step
    return times, q_out, p_out


def exact_propagate(
    chain: OscillatorChain,
    eigen: EigenSolution,
    q0: np.ndarray,
    p0: np.ndarray,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the exact linear-flow solution at arbitrary times.

    The modal solution is

    ``eta_n(t) = eta_n(0) cos(omega_n t)
                 + eta_dot_n(0) sin(omega_n t) / omega_n``,

    written with ``t * sinc(omega_n t / pi)`` so that zero-frequency modes
    are handled without division by zero. Then ``q = V eta`` and
    ``p = M V eta_dot``. The only error is round-off and eigenproblem error.

    Parameters
    ----------
    chain : OscillatorChain
        Physical model.
    eigen : EigenSolution
        Mass-orthonormal eigensystem for ``chain``.
    q0, p0 : ndarray, shape (N,)
        Initial displacement in m and momentum in kg m/s.
    times : ndarray, shape (n_times,)
        Times in s; any finite order is accepted.

    Returns
    -------
    q, p : ndarray, shape (n_times, N)
        Displacement and momentum at ``times``.
    """
    t = np.asarray(times, dtype=float)
    if t.ndim != 1:
        raise ValueError("times must be one-dimensional.")
    if not np.all(np.isfinite(t)):
        raise ValueError("times must contain only finite values.")
    q0_arr, p0_arr = _validate_state(q0, p0, chain.n_masses)
    modes = eigen.modes
    frequencies = eigen.frequencies
    if modes.shape != (chain.n_masses, chain.n_masses) or frequencies.shape != (
        chain.n_masses,
    ):
        raise ValueError("eigen does not match the chain dimensions.")

    masses = chain.masses
    eta0 = modes.T @ (masses * q0_arr)
    eta_dot0 = modes.T @ p0_arr
    argument = frequencies[:, None] * t[None, :]
    cos_term = np.cos(argument)
    sin_term = np.sin(argument)
    # np.sinc(x) = sin(pi x)/(pi x). Thus t * sinc(omega t/pi) = sin(omega t)/omega.
    eta = eta0[:, None] * cos_term + eta_dot0[:, None] * t[None, :] * np.sinc(
        argument / np.pi
    )
    eta_dot = -eta0[:, None] * frequencies[:, None] * sin_term + eta_dot0[
        :, None
    ] * cos_term
    q = (modes @ eta).T
    p = ((masses[:, None] * modes) @ eta_dot).T
    return np.asarray(q, dtype=float), np.asarray(p, dtype=float)

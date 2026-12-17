"""Tests of eigensolvers, exact propagation, and time integrators."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import eigh as scipy_eigh

from coupled_oscillators import (
    ChainParameters,
    OscillatorChain,
    SimulationEngine,
    exact_propagate,
    jacobi_eigh,
    rk4_integrate,
    solve_eigenproblem,
    velocity_verlet,
)


def _nonuniform_params(boundary: str = "fixed") -> ChainParameters:
    if boundary == "periodic":
        springs = [1.2, 2.0, 0.8, 1.5]
    else:
        springs = [2.0, 1.1, 2.4]
    return ChainParameters(
        n_masses=4,
        masses=[1.0, 1.7, 0.8, 1.3],
        spring_constants=springs,
        boundary=boundary,
        k_left=1.2,
        k_right=0.9,
    )


# ---------------------------------------------------------------------------
# Eigensolvers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("boundary", ["fixed", "free", "periodic"])
@pytest.mark.parametrize("method", ["dense", "jacobi"])
def test_eigensolution_residual_and_orthogonality(boundary, method):
    chain = OscillatorChain(_nonuniform_params(boundary))
    eigen = solve_eigenproblem(chain, method=method)
    n = chain.n_masses
    assert eigen.method == method
    assert eigen.frequencies.shape == (n,)
    assert eigen.modes.shape == (n, n)
    assert np.all(np.diff(eigen.frequencies) >= -1e-12)
    assert np.all(eigen.eigenvalues >= 0.0)
    np.testing.assert_allclose(eigen.frequencies**2, eigen.eigenvalues, rtol=1e-14, atol=1e-14)
    gram = eigen.modes.T @ (chain.masses[:, None] * eigen.modes)
    np.testing.assert_allclose(gram, np.eye(n), atol=1e-11)
    residual = chain.stiffness_matrix() @ eigen.modes - (
        chain.masses[:, None] * eigen.modes
    ) * eigen.eigenvalues[None, :]
    assert np.linalg.norm(residual) < 1e-11
    assert np.max(eigen.residuals) < 1e-12
    # Deterministic sign convention: largest component in each mode is positive.
    pivots = np.argmax(np.abs(eigen.modes), axis=0)
    assert np.all(eigen.modes[pivots, np.arange(n)] > 0.0)


def test_dense_and_jacobi_agree_for_nonuniform_chain():
    chain = OscillatorChain(_nonuniform_params("fixed"))
    dense = solve_eigenproblem(chain, method="dense")
    jacobi = solve_eigenproblem(chain, method="jacobi")
    np.testing.assert_allclose(dense.frequencies, jacobi.frequencies, rtol=1e-12, atol=1e-13)
    # Eigenvectors are unique only up to sign here because all eigenvalues are simple.
    overlaps = np.abs(dense.modes.T @ (chain.masses[:, None] * jacobi.modes))
    np.testing.assert_allclose(overlaps, np.eye(chain.n_masses), atol=1e-11)


def test_generalized_eigenproblem_matches_scipy_direct():
    chain = OscillatorChain(_nonuniform_params("fixed"))
    eigen = solve_eigenproblem(chain, method="dense")
    values, vectors = scipy_eigh(chain.stiffness_matrix(), chain.mass_matrix())
    np.testing.assert_allclose(eigen.eigenvalues, np.maximum(values, 0.0), rtol=1e-12, atol=1e-13)
    gram = vectors.T @ chain.mass_matrix() @ vectors
    np.testing.assert_allclose(gram, np.eye(chain.n_masses), atol=1e-12)


def test_jacobi_known_two_by_two_matrix():
    values, vectors = jacobi_eigh(np.array([[2.0, 1.0], [1.0, 2.0]]))
    np.testing.assert_allclose(values, [1.0, 3.0], atol=1e-14)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(2), atol=1e-14)
    np.testing.assert_allclose(np.array([[2.0, 1.0], [1.0, 2.0]]) @ vectors, vectors * values, atol=1e-14)


def test_jacobi_diagonal_matrix_is_untouched():
    matrix = np.diag([3.0, -1.0, 2.0])
    values, vectors = jacobi_eigh(matrix)
    np.testing.assert_allclose(values, [-1.0, 2.0, 3.0], atol=1e-15)
    expected_vectors = np.eye(3)[:, np.argsort([3.0, -1.0, 2.0])]
    np.testing.assert_allclose(np.abs(vectors), expected_vectors, atol=1e-15)


@pytest.mark.parametrize("seed", [0, 1, 5, 11])
def test_jacobi_random_symmetric_matrices(seed):
    rng = np.random.default_rng(seed)
    n = 7
    raw = rng.normal(size=(n, n))
    matrix = 0.5 * (raw + raw.T)
    values, vectors = jacobi_eigh(matrix, tol=1e-13)
    expected = np.linalg.eigvalsh(matrix)
    np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(n), atol=1e-12)
    np.testing.assert_allclose(matrix @ vectors, vectors * values, rtol=1e-12, atol=1e-12)


def test_jacobi_input_validation():
    with pytest.raises(ValueError):
        jacobi_eigh(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        jacobi_eigh(np.zeros((0, 0)))
    with pytest.raises(ValueError, match="symmetric"):
        jacobi_eigh(np.array([[1.0, 2.0], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        jacobi_eigh(np.eye(2), tol=0.0)
    with pytest.raises(TypeError):
        jacobi_eigh(np.eye(2), max_sweeps=2.0)
    with pytest.raises(ValueError):
        jacobi_eigh(np.eye(2), max_sweeps=0)


def test_jacobi_reports_nonconvergence():
    # A dense 6x6 matrix cannot be fully diagonalized in a single sweep at this tolerance.
    rng = np.random.default_rng(4)
    raw = rng.normal(size=(6, 6))
    matrix = raw + raw.T
    with pytest.raises(RuntimeError, match="did not converge"):
        jacobi_eigh(matrix, tol=1e-15, max_sweeps=1)


def test_solve_eigenproblem_rejects_unknown_method():
    chain = OscillatorChain(_nonuniform_params("fixed"))
    with pytest.raises(ValueError, match="Unknown eigen method"):
        solve_eigenproblem(chain, method="lapack")


def test_jacobi_and_dense_agree_for_degenerate_periodic_spectrum():
    chain = OscillatorChain(ChainParameters.uniform(7, 1.3, 2.1, "periodic"))
    dense = solve_eigenproblem(chain, method="dense")
    jacobi = solve_eigenproblem(chain, method="jacobi")
    np.testing.assert_allclose(dense.frequencies, jacobi.frequencies, rtol=1e-12, atol=1e-13)
    # Degenerate eigenvectors are not unique; only the subspace invariants are compared.
    for solver in (dense, jacobi):
        assert np.max(solver.residuals) < 1e-12
        gram = solver.modes.T @ (chain.masses[:, None] * solver.modes)
        np.testing.assert_allclose(gram, np.eye(7), atol=1e-11)


# ---------------------------------------------------------------------------
# Exact modal propagation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["dense", "jacobi"])
def test_exact_propagation_pure_mode_is_cosine(method):
    params = ChainParameters.uniform(5, 1.2, 2.0, "fixed")
    engine = SimulationEngine(params, eigen_method=method)
    for mode_index in range(1, 6):
        q0 = 0.17 * engine.modes[:, mode_index - 1]
        times = np.linspace(0.0, 5.0, 101)
        q, p = exact_propagate(engine.chain, engine.eigen, q0, np.zeros(5), times)
        omega = engine.frequencies[mode_index - 1]
        expected_q = np.cos(omega * times)[:, None] * q0[None, :]
        # p = M V eta_dot = -omega sin(omega t) * M q0 for this pure mode.
        expected_p = (-omega * np.sin(omega * times))[:, None] * (
            engine.chain.masses * q0
        )[None, :]
        np.testing.assert_allclose(q, expected_q, atol=2e-12)
        np.testing.assert_allclose(p, expected_p, atol=2e-12)


def test_exact_propagation_free_chain_zero_mode_translation_and_drift():
    params = ChainParameters.uniform(4, 1.5, 0.8, "free")
    engine = SimulationEngine(params)
    times = np.linspace(0.0, 3.0, 31)
    # Pure translation: zero momentum -> constant displacement.
    q_const = np.full(4, 0.07)
    q, p = exact_propagate(engine.chain, engine.eigen, q_const, np.zeros(4), times)
    np.testing.assert_allclose(q, np.tile(q_const, (len(times), 1)), atol=1e-12)
    np.testing.assert_allclose(p, 0.0, atol=1e-12)
    # Uniform velocity: p0 = m * v0 * ones -> q(t) = q0 + v0 t ones.
    velocity = 0.2
    p0 = engine.chain.masses * velocity
    # A uniform initial displacement and uniform velocity stay in the zero mode.
    q0 = np.full(4, 0.01)
    q, p = exact_propagate(engine.chain, engine.eigen, q0, p0, times)
    expected_q = q0[None, :] + times[:, None] * velocity
    np.testing.assert_allclose(q, expected_q, atol=2e-12)
    np.testing.assert_allclose(p, np.tile(p0, (len(times), 1)), atol=2e-12)


def test_exact_propagation_is_time_reversible_and_energy_conserving():
    params = _nonuniform_params("fixed")
    engine = SimulationEngine(params)
    rng = np.random.default_rng(12)
    q0 = rng.normal(scale=0.05, size=4)
    p0 = rng.normal(scale=0.05, size=4)
    t_forward = np.linspace(0.0, 4.0, 41)
    q, p = exact_propagate(engine.chain, engine.eigen, q0, p0, t_forward)
    q_back, p_back = exact_propagate(engine.chain, engine.eigen, q[-1], p[-1], np.array([-4.0]))
    np.testing.assert_allclose(q_back[0], q0, atol=2e-12)
    np.testing.assert_allclose(p_back[0], p0, atol=2e-12)
    energy = engine.chain.total_energy(q, p)
    np.testing.assert_allclose(energy, energy[0], rtol=1e-11, atol=1e-14)


def test_exact_propagation_validation():
    engine = SimulationEngine(ChainParameters.uniform(3))
    with pytest.raises(ValueError):
        exact_propagate(engine.chain, engine.eigen, np.zeros(3), np.zeros(3), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        exact_propagate(engine.chain, engine.eigen, np.zeros(2), np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError):
        exact_propagate(engine.chain, engine.eigen, np.zeros(3), np.zeros(3), np.array([0.0, np.nan]))


# ---------------------------------------------------------------------------
# Time integrators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("integrator", [velocity_verlet, rk4_integrate])
def test_time_integrator_shapes_store_every_and_initial_state(integrator):
    stiffness = np.array([[2.0]])
    inverse_mass = np.array([1.0])
    times, q, p = integrator(
        stiffness, inverse_mass, np.array([1.0]), np.array([0.0]), 0.1, 10, store_every=3
    )
    np.testing.assert_allclose(times, [0.0, 0.3, 0.6, 0.9, 1.0])
    assert q.shape == (5, 1) and p.shape == (5, 1)
    np.testing.assert_allclose(q[0], [1.0])
    np.testing.assert_allclose(p[0], [0.0])
    # Compare stored samples with a full run.
    _, q_full, p_full = integrator(
        stiffness, inverse_mass, np.array([1.0]), np.array([0.0]), 0.1, 10
    )
    np.testing.assert_allclose(q[:, 0], q_full[[0, 3, 6, 9, 10], 0], atol=1e-15)
    np.testing.assert_allclose(p[:, 0], p_full[[0, 3, 6, 9, 10], 0], atol=1e-15)


@pytest.mark.parametrize("integrator", [velocity_verlet, rk4_integrate])
def test_time_integrator_zero_steps_and_validation(integrator):
    times, q, p = integrator(np.eye(2), np.ones(2), np.array([0.1, 0.2]), np.array([0.3, 0.4]), 0.1, 0)
    np.testing.assert_allclose(times, [0.0])
    np.testing.assert_allclose(q, [[0.1, 0.2]])
    np.testing.assert_allclose(p, [[0.3, 0.4]])
    with pytest.raises(ValueError):
        integrator(np.eye(2), np.ones(2), np.zeros(3), np.zeros(3), 0.1, 1)
    with pytest.raises(ValueError):
        integrator(np.eye(2), np.ones(2), np.zeros(2), np.zeros(2), 0.0, 1)
    with pytest.raises(ValueError):
        integrator(np.eye(2), np.ones(2), np.zeros(2), np.zeros(2), 0.1, 1, store_every=0)
    with pytest.raises(ValueError):
        integrator(np.eye(2), np.ones(2), np.zeros(2), np.zeros(2), 0.1, -1)
    with pytest.raises(ValueError):
        integrator(np.eye(2), np.ones(2), np.array([np.nan, 0.0]), np.zeros(2), 0.1, 1)
    with pytest.raises(TypeError):
        integrator(np.eye(2), np.ones(2), np.zeros(2), np.zeros(2), 0.1, 1.5)


def test_velocity_verlet_single_oscillator_error_is_second_order():
    omega = np.sqrt(2.0)
    stiffness = np.array([[2.0]])
    inverse_mass = np.array([1.0])
    t_end = 4.0
    errors = []
    steps = [0.02, 0.01, 0.005]
    for dt in steps:
        n_steps = int(round(t_end / dt))
        _, q, _ = velocity_verlet(
            stiffness, inverse_mass, np.array([1.0]), np.array([0.0]), dt, n_steps
        )
        errors.append(abs(q[-1, 0] - np.cos(omega * t_end)))
    slope = np.polyfit(np.log(steps), np.log(errors), 1)[0]
    assert 1.85 < slope < 2.15, (errors, slope)


def test_rk4_single_oscillator_error_is_fourth_order():
    omega = np.sqrt(2.0)
    stiffness = np.array([[2.0]])
    inverse_mass = np.array([1.0])
    t_end = 4.0
    errors = []
    steps = [0.2, 0.1, 0.05]
    for dt in steps:
        n_steps = int(round(t_end / dt))
        _, q, _ = rk4_integrate(
            stiffness, inverse_mass, np.array([1.0]), np.array([0.0]), dt, n_steps
        )
        errors.append(abs(q[-1, 0] - np.cos(omega * t_end)))
    slope = np.polyfit(np.log(steps), np.log(errors), 1)[0]
    assert 3.7 < slope < 4.3, (errors, slope)


def test_velocity_verlet_is_time_reversible():
    stiffness = np.array([[2.0, -1.0], [-1.0, 2.0]])
    inverse_mass = np.ones(2)
    q0 = np.array([0.1, -0.05])
    p0 = np.array([0.2, 0.1])
    _, q1, p1 = velocity_verlet(stiffness, inverse_mass, q0, p0, 0.05, 20)
    _, q_back, p_back = velocity_verlet(
        stiffness, inverse_mass, q1[-1], p1[-1], -0.05, 20
    )
    np.testing.assert_allclose(q_back[-1], q0, atol=1e-13)
    np.testing.assert_allclose(p_back[-1], p0, atol=1e-13)

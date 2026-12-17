"""Tests of the physical model, stiffness assembly, and analytical relations."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import eigh as scipy_eigh
from scipy.linalg import solve as scipy_solve

from coupled_oscillators import (
    ChainParameters,
    OscillatorChain,
    damped_transfer_function,
    dispersion_uniform,
    inverse_participation_ratio,
    modal_coordinates,
    uniform_chain_reference,
    uniform_frequencies,
)
from coupled_oscillators.physics import kinetic_energy, potential_energy


# ---------------------------------------------------------------------------
# Stiffness and mass matrices
# ---------------------------------------------------------------------------


def test_two_mass_fixed_stiffness_matrix():
    params = ChainParameters(
        n_masses=2,
        masses=[1.0, 2.0],
        spring_constants=[3.0],
        boundary="fixed",
        k_left=4.0,
        k_right=5.0,
    )
    chain = OscillatorChain(params)
    expected = np.array([[7.0, -3.0], [-3.0, 8.0]])
    np.testing.assert_allclose(chain.stiffness_matrix(), expected, atol=1e-15)


def test_three_mass_nonuniform_stiffness_matrix():
    params = ChainParameters(
        n_masses=3,
        masses=[1.0, 2.0, 3.0],
        spring_constants=[2.0, 4.0],
        boundary="fixed",
        k_left=1.0,
        k_right=3.0,
    )
    chain = OscillatorChain(params)
    expected = np.array(
        [
            [3.0, -2.0, 0.0],
            [-2.0, 6.0, -4.0],
            [0.0, -4.0, 7.0],
        ]
    )
    np.testing.assert_allclose(chain.stiffness_matrix(), expected, atol=1e-15)
    assert chain.stiffness_matrix().flags["C_CONTIGUOUS"]
    # Returned arrays are copies; mutating them must not change the model.
    k_copy = chain.stiffness_matrix()
    k_copy[0, 0] = 999.0
    assert chain.stiffness_matrix()[0, 0] == 3.0


def test_free_and_periodic_stiffness_matrices():
    free = OscillatorChain(
        ChainParameters(n_masses=2, masses=[1.0, 1.0], spring_constants=[3.0], boundary="free")
    )
    np.testing.assert_allclose(free.stiffness_matrix(), [[3.0, -3.0], [-3.0, 3.0]])

    periodic = OscillatorChain(
        ChainParameters(
            n_masses=3,
            masses=[1.0, 1.0, 2.0],
            spring_constants=[1.0, 2.0, 3.0],
            boundary="periodic",
        )
    )
    expected = np.array(
        [
            [4.0, -1.0, -3.0],
            [-1.0, 3.0, -2.0],
            [-3.0, -2.0, 5.0],
        ]
    )
    np.testing.assert_allclose(periodic.stiffness_matrix(), expected)
    # Both wall spring inputs are ignored for non-fixed boundaries.
    assert periodic.k_left == 0.0 and periodic.k_right == 0.0


def test_periodic_two_mass_ring_has_double_spring():
    # Two masses connected by two springs of constants k1 and k2 have relative
    # stiffness k1 + k2.
    chain = OscillatorChain(
        ChainParameters(n_masses=2, masses=[1.0, 1.0], spring_constants=[1.0, 2.0], boundary="periodic")
    )
    np.testing.assert_allclose(chain.stiffness_matrix(), [[3.0, -3.0], [-3.0, 3.0]])
    eigenvalues = np.linalg.eigvalsh(chain.dynamic_matrix())
    np.testing.assert_allclose(eigenvalues, [0.0, 6.0], atol=1e-14)


def test_periodic_one_mass_self_loop_exerts_no_force():
    chain = OscillatorChain(
        ChainParameters(n_masses=1, masses=2.0, spring_constants=5.0, boundary="periodic")
    )
    np.testing.assert_allclose(chain.stiffness_matrix(), [[0.0]])


def test_default_wall_springs_follow_adjacent_couplings():
    scalar = ChainParameters(n_masses=3, spring_constants=2.5)
    assert scalar.k_left == pytest.approx(2.5)
    assert scalar.k_right == pytest.approx(2.5)

    vector = ChainParameters(n_masses=3, spring_constants=[1.0, 2.0, 3.0][:2])
    assert vector.k_left == pytest.approx(1.0)
    assert vector.k_right == pytest.approx(2.0)

    single = ChainParameters(n_masses=1, spring_constants=2.5)
    assert single.k_left == pytest.approx(2.5)
    assert single.k_right == pytest.approx(2.5)


def test_stiffness_is_symmetric_positive_semidefinite_for_all_boundaries():
    rng = np.random.default_rng(123)
    for boundary in ("fixed", "free", "periodic"):
        for n in (1, 2, 5, 9):
            masses = rng.uniform(0.4, 2.0, size=n)
            count = n if boundary == "periodic" else max(0, n - 1)
            springs = rng.uniform(0.2, 3.0, size=count) if count else 1.0
            params = ChainParameters(
                n_masses=n, masses=masses, spring_constants=springs, boundary=boundary
            )
            chain = OscillatorChain(params)
            k = chain.stiffness_matrix()
            np.testing.assert_allclose(k, k.T, atol=1e-13)
            eigenvalues = np.linalg.eigvalsh(k)
            assert eigenvalues[0] >= -1e-11, (boundary, n, eigenvalues[0])


def test_mass_matrix_and_dynamic_matrix():
    chain = OscillatorChain(
        ChainParameters(n_masses=3, masses=[1.0, 2.0, 4.0], spring_constants=[2.0, 3.0])
    )
    np.testing.assert_allclose(chain.mass_matrix(), np.diag([1.0, 2.0, 4.0]))
    k = chain.stiffness_matrix()
    m = chain.masses
    expected = k / np.sqrt(np.outer(m, m))
    np.testing.assert_allclose(chain.dynamic_matrix(), expected, atol=1e-15)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"n_masses": 0}, ValueError),
        ({"n_masses": -3}, ValueError),
        ({"n_masses": True}, TypeError),
        ({"n_masses": 2.5}, TypeError),
        ({"masses": 0.0}, ValueError),
        ({"masses": -1.0}, ValueError),
        ({"masses": np.inf}, ValueError),
        ({"masses": np.nan}, ValueError),
        ({"masses": "heavy"}, TypeError),
        ({"n_masses": 3, "masses": [1.0, 2.0]}, ValueError),
        ({"n_masses": 2, "masses": [[1.0, 2.0]]}, ValueError),
        ({"n_masses": 3, "spring_constants": [1.0, 2.0, 3.0]}, ValueError),
        ({"n_masses": 3, "boundary": "periodic", "spring_constants": [1.0, 2.0]}, ValueError),
        ({"spring_constants": 0.0}, ValueError),
        ({"spring_constants": -2.0}, ValueError),
        ({"spring_constants": np.nan}, ValueError),
        ({"k_left": -1.0}, ValueError),
        ({"k_right": np.inf}, ValueError),
        ({"boundary": "clamped"}, ValueError),
    ],
)
def test_invalid_parameters_raise_informative_errors(kwargs, error):
    with pytest.raises(error):
        ChainParameters(**kwargs)


def test_zero_wall_spring_is_allowed():
    params = ChainParameters(n_masses=1, k_left=2.0, k_right=0.0)
    assert params.k_left == 2.0 and params.k_right == 0.0


# ---------------------------------------------------------------------------
# Energy and normal coordinates
# ---------------------------------------------------------------------------


def test_energy_quadratic_forms():
    params = ChainParameters(n_masses=3, masses=[1.0, 2.0, 4.0], spring_constants=[2.0, 3.0])
    chain = OscillatorChain(params)
    q = np.array([0.1, -0.2, 0.05])
    p = np.array([0.3, 0.0, -0.8])
    expected_v = 0.5 * q @ chain.stiffness_matrix() @ q
    expected_t = 0.5 * float(np.sum(p**2 / chain.masses))
    assert float(chain.potential(q)) == pytest.approx(expected_v, rel=1e-14)
    assert float(chain.kinetic(p)) == pytest.approx(expected_t, rel=1e-14)
    assert float(chain.total_energy(q, p)) == pytest.approx(expected_v + expected_t, rel=1e-14)


def test_energy_vectorized_shapes_and_validation():
    stiffness = np.array([[2.0, -1.0], [-1.0, 2.0]])
    q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    potential = potential_energy(q, stiffness)
    np.testing.assert_allclose(potential, [1.0, 1.0, 1.0])
    masses = np.array([1.0, 2.0])
    momentum = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]])
    np.testing.assert_allclose(kinetic_energy(momentum, masses), [0.5, 1.0, 8.5])
    with pytest.raises(ValueError):
        kinetic_energy(np.zeros(3), masses)
    with pytest.raises(ValueError):
        potential_energy(np.zeros(3), stiffness)
    with pytest.raises(ValueError):
        potential_energy(np.zeros(2), np.zeros((2, 3)))


def test_modal_coordinates_project_onto_normal_modes():
    params = ChainParameters(
        n_masses=3,
        masses=[1.0, 2.0, 1.5],
        spring_constants=[2.0, 3.0],
        k_left=1.5,
        k_right=2.5,
    )
    chain = OscillatorChain(params)
    a = scipy_eigh(chain.dynamic_matrix())
    eigenvalues, u = a
    modes = u / np.sqrt(chain.masses)[:, None]
    amplitudes = np.array([0.1, -0.05, 0.02])
    q = modes @ amplitudes
    p = (chain.masses[:, None] * modes) @ np.array([0.0, 0.3, 0.0])
    eta, eta_dot = modal_coordinates(q, p, modes, chain.masses)
    np.testing.assert_allclose(eta, amplitudes, atol=1e-13)
    np.testing.assert_allclose(eta_dot, [0.0, 0.3, 0.0], atol=1e-13)


# ---------------------------------------------------------------------------
# Analytical uniform-chain solutions
# ---------------------------------------------------------------------------


def test_uniform_fixed_reference_satisfies_eigenproblem():
    n, mass, spring = 6, 2.0, 3.0
    params = ChainParameters.uniform(n, mass, spring, "fixed")
    chain = OscillatorChain(params)
    reference = uniform_chain_reference(n, mass, spring, "fixed")
    displacement = chain.stiffness_matrix() @ reference.modes
    inertia = mass * reference.modes * reference.frequencies[None, :] ** 2
    np.testing.assert_allclose(displacement, inertia, atol=1e-11, rtol=1e-11)
    gram = mass * reference.modes.T @ reference.modes
    np.testing.assert_allclose(gram, np.eye(n), atol=1e-13)
    # Compare with an independent NumPy diagonalization of the dynamic matrix.
    independent = np.sqrt(np.maximum(np.linalg.eigvalsh(chain.dynamic_matrix()), 0.0))
    np.testing.assert_allclose(reference.frequencies, independent, rtol=1e-13, atol=1e-14)


def test_uniform_free_reference_satisfies_eigenproblem():
    n, mass, spring = 6, 1.3, 2.2
    params = ChainParameters.uniform(n, mass, spring, "free")
    chain = OscillatorChain(params)
    reference = uniform_chain_reference(n, mass, spring, "free")
    displacement = chain.stiffness_matrix() @ reference.modes
    inertia = mass * reference.modes * reference.frequencies[None, :] ** 2
    np.testing.assert_allclose(displacement, inertia, atol=1e-11, rtol=1e-11)
    gram = mass * reference.modes.T @ reference.modes
    np.testing.assert_allclose(gram, np.eye(n), atol=1e-13)
    assert reference.frequencies[0] == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(reference.modes[:, 0], np.ones(n) / np.sqrt(n * mass))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 9])
def test_uniform_frequencies_match_dynamic_matrix_eigenvalues(n):
    mass, spring = 1.7, 2.3
    for boundary in ("fixed", "free", "periodic"):
        chain = OscillatorChain(ChainParameters.uniform(n, mass, spring, boundary))
        independent_squared = np.maximum(np.linalg.eigvalsh(chain.dynamic_matrix()), 0.0)
        analytic = uniform_frequencies(n, mass, spring, boundary)
        # Compare omega^2 so that independently computed round-off in a zero
        # eigenvalue does not create a spurious sqrt(1e-16) frequency offset.
        np.testing.assert_allclose(analytic**2, independent_squared, rtol=1e-12, atol=1e-12)
        positive = analytic > 0.0
        np.testing.assert_allclose(
            analytic[positive],
            np.sqrt(independent_squared[positive]),
            rtol=1e-13,
            atol=1e-14,
        )


def test_periodic_three_mass_frequencies_are_degenerate():
    frequencies = uniform_frequencies(3, 1.0, 1.0, "periodic")
    np.testing.assert_allclose(frequencies, [0.0, np.sqrt(3.0), np.sqrt(3.0)], atol=1e-14)


def test_zero_mode_counts_by_boundary():
    for n in (2, 4, 7):
        fixed = np.linalg.eigvalsh(OscillatorChain(ChainParameters.uniform(n, 1.0, 1.0, "fixed")).dynamic_matrix())
        free = np.linalg.eigvalsh(OscillatorChain(ChainParameters.uniform(n, 1.0, 1.0, "free")).dynamic_matrix())
        periodic = np.linalg.eigvalsh(
            OscillatorChain(ChainParameters.uniform(n, 1.0, 1.0, "periodic")).dynamic_matrix()
        )
        assert fixed[0] > 0.05
        np.testing.assert_allclose(free[0], 0.0, atol=1e-14)
        np.testing.assert_allclose(periodic[0], 0.0, atol=1e-14)
        assert np.sum(np.abs(free) < 1e-12) == 1
        assert np.sum(np.abs(periodic) < 1e-12) == 1


def test_uniform_reference_rejects_periodic_shape_request():
    with pytest.raises(ValueError, match="periodic"):
        uniform_chain_reference(4, boundary="periodic")


def test_dispersion_relation_limits():
    mass, spring = 2.0, 8.0
    assert dispersion_uniform(0.0, mass, spring) == pytest.approx(0.0, abs=1e-15)
    assert dispersion_uniform(np.pi, mass, spring) == pytest.approx(2.0 * np.sqrt(spring / mass))
    kappa = np.linspace(0.0, np.pi, 50)
    omega = dispersion_uniform(kappa, mass, spring)
    assert np.all(np.diff(omega) > 0.0)
    with pytest.raises(ValueError):
        dispersion_uniform(0.1, 0.0, spring)
    with pytest.raises(ValueError):
        uniform_frequencies(4, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Participation ratio and damped response
# ---------------------------------------------------------------------------


def test_inverse_participation_ratio_limits_and_scaling():
    np.testing.assert_allclose(inverse_participation_ratio([0.0, 2.0, 0.0], [1.0, 1.0, 1.0]), 1.0)
    np.testing.assert_allclose(inverse_participation_ratio([1.0, 1.0, 1.0, 1.0], [1.0] * 4), 0.25)
    # Mass weighting matters: heavy mass dominates the modal inertia.
    assert inverse_participation_ratio([1.0, 1.0], [9.0, 1.0]) == pytest.approx(0.82)
    # Scaling the mode must not change the result.
    assert inverse_participation_ratio([0.3, -0.4, 0.5], [1.0, 2.0, 3.0]) == pytest.approx(
        inverse_participation_ratio([3.0, -4.0, 5.0], [1.0, 2.0, 3.0])
    )
    with pytest.raises(ValueError):
        inverse_participation_ratio([0.0, 0.0], [1.0, 1.0])


def test_uniform_fixed_mode_ipr_known_values():
    n = 7
    reference = uniform_chain_reference(n)
    # For the fundamental mode of a fixed uniform chain: IPR = 3 / (2(N+1)).
    assert inverse_participation_ratio(reference.modes[:, 0], np.ones(n)) == pytest.approx(
        3.0 / (2.0 * (n + 1)), rel=1e-12
    )
    # For the middle mode of an odd-N chain: IPR = 2 / (N+1).
    middle = n // 2
    assert inverse_participation_ratio(reference.modes[:, middle], np.ones(n)) == pytest.approx(
        2.0 / (n + 1), rel=1e-12
    )
    # Also compare directly with the explicit fourth-power sum.
    for mode in reference.modes.T:
        normalized = mode / np.linalg.norm(mode)
        expected = float(np.sum(normalized**4))
        assert inverse_participation_ratio(mode, np.ones(n)) == pytest.approx(expected, rel=1e-13)


def test_damped_transfer_function_single_oscillator_matches_formula():
    mass = 1.3
    stiffness = 2.7
    damping = 0.15
    force = 1.9
    omega0 = np.sqrt(stiffness / mass)
    frequencies = np.linspace(0.0, 2.0 * omega0, 101)
    response = damped_transfer_function(
        frequencies,
        np.array([omega0]),
        np.array([[1.0 / np.sqrt(mass)]]),
        np.array([mass]),
        np.array([force]),
        damping,
    )
    expected = (force / mass) / (omega0**2 - frequencies**2 - 2j * damping * frequencies)
    assert response.shape == (101, 1)
    np.testing.assert_allclose(response[:, 0], expected, rtol=1e-13, atol=1e-15)
    # At resonance Omega = omega0 the amplitude is F / (2 gamma omega0 m).
    resonant = np.abs(
        damped_transfer_function(
            np.array([omega0]),
            np.array([omega0]),
            np.array([[1.0 / np.sqrt(mass)]]),
            np.array([mass]),
            np.array([force]),
            damping,
            response_index=0,
        )
    )[0]
    assert resonant == pytest.approx(force / (mass * 2.0 * damping * omega0), rel=1e-13)


def test_damped_transfer_function_matches_direct_dynamic_stiffness_solve():
    params = ChainParameters(
        n_masses=4,
        masses=[1.0, 1.7, 0.8, 1.3],
        spring_constants=[2.0, 1.1, 2.4],
        k_left=1.2,
        k_right=0.9,
    )
    chain = OscillatorChain(params)
    eigen = scipy_eigh(chain.dynamic_matrix())
    frequencies = np.sqrt(np.maximum(eigen[0], 0.0))
    modes = eigen[1] / np.sqrt(chain.masses)[:, None]
    stiffness = chain.stiffness_matrix()
    mass_matrix = chain.mass_matrix()
    damping = 0.07
    drive = np.array([0.3, -1.0, 0.5, 0.8])
    omegas = np.linspace(0.05, 3.2, 25)
    computed = damped_transfer_function(
        omegas, frequencies, modes, chain.masses, drive, damping
    )
    expected = []
    for omega in omegas:
        # C = 2*gamma*M follows from V^T C V = 2*gamma*I and V^T M V = I.
        dynamic = stiffness - (omega**2 + 2j * damping * omega) * mass_matrix
        expected.append(scipy_solve(dynamic, drive))
    np.testing.assert_allclose(computed, np.asarray(expected), rtol=1e-11, atol=1e-13)


def test_damped_transfer_function_validation():
    modes = np.eye(2)
    with pytest.raises(ValueError):
        damped_transfer_function([0.1], [1.0, 2.0], modes, [1.0, 1.0], [1.0, 0.0], 0.0)
    with pytest.raises(ValueError):
        damped_transfer_function([0.1], [1.0, 2.0], modes, [1.0, 1.0], [1.0, 0.0], -0.1)
    with pytest.raises(IndexError):
        damped_transfer_function(
            [0.1], [1.0, 2.0], modes, [1.0, 1.0], [1.0, 0.0], 0.1, response_index=2
        )
    with pytest.raises(ValueError):
        damped_transfer_function([], [1.0, 2.0], modes, [1.0, 1.0], [1.0, 0.0], 0.1)

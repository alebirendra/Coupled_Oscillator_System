"""Tests of the simulation engine, physical consistency, and data export."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from coupled_oscillators import (
    ChainParameters,
    OscillatorChain,
    SimulationEngine,
    SimulationResult,
    save_result,
    uniform_frequencies,
)
from coupled_oscillators.analysis import convergence_study


@pytest.fixture()
def engine() -> SimulationEngine:
    return SimulationEngine(ChainParameters.uniform(5, 1.0, 1.0, "fixed"))


@pytest.fixture()
def result(engine: SimulationEngine) -> SimulationResult:
    return engine.run(t_end=6.0, dt=0.01, method="verlet", mode=2, amplitude=0.1)


# ---------------------------------------------------------------------------
# Frequencies, time grid, and initial conditions
# ---------------------------------------------------------------------------


def test_engine_frequencies_match_uniform_reference(engine):
    np.testing.assert_allclose(
        engine.frequencies, uniform_frequencies(5, 1.0, 1.0, "fixed"), rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        engine.frequencies, 2.0 * np.sin(np.arange(1, 6) * np.pi / 12.0), rtol=1e-13, atol=1e-14
    )
    assert engine.modes.shape == (5, 5)
    assert engine.chain.n_masses == 5


def test_time_grid_ends_exactly_at_t_end_and_respects_requested_step(engine):
    result = engine.run(t_end=2.0, dt=0.03, method="exact", mode=1, amplitude=0.1)
    assert result.n_steps == 67  # ceil(2.0 / 0.03)
    assert result.dt == pytest.approx(2.0 / 67)
    assert result.requested_dt == pytest.approx(0.03)
    assert result.dt <= result.requested_dt
    assert result.times[0] == 0.0
    assert result.times[-1] == pytest.approx(2.0, abs=1e-15)
    assert result.q.shape == (68, 5)
    assert result.p.shape == (68, 5)
    assert result.total.shape == (68,)


def test_exact_time_step_when_dt_divides_t_end(engine):
    result = engine.run(t_end=1.25, dt=0.01, method="verlet")
    assert result.n_steps == 125
    assert result.dt == pytest.approx(0.01)
    np.testing.assert_allclose(result.times, np.arange(126) * 0.01, atol=1e-15)


def test_pure_mode_exact_solution_is_single_cosine(engine):
    mode = 3
    amplitude = 0.17
    result = engine.run(t_end=5.0, dt=0.05, method="exact", mode=mode, amplitude=amplitude)
    omega = engine.frequencies[mode - 1]
    shape = engine.modes[:, mode - 1]
    expected_q = amplitude * np.cos(omega * result.times)[:, None] * shape[None, :]
    expected_p = (
        -amplitude * omega * np.sin(omega * result.times)[:, None]
        * (engine.chain.masses * shape)[None, :]
    )
    np.testing.assert_allclose(result.q, expected_q, atol=2e-12)
    np.testing.assert_allclose(result.p, expected_p, atol=2e-12)
    assert result.initial_mode == mode
    assert result.amplitude == pytest.approx(amplitude)
    # Initial displacement is amplitude times the selected eigenvector.
    np.testing.assert_allclose(result.q[0], amplitude * shape, atol=1e-15)


def test_custom_state_overrides_mode(engine):
    q0 = np.array([0.01, -0.02, 0.03, 0.0, 0.02])
    result = engine.run(t_end=1.0, dt=0.05, method="exact", mode=5, q0=q0)
    assert result.initial_mode is None
    assert result.amplitude == 0.0
    np.testing.assert_allclose(result.q[0], q0, atol=1e-15)
    np.testing.assert_allclose(result.p[0], 0.0, atol=1e-15)


def test_dense_and_jacobi_engines_give_same_simulation():
    params = ChainParameters(
        n_masses=4,
        masses=[1.0, 1.7, 0.8, 1.3],
        spring_constants=[2.0, 1.1, 2.4],
    )
    dense = SimulationEngine(params, eigen_method="dense")
    jacobi = SimulationEngine(params, eigen_method="jacobi")
    r1 = dense.run(t_end=3.0, dt=0.01, method="verlet", mode=2, amplitude=0.1)
    r2 = jacobi.run(t_end=3.0, dt=0.01, method="verlet", mode=2, amplitude=0.1)
    np.testing.assert_allclose(r1.eigen.frequencies, r2.eigen.frequencies, rtol=1e-12)
    np.testing.assert_allclose(r1.q, r2.q, atol=1e-9)
    np.testing.assert_allclose(r1.total, r2.total, rtol=1e-10)


# ---------------------------------------------------------------------------
# Energy and modal diagnostics
# ---------------------------------------------------------------------------


def test_initial_energy_of_pure_mode_and_modal_fractions(engine, result):
    omega = result.frequencies[1]
    expected_energy = 0.5 * omega**2 * 0.1**2
    assert result.total[0] == pytest.approx(expected_energy, rel=1e-12)
    fractions = result.modal_energy_fractions()
    assert fractions.shape == (result.times.size, 5)
    np.testing.assert_allclose(np.sum(fractions, axis=1), 1.0, atol=1e-12)
    # A pure mode starts entirely in one mode; Verlet keeps it there.
    np.testing.assert_allclose(fractions[0], [0.0, 1.0, 0.0, 0.0, 0.0], atol=1e-13)
    assert np.min(fractions[:, 1]) > 1.0 - 1e-10


def test_modal_energy_fractions_sum_to_one_for_mixed_state(engine):
    rng = np.random.default_rng(9)
    q0 = rng.normal(scale=0.05, size=5)
    p0 = rng.normal(scale=0.05, size=5)
    result = engine.run(t_end=2.0, dt=0.01, method="verlet", q0=q0, p0=p0)
    fractions = result.modal_energy_fractions()
    np.testing.assert_allclose(np.sum(fractions, axis=1), 1.0, atol=1e-12)
    # Recompute modal energies independently and compare their sum with total energy.
    modes = result.modes
    eta = result.q @ (result.params.masses_array[:, None] * modes)
    eta_dot = result.p @ modes
    modal = 0.5 * eta_dot**2 + 0.5 * eta**2 * result.frequencies[None, :] ** 2
    np.testing.assert_allclose(np.sum(modal, axis=1), result.total, rtol=1e-12, atol=1e-15)


def test_zero_amplitude_state_has_zero_energy_and_zero_fractions(engine):
    result = engine.run(t_end=1.0, dt=0.05, method="verlet", amplitude=0.0)
    np.testing.assert_allclose(result.q, 0.0)
    np.testing.assert_allclose(result.total, 0.0)
    np.testing.assert_allclose(result.modal_energy_fractions(), 0.0)
    assert result.max_energy_deviation() == 0.0
    assert result.relative_energy_drift() == 0.0


def test_verlet_conserves_energy_for_long_simulation(engine):
    result = engine.run(t_end=40.0, dt=0.005, method="verlet", mode=2, amplitude=0.1)
    # Symplectic energy error is bounded and small at this step size.
    assert result.max_energy_deviation() < 1.0e-5
    assert abs(result.relative_energy_drift()) < 1.0e-5
    # Total energy must equal kinetic plus potential at every sample.
    np.testing.assert_allclose(result.kinetic + result.potential, result.total, atol=1e-15)


def test_rk4_conserves_energy_very_well_at_small_step(engine):
    result = engine.run(t_end=20.0, dt=0.01, method="rk4", mode=2, amplitude=0.1)
    assert result.max_energy_deviation() < 1.0e-7
    assert abs(result.relative_energy_drift()) < 1.0e-7


def test_verlet_and_rk4_converge_to_exact_solution(engine):
    exact = engine.run(t_end=4.0, dt=0.01, method="exact", mode=1, amplitude=0.1)
    verlet = engine.run(t_end=4.0, dt=0.01, method="verlet", mode=1, amplitude=0.1)
    rk4 = engine.run(t_end=4.0, dt=0.01, method="rk4", mode=1, amplitude=0.1)
    verlet_error = np.max(np.abs(verlet.q - exact.q))
    rk4_error = np.max(np.abs(rk4.q - exact.q))
    assert verlet_error < 1.0e-4
    assert rk4_error < 1.0e-7
    assert rk4_error < verlet_error


def test_rk4_error_decreases_faster_than_verlet_error():
    frame = convergence_study(
        params=ChainParameters.uniform(4),
        t_end=2.0,
        dts=(0.04, 0.02, 0.01),
        methods=("verlet", "rk4"),
    )
    orders = frame.groupby("method")["observed_order"].first()
    assert 1.8 < orders["verlet"] < 2.2
    assert 3.6 < orders["rk4"] < 4.4


# ---------------------------------------------------------------------------
# Conservation laws and symmetry
# ---------------------------------------------------------------------------


def test_free_chain_conserves_total_momentum_and_com_motion():
    engine = SimulationEngine(ChainParameters.uniform(4, 1.5, 0.8, "free"))
    rng = np.random.default_rng(3)
    q0 = rng.normal(scale=0.04, size=4)
    p0 = rng.normal(scale=0.10, size=4)
    for method in ("verlet", "rk4", "exact"):
        result = engine.run(t_end=5.0, dt=0.01, method=method, q0=q0, p0=p0)
        total_momentum = np.sum(result.p, axis=1)
        np.testing.assert_allclose(total_momentum, total_momentum[0], atol=1e-10)
        total_mass = float(np.sum(engine.chain.masses))
        center_of_mass = (result.q @ engine.chain.masses) / total_mass
        expected = center_of_mass[0] + (total_momentum[0] / total_mass) * result.times
        np.testing.assert_allclose(center_of_mass, expected, atol=1e-9)


def test_periodic_chain_conserves_total_momentum():
    engine = SimulationEngine(ChainParameters.uniform(5, 1.2, 0.9, "periodic"))
    rng = np.random.default_rng(13)
    result = engine.run(
        t_end=4.0,
        dt=0.01,
        method="verlet",
        q0=rng.normal(scale=0.03, size=5),
        p0=rng.normal(scale=0.05, size=5),
    )
    np.testing.assert_allclose(np.sum(result.p, axis=1), np.sum(result.p[0]), atol=1e-10)


def test_fixed_chain_does_not_conserve_total_momentum():
    engine = SimulationEngine(ChainParameters.uniform(4, 1.0, 1.0, "fixed"))
    q0 = np.array([0.1, 0.0, 0.0, 0.0])
    result = engine.run(t_end=1.0, dt=0.01, method="verlet", q0=q0, p0=np.zeros(4))
    # Walls exert external forces, so the sum of momenta changes.
    assert abs(np.sum(result.p[-1])) > 1.0e-3
    assert np.sum(result.p[0]) == 0.0


def test_free_chain_zero_mode_is_stationary_or_drifts_uniformly():
    engine = SimulationEngine(ChainParameters.uniform(4, 1.5, 0.8, "free"))
    q0 = np.full(4, 0.05)
    p0 = np.zeros(4)
    for method in ("verlet", "rk4", "exact"):
        static = engine.run(t_end=3.0, dt=0.02, method=method, q0=q0, p0=p0)
        np.testing.assert_allclose(static.q, np.tile(q0, (static.times.size, 1)), atol=1e-12)
        np.testing.assert_allclose(static.p, 0.0, atol=1e-12)

    velocity = 0.2
    drift = engine.run(
        t_end=3.0, dt=0.02, method="exact", q0=q0, p0=velocity * engine.chain.masses
    )
    expected = q0[None, :] + velocity * drift.times[:, None]
    np.testing.assert_allclose(drift.q, expected, atol=2e-12)


def test_superposition_of_normal_modes(engine):
    amplitude = 0.08
    q0 = amplitude * (engine.modes[:, 0] + 0.6 * engine.modes[:, 2])
    p0 = np.zeros(5)
    combined = engine.run(t_end=4.0, dt=0.05, method="exact", q0=q0, p0=p0)
    first = engine.run(t_end=4.0, dt=0.05, method="exact", mode=1, amplitude=amplitude)
    third = engine.run(t_end=4.0, dt=0.05, method="exact", mode=3, amplitude=0.6 * amplitude)
    np.testing.assert_allclose(combined.q, first.q + third.q, atol=2e-12)
    np.testing.assert_allclose(combined.p, first.p + third.p, atol=2e-12)


def test_store_every_returns_aligned_samples(engine):
    full = engine.run(t_end=1.0, dt=0.01, method="verlet", mode=2, amplitude=0.1)
    thinned = engine.run(
        t_end=1.0, dt=0.01, method="verlet", mode=2, amplitude=0.1, store_every=10
    )
    assert thinned.times.size == 11
    np.testing.assert_allclose(thinned.times, np.arange(0.0, 1.0001, 0.1))
    np.testing.assert_array_equal(thinned.q, full.q[::10])
    np.testing.assert_array_equal(thinned.p, full.p[::10])
    np.testing.assert_array_equal(thinned.total, full.total[::10])


def test_same_inputs_give_bitwise_reproducible_results(engine):
    r1 = engine.run(t_end=3.0, dt=0.01, method="rk4", mode=2, amplitude=0.1)
    r2 = engine.run(t_end=3.0, dt=0.01, method="rk4", mode=2, amplitude=0.1)
    assert np.array_equal(r1.q, r2.q)
    assert np.array_equal(r1.p, r2.p)
    assert np.array_equal(r1.total, r2.total)
    np.testing.assert_array_equal(r1.frequencies, r2.frequencies)


# ---------------------------------------------------------------------------
# Stability and input validation
# ---------------------------------------------------------------------------


def test_stability_limits_are_enforced_for_single_oscillator():
    # One mass with one wall spring: omega = sqrt(2) rad/s.
    engine = SimulationEngine(
        ChainParameters(n_masses=1, spring_constants=2.0, k_left=2.0, k_right=0.0)
    )
    omega = float(engine.frequencies[0])
    assert omega == pytest.approx(np.sqrt(2.0))
    # omega * dt = 2.12 > 2 for Verlet.
    with pytest.raises(ValueError, match="velocity-Verlet stability"):
        engine.run(t_end=1.5, dt=1.5, method="verlet")
    # The exact propagator has no step-size stability limit.
    exact = engine.run(t_end=1.5, dt=1.5, method="exact")
    assert exact.q.shape == (2, 1)
    assert np.all(np.isfinite(exact.q))
    # omega * dt = 2.26 < 2*sqrt(2) for RK4, so it is permitted.
    rk4 = engine.run(t_end=1.6, dt=1.6, method="rk4")
    assert np.all(np.isfinite(rk4.q))
    # omega * dt = 2.97 > 2*sqrt(2) for RK4 with dt = 2.1.
    with pytest.raises(ValueError, match="RK4 stability"):
        engine.run(t_end=2.1, dt=2.1, method="rk4")


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"t_end": 0.0}, ValueError),
        ({"t_end": -1.0}, ValueError),
        ({"t_end": np.inf}, ValueError),
        ({"dt": 0.0}, ValueError),
        ({"dt": -0.01}, ValueError),
        ({"dt": np.nan}, ValueError),
        ({"method": "euler"}, ValueError),
        ({"mode": 0}, ValueError),
        ({"mode": 6}, ValueError),
        ({"mode": 1.5}, TypeError),
        ({"mode": True}, TypeError),
        ({"amplitude": np.nan}, ValueError),
        ({"amplitude": np.inf}, ValueError),
        ({"q0": np.zeros(4)}, ValueError),
        ({"p0": np.zeros(6)}, ValueError),
        ({"q0": np.array([0.0, 0.0, np.nan, 0.0, 0.0])}, ValueError),
        ({"store_every": 0}, ValueError),
        ({"store_every": 2.5}, TypeError),
    ],
)
def test_run_rejects_invalid_inputs(engine, kwargs, error):
    with pytest.raises(error):
        engine.run(**kwargs)


def test_engine_rejects_wrong_types_and_eigen_method():
    with pytest.raises(TypeError):
        SimulationEngine({"n_masses": 3})
    with pytest.raises(ValueError, match="Unknown eigen method"):
        SimulationEngine(ChainParameters.uniform(3), eigen_method="unknown")


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def test_save_result_round_trip(engine, tmp_path):
    result = engine.run(t_end=2.0, dt=0.01, method="verlet", mode=2, amplitude=0.1)
    paths = save_result(result, tmp_path / "output")
    assert set(paths) == {"npz", "csv", "summary"}
    for path in paths.values():
        assert path.is_file()

    with np.load(paths["npz"]) as data:
        expected_keys = {
            "times_s",
            "q_m",
            "p_kg_m_s",
            "kinetic_energy_J",
            "potential_energy_J",
            "total_energy_J",
            "masses_kg",
            "coupling_springs_N_m",
            "k_left_N_m",
            "k_right_N_m",
            "stiffness_matrix_N_m",
            "eigenfrequencies_rad_s",
            "modes",
        }
        assert expected_keys.issubset(set(data.files))
        np.testing.assert_array_equal(data["times_s"], result.times)
        np.testing.assert_array_equal(data["q_m"], result.q)
        np.testing.assert_array_equal(data["p_kg_m_s"], result.p)
        np.testing.assert_array_equal(data["total_energy_J"], result.total)
        np.testing.assert_allclose(data["stiffness_matrix_N_m"], engine.chain.stiffness_matrix())
        np.testing.assert_allclose(data["modes"], result.modes)
        np.testing.assert_allclose(data["eigenfrequencies_rad_s"], result.frequencies)

    frame = pd.read_csv(paths["csv"])
    assert len(frame) == result.times.size
    assert frame.columns[0] == "time_s"
    assert {"q_1_m", "q_5_m", "p_5_kg_m_s", "total_energy_J"}.issubset(frame.columns)
    np.testing.assert_allclose(frame["time_s"], result.times, rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(frame["q_3_m"], result.q[:, 2], rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(frame["total_energy_J"], result.total, rtol=1e-10, atol=1e-14)

    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["n_masses"] == 5
    assert summary["method"] == "verlet"
    assert summary["initial_mode"] == 2
    assert summary["n_steps"] == 200
    assert summary["model"]["boundary"] == "fixed"
    assert len(summary["eigenfrequencies_rad_s"]) == 5
    np.testing.assert_allclose(
        summary["eigenfrequencies_rad_s"], result.frequencies, rtol=1e-14
    )
    assert summary["max_relative_energy_deviation"] == pytest.approx(
        result.max_energy_deviation(), rel=1e-12
    )


def test_save_result_rejects_non_result(tmp_path):
    with pytest.raises(TypeError):
        save_result({"not": "a result"}, tmp_path)


def test_result_summary_is_json_serializable(engine):
    result = engine.run(t_end=1.0, dt=0.05, method="exact")
    payload = json.dumps(result.summary())
    loaded = json.loads(payload)
    assert loaded["n_samples"] == 21
    assert loaded["method"] == "exact"
    np.testing.assert_allclose(loaded["eigenfrequencies_rad_s"], result.frequencies)

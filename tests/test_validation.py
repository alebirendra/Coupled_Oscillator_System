"""Analytical benchmarks, convergence checks, and ensemble validation tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coupled_oscillators import (
    ChainParameters,
    SimulationEngine,
    benchmark_eigenproblem,
    convergence_study,
    disorder_statistics,
    inverse_participation_ratio,
    load_reference_modes,
    nonuniform_crosscheck,
    resonance_curve,
    size_sweep,
    uniform_frequencies,
    validate_reference_database,
)


# ---------------------------------------------------------------------------
# Eigenvalue benchmarks
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def eigen_benchmark() -> pd.DataFrame:
    return benchmark_eigenproblem(
        n_values=(3, 4, 6, 8),
        boundaries=("fixed", "free", "periodic"),
        methods=("dense", "jacobi"),
    )


def test_eigen_benchmark_structure(eigen_benchmark):
    assert len(eigen_benchmark) == 4 * 3 * 2
    assert set(eigen_benchmark["method"]) == {"dense", "jacobi"}
    assert set(eigen_benchmark["boundary"]) == {"fixed", "free", "periodic"}
    assert np.all(np.isfinite(eigen_benchmark.select_dtypes(include=[float]).to_numpy()))


def test_eigen_benchmark_matches_analytical_frequencies(eigen_benchmark):
    assert eigen_benchmark["max_rel_frequency_error"].max() < 1.0e-12
    assert eigen_benchmark["max_residual"].max() < 1.0e-11
    assert eigen_benchmark["orthogonality_error"].max() < 1.0e-11


def test_jacobi_and_dense_have_similar_analytical_accuracy(eigen_benchmark):
    for (n, boundary), group in eigen_benchmark.groupby(["n_masses", "boundary"]):
        by_method = group.set_index("method")["max_rel_frequency_error"]
        assert by_method["dense"] < 1.0e-12, (n, boundary)
        assert by_method["jacobi"] < 1.0e-12, (n, boundary)


def test_benchmark_rejects_inconsistent_arrays_not_applicable():
    # All supported methods and boundaries are exercised by the fixture above;
    # here we check the non-uniform cross-method validation instead.
    crosscheck = nonuniform_crosscheck(n_masses=6, seed=3)
    assert crosscheck["max_rel_eigenvalue_difference"] < 1.0e-10
    assert crosscheck["max_residual_dense"] < 1.0e-11
    assert crosscheck["max_residual_jacobi"] < 1.0e-11
    assert crosscheck["orthogonality_error_dense"] < 1.0e-11
    assert crosscheck["orthogonality_error_jacobi"] < 1.0e-11
    assert "no closed-form" in crosscheck["statement"].lower()


def test_nonuniform_crosscheck_validation():
    with pytest.raises(ValueError):
        nonuniform_crosscheck(n_masses=1)
    with pytest.raises(TypeError):
        nonuniform_crosscheck(n_masses=4.0)


# ---------------------------------------------------------------------------
# Reference database
# ---------------------------------------------------------------------------


def test_reference_database_metadata_and_cases():
    database = load_reference_modes()
    assert "SymPy" in database["method"]
    assert set(database["formula"]) == {"fixed", "free", "periodic"}
    cases = database["cases"]
    assert len(cases) >= 12
    names = [case["name"] for case in cases]
    assert len(names) == len(set(names))
    for case in cases:
        frequencies = np.asarray(case["frequencies_rad_s"], dtype=float)
        assert frequencies.shape == (case["n_masses"],)
        assert np.all(np.diff(frequencies) >= -1e-15)
        assert np.all(frequencies >= 0.0)
        analytical = uniform_frequencies(
            case["n_masses"],
            case["mass_kg"],
            case["spring_constant_N_m"],
            case["boundary"],
        )
        np.testing.assert_allclose(frequencies, analytical, rtol=1e-13, atol=1e-14)


def test_reference_database_validation_all_passed():
    table = validate_reference_database()
    database = load_reference_modes()
    assert len(table) == 2 * len(database["cases"])
    assert table["passed"].all(), table.loc[~table["passed"]]
    assert table["max_rel_frequency_error"].max() < 1.0e-11
    assert table["max_residual"].max() < 1.0e-10
    assert table["orthogonality_error"].max() < 1.0e-10
    # The reference data use no eigensolver, so independent recomputation is expected.
    assert set(table["method"]) == {"dense", "jacobi"}


def test_reference_database_package_and_project_copies_agree():
    import json
    from pathlib import Path

    import coupled_oscillators

    project_copy = Path(__file__).resolve().parents[1] / "data" / "reference_modes.json"
    package_copy = Path(coupled_oscillators.__file__).resolve().parent / "data" / "reference_modes.json"
    assert project_copy.is_file() and package_copy.is_file()
    assert json.loads(project_copy.read_text(encoding="utf-8")) == json.loads(
        package_copy.read_text(encoding="utf-8")
    )
    assert load_reference_modes() == json.loads(package_copy.read_text(encoding="utf-8"))


def test_reference_database_missing_or_malformed_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_reference_modes(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text('{"no_cases": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_reference_modes(bad)


# ---------------------------------------------------------------------------
# Time-integration convergence
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def convergence_frame() -> pd.DataFrame:
    return convergence_study(
        params=ChainParameters.uniform(4),
        t_end=4.0,
        dts=(0.04, 0.02, 0.01, 0.005),
        methods=("verlet", "rk4"),
        mode=1,
        amplitude=0.1,
    )


def test_convergence_frame_structure(convergence_frame):
    assert len(convergence_frame) == 8
    assert set(convergence_frame["method"]) == {"verlet", "rk4"}
    assert set(convergence_frame["dt_s"]) == {0.04, 0.02, 0.01, 0.005}
    np.testing.assert_allclose(convergence_frame["n_steps"], [100, 200, 400, 800] * 2)
    assert np.all(convergence_frame["max_abs_error_m"] > 0.0)


def test_observed_convergence_orders_match_theory(convergence_frame):
    orders = convergence_frame.groupby("method")["observed_order"].first()
    assert 1.9 < orders["verlet"] < 2.1
    assert 3.8 < orders["rk4"] < 4.2
    # At every step, RK4 must be far more accurate than Verlet at this resolution.
    merged = convergence_frame.pivot(index="dt_s", columns="method", values="max_abs_error_m")
    assert np.all(merged["rk4"] < merged["verlet"] * 1.0e-2)


def test_energy_conservation_in_convergence_study(convergence_frame):
    finest = convergence_frame.loc[convergence_frame["dt_s"] == 0.005].set_index("method")
    assert finest.loc["verlet", "max_relative_energy_deviation"] < 1.0e-5
    assert finest.loc["rk4", "max_relative_energy_deviation"] < 1.0e-8
    coarsest = convergence_frame.loc[convergence_frame["dt_s"] == 0.04].set_index("method")
    assert (
        finest.loc["verlet", "max_relative_energy_deviation"]
        < coarsest.loc["verlet", "max_relative_energy_deviation"]
    )


def test_convergence_validation():
    params = ChainParameters.uniform(3)
    with pytest.raises(ValueError):
        convergence_study(params, dts=(0.1,))
    with pytest.raises(ValueError):
        convergence_study(params, dts=(0.1, 0.1))
    with pytest.raises(ValueError):
        convergence_study(params, dts=(0.1, 0.0))
    with pytest.raises(ValueError):
        convergence_study(params, dts=(0.1, 0.05), methods=("exact",))
    with pytest.raises(ValueError):
        convergence_study(params, dts=(0.1, 0.05), methods=("unknown",))
    with pytest.raises(TypeError):
        convergence_study("not-params", dts=(0.1, 0.05))


# ---------------------------------------------------------------------------
# Resonance curve
# ---------------------------------------------------------------------------


def test_resonance_curve_single_oscillator_matches_closed_form():
    mass = 1.3
    stiffness = 2.7
    damping = 0.15
    force = 1.7
    params = ChainParameters(
        n_masses=1, masses=mass, spring_constants=stiffness, boundary="fixed", k_left=stiffness, k_right=0.0
    )
    curve = resonance_curve(
        params,
        drive_mass=0,
        damping=damping,
        force_amplitude=force,
        omega_min=0.0,
        omega_max=3.0,
        n_points=2001,
    )
    omega0 = np.sqrt(stiffness / mass)
    x = curve["drive_frequency_rad_s"].to_numpy()
    expected = force / np.sqrt((stiffness - mass * x**2) ** 2 + (2.0 * damping * mass * x) ** 2)
    np.testing.assert_allclose(curve["amplitude_m"].to_numpy(), expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        curve["amplitude_per_newton_m_per_N"].to_numpy(), expected / force, rtol=1e-12
    )
    # Damped resonance peak of a driven displacement amplitude: omega_r = omega0 sqrt(1 - 2 zeta^2).
    zeta = damping / omega0
    expected_peak = omega0 * np.sqrt(1.0 - 2.0 * zeta**2)
    actual_peak = float(curve.loc[curve["amplitude_m"].idxmax(), "drive_frequency_rad_s"])
    spacing = float(x[1] - x[0])
    assert abs(actual_peak - expected_peak) <= 1.5 * spacing


def test_resonance_curve_multi_mode_matches_direct_linear_solve():
    from scipy.linalg import solve as scipy_solve

    from coupled_oscillators import OscillatorChain

    params = ChainParameters(
        n_masses=4,
        masses=[1.0, 1.7, 0.8, 1.3],
        spring_constants=[2.0, 1.1, 2.4],
        k_left=1.2,
        k_right=0.9,
    )
    chain = OscillatorChain(params)
    engine = SimulationEngine(params)
    drive_mass, response_mass = 2, 1
    damping, force = 0.08, 0.9
    curve = resonance_curve(
        params,
        drive_mass=drive_mass,
        response_mass=response_mass,
        damping=damping,
        force_amplitude=force,
        omega_min=0.05,
        omega_max=3.0,
        n_points=41,
    )
    drive = np.zeros(4)
    drive[drive_mass] = force
    mass_matrix = chain.mass_matrix()
    stiffness = chain.stiffness_matrix()
    expected = []
    for omega in curve["drive_frequency_rad_s"]:
        response = scipy_solve(
            stiffness - (omega**2 + 2j * damping * omega) * mass_matrix, drive
        )
        expected.append(abs(response[response_mass]))
    np.testing.assert_allclose(curve["amplitude_m"].to_numpy(), expected, rtol=1e-11, atol=1e-13)
    # Both molecules of the curve must be finite and non-negative.
    assert np.all(curve["amplitude_m"].to_numpy() >= 0.0)
    assert 0 < response_mass < 4 and drive_mass != response_mass


def test_resonance_curve_default_range_and_finite_amplitudes():
    curve = resonance_curve(ChainParameters.uniform(3), n_points=101)
    upper_expected = 1.5 * np.max(uniform_frequencies(3))
    assert curve["drive_frequency_rad_s"].iloc[-1] == pytest.approx(upper_expected)
    assert np.all(np.isfinite(curve["amplitude_m"]))
    # With the default drive and response both on mass 0, the curve is non-constant.
    assert curve["amplitude_m"].std() > 0.0


def test_resonance_curve_validation():
    params = ChainParameters.uniform(3)
    with pytest.raises(TypeError):
        resonance_curve("params")
    with pytest.raises(IndexError):
        resonance_curve(params, drive_mass=3)
    with pytest.raises(IndexError):
        resonance_curve(params, response_mass=-1)
    with pytest.raises(TypeError):
        resonance_curve(params, drive_mass=1.0)
    with pytest.raises(ValueError):
        resonance_curve(params, damping=0.0)
    with pytest.raises(ValueError):
        resonance_curve(params, force_amplitude=-1.0)
    with pytest.raises(ValueError):
        resonance_curve(params, omega_min=-0.1)
    with pytest.raises(ValueError):
        resonance_curve(params, omega_min=2.0, omega_max=1.0)
    with pytest.raises(ValueError):
        resonance_curve(params, n_points=1)


# ---------------------------------------------------------------------------
# Size sweep and disorder ensemble
# ---------------------------------------------------------------------------


def test_size_sweep_fixed_chain_trends():
    frame = size_sweep(n_min=2, n_max=12, boundary="fixed")
    assert len(frame) == 11
    assert list(frame["n_masses"]) == list(range(2, 13))
    assert frame["max_rel_frequency_error"].max() < 1.0e-11
    # Lowest frequency decreases monotonically with chain length.
    assert np.all(np.diff(frame["lowest_frequency_rad_s"]) < 0.0)
    # Highest frequency increases monotonically toward 2*sqrt(k/m) = 2 rad/s.
    assert np.all(np.diff(frame["highest_frequency_rad_s"]) > 0.0)
    assert frame["highest_frequency_rad_s"].iloc[-1] < 2.0
    np.testing.assert_allclose(
        frame["bandwidth_rad_s"],
        frame["highest_frequency_rad_s"] - frame["lowest_frequency_rad_s"],
    )
    last = frame.iloc[-1]
    assert last["lowest_frequency_rad_s"] == pytest.approx(
        2.0 * np.sin(np.pi / (2.0 * 13.0)), rel=1e-12
    )


def test_size_sweep_free_and_periodic_variants():
    free = size_sweep(n_min=1, n_max=4, boundary="free")
    assert free["lowest_frequency_rad_s"].eq(0.0).all()
    periodic = size_sweep(n_min=2, n_max=5, boundary="periodic")
    assert periodic["lowest_frequency_rad_s"].eq(0.0).all()
    with pytest.raises(ValueError):
        size_sweep(n_min=0)
    with pytest.raises(ValueError):
        size_sweep(n_min=5, n_max=4)
    with pytest.raises(TypeError):
        size_sweep(n_min=2.0)


def test_disorder_statistics_structure_and_reproducibility():
    params = ChainParameters.uniform(12)
    first = disorder_statistics(params, strengths=(0.0, 0.1, 0.4), n_realizations=8, seed=11)
    second = disorder_statistics(params, strengths=(0.0, 0.1, 0.4), n_realizations=8, seed=11)
    third = disorder_statistics(params, strengths=(0.0, 0.1, 0.4), n_realizations=8, seed=12)
    pd.testing.assert_frame_equal(first, second)
    assert not first["mean_ipr_all"].equals(third["mean_ipr_all"])
    assert len(first) == 3
    assert list(first["disorder_strength"]) == [0.0, 0.1, 0.4]
    assert (first["n_realizations"] == 8).all()
    # IPR is bounded between 1/N (delocalized) and 1 (single-site localized).
    assert (first["mean_ipr_all"] >= 1.0 / 12 - 1e-12).all()
    assert (first["mean_ipr_high_modes"] <= 1.0 + 1e-12).all()
    assert (first["max_ipr_high_modes"] <= 1.0 + 1e-12).all()


def test_zero_disorder_row_reproduces_unperturbed_modes():
    n = 10
    params = ChainParameters.uniform(n)
    frame = disorder_statistics(params, strengths=(0.0,), n_realizations=3, seed=5)
    engine = SimulationEngine(params)
    ipr = np.array(
        [inverse_participation_ratio(engine.modes[:, j], engine.chain.masses) for j in range(n)]
    )
    row = frame.iloc[0]
    assert row["mean_ipr_all"] == pytest.approx(float(np.mean(ipr)), rel=1e-13)
    assert row["mean_ipr_low_modes"] == pytest.approx(float(np.mean(ipr[:5])), rel=1e-13)
    assert row["mean_ipr_high_modes"] == pytest.approx(float(np.mean(ipr[5:])), rel=1e-13)
    # All realizations are identical when there is no disorder, so standard deviations vanish.
    assert row["std_ipr_all"] == pytest.approx(0.0, abs=1e-14)
    assert row["std_ipr_high_modes"] == pytest.approx(0.0, abs=1e-14)


def test_disorder_increases_localization_of_high_modes():
    params = ChainParameters.uniform(16)
    frame = disorder_statistics(params, strengths=(0.0, 0.6), n_realizations=12, seed=21)
    low_strength = frame.iloc[0]
    high_strength = frame.iloc[1]
    assert high_strength["mean_ipr_high_modes"] > low_strength["mean_ipr_high_modes"] * 1.5
    assert high_strength["max_ipr_high_modes"] > low_strength["max_ipr_high_modes"]


def test_disorder_statistics_validation():
    params = ChainParameters.uniform(5)
    with pytest.raises(TypeError):
        disorder_statistics("params")
    with pytest.raises(ValueError):
        disorder_statistics(params, strengths=(0.0, -0.1))
    with pytest.raises(ValueError):
        disorder_statistics(params, strengths=())
    with pytest.raises(ValueError):
        disorder_statistics(params, n_realizations=0)
    with pytest.raises(TypeError):
        disorder_statistics(params, n_realizations=2.0)
    with pytest.raises(ValueError):
        disorder_statistics(params, strengths=(np.nan,))

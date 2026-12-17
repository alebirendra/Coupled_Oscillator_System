"""Advanced example: non-uniform chain, convergence, resonance, and disorder.

Run from the project root:

    python examples/advanced_example.py

Writes tables and figures to ``results/advanced_example``. The full ensemble
takes a few seconds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from coupled_oscillators import (
    ChainParameters,
    SimulationEngine,
    convergence_study,
    disorder_statistics,
    nonuniform_crosscheck,
    resonance_curve,
    save_result,
    size_sweep,
)
from coupled_oscillators.visualization import (
    plot_convergence,
    plot_dashboard,
    plot_localization,
    plot_resonance,
    plot_size_sweep,
)

OUTPUT = Path("results") / "advanced_example"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # 1. A non-uniform chain with different masses, couplings, and wall springs.
    params = ChainParameters(
        n_masses=6,
        masses=[0.8, 1.2, 1.5, 0.9, 1.1, 1.4],
        spring_constants=[2.2, 1.4, 2.8, 1.7, 2.0],
        k_left=1.6,
        k_right=2.4,
        boundary="fixed",
    )
    engine = SimulationEngine(params)
    print("Non-uniform chain eigenfrequencies (rad/s):")
    print("  " + ", ".join(f"{omega:.5f}" for omega in engine.frequencies))

    # Compare the dense LAPACK solver with the independent cyclic Jacobi solver.
    crosscheck = nonuniform_crosscheck(n_masses=8, seed=7)
    print("\nDense vs Jacobi on a disordered N=8 chain:")
    print(f"  max relative eigenvalue difference: {crosscheck['max_rel_eigenvalue_difference']:.3e}")
    print(f"  max eigenpair residual (dense):     {crosscheck['max_residual_dense']:.3e}")

    # 2. Simulate a localized initial displacement and save the full output.
    rng = np.random.default_rng(2026)
    q0 = rng.normal(scale=0.02, size=params.n_masses)
    p0 = np.zeros(params.n_masses)
    result = engine.run(t_end=25.0, dt=0.005, method="verlet", q0=q0, p0=p0)
    save_result(result, OUTPUT / "nonuniform_run")
    plot_dashboard(result, path=OUTPUT / "nonuniform_dashboard.png")
    print(f"\nNon-uniform run max relative energy deviation: {result.max_energy_deviation():.3e}")

    # 3. Time-step convergence against exact propagation.
    convergence = convergence_study(
        params=ChainParameters.uniform(4),
        t_end=4.0,
        dts=(0.04, 0.02, 0.01, 0.005),
        methods=("verlet", "rk4"),
    )
    convergence.to_csv(OUTPUT / "convergence.csv", index=False)
    plot_convergence(convergence, path=OUTPUT / "convergence.png")
    orders = convergence.groupby("method")["observed_order"].first()
    print("\nObserved convergence orders:")
    print(f"  velocity Verlet: {orders['verlet']:.4f} (theory 2)")
    print(f"  RK4:             {orders['rk4']:.4f} (theory 4)")

    # 4. Steady-state resonance of a uniform five-mass chain driven at the last mass.
    forced_params = ChainParameters.uniform(5)
    forced_engine = SimulationEngine(forced_params)
    curve = resonance_curve(
        forced_params,
        drive_mass=4,
        response_mass=4,
        damping=0.05,
        force_amplitude=1.0,
        omega_min=0.0,
        n_points=1000,
    )
    curve.to_csv(OUTPUT / "resonance.csv", index=False)
    plot_resonance(
        curve,
        forced_engine.frequencies,
        path=OUTPUT / "resonance.png",
        title="Driven response of the last mass (N=5, gamma=0.05 1/s)",
    )
    peak = curve.loc[curve["amplitude_m"].idxmax()]
    print("\nResonance curve:")
    print(f"  sampled peak at Omega = {peak['drive_frequency_rad_s']:.4f} rad/s")
    print(f"  sampled peak amplitude = {peak['amplitude_m']:.4f} m")

    # 5. Disorder ensemble showing mode localization (seeded, reproducible).
    disorder = disorder_statistics(
        ChainParameters.uniform(16),
        strengths=(0.0, 0.05, 0.1, 0.2, 0.4, 0.6),
        n_realizations=40,
        seed=42,
    )
    disorder.to_csv(OUTPUT / "disorder.csv", index=False)
    plot_localization(disorder, path=OUTPUT / "localization.png")
    print("\nMean IPR of the upper half of modes:")
    for _, row in disorder.iterrows():
        print(f"  sigma={row['disorder_strength']:.2f}: {row['mean_ipr_high_modes']:.4f}")

    # 6. Chain-length parameter sweep.
    sweep = size_sweep(n_min=2, n_max=24, boundary="fixed")
    sweep.to_csv(OUTPUT / "size_sweep.csv", index=False)
    plot_size_sweep(sweep, path=OUTPUT / "size_sweep.png")
    print("\nFixed-chain frequency band, N=2..24:")
    print(f"  smallest lowest frequency: {sweep['lowest_frequency_rad_s'].min():.6f} rad/s")
    print(f"  largest highest frequency: {sweep['highest_frequency_rad_s'].max():.6f} rad/s")

    print(f"\nAll outputs written to {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()

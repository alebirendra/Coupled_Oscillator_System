"""Basic example: normal modes and a single-mode simulation.

Run from the project root:

    python examples/basic_example.py

Writes data, figures, and a short report to ``results/basic_example``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from coupled_oscillators import ChainParameters, SimulationEngine, save_result
from coupled_oscillators.visualization import (
    plot_dashboard,
    plot_dispersion,
    plot_energy,
    plot_mode_shapes,
    plot_time_series,
    save_interactive_html,
)

OUTPUT = Path("results") / "basic_example"


def main() -> None:
    # Six unit masses with seven unit springs: fixed ends, uniform chain.
    params = ChainParameters.uniform(n_masses=6, mass=1.0, spring_constant=1.0, boundary="fixed")
    engine = SimulationEngine(params)

    print("Angular eigenfrequencies (rad/s):")
    for index, omega in enumerate(engine.frequencies, start=1):
        print(f"  mode {index}: omega = {omega:.6f} rad/s, f = {omega / (2 * np.pi):.6f} Hz")

    # Start in mode 2 with a 0.1 m modal amplitude and zero initial momentum.
    result = engine.run(t_end=20.0, dt=0.01, method="verlet", mode=2, amplitude=0.1)

    # The initial energy of a pure mode is 1/2 * omega^2 * amplitude^2.
    omega_2 = engine.frequencies[1]
    analytic_energy = 0.5 * omega_2**2 * 0.1**2
    print(f"\nInitial energy (numerical): {float(result.total[0]):.12g} J")
    print(f"Initial energy (analytic):  {analytic_energy:.12g} J")
    print(f"Maximum relative energy deviation: {result.max_energy_deviation():.3e}")

    # The mode-2 fraction of the energy stays near one for this pure-mode state.
    fractions = result.modal_energy_fractions()
    print(f"Minimum modal-2 energy fraction: {float(np.min(fractions[:, 1])):.12f}")

    saved = save_result(result, OUTPUT)
    plot_mode_shapes(engine, modes=[1, 2, 3], amplitude=0.1, path=OUTPUT / "mode_shapes.png")
    plot_time_series(result, masses=[0, 2, 5], path=OUTPUT / "time_series.png")
    plot_energy(result, path=OUTPUT / "energy.png")
    plot_dispersion(engine, path=OUTPUT / "dispersion.png")
    plot_dashboard(result, path=OUTPUT / "dashboard.png")
    html_path = save_interactive_html(engine, result, OUTPUT / "dashboard.html", include_plotlyjs="cdn")
    print("\nSaved files:")
    for path in [*saved.values(), html_path]:
        print(f"  {path}")


if __name__ == "__main__":
    main()

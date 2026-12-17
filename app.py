"""Streamlit user interface for the coupled oscillator simulation engine.

Run from the project root with:

    streamlit run app.py

The interface only collects parameters, calls the independent computational
engine, and displays or exports the results.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    from coupled_oscillators import (
        ChainParameters,
        SimulationEngine,
        save_result,
    )
    from coupled_oscillators.analysis import convergence_study, resonance_curve
    from coupled_oscillators.visualization import (
        build_interactive_figure,
        plot_convergence,
        plot_dashboard,
        plot_dispersion,
        plot_energy,
        plot_localization,
        plot_mode_shapes,
        plot_resonance,
        plot_time_series,
    )
except ModuleNotFoundError:  # Allow running from a source checkout without installation.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from coupled_oscillators import ChainParameters, SimulationEngine, save_result
    from coupled_oscillators.analysis import convergence_study, resonance_curve
    from coupled_oscillators.visualization import (
        build_interactive_figure,
        plot_convergence,
        plot_dashboard,
        plot_dispersion,
        plot_energy,
        plot_localization,
        plot_mode_shapes,
        plot_resonance,
        plot_time_series,
    )

st.set_page_config(page_title="Coupled Oscillator System", page_icon="〜", layout="wide")

st.title("Coupled Oscillator System")
st.caption(
    "Normal modes, eigenfrequencies, and time evolution of a one-dimensional "
    "mass-spring chain. All results come from the validated numerical engine."
)

with st.sidebar:
    st.header("Chain parameters")
    n_masses = st.slider("Number of masses N", 1, 24, 8)
    boundary = st.selectbox("Boundary condition", ["fixed", "free", "periodic"], index=0)
    mass = st.number_input("Common mass m (kg)", min_value=0.01, max_value=100.0, value=1.0, step=0.1, format="%.3f")
    spring = st.number_input(
        "Coupling spring constant k (N/m)", min_value=0.01, max_value=100.0, value=1.0, step=0.1, format="%.3f"
    )
    st.header("Initial condition")
    amplitude = st.number_input("Modal amplitude (m)", min_value=0.0, max_value=10.0, value=0.1, step=0.01, format="%.3f")
    mode = st.slider("Normal mode n", 1, n_masses, 1)
    st.header("Time integration")
    t_end = st.number_input("Final time (s)", min_value=0.05, max_value=500.0, value=20.0, step=0.5, format="%.2f")
    dt = st.number_input("Requested time step (s)", min_value=0.0005, max_value=1.0, value=0.01, step=0.005, format="%.4f")
    method = st.selectbox("Integrator", ["verlet", "rk4", "exact"], index=0)
    eigen_method = st.selectbox("Eigensolver", ["dense", "jacobi"], index=0)
    run_clicked = st.button("Run simulation", type="primary", use_container_width=True)

st.info(
    "Fixed ends attach mass 1 and mass N to rigid walls with the same spring "
    "constant as the couplings. Free ends have no wall springs, so uniform "
    "translation is a zero-frequency mode. Periodic boundaries form a ring."
)

if run_clicked:
    try:
        params = ChainParameters.uniform(n_masses, mass, spring, boundary)
        engine = SimulationEngine(params, eigen_method=eigen_method)
        result = engine.run(
            t_end=float(t_end),
            dt=float(dt),
            method=method,
            mode=int(mode),
            amplitude=float(amplitude),
        )
    except (ValueError, TypeError, IndexError) as exc:
        st.error(f"Simulation could not run: {exc}")
        st.stop()

    st.subheader("Run summary")
    first_row = st.columns(2)
    second_row = st.columns(2)
    first_row[0].metric("Masses", result.n_masses)
    first_row[1].metric("Integration steps", result.n_steps)
    second_row[0].metric("Initial energy (J)", f"{float(result.total[0]):.6g}")
    second_row[1].metric("Max relative energy deviation", f"{result.max_energy_deviation():.2e}")
    if result.method != "exact":
        st.caption(
            f"Actual step used: {result.dt:.6g} s (requested {result.requested_dt:.6g} s). "
            f"Eigensolver: {result.eigen.method}; largest eigenpair residual: "
            f"{np.max(result.eigen.residuals):.2e}."
        )

    frequency_table = pd.DataFrame(
        {
            "Mode n": np.arange(1, result.n_masses + 1),
            "Angular frequency ω (rad/s)": result.frequencies,
            "Frequency f (Hz)": result.frequencies / (2.0 * np.pi),
            "Period T (s)": np.divide(
                2.0 * np.pi,
                result.frequencies,
                out=np.full(result.n_masses, np.inf),
                where=result.frequencies > 0.0,
            ),
        }
    )

    tabs = st.tabs(
        [
            "Overview",
            "Normal modes",
            "Time series and energy",
            "Dispersion and resonance",
            "Convergence",
            "Export",
            "Physics notes",
        ]
    )

    with tabs[0]:
        st.markdown(
            "The generalized eigenproblem `K v = ω² M v` gives the angular "
            "eigenfrequencies in rad/s. The four-panel dashboard below summarizes "
            "the motion, energy balance, lowest mode shapes, and spectrum."
        )
        st.pyplot(plot_dashboard(result))
        plt.close("all")
        st.dataframe(frequency_table, hide_index=True, use_container_width=True)

    with tabs[1]:
        defaults = list(range(1, min(result.n_masses, 6) + 1))
        chosen = st.multiselect("Modes to display", options=list(range(1, result.n_masses + 1)), default=defaults)
        if chosen:
            st.pyplot(plot_mode_shapes(engine, modes=chosen, amplitude=float(amplitude)))
            plt.close("all")
        else:
            st.warning("Select at least one mode.")

    with tabs[2]:
        count = max(1, min(result.n_masses, 4))
        default_masses = sorted(
            set(np.linspace(0, result.n_masses - 1, count).round().astype(int).tolist())
        )
        chosen_masses = st.multiselect(
            "Masses to display (1-based)",
            options=list(range(1, result.n_masses + 1)),
            default=[index + 1 for index in default_masses],
        )
        if chosen_masses:
            st.pyplot(plot_time_series(result, masses=[index - 1 for index in chosen_masses]))
            plt.close("all")
        st.pyplot(plot_energy(result))
        plt.close("all")

    with tabs[3]:
        st.markdown("**Eigenfrequencies and dispersion relation**")
        st.pyplot(plot_dispersion(engine))
        plt.close("all")
        st.markdown("**Steady-state response to a harmonic point force**")
        col_a, col_b, col_c = st.columns(3)
        drive_mass = col_a.number_input("Driven mass index", min_value=1, max_value=result.n_masses, value=result.n_masses, step=1)
        damping = col_b.number_input("Modal damping γ (1/s)", min_value=0.001, max_value=5.0, value=0.05, step=0.01, format="%.3f")
        force = col_c.number_input("Force amplitude (N)", min_value=0.01, max_value=100.0, value=1.0, step=0.1)
        try:
            curve = resonance_curve(
                params,
                drive_mass=int(drive_mass) - 1,
                response_mass=int(drive_mass) - 1,
                damping=float(damping),
                force_amplitude=float(force),
                omega_min=0.0,
                n_points=800,
            )
        except ValueError as exc:
            st.error(f"Resonance curve could not be computed: {exc}")
        else:
            st.pyplot(
                plot_resonance(
                    curve,
                    engine.frequencies,
                    title="Steady-state response at the driven mass",
                )
            )
            plt.close("all")
            st.caption(
                "The curve uses the steady-state modal transfer function with "
                "uniform modal damping. It is not a time-domain transient simulation."
            )

    with tabs[4]:
        st.markdown(
            "Compare velocity Verlet and RK4 against exact modal propagation over "
            "a fixed set of time steps. The local chain is always a uniform fixed "
            "chain with 4 masses, so this panel is a method check independent of "
            "the chain parameters selected in the sidebar."
        )
        if st.button("Run convergence check"):
            try:
                frame = convergence_study(
                    params=ChainParameters.uniform(4),
                    t_end=4.0,
                    dts=(0.04, 0.02, 0.01, 0.005),
                    methods=("verlet", "rk4"),
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.pyplot(plot_convergence(frame))
                plt.close("all")
                st.dataframe(frame, hide_index=True, use_container_width=True)
                orders = frame.groupby("method")["observed_order"].first()
                st.write(
                    "Observed order: "
                    + ", ".join(f"{name} = {value:.3f}" for name, value in orders.items())
                    + "."
                )

    with tabs[5]:
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            times_s=result.times,
            q_m=result.q,
            p_kg_m_s=result.p,
            total_energy_J=result.total,
            eigenfrequencies_rad_s=result.frequencies,
            modes=result.modes,
        )
        csv_bytes = pd.DataFrame(
            {
                "time_s": result.times,
                "total_energy_J": result.total,
                **{f"q_{j + 1}_m": result.q[:, j] for j in range(result.n_masses)},
            }
        ).to_csv(index=False).encode("utf-8")
        col_a, col_b, col_c = st.columns(3)
        col_a.download_button("Download arrays (NPZ)", buffer.getvalue(), "coupled_oscillators.npz", "application/octet-stream", use_container_width=True)
        col_b.download_button("Download observables (CSV)", csv_bytes, "coupled_oscillators.csv", "text/csv", use_container_width=True)
        col_c.download_button(
            "Download summary (JSON)",
            json.dumps(result.summary(), indent=2).encode("utf-8"),
            "summary.json",
            "application/json",
            use_container_width=True,
        )
        st.markdown("**Interactive dashboard**")
        st.plotly_chart(build_interactive_figure(engine, result), use_container_width=True)

    with tabs[6]:
        st.markdown(
            """
**Model.** Point masses `m_j` move along a line with displacements `q_j(t)`.
Massless springs obey Hooke's law with constants `k_j`. For small displacements
the Lagrangian is `L = 1/2 q̇ᵀ M q̇ − 1/2 qᵀ K q`, which gives `M q̈ + K q = 0`.

**Normal modes.** With `A = M^(-1/2) K M^(-1/2)`, diagonalizing `A = U Λ Uᵀ`
gives `V = M^(-1/2) U`, angular eigenfrequencies `ω_n = sqrt(λ_n)`, and
mass-orthonormality `Vᵀ M V = I`. A pure mode oscillates as `q(t) = A_n cos(ω_n t) v_n`.

**Energy.** `T = 1/2 pᵀ M⁻¹ p` and `V = 1/2 qᵀ K q`. In normal coordinates the
total energy is a sum of independent modal energies, so modal energy fractions
must sum to one.

**Boundaries.** Fixed chains have no zero mode and do not conserve total
momentum. Free and periodic chains have one zero-frequency translation mode,
conserve total momentum, and have a center of mass that moves uniformly.

**Steady-state drive.** With uniform modal damping `γ`, the complex response is
`q̂(Ω) = Σ_n v_n (v_nᵀ F0) / (ω_n² − Ω² − 2iγΩ)` for forcing
`F0 cos(Ωt)`. The steady-state amplitude is `|q̂(Ω)|`.
"""
        )
        st.warning(
            "Limitations: linear Hookean springs, point masses, one dimension, "
            "no damping in the free dynamics, and no external driving transient. "
            "Invalid or unstable time steps are rejected before integration."
        )
else:
    st.markdown(
        "Set the parameters in the sidebar and press **Run simulation**. "
        "The engine, tests, example scripts, and notebooks can also be used "
        "without this interface."
    )
    st.code(
        "python -m coupled_oscillators.cli run --n-masses 8 --mode 2 --method verlet\n"
        "python -m coupled_oscillators.cli benchmark\n"
        "pytest -q",
        language="bash",
    )

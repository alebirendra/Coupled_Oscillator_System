"""Scientific visualizations for coupled oscillator chains.

Static figures use Matplotlib and return the figure object. Saving is optional
and controlled by the ``path`` argument. Interactive dashboards use Plotly and
are written as self-contained or CDN-backed HTML files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

from . import physics
from .simulation import SimulationEngine, SimulationResult
from .utils import ensure_directory

__all__ = [
    "plot_convergence",
    "plot_dashboard",
    "plot_dispersion",
    "plot_energy",
    "plot_localization",
    "plot_mode_shapes",
    "plot_resonance",
    "plot_size_sweep",
    "plot_time_series",
    "build_interactive_figure",
    "save_interactive_html",
]

_COLORS = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
    "#8c564b",
    "#e377c2",
]
_INK = "#1b1b1b"


def _style_axis(ax: plt.Axes) -> None:
    ax.grid(True, which="major", color="#d9d9d9", linewidth=0.7, alpha=0.9)
    ax.grid(True, which="minor", color="#eeeeee", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=_INK, labelsize=9)
    ax.xaxis.label.set_color(_INK)
    ax.yaxis.label.set_color(_INK)
    ax.title.set_color(_INK)


def _finish(fig: Figure, path: str | Path | None) -> Figure:
    if path is not None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=200, bbox_inches="tight", facecolor="white")
    return fig


def _mode_indices(n: int, requested: Sequence[int] | None, limit: int = 6) -> list[int]:
    if requested is None:
        return list(range(min(n, limit)))
    result: list[int] = []
    for mode in requested:
        if isinstance(mode, (bool, np.bool_)) or not isinstance(mode, (int, np.integer)):
            raise TypeError("modes must contain integers.")
        index = int(mode) - 1
        if not 0 <= index < n:
            raise ValueError(f"Mode number must lie in [1, {n}].")
        if index not in result:
            result.append(index)
    if not result:
        raise ValueError("At least one mode is required.")
    return result


def plot_mode_shapes(
    engine: SimulationEngine,
    modes: Sequence[int] | None = None,
    amplitude: float = 1.0,
    path: str | Path | None = None,
) -> Figure:
    """Plot normal-mode displacement profiles versus mass index.

    Parameters
    ----------
    engine : SimulationEngine
        Engine with solved eigenpairs.
    modes : sequence of int or None
        One-based mode numbers. ``None`` shows the first up to six modes.
    amplitude : float, default 1.0
        Modal displacement amplitude in m used to scale the profiles.
    path : str or Path or None
        If given, save the figure to this path.
    """
    n = engine.chain.n_masses
    indices = _mode_indices(n, modes)
    positions = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True)
    for color_index, mode_index in enumerate(indices):
        values = amplitude * engine.modes[:, mode_index]
        ax.plot(
            positions,
            values,
            marker="o",
            markersize=5,
            linewidth=1.8,
            color=_COLORS[color_index % len(_COLORS)],
            label=f"n={mode_index + 1}, ω={engine.frequencies[mode_index]:.4g} rad/s",
        )
    ax.axhline(0.0, color="#666666", linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xlabel("Mass index j")
    ax.set_ylabel("Modal displacement (m)")
    ax.set_title("Normal-mode shapes")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    _style_axis(ax)
    return _finish(fig, path)


def plot_time_series(
    result: SimulationResult,
    masses: Sequence[int] | None = None,
    path: str | Path | None = None,
    max_masses: int = 4,
) -> Figure:
    """Plot displacement versus time for selected masses.

    Parameters
    ----------
    result : SimulationResult
    masses : sequence of int or None
        Zero-based mass indices. ``None`` selects up to ``max_masses`` evenly
        spaced masses, always including the two ends.
    path : str or Path or None
        If given, save the figure to this path.
    max_masses : int, default 4
        Maximum number of curves when ``masses`` is ``None``.
    """
    n = result.n_masses
    if masses is None:
        count = max(1, min(n, int(max_masses)))
        selected = sorted(set(np.linspace(0, n - 1, count).round().astype(int).tolist()))
    else:
        selected = []
        for value in masses:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError("masses must contain zero-based integer indices.")
            if not 0 <= int(value) < n:
                raise IndexError(f"Mass index must lie in [0, {n - 1}].")
            if int(value) not in selected:
                selected.append(int(value))
    fig, ax = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
    for color_index, mass_index in enumerate(selected):
        ax.plot(
            result.times,
            result.q[:, mass_index],
            linewidth=1.5,
            color=_COLORS[color_index % len(_COLORS)],
            label=f"mass {mass_index + 1}",
        )
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Displacement q (m)")
    ax.set_title(f"Displacement history ({result.method} integrator)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    _style_axis(ax)
    return _finish(fig, path)


def plot_energy(result: SimulationResult, path: str | Path | None = None) -> Figure:
    """Plot kinetic, potential, and total mechanical energy versus time."""
    fig, ax = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
    ax.plot(result.times, result.total, color=_INK, linewidth=2.0, label="Total E")
    ax.plot(
        result.times,
        result.kinetic,
        color=_COLORS[0],
        linewidth=1.3,
        alpha=0.9,
        label="Kinetic T",
    )
    ax.plot(
        result.times,
        result.potential,
        color=_COLORS[1],
        linewidth=1.3,
        alpha=0.9,
        label="Potential V",
    )
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Energy (J)")
    ax.set_title(
        f"Energy balance (max relative deviation {result.max_energy_deviation():.2e})"
    )
    ax.legend(frameon=False, fontsize=8, ncol=3)
    _style_axis(ax)
    return _finish(fig, path)


def plot_dispersion(engine: SimulationEngine, path: str | Path | None = None) -> Figure:
    """Plot discrete eigenfrequencies and, for uniform chains, the dispersion curve.

    For uniform fixed or free chains, the exact wave numbers from
    :func:`coupled_oscillators.physics.uniform_chain_reference` are plotted
    against angular frequency and overlaid with the infinite-chain relation
    ``omega = 2 sqrt(k/m) sin(kappa/2)``. Periodic chains show folded wave
    numbers. Non-uniform chains have no single dispersion relation, so their
    angular frequencies are plotted against the mode index instead.
    """
    fig, ax = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True)
    chain = engine.chain
    n = chain.n_masses
    uniform_dispersion = chain.is_uniform and not (
        n == 1 and chain.boundary in ("free", "periodic")
    )
    if uniform_dispersion:
        mass = chain.uniform_mass
        coupling = chain.uniform_coupling
        reference = physics.uniform_chain_reference(n, mass, coupling, chain.boundary)
        kappa_dense = np.linspace(0.0, np.pi, 400)
        omega_dense = physics.dispersion_uniform(kappa_dense, mass, coupling)
        ax.plot(
            kappa_dense,
            omega_dense,
            color="#777777",
            linewidth=1.6,
            linestyle="--",
            label="Infinite-chain ω(κ)",
        )
        ax.plot(
            reference.wave_numbers,
            engine.frequencies,
            linestyle="none",
            marker="o",
            markersize=7,
            markerfacecolor=_COLORS[0],
            markeredgecolor="white",
            markeredgewidth=0.8,
            label="Chain eigenfrequencies",
        )
        ax.set_xlim(0.0, np.pi)
        ax.set_xticks([0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
        ax.set_xticklabels(["0", "π/4", "π/2", "3π/4", "π"])
        ax.set_xlabel("Dimensionless wave number κ (rad)")
        ax.set_title(f"Phonon dispersion: {chain.boundary} chain, N={n}")
    else:
        mode_numbers = np.arange(1, n + 1)
        ax.plot(
            mode_numbers,
            engine.frequencies,
            linestyle="none",
            marker="o",
            markersize=7,
            markerfacecolor=_COLORS[0],
            markeredgecolor="white",
            markeredgewidth=0.8,
            label="Chain eigenfrequencies",
        )
        ax.set_xticks(mode_numbers)
        ax.set_xlabel("Mode index n (sorted by frequency)")
        ax.set_title(f"Eigenfrequencies: {chain.boundary} chain, N={n}")
    ax.set_ylabel("Angular frequency ω (rad/s)")
    ax.legend(frameon=False, fontsize=8)
    _style_axis(ax)
    return _finish(fig, path)


def plot_resonance(
    curve: pd.DataFrame,
    eigenfrequencies: np.ndarray | Sequence[float],
    path: str | Path | None = None,
    title: str = "Steady-state harmonic response",
) -> Figure:
    """Plot response amplitude versus drive frequency and mark eigenfrequencies.

    ``curve`` is the DataFrame returned by
    :func:`coupled_oscillators.analysis.resonance_curve`.
    """
    required = {"drive_frequency_rad_s", "amplitude_m"}
    if not required.issubset(curve.columns):
        raise ValueError("curve must contain drive_frequency_rad_s and amplitude_m columns.")
    x = curve["drive_frequency_rad_s"].to_numpy(dtype=float)
    y = curve["amplitude_m"].to_numpy(dtype=float)
    omega_n = np.asarray(eigenfrequencies, dtype=float)
    fig, ax = plt.subplots(figsize=(8.0, 4.6), constrained_layout=True)
    ax.plot(x, y, color=_COLORS[0], linewidth=1.8, label="Driven response |q(Ω)|")
    lower, upper = float(np.min(x)), float(np.max(x))
    in_range = omega_n[(omega_n >= lower) & (omega_n <= upper)]
    for index, value in enumerate(in_range):
        ax.axvline(
            value,
            color="#888888",
            linestyle=":",
            linewidth=1.0,
            label="Eigenfrequencies" if index == 0 else None,
        )
    ax.set_xlabel("Drive angular frequency Ω (rad/s)")
    ax.set_ylabel("Displacement amplitude (m)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    _style_axis(ax)
    return _finish(fig, path)


def plot_convergence(frame: pd.DataFrame, path: str | Path | None = None) -> Figure:
    """Plot integration error and energy deviation versus time step.

    ``frame`` is the DataFrame returned by
    :func:`coupled_oscillators.analysis.convergence_study`.
    """
    required = {
        "method",
        "dt_s",
        "max_abs_error_m",
        "max_relative_energy_deviation",
        "observed_order",
    }
    if not required.issubset(frame.columns):
        raise ValueError("frame must be a convergence_study result.")
    methods = list(dict.fromkeys(frame["method"].tolist()))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    for color_index, method in enumerate(methods):
        subset = frame.loc[frame["method"] == method].sort_values("dt_s")
        color = _COLORS[color_index % len(_COLORS)]
        order = subset["observed_order"].iloc[0]
        label = f"{method} (observed order {order:.2f})" if np.isfinite(order) else method
        axes[0].loglog(
            subset["dt_s"],
            subset["max_abs_error_m"],
            marker="o",
            linewidth=1.8,
            color=color,
            label=label,
        )
        axes[1].loglog(
            subset["dt_s"],
            np.maximum(subset["max_relative_energy_deviation"], 1.0e-17),
            marker="s",
            linewidth=1.8,
            color=color,
            label=method,
        )
    axes[0].set_xlabel("Time step Δt (s)")
    axes[0].set_ylabel("Max absolute displacement error (m)")
    axes[0].set_title("Error against exact propagation")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_xlabel("Time step Δt (s)")
    axes[1].set_ylabel("Max relative total-energy deviation")
    axes[1].set_title("Energy conservation")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        _style_axis(ax)
    fig.suptitle("Time-integration convergence", color=_INK)
    return _finish(fig, path)


def plot_localization(frame: pd.DataFrame, path: str | Path | None = None) -> Figure:
    """Plot mean inverse participation ratio versus disorder strength."""
    required = {"disorder_strength", "mean_ipr_all", "mean_ipr_high_modes"}
    if not required.issubset(frame.columns):
        raise ValueError("frame must be a disorder_statistics result.")
    n_masses = int(frame["n_masses"].iloc[0])
    fig, ax = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True)
    strength = frame["disorder_strength"].to_numpy(dtype=float)
    ax.plot(
        strength,
        frame["mean_ipr_all"],
        marker="o",
        linewidth=1.8,
        color=_COLORS[0],
        label="All modes (mean)",
    )
    ax.errorbar(
        strength,
        frame["mean_ipr_high_modes"],
        yerr=frame["std_ipr_high_modes"],
        marker="s",
        linewidth=1.8,
        capsize=3,
        color=_COLORS[1],
        label="Upper half of modes (mean ± 1σ)",
    )
    ax.axhline(
        1.0 / n_masses,
        color="#777777",
        linestyle="--",
        linewidth=1.0,
        label=f"Delocalized limit 1/N = {1.0 / n_masses:.3f}",
    )
    ax.set_xlabel("Log-normal coupling disorder strength σ (dimensionless)")
    ax.set_ylabel("Inverse participation ratio (dimensionless)")
    ax.set_title(f"Disorder-induced mode localization (N={n_masses})")
    ax.set_ylim(bottom=0.0)
    ax.legend(frameon=False, fontsize=8)
    _style_axis(ax)
    return _finish(fig, path)


def plot_size_sweep(frame: pd.DataFrame, path: str | Path | None = None) -> Figure:
    """Plot the lowest and highest eigenfrequencies versus chain length."""
    required = {
        "n_masses",
        "lowest_frequency_rad_s",
        "highest_frequency_rad_s",
    }
    if not required.issubset(frame.columns):
        raise ValueError("frame must be a size_sweep result.")
    ordered = frame.sort_values("n_masses")
    n = ordered["n_masses"].to_numpy(dtype=float)
    lowest = ordered["lowest_frequency_rad_s"].to_numpy(dtype=float)
    highest = ordered["highest_frequency_rad_s"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True)
    ax.plot(n, highest, marker="o", markersize=4, linewidth=1.8, color=_COLORS[1], label="Highest ω")
    ax.plot(n, lowest, marker="o", markersize=4, linewidth=1.8, color=_COLORS[0], label="Lowest ω")
    ax.fill_between(n, lowest, highest, color=_COLORS[0], alpha=0.10, label="Frequency band")
    ax.set_xlabel("Number of masses N")
    ax.set_ylabel("Angular eigenfrequency ω (rad/s)")
    ax.set_title("Eigenfrequency band versus chain length")
    ax.set_ylim(bottom=0.0)
    ax.legend(frameon=False, fontsize=8)
    _style_axis(ax)
    return _finish(fig, path)


def plot_dashboard(result: SimulationResult, path: str | Path | None = None) -> Figure:
    """Create a four-panel summary: motion, energy, modes, and spectrum."""
    engine = SimulationEngine(result.params)
    n = result.n_masses
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), constrained_layout=True)

    ax = axes[0, 0]
    count = max(1, min(n, 3))
    masses = sorted(set(np.linspace(0, n - 1, count).round().astype(int).tolist()))
    for color_index, mass_index in enumerate(masses):
        ax.plot(
            result.times,
            result.q[:, mass_index],
            linewidth=1.3,
            color=_COLORS[color_index % len(_COLORS)],
            label=f"mass {mass_index + 1}",
        )
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Displacement q (m)")
    ax.set_title("(a) Selected mass trajectories")
    ax.legend(frameon=False, fontsize=8)
    _style_axis(ax)

    ax = axes[0, 1]
    ax.plot(result.times, result.total, color=_INK, linewidth=2.0, label="Total E")
    ax.plot(result.times, result.kinetic, color=_COLORS[0], linewidth=1.2, label="Kinetic T")
    ax.plot(result.times, result.potential, color=_COLORS[1], linewidth=1.2, label="Potential V")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Energy (J)")
    ax.set_title("(b) Energy balance")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    _style_axis(ax)

    ax = axes[1, 0]
    positions = np.arange(1, n + 1)
    for color_index, mode_index in enumerate(range(min(n, 4))):
        ax.plot(
            positions,
            result.modes[:, mode_index],
            marker="o",
            markersize=4,
            linewidth=1.5,
            color=_COLORS[color_index % len(_COLORS)],
            label=f"n={mode_index + 1}",
        )
    ax.axhline(0.0, color="#666666", linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xlabel("Mass index j")
    ax.set_ylabel("Mass-normalized mode shape (kg$^{-1/2}$)")
    ax.set_title("(c) Lowest normal modes")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    _style_axis(ax)

    ax = axes[1, 1]
    mode_numbers = np.arange(1, n + 1)
    ax.vlines(mode_numbers, 0.0, result.frequencies, color=_COLORS[0], linewidth=1.8)
    ax.plot(mode_numbers, result.frequencies, "o", color=_COLORS[0], markersize=6)
    ax.set_xticks(mode_numbers if n <= 16 else np.arange(1, n + 1, max(1, n // 12)))
    ax.set_xlabel("Mode index n")
    ax.set_ylabel("Angular eigenfrequency ω (rad/s)")
    ax.set_title("(d) Eigenfrequency spectrum")
    ax.set_ylim(bottom=0.0)
    _style_axis(ax)

    fig.suptitle(
        f"Coupled oscillator dashboard — {n} masses, {result.params.boundary} ends, "
        f"{result.method}",
        color=_INK,
        fontsize=13,
    )
    return _finish(fig, path)


def build_interactive_figure(
    engine: SimulationEngine,
    result: SimulationResult,
) -> go.Figure:
    """Build the interactive Plotly dashboard with three linked panels.

    The figure contains normal-mode shapes, displacement histories for all
    masses, and the energy balance. Hovering shows values and units; legends
    toggle traces; the Plotly toolbar zooms, pans, and exports PNG. In a
    Jupyter notebook call ``fig.show()``; in scripts use
    :func:`save_interactive_html`.
    """
    if not isinstance(result, SimulationResult):
        raise TypeError("result must be a SimulationResult.")
    n = engine.chain.n_masses
    fig = make_subplots(
        rows=3,
        cols=1,
        subplot_titles=(
            "Normal-mode shapes",
            "Displacement histories",
            "Energy balance",
        ),
        vertical_spacing=0.09,
        row_heights=[0.32, 0.38, 0.30],
    )
    positions = np.arange(1, n + 1)
    for color_index, mode_index in enumerate(range(min(n, 6))):
        fig.add_trace(
            go.Scatter(
                x=positions,
                y=engine.modes[:, mode_index],
                mode="lines+markers",
                name=f"mode {mode_index + 1}: ω={engine.frequencies[mode_index]:.4g} rad/s",
                legendgroup=f"mode{mode_index + 1}",
                line={"color": _COLORS[color_index % len(_COLORS)], "width": 2},
                marker={"size": 6},
                hovertemplate=(
                    "mass %{x}<br>mode shape %{y:.4e} kg<sup>-1/2</sup><extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
    for color_index, mass_index in enumerate(range(n)):
        fig.add_trace(
            go.Scatter(
                x=result.times,
                y=result.q[:, mass_index],
                mode="lines",
                name=f"mass {mass_index + 1}",
                legendgroup=f"mass{mass_index + 1}",
                line={"color": _COLORS[color_index % len(_COLORS)], "width": 1.5},
                hovertemplate=(
                    "t=%{x:.4g} s<br>q=%{y:.4e} m<extra>mass "
                    f"{mass_index + 1}</extra>"
                ),
            ),
            row=2,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=result.times,
            y=result.total,
            mode="lines",
            name="Total E",
            line={"color": _INK, "width": 2.4},
            hovertemplate="t=%{x:.4g} s<br>E=%{y:.6e} J<extra>total</extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=result.times,
            y=result.kinetic,
            mode="lines",
            name="Kinetic T",
            line={"color": _COLORS[0], "width": 1.4},
            hovertemplate="t=%{x:.4g} s<br>T=%{y:.6e} J<extra>kinetic</extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=result.times,
            y=result.potential,
            mode="lines",
            name="Potential V",
            line={"color": _COLORS[1], "width": 1.4},
            hovertemplate="t=%{x:.4g} s<br>V=%{y:.6e} J<extra>potential</extra>",
        ),
        row=3,
        col=1,
    )
    fig.update_xaxes(title_text="Mass index j", row=1, col=1, dtick=1)
    fig.update_yaxes(title_text="Mode shape (kg<sup>-1/2</sup>)", row=1, col=1)
    fig.update_xaxes(title_text="Time t (s)", row=2, col=1)
    fig.update_yaxes(title_text="Displacement q (m)", row=2, col=1)
    fig.update_xaxes(title_text="Time t (s)", row=3, col=1)
    fig.update_yaxes(title_text="Energy (J)", row=3, col=1)
    fig.update_layout(
        title=(
            f"Interactive coupled-oscillator dashboard — N={n}, "
            f"{result.params.boundary}, {result.method}"
        ),
        template="plotly_white",
        height=980,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 70, "r": 30, "t": 110, "b": 55},
    )
    return fig


def save_interactive_html(
    engine: SimulationEngine,
    result: SimulationResult,
    path: str | Path = "oscillator_dashboard.html",
    include_plotlyjs: bool | str = "cdn",
) -> Path:
    """Write the interactive Plotly dashboard as an HTML file.

    Parameters
    ----------
    engine : SimulationEngine
    result : SimulationResult
    path : str or Path, default "oscillator_dashboard.html"
    include_plotlyjs : bool or {"cdn"}, default "cdn"
        ``"cdn"`` loads plotly.js from the internet and keeps the file small.
        ``True`` embeds plotly.js for fully offline use.

    Returns
    -------
    pathlib.Path
        The written HTML file.
    """
    fig = build_interactive_figure(engine, result)
    target = Path(path)
    ensure_directory(target.parent)
    fig.write_html(target, include_plotlyjs=include_plotlyjs, full_html=True)
    return target

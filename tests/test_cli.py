"""End-to-end tests for the command-line interface and exported files."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from coupled_oscillators.cli import main


def test_run_command_writes_all_outputs(tmp_path):
    output = tmp_path / "run"
    code = main(
        [
            "run",
            "--n-masses",
            "4",
            "--mode",
            "2",
            "--amplitude",
            "0.05",
            "--t-end",
            "2",
            "--dt",
            "0.02",
            "--method",
            "verlet",
            "--store-every",
            "2",
            "--output-dir",
            str(output),
        ]
    )
    assert code == 0
    expected = {
        "simulation_data.npz",
        "observables.csv",
        "summary.json",
        "mode_shapes.png",
        "time_series.png",
        "energy.png",
        "dispersion.png",
        "dashboard.png",
        "dashboard.html",
        "report.md",
    }
    present = {path.name for path in output.iterdir()}
    assert expected.issubset(present)

    for name in ("mode_shapes.png", "time_series.png", "energy.png", "dispersion.png", "dashboard.png"):
        content = (output / name).read_bytes()
        assert content[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(content) > 10_000

    html = (output / "dashboard.html").read_text(encoding="utf-8")
    assert "<html>" in html.lower()
    assert "plotly" in html.lower()
    assert "mode 1" in html

    report = (output / "report.md").read_text(encoding="utf-8")
    assert "# Coupled Oscillator Simulation Report" in report
    assert "pure mode 2" in report
    assert "Normal-mode frequencies" in report

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_masses"] == 4
    assert summary["method"] == "verlet"
    assert summary["initial_mode"] == 2
    assert summary["n_steps"] == 100
    assert summary["n_samples"] == 51  # every second step from 0 to 100

    frame = pd.read_csv(output / "observables.csv")
    assert len(frame) == 51
    assert frame["time_s"].iloc[-1] == 2.0
    with np.load(output / "simulation_data.npz") as data:
        assert data["q_m"].shape == (51, 4)
        assert np.max(np.abs(data["total_energy_J"] - data["total_energy_J"][0])) < 1e-6


def test_run_command_inline_html_option(tmp_path):
    output = tmp_path / "inline"
    code = main(
        [
            "run",
            "--n-masses",
            "3",
            "--t-end",
            "1",
            "--dt",
            "0.05",
            "--method",
            "exact",
            "--output-dir",
            str(output),
            "--inline-html",
        ]
    )
    assert code == 0
    html = (output / "dashboard.html").read_text(encoding="utf-8")
    # With inline plotly.js the bundle is embedded, so the page does not rely on a CDN script tag.
    assert len(html) > 2_000_000
    assert "plotly" in html.lower()


def test_run_command_reports_invalid_physics_input(tmp_path, capsys):
    code = main(["run", "--n-masses", "0", "--output-dir", str(tmp_path / "bad")])
    assert code == 2
    captured = capsys.readouterr()
    assert "error:" in captured.err.lower()
    assert "n_masses" in captured.err
    assert not (tmp_path / "bad").exists()


def test_run_command_reports_unstable_step(tmp_path, capsys):
    # N=8 unit chain has omega_max about 1.879 rad/s; dt=5 exceeds Verlet's limit.
    code = main(
        [
            "run",
            "--n-masses",
            "8",
            "--t-end",
            "10",
            "--dt",
            "5",
            "--method",
            "verlet",
            "--output-dir",
            str(tmp_path / "unstable"),
        ]
    )
    assert code == 2
    captured = capsys.readouterr()
    assert "stability limit" in captured.err

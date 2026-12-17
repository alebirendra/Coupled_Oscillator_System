"""Measure eigensolver and time-integration performance.

Run from the project root:

    python scripts/performance_benchmark.py

Writes ``results/performance/performance.csv`` and ``summary.json``. Timings
are machine-dependent; the reported values are wall-clock medians of repeated
calls and are meant for relative comparison on the same machine.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sympy

from coupled_oscillators import ChainParameters, SimulationEngine, solve_eigenproblem
from coupled_oscillators.models import OscillatorChain

OUTPUT = Path("results") / "performance"


def median_time(function, repeats: int = 5) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in (8, 16, 32, 64, 128):
        chain = OscillatorChain(ChainParameters.uniform(n))
        for method in ("dense", "jacobi"):
            if method == "jacobi" and n > 64:
                continue  # Cyclic Jacobi is intentionally a small-matrix cross-check.
            repeats = 5 if n <= 64 else 3
            elapsed = median_time(lambda: solve_eigenproblem(chain, method=method), repeats)
            rows.append(
                {
                    "task": "eigenproblem",
                    "method": method,
                    "n_masses": n,
                    "n_steps": None,
                    "median_time_ms": elapsed * 1.0e3,
                }
            )
            print(f"eigen {method:6s} N={n:4d}: {elapsed * 1.0e3:10.3f} ms")
    frame = pd.DataFrame(rows)

    # Time integration at fixed N and step count.
    integration_rows = []
    params = ChainParameters.uniform(16)
    for method in ("verlet", "rk4", "exact"):
        engine = SimulationEngine(params, eigen_method="dense")
        for n_steps in (1000, 10000, 100000):
            t_end = n_steps * 0.005
            elapsed = median_time(
                lambda: engine.run(t_end=t_end, dt=0.005, method=method, mode=1), repeats=3
            )
            integration_rows.append(
                {
                    "task": "integration",
                    "method": method,
                    "n_masses": 16,
                    "n_steps": n_steps,
                    "median_time_ms": elapsed * 1.0e3,
                }
            )
            print(f"integrate {method:6s} steps={n_steps:6d}: {elapsed * 1.0e3:10.3f} ms")
    frame = pd.concat([frame, pd.DataFrame(integration_rows)], ignore_index=True)
    frame.to_csv(OUTPUT / "performance.csv", index=False)

    summary = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sympy": sympy.__version__,
            "pandas": pd.__version__,
        },
        "notes": [
            "Median wall-clock times on the benchmark machine; absolute values are machine-dependent.",
            "Jacobi is skipped for N > 64 because it is an O(N^3) per sweep cross-check, not a large-scale solver.",
            "Eigenproblem timings exclude OscillatorChain construction and include only solve_eigenproblem.",
        ],
        "rows": frame.to_dict(orient="records"),
    }
    with (OUTPUT / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(f"Wrote {OUTPUT / 'performance.csv'}")


if __name__ == "__main__":
    main()

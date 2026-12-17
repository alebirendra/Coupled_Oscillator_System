"""Generate ``data/reference_modes.json`` from closed-form expressions.

The reference frequencies are evaluated with SymPy at 50 decimal digits of
precision and stored as double-precision numbers. Run from the project root:

    python scripts/generate_reference_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET = PROJECT_ROOT / "data" / "reference_modes.json"
PACKAGE_TARGET = PROJECT_ROOT / "src" / "coupled_oscillators" / "data" / "reference_modes.json"


def exact_frequencies(n: int, mass: float, spring: float, boundary: str) -> list[float]:
    """Return sorted exact frequencies from the uniform-chain dispersion formulas."""
    m = sp.Rational(str(mass))
    k = sp.Rational(str(spring))
    omega0 = 2 * sp.sqrt(k / m)
    if boundary == "fixed":
        order = range(1, n + 1)
        expressions = [
            omega0 * sp.sin(sp.pi * index / (2 * (n + 1))) for index in order
        ]
    elif boundary == "free":
        expressions = [
            omega0 * sp.sin(sp.pi * index / (2 * n)) for index in range(0, n)
        ]
    elif boundary == "periodic":
        expressions = [
            omega0 * sp.Abs(sp.sin(sp.pi * index / n)) for index in range(0, n)
        ]
    else:
        raise ValueError(f"Unsupported boundary: {boundary}")
    numeric = [(expr, float(sp.N(expr, 50))) for expr in expressions]
    numeric.sort(key=lambda item: item[1])
    return [value for _, value in numeric]


def main() -> int:
    cases = []
    for n in (3, 4, 5, 6):
        for boundary in ("fixed", "free", "periodic"):
            cases.append((n, 1.0, 1.0, boundary))
    cases.extend(
        [
            (5, 2.5, 4.0, "fixed"),
            (4, 0.8, 1.7, "free"),
            (5, 1.3, 2.2, "periodic"),
            (1, 1.4, 2.6, "fixed"),
        ]
    )

    payload = {
        "description": (
            "Analytical eigenfrequencies of uniform one-dimensional coupled "
            "oscillator chains, evaluated from closed-form dispersion relations."
        ),
        "formula": {
            "fixed": "omega_n = 2*sqrt(k/m)*sin(n*pi/(2*(N+1))), n=1..N",
            "free": "omega_n = 2*sqrt(k/m)*sin(n*pi/(2*N)), n=0..N-1",
            "periodic": "omega_n = 2*sqrt(k/m)*abs(sin(pi*n/N)), n=0..N-1, sorted ascending",
        },
        "units": "rad/s (angular frequency); masses in kg; spring constants in N/m",
        "method": (
            "SymPy symbolic expression evaluated with evalf(50), then rounded "
            "to IEEE-754 double precision. No numerical eigensolver is used."
        ),
        "sympy_version": sp.__version__,
        "generated_by": "scripts/generate_reference_data.py",
        "cases": [],
    }
    for n, mass, spring, boundary in cases:
        frequencies = exact_frequencies(n, mass, spring, boundary)
        payload["cases"].append(
            {
                "name": f"uniform_{boundary}_N{n}_m{mass:g}_k{spring:g}",
                "n_masses": n,
                "mass_kg": mass,
                "spring_constant_N_m": spring,
                "boundary": boundary,
                "frequencies_rad_s": frequencies,
            }
        )

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    for target in (TARGET, PACKAGE_TARGET):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        print(f"Wrote {len(cases)} reference cases to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

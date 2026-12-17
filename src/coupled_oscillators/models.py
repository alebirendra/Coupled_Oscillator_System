"""Validated physical model of a one-dimensional coupled oscillator chain."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from numpy.typing import NDArray

from . import physics

__all__ = ["Boundary", "ChainParameters", "OscillatorChain"]

Boundary = Literal["fixed", "free", "periodic"]
_BOUNDARIES = ("fixed", "free", "periodic")


def _positive_finite(value: object, name: str, *, allow_zero: bool = False) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number.") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    if allow_zero:
        if number < 0.0:
            raise ValueError(f"{name} must be non-negative; got {number}.")
    elif number <= 0.0:
        raise ValueError(f"{name} must be positive; got {number}.")
    return number


def _normalize_masses(value: float | Sequence[float], n: int) -> tuple[float, ...]:
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("masses must be a real scalar or a one-dimensional sequence.") from exc
    if arr.ndim == 0:
        mass = _positive_finite(arr, "mass")
        return tuple(float(mass) for _ in range(n))
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError(
            f"masses must be a scalar or a sequence with length n_masses={n}; got shape {arr.shape}."
        )
    result = []
    for index, item in enumerate(arr):
        result.append(_positive_finite(item, f"masses[{index}]"))
    return tuple(result)


def _normalize_springs(
    value: float | Sequence[float], expected: int, *, periodic: bool
) -> tuple[tuple[float, ...], float | None]:
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "spring_constants must be a real scalar or a one-dimensional sequence."
        ) from exc
    kind = "N" if periodic else "N-1"
    if arr.ndim == 0:
        k = _positive_finite(arr, "spring constant")
        return tuple(float(k) for _ in range(expected)), float(k)
    if arr.ndim != 1 or arr.shape[0] != expected:
        raise ValueError(
            f"spring_constants must be a scalar or a sequence with length {kind}="
            f"{expected} for this boundary condition; got shape {arr.shape}."
        )
    result = [
        _positive_finite(item, f"spring_constants[{index}]")
        for index, item in enumerate(arr)
    ]
    return tuple(result), None


@dataclass(frozen=True)
class ChainParameters:
    """Physical and boundary parameters of a 1D chain of point masses.

    Parameters
    ----------
    n_masses : int, default 8
        Number of masses ``N >= 1``.
    masses : float or sequence of float, default 1.0
        A common mass in kg (scalar) or one mass per oscillator in kg.
    spring_constants : float or sequence of float, default 1.0
        Coupling spring constants in N/m. A scalar sets every coupling.
        A sequence must have length ``N-1`` for ``fixed``/``free`` and length
        ``N`` for ``periodic`` (spring ``N`` joins mass ``N`` to mass ``1``).
    boundary : {"fixed", "free", "periodic"}, default "fixed"
        * ``fixed``: mass 1 connects to a left wall through ``k_left`` and
          mass N connects to a right wall through ``k_right``.
        * ``free``: no wall springs; uniform translation is a zero mode.
        * ``periodic``: ring geometry.
    k_left, k_right : float or None, default None
        Wall spring constants in N/m for fixed chains. ``None`` uses the first
        coupling for ``k_left`` and the last coupling for ``k_right``. For a
        single mass with a scalar spring input, both default to that scalar.
        Zero is allowed and means no wall spring. Ignored for free and
        periodic chains.

    Notes
    -----
    All masses and coupling spring constants must be finite and strictly
    positive. Wall springs may be zero. Hooke's law is assumed, so
    displacements must remain small enough for the linear approximation to
    hold.
    """

    n_masses: int = 8
    masses: float | Sequence[float] = 1.0
    spring_constants: float | Sequence[float] = 1.0
    boundary: Boundary = "fixed"
    k_left: float | None = None
    k_right: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.n_masses, (bool, np.bool_)) or not isinstance(
            self.n_masses, (int, np.integer)
        ):
            raise TypeError("n_masses must be an integer.")
        n = int(self.n_masses)
        if n < 1:
            raise ValueError("n_masses must be at least 1.")
        boundary = str(self.boundary).lower()
        if boundary not in _BOUNDARIES:
            raise ValueError(f"boundary must be one of {_BOUNDARIES}; got {self.boundary!r}.")

        mass_vector = _normalize_masses(self.masses, n)
        expected_springs = n if boundary == "periodic" else n - 1
        couplings, scalar_spring = _normalize_springs(
            self.spring_constants, expected_springs, periodic=(boundary == "periodic")
        )

        left: float
        right: float
        if boundary == "fixed":
            default_left = scalar_spring
            if default_left is None:
                default_left = couplings[0] if couplings else 1.0
            default_right = scalar_spring
            if default_right is None:
                default_right = couplings[-1] if couplings else 1.0
            left = _positive_finite(
                default_left if self.k_left is None else self.k_left, "k_left", allow_zero=True
            )
            right = _positive_finite(
                default_right if self.k_right is None else self.k_right, "k_right", allow_zero=True
            )
        else:
            left = 0.0
            right = 0.0

        object.__setattr__(self, "n_masses", n)
        object.__setattr__(self, "boundary", boundary)
        object.__setattr__(self, "masses", mass_vector)
        object.__setattr__(self, "spring_constants", couplings)
        object.__setattr__(self, "k_left", left)
        object.__setattr__(self, "k_right", right)

    @classmethod
    def uniform(
        cls,
        n_masses: int = 8,
        mass: float = 1.0,
        spring_constant: float = 1.0,
        boundary: Boundary = "fixed",
    ) -> "ChainParameters":
        """Construct a uniform chain with wall springs equal to the coupling."""
        return cls(
            n_masses=n_masses,
            masses=mass,
            spring_constants=spring_constant,
            boundary=boundary,
        )

    @property
    def masses_array(self) -> NDArray[np.float64]:
        """Masses as a float array in kg."""
        return np.asarray(self.masses, dtype=float)

    @property
    def couplings_array(self) -> NDArray[np.float64]:
        """Coupling spring constants as a float array in N/m."""
        return np.asarray(self.spring_constants, dtype=float)

    @property
    def is_uniform(self) -> bool:
        """True when all masses, couplings, and active wall springs are equal."""
        masses = self.masses_array
        if not np.allclose(masses, masses[0], rtol=1e-12, atol=0.0):
            return False
        n = self.n_masses
        couplings = self.couplings_array
        if n == 1:
            if self.boundary == "fixed":
                return bool(np.isclose(self.k_left, self.k_right, rtol=1e-12, atol=0.0))
            return True
        if not np.allclose(couplings, couplings[0], rtol=1e-12, atol=0.0):
            return False
        if self.boundary == "fixed":
            reference = couplings[0]
            return bool(
                np.isclose(self.k_left, reference, rtol=1e-12, atol=0.0)
                and np.isclose(self.k_right, reference, rtol=1e-12, atol=0.0)
            )
        return True

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dictionary of the normalized parameters."""
        return {
            "n_masses": self.n_masses,
            "masses": list(self.masses),
            "spring_constants": list(self.spring_constants),
            "boundary": self.boundary,
            "k_left": self.k_left,
            "k_right": self.k_right,
        }


class OscillatorChain:
    """Linear 1D chain with mass matrix ``M`` and stiffness matrix ``K``.

    The equation of motion is ``M q'' + K q = 0``. The potential energy is
    ``V = 1/2 q^T K q``, where ``K`` is assembled spring by spring so that it
    is symmetric and positive semidefinite by construction for non-negative
    spring constants.

    Examples
    --------
    >>> chain = OscillatorChain(ChainParameters.uniform(4))
    >>> chain.stiffness_matrix().shape
    (4, 4)
    >>> chain.masses
    array([1., 1., 1., 1.])
    """

    def __init__(self, params: ChainParameters | None = None) -> None:
        if params is None:
            params = ChainParameters()
        if not isinstance(params, ChainParameters):
            raise TypeError("params must be a ChainParameters instance.")
        self.params = params
        self._masses = params.masses_array.copy()
        self._couplings = params.couplings_array.copy()
        self._inverse_mass = 1.0 / self._masses
        self._stiffness = self._assemble_stiffness()
        sqrt_m = np.sqrt(self._masses)
        self._dynamic = self._stiffness / np.outer(sqrt_m, sqrt_m)

    @property
    def n_masses(self) -> int:
        """Number of masses."""
        return self.params.n_masses

    @property
    def boundary(self) -> str:
        """Boundary condition name."""
        return self.params.boundary

    @property
    def masses(self) -> NDArray[np.float64]:
        """Copy of the mass vector in kg."""
        return self._masses.copy()

    @property
    def couplings(self) -> NDArray[np.float64]:
        """Copy of the coupling spring constants in N/m."""
        return self._couplings.copy()

    @property
    def k_left(self) -> float:
        """Left wall spring constant in N/m (zero when not fixed)."""
        return float(self.params.k_left)

    @property
    def k_right(self) -> float:
        """Right wall spring constant in N/m (zero when not fixed)."""
        return float(self.params.k_right)

    @property
    def inverse_mass(self) -> NDArray[np.float64]:
        """Copy of ``1 / m_j`` in 1/kg."""
        return self._inverse_mass.copy()

    @property
    def is_uniform(self) -> bool:
        """True when the chain parameters describe a uniform chain."""
        return self.params.is_uniform

    @property
    def uniform_mass(self) -> float:
        """Common mass in kg. Raises ValueError for a non-uniform mass vector."""
        if not np.allclose(self._masses, self._masses[0], rtol=1e-12, atol=0.0):
            raise ValueError("Chain does not have a single common mass.")
        return float(self._masses[0])

    @property
    def uniform_coupling(self) -> float:
        """Common coupling spring constant in N/m for a uniform chain."""
        n = self.n_masses
        if not self.is_uniform:
            raise ValueError("Chain is not uniform.")
        if n == 1:
            if self.boundary == "fixed":
                return float(self.params.k_left)
            raise ValueError("A one-mass chain without fixed walls has no coupling spring.")
        return float(self._couplings[0])

    def spring_list(self) -> list[tuple[int | None, int | None, float]]:
        """Return springs as ``(i, j, k)`` with zero-based mass indices.

        A wall spring has one endpoint equal to ``None``. Periodic coupling
        springs connect ``i`` to ``(i+1) mod N``. This representation is used
        by the stiffness assembly and by documentation/tests.
        """
        springs: list[tuple[int | None, int | None, float]] = []
        n = self.n_masses
        if self.boundary == "fixed":
            springs.append((None, 0, float(self.params.k_left)))
            for j, k in enumerate(self._couplings):
                springs.append((j, j + 1, float(k)))
            springs.append((n - 1, None, float(self.params.k_right)))
        elif self.boundary == "free":
            for j, k in enumerate(self._couplings):
                springs.append((j, j + 1, float(k)))
        else:
            for j, k in enumerate(self._couplings):
                springs.append((j, (j + 1) % n, float(k)))
        return springs

    def _assemble_stiffness(self) -> NDArray[np.float64]:
        n = self.n_masses
        stiffness = np.zeros((n, n), dtype=float)
        for left, right, k in self.spring_list():
            if left is None:
                # Wall spring: contributes k * q_j^2 / 2.
                stiffness[right, right] += k
            elif right is None:
                stiffness[left, left] += k
            elif left == right:
                # A periodic one-mass self-loop exerts no net force.
                continue
            else:
                stiffness[left, left] += k
                stiffness[right, right] += k
                stiffness[left, right] -= k
                stiffness[right, left] -= k
        return stiffness

    def mass_matrix(self) -> NDArray[np.float64]:
        """Dense diagonal mass matrix ``M`` in kg."""
        return np.diag(self._masses).copy()

    def stiffness_matrix(self) -> NDArray[np.float64]:
        """Copy of the symmetric stiffness matrix ``K`` in N/m."""
        return self._stiffness.copy()

    def dynamic_matrix(self) -> NDArray[np.float64]:
        """Copy of the symmetric dynamic matrix ``M^{-1/2} K M^{-1/2}`` in 1/s^2."""
        return self._dynamic.copy()

    def potential(self, q: NDArray[np.float64] | float) -> NDArray[np.float64] | float:
        """Potential energy in J for displacement ``q`` (N or (n_times, N))."""
        return physics.potential_energy(q, self._stiffness)

    def kinetic(self, p: NDArray[np.float64] | float) -> NDArray[np.float64] | float:
        """Kinetic energy in J for canonical momentum ``p``."""
        return physics.kinetic_energy(p, self._masses)

    def total_energy(
        self, q: NDArray[np.float64], p: NDArray[np.float64]
    ) -> NDArray[np.float64] | float:
        """Total mechanical energy ``T + V`` in J."""
        return self.kinetic(p) + self.potential(q)

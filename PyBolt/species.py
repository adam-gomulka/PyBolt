"""The evolved species X: its mass, internal dof and statistics, and its equilibrium
distribution, number density and comoving abundance."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.special import kve

from .constants import Zeta3
from .cosmology import s_ent

STATISTICS = {"b": "Bose-Einstein", "f": "Fermi-Dirac", "m": "Maxwell-Boltzmann"}

# At or below this m/T the massless closed forms are used: their relative error is
# of order (m/T)^2.
MASSLESS_LIMIT = 1e-6
# At or above this m/T, n_eq of bosons and fermions uses the Bessel series, whose
# terms fall like e^{-k m/T}; below it, quadrature over q.
SERIES_THRESHOLD = 1.0
MAX_SERIES_TERMS = 50

# n_eq / (g T^3 / pi^2) of a massless species.
_MASSLESS_DENSITY = {"b": Zeta3, "f": 0.75 * Zeta3, "m": 1.0}


@dataclass(frozen=True)
class Species:
    """The particle X a Model evolves.

    mass: [GeV]; g: internal dof; statistics: "b" Bose-Einstein, "f" Fermi-Dirac or
    "m" Maxwell-Boltzmann. The default is the massless g = 1 boson every process
    assumed before species existed.
    """

    mass: float = 0.0
    g: float = 1.0
    statistics: str = "b"

    def __post_init__(self):
        if self.statistics not in STATISTICS:
            raise ValueError("statistics must be one of {}, got {!r}".format(
                ", ".join(STATISTICS), self.statistics))
        if not self.mass >= 0.0:
            raise ValueError("mass must be non-negative, got {!r}".format(self.mass))
        if not self.g > 0.0:
            raise ValueError("g must be positive, got {!r}".format(self.g))

    def f_eq(self, T: float, q: np.ndarray) -> np.ndarray:
        """Physical equilibrium distribution at bath temperature T, with
        E/T = sqrt(q^2 + (mass/T)^2). [1]"""

        q = np.asarray(q, dtype=float)
        E = np.sqrt(q**2 + (self.mass / T) ** 2)
        if self.statistics == "b":
            # 1/(e^E - 1) without overflowing at large E.
            return np.exp(-E) / -np.expm1(-E)
        if self.statistics == "f":
            # 1/(e^E + 1) without overflowing at large E.
            return np.exp(-E) / (1.0 + np.exp(-E))
        return np.exp(-E)

    def n_eq(self, T: float) -> float:
        """Equilibrium number density at temperature T [GeV^3]."""

        return self.n_eq_scaled(T) * np.exp(-self.mass / T)

    def n_eq_scaled(self, T: float) -> float:
        """n_eq(T) e^{mass/T} [GeV^3]: finite and non-zero however large mass/T is,
        where n_eq itself underflows to 0 beyond mass/T ~ 700."""

        z = self.mass / T
        if z <= MASSLESS_LIMIT:
            n = self.g * _MASSLESS_DENSITY[self.statistics] * T**3 / np.pi**2
            return n * np.exp(z)
        if self.statistics == "m":
            return self.g * self.mass**2 * T * kve(2, z) / (2 * np.pi**2)
        if z >= SERIES_THRESHOLD:
            # kn(2, k z) e^{z} = kve(2, k z) e^{-(k - 1) z}.
            sign = 1.0 if self.statistics == "b" else -1.0
            total = 0.0
            for k in range(1, MAX_SERIES_TERMS + 1):
                term = sign ** (k + 1) * kve(2, k * z) * np.exp(-(k - 1) * z) / k
                total += term
                if total == 0.0 or abs(term) < 1e-16 * abs(total):
                    break
            return self.g * self.mass**2 * T * total / (2 * np.pi**2)
        # z < 1 here, so the factor e^{z} cannot overflow.
        integral = quad(lambda q: q * q * float(self.f_eq(T, q)), 0.0, np.inf,
                        epsabs=0.0, epsrel=1e-12, limit=200)[0]
        return self.g * T**3 * integral * np.exp(z) / (2 * np.pi**2)

    def Y_eq(self, T: float) -> float:
        """Equilibrium comoving abundance n_eq/s at temperature T [1]."""

        return self.n_eq(T) / float(s_ent(T))

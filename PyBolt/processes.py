import warnings

import numpy as np
from abc import ABC
from scipy.interpolate import CubicSpline
from scipy.special import kve  # Bessel functions
from scipy.integrate import quad
from .cosmology import nmeq, npheq, s_ent
from .constants import e_g
from .species import Species

# Default number of x nodes in Process.tabulate. Over x in [1e-3, 30] this matches
# adaptive quadrature to ~1e-7, the accuracy of the quadrature itself.
N_TABULATION_POINTS = 200

# Extra range in log x at each end of the table; LSODA steps slightly past the
# integration interval.
TABULATION_LOG_MARGIN = 0.02


# Classes of processes
class Process(ABC):
    """
    Base class for all the processes.

    A subclass implements ``collision(T, q, f, f_eq)`` and ``number_rate(T, Y)``,
    which see the bath temperature and the physical distribution. The legacy
    ``collisionTerm(x, q, q^2 f, q^2 f_eq)`` and ``rate(x, Y)``, with x = m1/T, are
    derived from them. A subclass that still implements only the legacy pair keeps
    working: the new methods are then derived from it, with a DeprecationWarning.
    """

    # (new method, legacy method): a subclass must override at least one of each.
    _METHOD_PAIRS = (("collision", "collisionTerm"), ("number_rate", "rate"))

    # Whether this process's kinematics handle a massive X. A Model warns when a
    # process without it runs with a mass that is not negligible against T.
    massive_X_supported = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for new, legacy in Process._METHOD_PAIRS:
            if getattr(cls, new) is getattr(Process, new) and \
                    getattr(cls, legacy) is getattr(Process, legacy):
                # The base versions call each other, so neither may be missing.
                raise TypeError(
                    "{} must implement {} (or the deprecated {})".format(
                        cls.__name__, new, legacy)
                )

    def __init__(self, m1: float, g_1: float, coupling: float, simplify: bool = False):
        if type(self) is Process:
            raise TypeError(
                "Process is a base class; subclass it and implement collision() and "
                "number_rate()"
            )
        self._m1 = m1
        self._g_1 = g_1
        self._coupling = coupling
        self.simplify = simplify
        self._kernel_table = None
        self._kernel_table_q = None
        self._species = None  # bound by bind_species; None means the massless boson

    @property
    def species(self) -> Species:
        """The species X this process produces or destroys. A process that was never
        bound reports the massless g = 1 boson."""

        # getattr: a subclass whose __init__ skips Process.__init__ has no _species.
        species = getattr(self, "_species", None)
        return Species() if species is None else species

    def bind_species(self, species: Species) -> "Process":
        """Bind the species X. Model.add_process does this with the model's species.

        Re-binding an equal species is a no-op; binding a different one raises
        ValueError, so a process cannot serve two different X. Returns ``self``.
        """

        if not isinstance(species, Species):
            raise TypeError("bind_species takes a Species, got {!r}".format(species))
        bound = getattr(self, "_species", None)
        if bound is not None:
            if bound != species:
                raise ValueError(
                    "{} is already bound to {}; it cannot also serve {}".format(
                        type(self).__name__, bound, species)
                )
            return self
        self._check_species(species)
        self._species = species
        return self

    def _check_species(self, species: Species) -> None:
        """Refuse a species this process cannot describe. No check by default."""

    def collision(self, T: float, q: np.array, f: np.array, f_eq: np.array) -> np.array:
        """
        The collision term of particle X that enters the phase-space Boltzmann equation

        Returns C[f]/T [GeV], with E (d/dt - H p d/dp) f = C[f] / (2 g_X).

        Parameters
        ----------
        T: float
            The bath temperature [GeV]
        q: np.array
            The vector of momenta of particle X divided by T [1]
        f: np.array
            The distribution function of X (same size as q) [1]
        f_eq: np.array
            The equilibrium distribution of X [1]
        """

        warnings.warn(
            "{} implements the deprecated collisionTerm(x, q, q^2 f, q^2 f_eq); "
            "implement collision(T, q, f, f_eq) instead".format(type(self).__name__),
            DeprecationWarning, stacklevel=2,
        )
        return self.collisionTerm(self._m1 / T, q, q**2 * f, q**2 * f_eq)

    def number_rate(self, T: float, Y: float) -> float:
        """
        The rate that enters the number density Boltzmann equation [GeV**4]

        Parameters
        ----------
        T: float
            The bath temperature [GeV]
        Y: float
            The comoving abundance of particle X at that temperature
        """

        warnings.warn(
            "{} implements the deprecated rate(x, Y); implement number_rate(T, Y) "
            "instead".format(type(self).__name__),
            DeprecationWarning, stacklevel=2,
        )
        return self.rate(self._m1 / T, Y)

    def collisionTerm(self, x: float, q: np.array, f: np.array, feq: np.array) -> np.array:
        """
        Deprecated: use ``collision(T, q, f, f_eq)``.

        The collision term on the legacy interface: x = m1/T, and f and feq are q^2
        times the distribution function. Returns C[f]/T [GeV] for f itself.
        """

        warnings.warn(
            "collisionTerm(x, q, q^2 f, q^2 f_eq) is deprecated; use "
            "collision(T, q, f, f_eq) with T = m1/x and the physical f",
            DeprecationWarning, stacklevel=2,
        )
        return self.collision(self._m1 / x, q, f / q**2, feq / q**2)

    def rate(self, x: float, Y: float) -> float:
        """
        Deprecated: use ``number_rate(T, Y)``.

        The number-density rate on the legacy interface, x = m1/T [GeV**4].
        """

        warnings.warn(
            "rate(x, Y) is deprecated; use number_rate(T, Y) with T = m1/x",
            DeprecationWarning, stacklevel=2,
        )
        return self.number_rate(self._m1 / x, Y)

    # -- the f-independent kernel ---------------------------------------------
    #
    # The ek integral runs over the energy of an equilibrium bath particle, so it
    # depends only on x and q, not on f or the coupling. It can therefore be
    # tabulated once and reused for every f_a.

    def _lower_limit(self, x: float, q: np.array) -> np.array:
        """Lower limit of the ek integral, per q. [1]"""

        raise NotImplementedError

    def _reduced_integrand(self, t: float, q_i: float, x2: float, a: float) -> float:
        """The ek integrand at ``ek = a + t``, with ``exp(-a)`` divided out.

        ``exp(-a)`` underflows at large x and small q; ``_kernel`` multiplies it
        back in analytically.
        """

        raise NotImplementedError

    def _kernel_prefactor(self, x: float, q: np.array) -> np.array:
        """Everything multiplying the ek integral in the collision term."""

        raise NotImplementedError

    def _reduced_integral(self, x: float, q: np.array) -> np.array:
        """The reduced ek integral evaluated by adaptive quadrature, per q."""

        x2 = x**2
        a = np.broadcast_to(self._lower_limit(x, q), np.shape(q))

        return np.array([
            quad(self._reduced_integrand, 0.0, np.inf, args=(q_i, x2, a_i))[0]
            for q_i, a_i in zip(q, a)
        ])

    def _reduced_integral_at(self, x: float, q: np.array) -> np.array:
        """The reduced integral, from the table when one has been built."""

        if self._kernel_table is None:
            return self._reduced_integral(x, q)

        if not np.array_equal(q, self._kernel_table_q):
            raise ValueError(
                "The kernel table was built for a different q grid. Call tabulate() "
                "again with the grid the solver will use, or drop the table."
            )

        # The cubic spline would extrapolate log I silently outside its nodes.
        log_x = np.log(x)
        lo, hi = self._kernel_table.x[0], self._kernel_table.x[-1]
        if np.any(log_x < lo) or np.any(log_x > hi):
            raise ValueError(
                "x = m1/T = {} is outside the kernel table, which covers x = {:.6g} "
                "to {:.6g}. Call tabulate() with the x = m1/T range of this process "
                "(x * m1/m on a model grid of mass m), or drop the table.".format(
                    x, np.exp(lo), np.exp(hi))
            )

        return np.exp(self._kernel_table(log_x))

    def _kernel(self, x: float, q: np.array) -> np.array:
        """``A(x, q)``: the collision term with the ``f``-dependent factor removed."""

        reduced = self._reduced_integral_at(x, q)
        damping = np.exp(-np.broadcast_to(self._lower_limit(x, q), np.shape(q)))

        return self._kernel_prefactor(x, q) * reduced * damping

    def tabulate(self, x: np.array, q: np.array,
                 n_points: int = N_TABULATION_POINTS) -> "Process":
        """Precompute the reduced integral on a log-spaced x grid and spline it.

        The spline is cubic in (log x, log integral).

        Parameters
        ----------
        x: np.array
            The x = m1/T grid of this process (m1 its own mass) the solve will run
            over. Only its endpoints are used.
        q: np.array
            The momentum grid. The table is tied to it, and ``collision`` will
            refuse a different one.
        n_points: int
            Number of x nodes.

        Returns ``self``, so the call can be chained onto the constructor.
        """

        log_x = np.linspace(
            np.log(x[0]) - TABULATION_LOG_MARGIN,
            np.log(x[-1]) + TABULATION_LOG_MARGIN,
            n_points,
        )
        reduced = np.array([self._reduced_integral(xi, q) for xi in np.exp(log_x)])

        self._kernel_table = CubicSpline(log_x, np.log(reduced), axis=0)
        self._kernel_table_q = np.array(q, copy=True)

        return self

    def adopt_table(self, other: "Process") -> "Process":
        """Reuse another process's kernel table.

        Both processes must be the same class with the same ``simplify`` flag; the
        coupling may differ.

        Returns ``self``, so the call can be chained onto the constructor.
        """

        if type(self) is not type(other):
            raise TypeError(
                f"Cannot adopt a {type(other).__name__} table into a "
                f"{type(self).__name__}: the integrands differ."
            )
        if bool(self.simplify) != bool(other.simplify):
            raise ValueError(
                "Cannot adopt a table built with a different 'simplify' setting: "
                "it selects a different bath distribution under the integral."
            )
        if other._kernel_table is None:
            raise ValueError("The donor process has no table; call tabulate() first.")

        self._kernel_table = other._kernel_table
        self._kernel_table_q = other._kernel_table_q

        return self


class _KernelCollision:
    """``collision`` for a process built on the tabulatable kernel ``A(x, q)``.

    A mixin rather than a Process subclass: Process.__init_subclass__ requires every
    subclass to implement number_rate, which this shared piece does not.
    """

    def collision(self, T, q, f, f_eq):
        C_func = self._kernel(self._m1 / T, q)

        if self.simplify:
            return C_func
        else:
            return (1 - f/f_eq) * C_func


def kallen(a: float, b: float, c: float) -> float:
    """Kallen function lambda(a, b, c) = a^2 + b^2 + c^2 - 2ab - 2ac - 2bc."""

    return a * a + b * b + c * c - 2 * a * b - 2 * a * c - 2 * b * c


class DecayToX(Process): # 1 -> 2 + X
    """
    Two-body decay 1 -> 2 + X of a fermion 1 (mass m1, g_1 dof, Fermi-Dirac in the
    bath) into a fermion 2 (mass m2) and the species X, of any mass and statistics
    (the bound species). collision is used for the fBE, number_rate for the nBE.

    Derivation of collision, in units of T, with x = m1/T, mu = m2/m1,
    mu_X = m_X/m1 and E_X = sqrt(q^2 + (mu_X x)^2):

    - With the bath in equilibrium, f2 (1 - f1) = f1 (1 - f2) e^{E_X}, so the
      gain-minus-loss bracket for X is
      f1 (1 - f2) [(1 +- f) - e^{E_X} f] = f1 (1 - f2) (e^{E_X} -+ 1) (f_eq - f)
      (upper signs for a bosonic X, lower for a fermion; e^{E_X} for MB).
    - For Fermi-Dirac f1, f2 with E2 = E1 - E_X, f1 (1 - f2) = (f(E2) - f(E1)) /
      (e^{E_X} - 1). Over the parent energies E1- <= E1 <= E1+ that kinematics
      allows, int f1 (1 - f2) dE1 =
      [L(E1- - E_X) - L(E1+ - E_X) - L(E1-) + L(E1+)] / (e^{E_X} - 1), with
      L(E) = log(1 + e^{-E}).
    - E1+- = [Delta E_X +- q sqrt(Delta^2 - 4 mu_X^2)] / (2 mu_X^2), with
      Delta = 1 + mu_X^2 - mu^2. The lower root is evaluated in the cancellation-free
      form (Delta^2 x^2 + 4 q^2) / (2 (Delta E_X + q sqrt(...))). For mu_X = 0, E1+
      is infinite.

    Hence C = (1/q) prefactor [L-terms] S (f_eq - f), with the statistics factor
    S = (e^{E_X} -+ 1)/(e^{E_X} - 1): 1 for a bosonic X, coth(E_X/2) for a fermion,
    and e^{E_X}/(e^{E_X} - 1) for MB.
    """

    massive_X_supported = True

    def __init__(self, m1, g_1, coupling,
                 m2: float,
                 Msquared_stripped: float
                ):
        super().__init__(m1 = m1, g_1 = g_1, coupling = coupling)
        self._Msquared = coupling**2*Msquared_stripped
        self._m2 = m2
        self._mu = m2 / m1  # ratio of masses [1]

    def _check_species(self, species):
        if self._m1 <= self._m2 + species.mass:
            raise ValueError(
                "the decay {:g} -> {:g} + {:g} GeV is kinematically closed".format(
                    self._m1, self._m2, species.mass)
            )

    def _width(self):
        """Partial width Gamma(1 -> 2 + X) [GeV]."""

        mu_X = self.species.mass / self._m1
        return (self._Msquared * np.sqrt(kallen(1.0, self._mu**2, mu_X**2))
                / self._m1 / 16 / np.pi)

    def number_rate(self, T, Y):
        x = self._m1 / T
        z = self.species.mass / T

        # production * (1 - Y/Y_eq), with the Boltzmann factors written out so that
        # neither underflows: K1(x) = kve(1, x) e^{-x}, and Y/Y_eq =
        # Y s e^{z} / n_eq_scaled. The inverse decays per X go like e^{-(x - z)},
        # which stays finite where Y_eq (~ e^{-z}) underflows to 0.
        common = 8 * self._width() * self._m1**3 * kve(1, x) / x / (2 * np.pi) ** 2
        production = common * np.exp(-x)
        inverse = (common * Y * float(s_ent(T)) / self.species.n_eq_scaled(T)
                   * np.exp(-(x - z)))
        return production - inverse

    def _statistics_factor(self, E_X):
        """S = (e^{E_X} -+ 1)/(e^{E_X} - 1) for the bound species' statistics."""

        statistics = self.species.statistics
        if statistics == "b":
            return 1.0
        if statistics == "f":
            return 1.0 / np.tanh(E_X / 2.0)
        return -1.0 / np.expm1(-E_X)

    def collision(self, T, q, f, f_eq):
        x = self._m1 / T
        mu_X = self.species.mass / self._m1
        E_X = np.sqrt(q**2 + (mu_X * x) ** 2)

        Delta = 1.0 + mu_X**2 - self._mu**2
        root = np.sqrt(Delta**2 - 4.0 * mu_X**2)
        E_lo = (Delta**2 * x**2 + 4.0 * q**2) / (2.0 * (Delta * E_X + q * root))
        # Physical bounds E1 >= m1 and E2 >= m2; the exact root already satisfies
        # them, so this only absorbs rounding.
        E_lo = np.maximum(E_lo, np.maximum(x, x * self._mu + E_X))

        energy_integral = np.log1p(np.exp(-(E_lo - E_X))) - np.log1p(np.exp(-E_lo))
        if mu_X > 0.0:
            E_hi = (Delta * E_X + q * root) / (2.0 * mu_X**2)
            energy_integral = (energy_integral + np.log1p(np.exp(-E_hi))
                               - np.log1p(np.exp(-(E_hi - E_X))))

        return (
            (2 * self._g_1 * self._Msquared * x / self._m1 / 8 / np.pi / q)
            * energy_integral
            * self._statistics_factor(E_X)
            * (f_eq - f)
        )


def lam_f(x: float, y: float, z: float) -> float:
        """ Auxiliary function for the calculation of the velocity-averaged cross section"""

        return (x - (y+z)**2)*(x - (y-z)**2) # [GeV**4]


class LeptonAnnihilationToAxionMB(_KernelCollision, Process): # l_i + l_j -> X + gamma_k
    """
    Annihilation of two leptons into an axion and a photon. Axion (massless) is the particle of interest in this reaction. The leptons are Maxwell-Boltzmann. We also assume that the axion number of dof is 1.
    """

    def __init__(self, m1, g_1, coupling, simplify: bool = False):
        """
        Parameters
        ----------
        m1 : float
            The mass of the lepton
        g_1 : float
            The number of degrees of freedom of the annihilated particles.
        coupling : float
            The coupling constant for this process (C_l/f_a)
        simplify : bool
            Affects ``collision`` only.
            False (default): Bose-Einstein photon, 1/(1 - exp(-ek)), and the
            inverse process through (1 - f/f_eq).
            True: Maxwell-Boltzmann photon and no inverse process (f << f_eq).
        """
        super().__init__(m1 = m1, g_1 = g_1, coupling = coupling, simplify = simplify)

    def sigma_ann(self, s: float) -> float:
        """ Annihilation cross section """

        return (self._coupling*e_g*self._m1)**2*np.atanh(np.sqrt(1-4*self._m1**2/s))/(s-4*self._m1**2)/4/np.pi # [GeV**(-2)]

    def sigmaV_ann(self, x: float) -> float:
        """ Velocity-averaged annihilation cross section (for MB distributions)"""

        # K1(y)/K2(x)^2 with y = sqrt(s) x/m1 >= 2x, written as kve(1, y) e^{-(y - 2x)}
        # / kve(2, x)^2: kn underflows beyond x ~ 700 and the ratio became 0/0.
        def integrand(s):
            y = np.sqrt(s) * x / self._m1
            return (lam_f(s, self._m1, self._m1) * self.sigma_ann(s)
                    * kve(1, y) * np.exp(-(y - 2 * x)) / np.sqrt(s))

        integral, _ = quad(integrand, 4*self._m1**2, np.inf)

        return x*integral/kve(2,x)**2/8/self._m1**5 # [GeV**-2]
        

    def number_rate(self, T, Y):
        x = self._m1 / T

        return nmeq(x, self._g_1, self._m1)**2*self.sigmaV_ann(x)*(1 - Y/self.species.Y_eq(T)) # [GeV**4]
        

    def _lower_limit(self, x, q):
        return x**2 / q

    def _reduced_integrand(self, t, q_i, x2, a):
        ek = a + t
        w = np.sqrt(1 - x2/(ek*q_i))
        damped = ((2*ek*q_i - x2)*np.arctanh(w) - ek*q_i*w) * np.exp(-t)

        if self.simplify:
            return damped

        # Bose-Einstein factor; expm1 stays accurate as ek -> 0.
        return damped / -np.expm1(-ek)

    def _kernel_prefactor(self, x, q):
        prefactor = self._g_1**2 * (e_g * self._coupling)**2 * self._m1**3

        return prefactor * np.exp(-q) / (q * x * 2 * (2*np.pi)**3)


# Below this v, _primakoff_G uses its Taylor series; the closed form cancels there.
_PRIMAKOFF_SERIES_MAX_V = 0.05
# G(v) = sum_{n>=3} (-1)^(n+1) (n-1)(n-2) / (2n(n+1)) v^(n+1), from n = 3 up.
_PRIMAKOFF_SERIES_COEFFS = tuple((-1.0) ** (n + 1) * (n - 1) * (n - 2) / (2.0 * n * (n + 1))
                                 for n in range(3, 16))


def _primakoff_G(v: np.array) -> np.array:
    """G(v) = (3 + v) log(1 + v) - 5v/2 - v/(2(1 + v)), which is O(v^4) as v -> 0.

    With s = x^2 (1 + v), the s integral of the Primakoff cross section is
    S(s) = 2 x^2 G(v) + const, so S(s+) - S(s-) = 2 x^2 (G(v+) - G(v-)).
    """

    v = np.asarray(v, dtype=float)
    v_small = np.minimum(v, _PRIMAKOFF_SERIES_MAX_V)
    series = np.zeros_like(v_small)
    for coefficient in reversed(_PRIMAKOFF_SERIES_COEFFS):  # Horner in v
        series = series * v_small + coefficient
    series = series * v_small**4
    closed_form = (3 + v) * np.log1p(v) - 2.5 * v - v / (2 * (1 + v))
    return np.where(v < _PRIMAKOFF_SERIES_MAX_V, series, closed_form)


class PrimakoffScatteringMB(_KernelCollision, Process): # l_i + X -> l_j + gamma_k
    """
    Primakoff scattering of axion on a lepton. Axion (massless) is the particle of interest in this reaction. The leptons are Maxwell-Boltzmann, except as described under ``simplify``. We also assume that the axion number of dof is 1.

    g_1 counts the dof of one charge; both l- and l+ scatter, and collision and
    number_rate each count both.
    """

    def __init__(self, m1, g_1, coupling, simplify: bool = False):
        """
        Parameters
        ----------
        m1 : float
            The mass of the lepton
        g_1 : float
            The number of degrees of freedom of the lepton.
        coupling : float
            The coupling constant for this process (C_l/f_a)
        simplify : bool
            Affects ``collision`` only.
            False (default): Fermi-Dirac lepton in the ek integral,
            1/(exp(ek) + 1), and the inverse process through (1 - f/f_eq).
            True: Maxwell-Boltzmann lepton and no inverse process (f << f_eq).
        """
        super().__init__(m1 = m1, g_1 = g_1, coupling = coupling, simplify = simplify)

    def sigma_prim(self, s: float) -> float:
        """ Primakoff scattering cross section """
        
        return (
            (e_g*self._coupling*self._m1)**2
            * (2*s**2*np.log(s/self._m1**2) - 3*s**2 + 4*self._m1**2*s - self._m1**4)
            / s**2/(s-self._m1**2)/32/np.pi
        )# [GeV**-2]

    def sigmaV_prim(self, x: float) -> float:
        """ Velocity-averaged cross section of the Primakoff scattering (for MB distributions)"""

        # K1(y)/K2(x) with y = sqrt(s) x/m1 >= x, written as kve(1, y) e^{-(y - x)}
        # / kve(2, x): kn underflows beyond x ~ 700 and the ratio became 0/0.
        def integrand(s):
            y = np.sqrt(s) * x / self._m1
            return (lam_f(s, self._m1, 0.0) * self.sigma_prim(s)
                    * kve(1, y) * np.exp(-(y - x)) / np.sqrt(s))

        integral, _ = quad(integrand, self._m1**2, np.inf)

        return x**3*integral/kve(2,x)/16/self._m1**5 # [GeV**-2]


    def number_rate(self, T, Y):
        x = self._m1 / T

        return 2*nmeq(x, self._g_1, self._m1)*npheq(T)*self.sigmaV_prim(x)*(1 - Y/self.species.Y_eq(T)) # [GeV**4]
        

    def _lower_limit(self, x, q):
        return x

    def _reduced_integrand(self, t, q_i, x2, a):
        ek = a + t

        # S(s+) - S(s-) for s+- = x^2 + 2 ek q +- 2 q sqrt(ek^2 - x^2), written via
        # v+- = s+-/x^2 - 1. Taking S at each end cancels catastrophically at small q.
        x = np.sqrt(x2)
        root = np.sqrt((ek - x) * (ek + x))
        v_plus = 2*q_i*(ek + root)/x2
        v_minus = 2*q_i/(ek + root)
        damped = 2*x2*(_primakoff_G(v_plus) - _primakoff_G(v_minus)) * np.exp(-t)

        if self.simplify:
            return damped

        # Fermi-Dirac factor.
        return damped / (1.0 + np.exp(-ek))

    def _kernel_prefactor(self, x, q):
        prefactor = 2 * self._g_1**2 * (e_g * self._coupling)**2 * self._m1**3

        return prefactor * np.exp(-q) / (q * x * 32 * (2*np.pi)**3)


class SelfAnnihilationNBE(Process): # X X <-> SM SM
    """
    Self-annihilation X X <-> SM SM in the number-density equation, for the freeze-out
    of a thermal relic X: number_rate = <sigma v>(T) (n_eq^2 - n^2), with n = Y s.

    sigma_v(T) returns <sigma v> [GeV^-2]; s_p_wave builds the usual a + 6 b T/m.
    n is the density of X, taken to be self-conjugate (Majorana, or a real scalar).
    For a Dirac X with n counting both X and anti-X, pass <sigma v>/2.

    The process reads only its bound species: bind one, or add the process to a
    Model whose mDM > 0. It has no bath particle, so m1, g_1 and coupling are unset
    and the legacy x-based rate and collisionTerm raise NotImplementedError. The
    phase-space term for freeze-out is not implemented yet: collision raises
    NotImplementedError.
    """

    massive_X_supported = True

    def __init__(self, sigma_v):
        super().__init__(m1=float("nan"), g_1=None, coupling=None)
        self._sigma_v = sigma_v

    def number_rate(self, T, Y):
        """<sigma v>(T) (n_eq^2 - n^2) [GeV**4]; T is a scalar bath temperature."""

        species = self.species
        if species.mass == 0.0:
            raise ValueError(
                "SelfAnnihilationNBE needs a massive species: bind one, or add the "
                "process to a Model with mDM > 0"
            )
        n = Y * float(s_ent(T))
        return self._sigma_v(T) * (species.n_eq(T) ** 2 - n**2) # [GeV**4]

    def collision(self, T, q, f, f_eq):
        raise NotImplementedError(
            "the phase-space term of self-annihilation is not implemented yet; use "
            "solve_nBE for freeze-out"
        )

    def rate(self, x, Y):
        # The legacy wrapper would read T = m1/x with m1 = nan and return NaN.
        raise NotImplementedError(
            "SelfAnnihilationNBE has no m1 to turn x into T; use number_rate(T, Y)"
        )

    def collisionTerm(self, x, q, f, feq):
        raise NotImplementedError(
            "SelfAnnihilationNBE has no m1 to turn x into T, and its phase-space term "
            "is not implemented yet; use solve_nBE for freeze-out"
        )


def s_p_wave(a: float, b: float, mass: float):
    """<sigma v>(T) = a + 6 b T / mass [GeV^-2]: the s- plus p-wave expansion, with
    <v^2> = 6 T / mass."""

    return lambda T: a + 6.0 * b * T / mass

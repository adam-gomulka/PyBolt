import numpy as np
import matplotlib.pyplot as plt
from .cosmology import s_ent, LOG10_T_TABLE_MIN
from .background import StandardCosmology
from .processes import Process
from scipy.integrate import solve_ivp
import time
import logging
import warnings
from typing import Callable

# Silent unless the caller configures logging, e.g. logging.basicConfig(level=logging.INFO).
logger = logging.getLogger(__name__)

P_TYPES = {"b": "boson", "f": "fermion", "m": "Maxwell-Boltzmann"}

# Defaults for solve_nBE. atol sits far below any abundance of interest: freeze-in
# yields for weak couplings reach 1e-10 and less, which atol = 1e-8 swamped.
NBE_SOLVER_OPTIONS = {"method": "Radau", "rtol": 1e-6, "atol": 1e-30}


def _check_x_grid(x: np.array) -> np.array:
    """x = m/T must be positive and strictly increasing; returns it as an array.

    A decreasing grid would make solve_ivp integrate backwards in time.
    """

    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("x grid must be a 1D array of at least 2 points")
    if np.any(x <= 0.0):
        raise ValueError("x grid must be positive (x = m/T)")
    if np.any(np.diff(x) <= 0.0):
        raise ValueError(
            "x grid must be strictly increasing; x = m/T grows as the universe cools"
        )
    return x


def _check_q_grid(q: np.array) -> np.array:
    """The q derivative stencil needs at least 4 positive, uniformly spaced points.

    Returns q as an array.
    """

    q = np.asarray(q, dtype=float)
    if q.ndim != 1 or q.size < 4:
        raise ValueError("q grid must be a 1D array of at least 4 points")
    if np.any(q <= 0.0):
        raise ValueError("q grid must be positive (the equations divide by q)")
    dq = np.diff(q)
    if dq[0] <= 0.0 or not np.allclose(dq, dq[0], rtol=1e-6, atol=0.0):
        raise ValueError(
            "q grid must be increasing and uniformly spaced, e.g. np.linspace; "
            "the derivative in solve_fBE assumes a constant step"
        )
    return q


class Model:
    """
    A class that defines a DM model with all the necessary parameters and processes that are relevant for the DM phase-space evolution,
    as well as a grid of x and q values that is used for the solution of the density and phase-space equations

    The phase-space solver evolves q^2 f(q), not f(q) itself: ``getSolution`` and
    ``equilibriumFunction`` return q^2 times the distribution function. Processes and
    ``add_collision`` terms see the physical f and the temperature T.

    Parameters
    ----------
    m: float
        The mass that sets the integration variable x = m/T [GeV]. Processes added
        with add_process may have any mass; the deprecated addCollisionTerm and
        solve_nBE(x, Rate, ...) still require m1 == m.
    mDM: float
        The mass of DM particle [GeV]
    g_dof: float
        The number of dof of the DM particle [1]
    p_type: str
        The DM particle spin type (b = boson, f = fermion, m = Maxwell-Boltzmann particle)
    x: np.array
        The initial grid of x=m/T values; positive and strictly increasing [1]
    q: np.array
        The initial grid of DM momenta divided by T; positive and uniformly spaced [1]
    background: Background
        The expansion history to solve against. Defaults to StandardCosmology, i.e.
        radiation domination with a conserved comoving entropy.

    The grid can be changed later.
    """

    def __init__(
        self,
        m: float,
        mDM: float,
        g_dof: float,
        p_type: str = "m",
        x: np.array = None,
        q: np.array = None,
        background=None,
    ):
        if x is None:
            x = np.linspace(1.0, 10.0, 10)
        if q is None:
            q = np.linspace(0.1, 20.0, 10)

        if p_type not in P_TYPES:
            raise ValueError(
                "p_type must be one of {}, got {!r}".format(
                    ", ".join("'{}' ({})".format(k, v) for k, v in P_TYPES.items()),
                    p_type,
                )
            )
        x = _check_x_grid(x)
        q = _check_q_grid(q)

        self._m = m
        self._mDM = mDM
        self._g = g_dof
        self._p_type = p_type
        self._bg = StandardCosmology() if background is None else background

        self._x = x
        self._q = q

        self._f = np.zeros(
            (np.size(self._x), np.size(self._q)), dtype=float
        )  # solution of the fBE - matrix of size Nx*Nq
        self._processes = []  # Process objects: collision() for the fBE, number_rate() for the nBE
        self._collisions = []  # func(T, q, f, f_eq) with the physical f
        self._collision_terms = []  # deprecated func(x, q, q^2 f, q^2 f_eq)
        self._Y = None  # solution of the nBE

    def getX(self) -> np.array:
        """ Returns the vector of x values in the grid """

        return self._x

    def getQ(self) -> np.array:
        """ Returns the vector of q values in the grid """

        return self._q

    def getSolution(self) -> np.array:
        """ Returns the solution of the fBE, q^2 f(q), as an Nx x Nq matrix """

        return self._f

    def getAbundance(self) -> np.array:
        """ Returns Y = n/s from the last solve_nBE, on the x grid passed to it """

        return self._Y

    def getBackground(self):
        """ Returns the expansion history the model is being solved against """

        return self._bg

    def changeGrid(self, x_new: np.array, q_new: np.array) -> None:
        """ Changes the x and q grid for the model """

        x_new = _check_x_grid(x_new)
        q_new = _check_q_grid(q_new)

        self._x = x_new
        self._q = q_new
        self._f = np.zeros((np.size(x_new), np.size(q_new)), dtype=float)

    def equilibriumFunction(self, q: np.array) -> np.array:
        """ q^2 f_eq(q) for the DM spin type (massless), for a given vector of q values """

        match self._p_type:
            case "b":
                return q**2 / (np.exp(q) - 1.0)
            case "f":
                return q**2 / (np.exp(q) + 1.0)
            case "m":
                return q**2 * np.exp(-q)

    def add_process(self, process) -> None:
        """Add a Process to both equations: its collision() to solve_fBE and its
        number_rate() to solve_nBE. Its mass need not equal m."""

        if not isinstance(process, Process):
            raise TypeError(
                "add_process takes a Process, got {!r}; use add_collision for a plain "
                "function".format(process)
            )

        cls = type(process)
        legacy = [name for name, new in (("collisionTerm", "collision"),
                                         ("rate", "number_rate"))
                  if getattr(cls, new) is getattr(Process, new)]
        if legacy:
            # The per-call warnings in Process are attributed to PyBolt, which
            # Python's default filters hide; this one lands on the caller's line.
            warnings.warn(
                "{} implements the deprecated {}; implement collision(T, q, f, f_eq) "
                "and number_rate(T, Y) instead".format(cls.__name__, " and ".join(legacy)),
                DeprecationWarning, stacklevel=2,
            )
        self._processes.append(process)

    def add_collision(self, func) -> None:
        """Add func(T, q, f, f_eq) -> C[f]/T [GeV] to the collision integral of the
        fBE. T is the bath temperature [GeV]; f and f_eq are the physical
        distribution, not q^2 times it."""

        if isinstance(getattr(func, "__self__", None), Process):
            raise TypeError(
                "add_collision takes a plain function(T, q, f, f_eq); {!r} is a method "
                "of a Process, use model.add_process(process)".format(func)
            )
        self._collisions.append(func)

    def addCollisionTerm(self, CollTerm) -> None:
        """ Deprecated: use add_process(process) or add_collision(func).

        CollTerm(x, q, f, feq) receives x = m/T and f, feq as q^2 times the
        distribution function, and returns C[f]/T for f itself.
        """

        warnings.warn(
            "addCollisionTerm is deprecated; use add_process(process), or "
            "add_collision(func) with func(T, q, f, f_eq) taking the physical f",
            DeprecationWarning, stacklevel=2,
        )
        self._check_mass_scale(CollTerm)
        self._collision_terms.append(CollTerm)

    def _check_mass_scale(self, term) -> None:
        """Refuse a process whose m1 differs from m: it would read x = m/T as m1/T.

        Only bound methods of a Process can be checked; plain functions are trusted.
        """

        process = getattr(term, "__self__", None)
        if isinstance(process, Process) and \
                getattr(term, "__name__", None) in ("collision", "number_rate"):
            raise TypeError(
                "{}.{} takes T and the physical f, not the legacy x and q^2 f; use "
                "model.add_process(process) instead".format(
                    type(process).__name__, term.__name__)
            )
        if isinstance(process, Process) and not np.isclose(process._m1, self._m):
            raise ValueError(
                "{} has m1 = {:g} GeV but the model has m = {:g} GeV. Processes "
                "read x as m1/T, so the two must be equal.".format(
                    type(process).__name__, process._m1, self._m)
            )

    def _warn_below_dof_table(self, x: np.array) -> None:
        """Warn if the run reaches T below the dof table, where g_rho and h_s are
        extrapolated and miss e+e- annihilation."""

        T_min = self._m / np.max(x)
        if np.log10(T_min) < LOG10_T_TABLE_MIN:
            warnings.warn(
                "the run reaches T = {:.3g} GeV, below the dof table (1 MeV); g_rho "
                "and h_s are extrapolated there and miss e+e- annihilation".format(T_min),
                stacklevel=3,
            )

    def _CI(self, x: float, q: np.array, fq: np.array, f_eq: np.array) -> np.array:
        """ C[f]/T summed over every term; fq is the solver's q^2 f, f_eq the physical
        equilibrium distribution """

        T = self._m / x
        f = fq / q**2

        return sum(
            [p.collision(T, q, f, f_eq) for p in self._processes]
            + [func(T, q, f, f_eq) for func in self._collisions]
            + [term(x, q, fq, q**2 * f_eq) for term in self._collision_terms]
        )

    
    # ***************************************************************************************************
    def solve_fBE(self, f0: np.array, solver_options: dict) -> None:
        """
        The full Boltzmann equation solver function that takes an initial DM distribution (f0: np.array) and computes
        the distribution function on the x grid of the model, integrating the collision terms registered with add_process and
        add_collision (and the deprecated addCollisionTerm)

        f0 and the stored solution are q^2 f(q).

        Authors: Maxim Laletin, Michal Lukawski
        """

        x = self._x
        q = self._q
        self._warn_below_dof_table(x)

        # Sizes of x and q arrays
        sx = x.size
        sq = q.size

        # Step size in q
        dq = q[-1] - q[-2]

        # Physical equilibrium distribution; the solver variable itself is q^2 f.
        f_eq = self.equilibriumFunction(q) / q**2

        def fBE_RHS(x: float, fq: np.array) -> np.array:
            """ The right-hand side of the full Boltzmann equation df/dx = RHS """

            eq = np.sqrt((self._mDM * x / self._m) ** 2 + q**2)

            coeff = float(self._bg.redshift_coeff(self._m / x))

            dfdq = np.zeros_like(fq)

            # Third-order upwind-biased derivative. Momenta drift as
            # dq/dlnx = -coeff*q, so for coeff > 0 information comes from larger q.
            # A centred stencil lets an odd-even sawtooth grow when coeff is large
            # (5/3 under reheating). The stencil fits inside lband = uband = 2.
            if coeff >= 0.0:
                dfdq[1:-2] = (
                    -2.0 * fq[:-3] - 3.0 * fq[1:-2] + 6.0 * fq[2:-1] - fq[3:]
                ) / (6.0 * dq)
                # Outflow edge: one-sided difference.
                dfdq[0] = (-3.0 * fq[0] + 4.0 * fq[1] - fq[2]) / (2.0 * dq)
                # Inflow edge: assume the equilibrium shape.
                dfdq[-2:] = (2 / q[-2:] - q[-2:] / eq[-2:]) * fq[-2:]
            else:
                dfdq[2:-1] = (
                    fq[:-3] - 6.0 * fq[1:-2] + 3.0 * fq[2:-1] + 2.0 * fq[3:]
                ) / (6.0 * dq)
                dfdq[-1] = (3.0 * fq[-1] - 4.0 * fq[-2] + fq[-3]) / (2.0 * dq)
                dfdq[:2] = (2 / q[:2] - q[:2] / eq[:2]) * fq[:2]

            # as defined by Eq. 9 in 2410.18186
            dfq_x = (
                coeff * (q * dfdq - 2 * fq)
                + q**2
                * (self._CI(x, q, fq, f_eq) / (2 * self._g * eq))
                / self._bg.H_t(self._m / x)
            ) / x

            return dfq_x

        logger.info("Starting solve_fBE...")
        start_time = time.time()

        # Solving a system of ODEs for each momentum mode
        fBE_sol = solve_ivp(fBE_RHS, [x[0], x[-1]], f0, t_eval=x, **solver_options)

        if not fBE_sol.success:
            raise RuntimeError(f"solve_fBE integration failed: {fBE_sol.message}")

        total_time = time.time() - start_time
        logger.info(f"solve_fBE completed in {total_time:.2f} seconds")
        self._f = np.transpose(fBE_sol.y)

    # ***************************************************************************************************
    

    def solve_nBE(self, x: np.array, Rate: Callable[[float, float], float] = None,
                  Y0: float = 0.0, solver_options: dict = None) -> np.array:
        """
        Solve the comoving number density Boltzmann equation on the x = m/T grid x,
        from the initial comoving abundance Y0, and return Y on that grid.

        The rate is the sum of number_rate(T, Y) over the processes added with
        add_process. Passing Rate(x, Y) instead, with x = m/T of this model, is
        deprecated, and then the processes registered with add_process are not used.
        solver_options are passed to solve_ivp on top of NBE_SOLVER_OPTIONS.
        The result is also stored and returned by getAbundance(). Raises RuntimeError
        if the integration fails.

        Authors: Maxim Laletin, Adam Gomułka
        """
        x = _check_x_grid(x)

        if Rate is None:
            if not self._processes:
                raise ValueError(
                    "solve_nBE has nothing to integrate: add_process first"
                )
            processes = tuple(self._processes)
            m = self._m

            def Rate(x_, Y_):
                T = m / x_
                return sum(p.number_rate(T, Y_) for p in processes)
        else:
            warnings.warn(
                "passing Rate(x, Y) to solve_nBE is deprecated, and the processes "
                "registered with add_process are not used when it is passed; "
                "add_process(process) and call solve_nBE(x, Y0=...)",
                DeprecationWarning, stacklevel=2,
            )
            self._check_mass_scale(Rate)
        self._warn_below_dof_table(x)

        start_time = time.time()
        last_log_time = start_time
        log_interval = 1  # Log every 1 second
        x_start, x_end = x[0], x[-1]

        def YBE_RHS(x, Y):
            nonlocal last_log_time
            current_time = time.time()

            if current_time - last_log_time >= log_interval:
                elapsed_time = current_time - start_time
                progress = (x - x_start) / (x_end - x_start) * 100
                logger.info(
                    f"Progress: {x}/{x_end}, {progress:.2f}% - Elapsed time: {elapsed_time:.2f} seconds"
                )
                last_log_time = current_time

            # The second term dilutes Y = n/s while entropy is injected; it vanishes
            # in the standard cosmology.
            return (
                Rate(x, Y)
                * (self._bg.H_t(self._m / x) * s_ent(self._m / x) * x) ** (-1)
                - Y * self._bg.dln_sa3_dlnx(self._m / x) / x
            )

        logger.info("Starting solve_nBE...")

        # Solve the differential equation
        sol = solve_ivp(
            YBE_RHS,
            [x_start, x_end],
            [Y0],
            t_eval=x,
            vectorized=True,
            **{**NBE_SOLVER_OPTIONS, **(solver_options or {})},
        )

        if not sol.success:
            raise RuntimeError(f"solve_nBE integration failed: {sol.message}")

        total_time = time.time() - start_time
        logger.info(f"solve_nBE completed in {total_time:.2f} seconds")
        self._Y = sol.y[0]

        return self._Y


    # ***************************************************************************************************


    def getDensity(self) -> np.array:
        """
        Return the comoving density values from the solution of the fBE (by using a trapezoidal rule to integrate the distribution accordingly) [1]
        """

        Y_pde = (
            self._g
            * np.trapezoid(self._f, self._q, axis=1)
            * (self._m / self._x) ** 3
            / 2
            / np.pi**2
            / s_ent(self._m / self._x)
        )

        return Y_pde

    def plot2D(self):
        """ Create a 2D color plot to represent the solution of the fBE in x and q """

        mesh_q, mesh_x = np.meshgrid(self._q, self._x)

        plt.figure()
        plt.pcolormesh(mesh_q, mesh_x, self._f)
        plt.colorbar()
        plt.gca().set_title("fBE solution")
        plt.xlabel("q")
        plt.ylabel("x")
        plt.show()

    def plotFinalPDF(self, ax=None, show=True, f_kwargs=None, eq_kwargs=None):
        """ Plot the final q^2 f(q) against the equilibrium shape with the same number density """

        f_kwargs = {"label": "fBE solution", **(f_kwargs or {})}
        eq_kwargs = {"linestyle": "--", "label": "equilibrium shape, same density",
                     **(eq_kwargs or {})}

        f_final = self._f[-1, :]
        q = self._q

        # Normalised on the grid itself, so it holds for any g_dof and p_type.
        eq_shape = self.equilibriumFunction(q)
        eq_norm = eq_shape * np.trapezoid(f_final, q) / np.trapezoid(eq_shape, q)

        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        line_f, = ax.plot(q, f_final, **f_kwargs)
        line_eq, = ax.plot(q, eq_norm, **eq_kwargs)
        
        
        ax.set_xlabel(r"$q$")
        ax.set_ylabel(r"$q^2 f(q)$")
        ax.set_title("Final distribution function")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.66)
        if show:
            plt.show()

        return fig, ax, {"fBE": line_f, "Equilibrium": line_eq}
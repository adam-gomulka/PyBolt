import numpy as np
from .cosmology import s_ent, LOG10_T_TABLE_MIN
from .background import StandardCosmology
from .processes import Process
from .species import MASSLESS_LIMIT, Species
from .results import FBEResult, NBEResult, SolverInfo, q2_f_eq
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

# A process whose kinematics treat X as massless is accepted, but solve_fBE and
# solve_nBE warn once mass/T exceeds this at the end of the run.
MASSLESS_X_TOLERANCE = 0.1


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

    The phase-space solver evolves q^2 f(q) internally. solve_fBE returns an FBEResult
    exposing both q2f and the physical f, and takes the initial condition as the
    physical f_init; equilibriumFunction returns q^2 f_eq. Processes and add_collision
    terms see the physical f and the temperature T.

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
        self._species = Species(mDM, g_dof, p_type)  # the only copy of mDM, g_dof, p_type
        self._bg = StandardCosmology() if background is None else background

        self._x = x
        self._q = q

        self._fbe_result = None  # FBEResult of the last solve_fBE on this grid
        self._nbe_result = None  # NBEResult of the last solve_nBE
        self._processes = []  # Process objects: collision() for the fBE, number_rate() for the nBE
        self._collisions = []  # func(T, q, f, f_eq) with the physical f
        self._collision_terms = []  # deprecated func(x, q, q^2 f, q^2 f_eq)

    def getX(self) -> np.array:
        """ Returns the vector of x values in the grid """

        return self._x

    def getQ(self) -> np.array:
        """ Returns the vector of q values in the grid """

        return self._q

    def getSolution(self) -> np.array:
        """ Deprecated: use solve_fBE(...).q2f (or .f for the physical f).

        q^2 f(q) of the last solve_fBE as an Nx x Nq matrix; zeros before any solve
        on the current grid. """

        warnings.warn(
            "getSolution is deprecated; use the result of solve_fBE: result.q2f, or "
            "result.f for the physical f", DeprecationWarning, stacklevel=2,
        )
        if self._fbe_result is None:
            return np.zeros((self._x.size, self._q.size), dtype=float)
        return self._fbe_result.q2f

    def getAbundance(self) -> np.array:
        """ Deprecated: use solve_nBE(...).Y. Y = n/s from the last solve_nBE, or None """

        warnings.warn(
            "getAbundance is deprecated; use the result of solve_nBE: result.Y",
            DeprecationWarning, stacklevel=2,
        )
        return None if self._nbe_result is None else self._nbe_result.Y

    def getBackground(self):
        """ Returns the expansion history the model is being solved against """

        return self._bg

    @property
    def species(self) -> Species:
        """The species X this model evolves (mass mDM, g_dof dof, statistics p_type)."""

        return self._species

    def changeGrid(self, x_new: np.array, q_new: np.array) -> None:
        """ Changes the x and q grid for the model """

        x_new = _check_x_grid(x_new)
        q_new = _check_q_grid(q_new)

        self._x = x_new
        self._q = q_new
        self._fbe_result = None

    def equilibriumFunction(self, q: np.array, T: float = None) -> np.array:
        """ q^2 f_eq(q) of the model's species at bath temperature T [GeV]. T may be
        omitted for a massless species, whose f_eq does not depend on it, and for one
        whose mDM/T stays at or below MASSLESS_LIMIT over the whole x grid. """

        if T is None:
            T_min = self._m / np.max(self._x)
            if self._species.mass / T_min > MASSLESS_LIMIT:
                raise ValueError(
                    "the equilibrium of a massive species depends on the temperature; "
                    "call equilibriumFunction(q, T)"
                )
            return q2_f_eq(q, self._species.statistics)
        return q**2 * self._species.f_eq(T, q)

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
        process.bind_species(self._species)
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

    def _warn_massless_only(self, x: np.array) -> None:
        """Warn for each registered process whose kinematics treat X as massless when
        the mass is not negligible at the end of the run."""

        ratio = self._species.mass / (self._m / np.max(x))
        if ratio <= MASSLESS_X_TOLERANCE:
            return
        for process in self._processes:
            if not type(process).massive_X_supported:
                warnings.warn(
                    "{} treats X as massless, but m_DM/T reaches {:.3g} in this run "
                    "(above {:g})".format(type(process).__name__, ratio,
                                          MASSLESS_X_TOLERANCE),
                    UserWarning, stacklevel=3,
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
    def solve_fBE(self, f0: np.array = None, solver_options: dict = None, *,
                  f_init: np.array = None) -> FBEResult:
        """
        The full Boltzmann equation solver function: evolves the DM distribution on the
        x grid of the model from the physical initial distribution f_init (zero if not
        given), integrating the collision terms registered with add_process and
        add_collision (and the deprecated addCollisionTerm). solver_options are passed
        to solve_ivp.

        Returns an FBEResult, which is also what the deprecated getSolution() and
        getDensity() read. Passing f0, q^2 times the initial distribution, is
        deprecated. Raises RuntimeError if the integration fails.

        Authors: Maxim Laletin, Michal Lukawski
        """

        x = self._x
        q = self._q
        if f0 is not None and f_init is not None:
            raise TypeError(
                "pass f_init (the physical f) or the deprecated f0 (q^2 f), not both"
            )
        if f0 is not None:
            warnings.warn(
                "solve_fBE(f0) is deprecated: f0 is q^2 f; pass f_init=... with the "
                "physical f", DeprecationWarning, stacklevel=2,
            )
        initial = f0 if f0 is not None else f_init
        initial = np.zeros_like(q) if initial is None else np.asarray(initial, dtype=float)
        if initial.shape != q.shape:
            raise ValueError(
                "the initial condition needs one value per q grid point, shape "
                "({},); got {}".format(q.size, initial.shape)
            )
        fq0 = initial if f0 is not None else q**2 * initial
        if not (self._processes or self._collisions or self._collision_terms):
            # Free streaming is a valid run, but far more often add_process was missed.
            warnings.warn(
                "solve_fBE has no collision terms, so f_init only redshifts; "
                "add_process(process) or add_collision(func) first, or add a zero "
                "collision to free-stream on purpose",
                UserWarning, stacklevel=2,
            )
        solver_options = dict(solver_options or {})
        self._warn_below_dof_table(x)
        self._warn_massless_only(x)

        species = self._species

        # Sizes of x and q arrays
        sx = x.size
        sq = q.size

        # Step size in q
        dq = q[-1] - q[-2]

        def fBE_RHS(x: float, fq: np.array) -> np.array:
            """ The right-hand side of the full Boltzmann equation df/dx = RHS """

            eq = np.sqrt((species.mass * x / self._m) ** 2 + q**2)
            # Physical equilibrium of the species at this T; the solver variable itself
            # is q^2 f.
            f_eq = species.f_eq(self._m / x, q)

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
                * (self._CI(x, q, fq, f_eq) / (2 * species.g * eq))
                / self._bg.H_t(self._m / x)
            ) / x

            return dfq_x

        logger.info("Starting solve_fBE...")
        start_time = time.time()

        # Solving a system of ODEs for each momentum mode
        fBE_sol = solve_ivp(fBE_RHS, [x[0], x[-1]], fq0, t_eval=x, **solver_options)

        if not fBE_sol.success:
            raise RuntimeError(f"solve_fBE integration failed: {fBE_sol.message}")

        total_time = time.time() - start_time
        logger.info(f"solve_fBE completed in {total_time:.2f} seconds")
        self._fbe_result = FBEResult(
            x=x, q=q, q2f=np.transpose(fBE_sol.y), m=self._m, mDM=species.mass,
            g_dof=species.g, p_type=species.statistics, background=self._bg,
            info=SolverInfo.from_solution(fBE_sol, solver_options, total_time),
        )
        return self._fbe_result

    # ***************************************************************************************************
    

    def solve_nBE(self, x: np.array, Rate: Callable[[float, float], float] = None,
                  Y0: float = 0.0, solver_options: dict = None) -> NBEResult:
        """
        Solve the comoving number density Boltzmann equation on the x = m/T grid x,
        from the initial comoving abundance Y0, and return an NBEResult with Y on
        that grid.

        The rate is the sum of number_rate(T, Y) over the processes added with
        add_process. Passing Rate(x, Y) instead, with x = m/T of this model, is
        deprecated, and then the processes registered with add_process are not used.
        solver_options are passed to solve_ivp on top of NBE_SOLVER_OPTIONS.
        The result is also what the deprecated getAbundance() reads. Raises
        RuntimeError if the integration fails.

        Authors: Maxim Laletin, Adam Gomułka
        """
        x = _check_x_grid(x)

        if Rate is None:
            if not self._processes:
                raise ValueError(
                    "solve_nBE has nothing to integrate: add_process first"
                )
            processes = tuple(self._processes)
            self._warn_massless_only(x)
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
        options = {**NBE_SOLVER_OPTIONS, **(solver_options or {})}
        sol = solve_ivp(
            YBE_RHS,
            [x_start, x_end],
            [Y0],
            t_eval=x,
            vectorized=True,
            **options,
        )

        if not sol.success:
            raise RuntimeError(f"solve_nBE integration failed: {sol.message}")

        total_time = time.time() - start_time
        logger.info(f"solve_nBE completed in {total_time:.2f} seconds")
        self._nbe_result = NBEResult(
            x=x, Y=sol.y[0], Y0=Y0, m=self._m, background=self._bg,
            info=SolverInfo.from_solution(sol, options, total_time),
            species=self._species,
        )
        return self._nbe_result


    # ***************************************************************************************************


    def getDensity(self) -> np.array:
        """ Deprecated: use solve_fBE(...).density(). Comoving density of the last
        solve_fBE on the x grid; zeros before any solve """

        warnings.warn(
            "getDensity is deprecated; use the result of solve_fBE: result.density()",
            DeprecationWarning, stacklevel=2,
        )
        if self._fbe_result is None:
            return np.zeros(self._x.size, dtype=float)
        return self._fbe_result.density()

    def _last_fbe_result_to_plot(self) -> FBEResult:
        if self._fbe_result is None:
            raise RuntimeError("no solve_fBE result to plot; call solve_fBE first")
        return self._fbe_result

    def plot2D(self):
        """ Deprecated: use solve_fBE(...).plot_2d() """

        warnings.warn(
            "plot2D is deprecated; use the result of solve_fBE: result.plot_2d()",
            DeprecationWarning, stacklevel=2,
        )
        self._last_fbe_result_to_plot().plot_2d()

    def plotFinalPDF(self, ax=None, show=True, f_kwargs=None, eq_kwargs=None):
        """ Deprecated: use solve_fBE(...).plot_final(...) """

        warnings.warn(
            "plotFinalPDF is deprecated; use the result of solve_fBE: "
            "result.plot_final()", DeprecationWarning, stacklevel=2,
        )
        return self._last_fbe_result_to_plot().plot_final(
            ax=ax, show=show, f_kwargs=f_kwargs, eq_kwargs=eq_kwargs)

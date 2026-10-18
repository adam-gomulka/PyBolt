"""Results of Model.solve_fBE and Model.solve_nBE.

A result is a snapshot of one solve: it copies the grid, the solution and the model
parameters it needs, so changing the Model afterwards (changeGrid, another solve)
does not change it. Arrays are read-only.
"""

import os
import sys
import types
import warnings
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from .cosmology import s_ent


def q2_f_eq(q: np.ndarray, p_type: str) -> np.ndarray:
    """q^2 f_eq(q) of the massless equilibrium distribution for p_type
    ('b' boson, 'f' fermion, 'm' Maxwell-Boltzmann)."""

    match p_type:
        case "b":
            return q**2 / (np.exp(q) - 1.0)
        case "f":
            return q**2 / (np.exp(q) + 1.0)
        case "m":
            return q**2 * np.exp(-q)
    raise ValueError("p_type must be 'b', 'f' or 'm', got {!r}".format(p_type))


def _frozen(a) -> np.ndarray:
    """A read-only float copy of a."""

    a = np.array(a, dtype=float)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class SolverInfo:
    """Diagnostics of one solve_ivp call."""

    method: str          # integrator name
    options: dict        # read-only copy of the keywords passed to solve_ivp
    status: int
    message: str
    nfev: int
    njev: int
    nlu: int
    elapsed: float       # wall-clock seconds

    @classmethod
    def from_solution(cls, sol, options: dict, elapsed: float) -> "SolverInfo":
        method = options.get("method", "RK45")
        return cls(
            method=getattr(method, "__name__", str(method)),
            options=types.MappingProxyType(dict(options)),
            status=int(sol.status),
            message=str(sol.message),
            nfev=int(sol.nfev),
            njev=int(sol.njev),
            nlu=int(sol.nlu),
            elapsed=float(elapsed),
        )


@dataclass(frozen=True, eq=False)
class FBEResult:
    """Solution of the phase-space Boltzmann equation on an x = m/T, q = p/T grid.

    q2f is q^2 f(q), Nx x Nq; f is the physical distribution.
    """

    x: np.ndarray
    q: np.ndarray
    q2f: np.ndarray
    m: float             # mass setting x = m/T [GeV]
    mDM: float           # DM mass [GeV]
    g_dof: float
    p_type: str
    background: object   # the Background the solve ran against
    info: SolverInfo

    def __post_init__(self):
        for name in ("x", "q", "q2f"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        if self.q2f.shape != (self.x.size, self.q.size):
            raise ValueError("q2f must have shape (Nx, Nq) = ({}, {}), got {}".format(
                self.x.size, self.q.size, self.q2f.shape))

    @property
    def T(self) -> np.ndarray:
        """Bath temperature on the x grid [GeV]."""
        return self.m / self.x

    @property
    def f(self) -> np.ndarray:
        """The physical distribution f(q), Nx x Nq."""
        return self.q2f / self.q**2

    @property
    def f_eq(self) -> np.ndarray:
        """The physical massless equilibrium distribution on the q grid."""
        return q2_f_eq(self.q, self.p_type) / self.q**2

    def density(self) -> np.ndarray:
        """Comoving density Y = n/s on the x grid, by the trapezoidal rule in q [1]."""

        return (
            self.g_dof
            * np.trapezoid(self.q2f, self.q, axis=1)
            * (self.m / self.x) ** 3
            / 2
            / np.pi**2
            / s_ent(self.m / self.x)
        )

    def plot_final(self, ax=None, show=True, f_kwargs=None, eq_kwargs=None):
        """Plot the final q^2 f(q) against the equilibrium shape with the same number
        density. Returns (fig, ax, {"fBE": line, "Equilibrium": line})."""

        f_kwargs = {"label": "fBE solution", **(f_kwargs or {})}
        eq_kwargs = {"linestyle": "--", "label": "equilibrium shape, same density",
                     **(eq_kwargs or {})}

        f_final = self.q2f[-1, :]
        q = self.q

        # Normalised on the grid itself, so it holds for any g_dof and p_type.
        eq_shape = q2_f_eq(q, self.p_type)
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

    def plot_2d(self, ax=None, show=True):
        """Colour plot of q^2 f in q and x. Returns (fig, ax, mesh)."""

        mesh_q, mesh_x = np.meshgrid(self.q, self.x)

        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        mesh = ax.pcolormesh(mesh_q, mesh_x, self.q2f)
        fig.colorbar(mesh, ax=ax)
        ax.set_title("fBE solution")
        ax.set_xlabel("q")
        ax.set_ylabel("x")
        if show:
            plt.show()

        return fig, ax, mesh


# Frames in these directories are skipped when attributing the array-use warning, so
# it lands on the user's line whichever numpy path (asarray, a ufunc, an operator)
# reached NBEResult.
_INTERNAL_DIRS = tuple(
    os.path.dirname(os.path.abspath(path)) + os.sep for path in (__file__, np.__file__)
)


def _warn_array_use() -> None:
    frame, level = sys._getframe(1), 2
    while frame is not None and frame.f_code.co_filename.startswith(_INTERNAL_DIRS):
        frame, level = frame.f_back, level + 1
    warnings.warn(
        "using the solve_nBE result as an array is deprecated; use result.Y",
        DeprecationWarning, stacklevel=level,
    )


@dataclass(frozen=True, eq=False)
class NBEResult(np.lib.mixins.NDArrayOperatorsMixin):
    """Solution of the number-density Boltzmann equation, Y = n/s on the x grid.

    solve_nBE used to return the Y array itself. For that code, the result still
    acts like Y -- indexing, len, iteration, arithmetic, numpy functions -- but each
    such use warns; read result.Y instead.
    """

    x: np.ndarray
    Y: np.ndarray
    Y0: float
    m: float             # mass setting x = m/T [GeV]
    background: object   # the Background the solve ran against
    info: SolverInfo

    def __post_init__(self):
        for name in ("x", "Y"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))

    @property
    def T(self) -> np.ndarray:
        """Bath temperature on the x grid [GeV]."""
        return self.m / self.x

    # -- deprecated: the result as the Y array --------------------------------

    def __array__(self, dtype=None, copy=None):
        _warn_array_use()
        if copy is False:
            raise ValueError("an NBEResult cannot be viewed as an array without a copy")
        return np.array(self.Y, dtype=dtype)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        _warn_array_use()
        inputs = tuple(i.Y if isinstance(i, NBEResult) else i for i in inputs)
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __getitem__(self, key):
        _warn_array_use()
        return self.Y[key]

    def __len__(self):
        _warn_array_use()
        return len(self.Y)

    def __iter__(self):
        _warn_array_use()
        return iter(self.Y)

    @property
    def shape(self):
        _warn_array_use()
        return self.Y.shape

    @property
    def size(self):
        _warn_array_use()
        return self.Y.size

    @property
    def ndim(self):
        _warn_array_use()
        return self.Y.ndim

    @property
    def dtype(self):
        _warn_array_use()
        return self.Y.dtype

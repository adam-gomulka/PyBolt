import numpy as np
from .constants import MPL, Zeta3
from scipy.interpolate import PchipInterpolator  # monotone interpolation
from scipy.integrate import quad
from scipy.special import kn  # Bessel function

# == Extracting the entropy degrees of freedom (taken from 1606.07494) ==

# | log10(T/MeV) | g_rho | g_rho/g_s |
dof_arr = np.array(
    [
        [0.00, 10.71, 1.00228],
        [0.50, 10.74, 1.00029],
        [1.00, 10.76, 1.00048],
        [1.25, 11.09, 1.00505],
        [1.60, 13.68, 1.02159],
        [2.00, 17.61, 1.02324],
        [2.15, 24.07, 1.05423],
        [2.20, 29.84, 1.07578],
        [2.40, 47.83, 1.06118],
        [2.50, 53.04, 1.04690],
        [3.00, 73.48, 1.01778],
        [4.00, 83.10, 1.00123],
        [4.30, 85.56, 1.00389],
        [4.60, 91.97, 1.00887],
        [5.00, 102.17, 1.00750],
        [5.45, 104.98, 1.00023],
    ]
)


G_PLATEAU = 106.75  # all SM dof relativistic

# Not from 1606.07494: the table stops at 282 GeV with g_rho = 104.98, short of the
# plateau. These nodes join it to G_PLATEAU at 10 TeV; the second one is flat, so
# the interpolant reaches the plateau with zero slope and gtilda stays continuous.
# | log10(T/MeV) | g_rho | g_rho/g_s |
plateau_arr = np.array(
    [
        [7.00, G_PLATEAU, 1.0],
        [8.00, G_PLATEAU, 1.0],
    ]
)

nodes = np.vstack([dof_arr, plateau_arr])
gx = nodes[:, 0] - 3  # log10(T/GeV) points
gy = nodes[:, 1]  # g points
hy = nodes[:, 1] / nodes[:, 2]  # h points

# Monotone (PCHIP) interpolation: a cubic spline overshoots between the nodes, which
# made h_s decrease with T, and so gtilda negative, near 10 MeV and 250 GeV.
gy_spline = PchipInterpolator(gx, gy)
hy_spline = PchipInterpolator(gx, hy)

# Above the last node the dofs are clamped to the SM plateau, which the interpolants
# already reach there. Below 1 MeV they still extrapolate.
LOG10_T_TABLE_MAX = gx[-1]  # log10(T/GeV) of the last node (100 TeV)
LOG10_T_TABLE_MIN = gx[0]  # log10(T/GeV) of the first tabulated point


# Functions for density and entropy dofs
g_rho = lambda T: np.where(
    np.log10(T) > LOG10_T_TABLE_MAX, G_PLATEAU, gy_spline(np.log10(T))
)
h_s = lambda T: np.where(
    np.log10(T) > LOG10_T_TABLE_MAX, G_PLATEAU, hy_spline(np.log10(T))
)

# Derivative of the h_s spline in log10 T
dh_dlog10T = hy_spline.derivative()
# gtilda = (1/3) dln h_s/dln T of the h_s above, so that the fBE's momentum redshift
# conserves n/s; zero above the table, where h_s is constant.
gtilda = lambda T: np.where(
    np.log10(T) > LOG10_T_TABLE_MAX,
    0.0,
    dh_dlog10T(np.log10(T)) / (3 * np.log(10.0) * hy_spline(np.log10(T))),
)

# ============== Cosmological quantities ==============

# Hubble parameter in radiation domination
H = lambda T: T**2 / (MPL / np.sqrt(8 * np.pi**3.0 * g_rho(T) / 90))  # GeV

# Reduced Hubble parameter \tilde{H}
H_t = lambda T: H(T) / (1 + gtilda(T))  # GeV

# Entropy density
s_ent = lambda T: h_s(T) * 4 * np.pi**2 * T**3 / 90
# GeV^3

# Comoving equilibrium number density of massless (relativistic) particles [per number of degrees of freedom (!)]
Y_x_eq = lambda T: 90.0 * Zeta3 / (h_s(T) * 4 * np.pi**4)  # 1
# Comoving equilibrium number density of massive non-relativistic particles [per number of degrees of freedom (!)]
Y_x_eq_massive = (
    lambda T, m: 45.0
    / (2 * np.pi**4 * h_s(T))
    * (np.pi / 8) ** (1 / 2)
    * (m / T) ** (3 / 2)
    * np.exp(-m / T)
)  # 1

def nmeq_MB(x: float, g: float, m: float) -> float:
    """ Equilibrium number density for Maxwell-Boltzmann distribution """
    
    return g*m**3*kn(2,x)/2/np.pi**2/x # [GeV**3]
    
def nmeq(x: float, g: float, m: float) -> float: 
    """ Equilibrium number density for fermions (general)"""

    integral, _ = quad(lambda t: np.sqrt(t**2 - x**2)*t/(np.exp(t)+1.0),x,np.inf)
    
    return g*m**3*integral/2/np.pi**2/x**3 # [GeV**3]

# Equilibrium photon number density
npheq = lambda T: 2*Zeta3*T**3/np.pi**2 # [GeV**3]
